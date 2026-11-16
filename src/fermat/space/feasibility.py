"""Deterministic pre-evaluation pruning (spec §10.3). Pure function."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import EffectiveConfig

GIB = 1024**3
HBM_BYTES = 64 * GIB  # 910B3
RESERVE_BYTES = 4 * GIB
DEFAULT_GMU = 0.92  # vLLM 0.23.0 default (harvest)
DEFAULT_MAX_NUM_SEQS = 256
DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "auto": 2}


@dataclass
class Feasibility:
    feasible: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    estimates: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"feasible": self.feasible, "reasons": self.reasons, "warnings": self.warnings,
                "estimates": self.estimates}


def text_config(cfg: dict) -> dict:
    return cfg.get("text_config") or cfg.get("llm_config") or cfg


def kv_bytes_per_token(model_cfg: dict, kv_dtype_bytes: int = 2) -> tuple[float, str]:
    c = text_config(model_cfg)
    layers = int(c.get("num_hidden_layers", 0))
    if "kv_lora_rank" in c and c.get("kv_lora_rank"):
        per = layers * (int(c["kv_lora_rank"]) + int(c.get("qk_rope_head_dim", 0))) * kv_dtype_bytes
        return per, "mla: layers x (kv_lora_rank + qk_rope_head_dim) x dtype_bytes"
    heads = int(c.get("num_attention_heads", 1))
    kv_heads = int(c.get("num_key_value_heads") or heads)
    head_dim = int(c.get("head_dim") or int(c.get("hidden_size", 0)) // max(1, heads))
    layer_types = c.get("layer_types")
    formula = "standard: 2 x layers x kv_heads x head_dim x dtype_bytes"
    if isinstance(layer_types, list) and layer_types:
        full = sum(1 for t in layer_types if "full" in str(t))
        if 0 < full < layers:
            layers = full
            formula += f" (full-attention layers only: {full}; linear-attention state ignored)"
    return 2.0 * layers * kv_heads * head_dim * kv_dtype_bytes, formula


def num_experts(model_cfg: dict) -> int | None:
    c = text_config(model_cfg)
    for k in ("n_routed_experts", "num_experts", "num_local_experts"):
        if c.get(k):
            return int(c[k])
    return None


def check(eff: EffectiveConfig, *, model_cfg: dict, weights_bytes: int, isl: int, osl: int,
          concurrency: int, default_tp: int, n_npus: int) -> Feasibility:
    sa, cc = eff.server_args, eff.compilation_config
    reasons: list[str] = []
    warns: list[str] = []
    tp = int(sa.get("tensor-parallel-size", default_tp))
    dp = int(sa.get("data-parallel-size", 1))
    devices = tp * dp
    if devices > min(n_npus, 4):
        reasons.append(f"needs {devices} devices (tp {tp} x dp {dp}); at most {min(n_npus, 4)} available")

    gmu = float(sa.get("gpu-memory-utilization", DEFAULT_GMU))
    kv_dtype = str(sa.get("kv-cache-dtype", "auto"))
    kvb = 1 if kv_dtype.startswith(("fp8", "int8")) else 2
    kv_tok, formula = kv_bytes_per_token(model_cfg, kvb)
    weights_dev = weights_bytes / max(1, tp)
    kv_need = concurrency * (isl + osl) * kv_tok / max(1, tp)
    budget = gmu * HBM_BYTES
    need = weights_dev + kv_need + RESERVE_BYTES
    if need > budget:
        reasons.append(f"memory: weights/device {weights_dev / GIB:.1f} GiB + KV {kv_need / GIB:.1f} GiB "
                       f"+ reserve 4 GiB = {need / GIB:.1f} GiB > {gmu:.2f} x 64 GiB = {budget / GIB:.1f} GiB")

    seqs = int(sa.get("max-num-seqs", DEFAULT_MAX_NUM_SEQS))
    if seqs < concurrency:
        warns.append(f"max-num-seqs {seqs} < workload concurrency {concurrency}: throttles the workload")
    sizes = cc.get("cudagraph_capture_sizes") or []
    too_big = [s for s in sizes if s > seqs]
    if too_big:
        reasons.append(f"cudagraph_capture_sizes {too_big} exceed max-num-seqs {seqs}")

    # torch_npu refuses level-2 task queueing inside NPU graph capture, which stock vllm-ascend does
    # (cudagraph_mode FULL_AND_PIECEWISE): "Do not support TASK_QUEUE_ENABLE = 2 during NPU graph
    # capture" (smoke session olmoe-smoke-20261116T120411, c0003; tests/fixtures/logs/graph_capture_task_queue_2.log).
    graphs_on = sa.get("enforce-eager") is not True and cc.get("cudagraph_mode", "FULL_AND_PIECEWISE") != "NONE"
    if eff.env.get("TASK_QUEUE_ENABLE") == "2" and graphs_on:
        reasons.append("TASK_QUEUE_ENABLE=2 is rejected during NPU graph capture; it needs enforce-eager "
                       "or cudagraph_mode NONE")

    c = text_config(model_cfg)
    heads = int(c.get("num_attention_heads", 0) or 0)
    if heads and heads % tp:
        reasons.append(f"tp {tp} does not divide {heads} attention heads")
    ne = num_experts(model_cfg)
    if sa.get("enable-expert-parallel") is True:
        if devices < 2:
            reasons.append("enable-expert-parallel needs tp x dp > 1")
        elif ne and ne % devices:
            reasons.append(f"{devices} devices do not divide {ne} routed experts (expert parallel)")

    est = {"devices": devices, "tp": tp, "weights_per_device_gib": round(weights_dev / GIB, 2),
           "kv_bytes_per_token": kv_tok, "kv_formula": formula,
           "required_kv_gib": round(kv_need / GIB, 2), "memory_budget_gib": round(budget / GIB, 2),
           "headroom_gib": round((budget - need) / GIB, 2),
           "max_concurrent_seqs_by_kv": int((budget - weights_dev - RESERVE_BYTES) * max(1, tp)
                                            / max(1.0, (isl + osl) * kv_tok)),
           "max_num_seqs": seqs}
    return Feasibility(not reasons, reasons, warns, est)
