"""Seeded synthetic response surface (spec §17.2). Pure stdlib so tests/fake_vllm can import it.

Works on a materialised config as a plain dict:
    {"server_args": {...}, "env": {...}, "compilation_config": {...}, "additional_config": {...}}

Planted structure (what scenario tests look for):
  * best region: max-num-seqs ~128, cudagraph_mode FULL_DECODE_ONLY, TASK_QUEUE_ENABLE=1, async-scheduling
  * crash regions: gpu-memory-utilization > 0.93 with max-num-seqs > 256 -> OOM;
    cudagraph_mode FULL with enforce-eager -> config error;
    enable-expert-parallel with tensor-parallel-size 1 -> config error;
    TASK_QUEUE_ENABLE=2 with graph capture on -> graph-capture failure (as measured on the node)
  * accuracy-breaking: VLLM_ASCEND_ENABLE_NZ=2 flips 10% of answers to wrong and shifts token
    logprobs by -0.3 nats (decode diverges from stock after 2 tokens)
  * logprobs: every other config differs from stock by up to +-0.005 nats per token (numerics),
    and server instances by up to +-0.002 (run-to-run noise)
"""

from __future__ import annotations

import hashlib
import json
import math
import random

BASE_THROUGHPUT = 1000.0  # output tok/s per NPU for the stock config at the reference concurrency
STOCK_ACCURACY = 0.60

OOM_LINE = "RuntimeError: NPU out of memory. Tried to allocate 2.00 GiB (fake)"
CONFIG_ERROR_LINE = "ValueError: cudagraph_mode FULL is incompatible with enforce_eager (fake)"
EP_ERROR_LINE = "ValueError: enable_expert_parallel requires tensor_parallel_size > 1 (fake)"
# the real line from tests/fixtures/logs/graph_capture_task_queue_2.log
GRAPH_CAPTURE_LINE = ("RuntimeError: Do not support TASK_QUEUE_ENABLE = 2 during NPU graph capture, "
                      "please export TASK_QUEUE_ENABLE=1/0. (fake)")


def _u(*parts: object) -> float:
    """Deterministic uniform [0,1) from the parts."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def rng(*parts: object) -> random.Random:
    return random.Random(int(_u(*parts) * 2**53))


def failure(cfg: dict) -> tuple[str, str] | None:
    """(arm status, log line) if this config cannot start, else None."""
    sa, cc = cfg.get("server_args", {}), cfg.get("compilation_config", {})
    if float(sa.get("gpu-memory-utilization", 0.92)) > 0.93 and int(sa.get("max-num-seqs", 256)) > 256:
        return "server_failed", OOM_LINE
    if cc.get("cudagraph_mode") == "FULL" and sa.get("enforce-eager") is True:
        return "server_failed", CONFIG_ERROR_LINE
    if sa.get("enable-expert-parallel") is True and int(sa.get("tensor-parallel-size", 1)) == 1:
        return "server_failed", EP_ERROR_LINE
    if (cfg.get("env", {}).get("TASK_QUEUE_ENABLE") == "2" and sa.get("enforce-eager") is not True
            and cc.get("cudagraph_mode", "FULL_AND_PIECEWISE") != "NONE"):
        return "server_failed", GRAPH_CAPTURE_LINE
    return None


def throughput_factor(cfg: dict, concurrency: int) -> float:
    sa, env, cc = cfg.get("server_args", {}), cfg.get("env", {}), cfg.get("compilation_config", {})
    f = 1.0
    seqs = int(sa.get("max-num-seqs", 256))
    if seqs < concurrency:
        f *= seqs / concurrency
    f *= 1 + 0.08 * math.exp(-((math.log2(max(seqs, 1)) - 7) ** 2) / 2)
    f /= 1 + 0.08 * math.exp(-((math.log2(256) - 7) ** 2) / 2)  # stock (256) = 1.0
    if int(sa.get("max-num-batched-tokens", 2048)) >= 8192:
        f *= 1.03
    f *= 1 + 0.02 * (float(sa.get("gpu-memory-utilization", 0.92)) - 0.92) / 0.03
    if sa.get("enforce-eager") is True:
        f *= 0.6
    f *= {"FULL_DECODE_ONLY": 1.06, "FULL": 1.04, "NONE": 0.6, "FULL_AND_PIECEWISE": 1.03}.get(
        str(cc.get("cudagraph_mode", "")), 1.0)
    f *= {"2": 1.02, "1": 1.05, "0": 0.97}.get(env.get("TASK_QUEUE_ENABLE", ""), 1.0)
    if sa.get("async-scheduling") is True:
        f *= 1.04
    tp = int(sa.get("tensor-parallel-size", 1))
    f *= 0.8 ** (tp > 1)  # per NPU
    return f


def devices(cfg: dict) -> int:
    return int(cfg.get("server_args", {}).get("tensor-parallel-size", 1))


def bench_metrics(cfg: dict, *, concurrency: int, num_prompts: int, isl: int, osl: int,
                  noise: float) -> dict:
    """vLLM-bench-shaped metrics (vLLM's key names). `noise` is the multiplicative noise draw."""
    per_npu = BASE_THROUGHPUT * throughput_factor(cfg, concurrency) * noise
    out_tp = per_npu * devices(cfg) * min(1.0, concurrency / 32) ** 0.7
    duration = num_prompts * osl / out_tp
    mean_tpot = 1000.0 * min(concurrency, int(cfg.get("server_args", {}).get("max-num-seqs", 256))) / out_tp
    mean_ttft = 40.0 + isl / 20.0 / noise
    return {
        "duration": duration, "completed": num_prompts, "failed": 0,
        "output_throughput": out_tp, "total_token_throughput": out_tp * (isl + osl) / osl,
        "request_throughput": num_prompts / duration,
        "mean_ttft_ms": mean_ttft, "median_ttft_ms": mean_ttft * 0.95, "p99_ttft_ms": mean_ttft * 2.5,
        "mean_tpot_ms": mean_tpot, "median_tpot_ms": mean_tpot * 0.98, "p99_tpot_ms": mean_tpot * 1.3,
    }


def answer_correct(cfg: dict, question_id: str, seed: int = 0) -> bool:
    ok = _u("stock", seed, question_id) < STOCK_ACCURACY
    if ok and _breaks_accuracy(cfg) and _u("flip", question_id) < 0.10:
        ok = False  # only correct answers break
    return ok


def _breaks_accuracy(cfg: dict) -> bool:
    return cfg.get("env", {}).get("VLLM_ASCEND_ENABLE_NZ") == "2"


def _cfg_key(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True)


def token_logprobs(cfg: dict, passage_id: str, n: int, *, instance: int = 0, seed: int = 0,
                   kind: str = "prefill") -> list[float]:
    """Synthetic per-token logprobs of a passage (prefill) or of a greedy continuation (decode)."""
    key = _cfg_key(cfg)  # identical configs share their numerics; different ones differ slightly
    out = []
    for i in range(n):
        lp = -0.1 - 4.0 * _u("lp", kind, seed, passage_id, i)
        lp += (_u("inst", instance, kind, passage_id, i) - 0.5) * 0.004
        lp += (_u("cfg", key, kind, passage_id, i) - 0.5) * 0.005
        if _breaks_accuracy(cfg):
            lp -= 0.3
        out.append(min(0.0, lp))
    return out


def decode_tokens(cfg: dict, passage_id: str, n: int, seed: int = 0) -> list[str]:
    toks = [f" w{int(_u('tok', seed, passage_id, i) * 1000)}" for i in range(n)]
    if _breaks_accuracy(cfg):
        toks = toks[:2] + [f" x{int(_u('bad', passage_id, i) * 1000)}" for i in range(2, n)]
    return toks


def startup_seconds(cfg: dict) -> float:
    s = 120.0
    if cfg.get("server_args", {}).get("enforce-eager") is not True:
        s += 60.0  # graph capture
    return s


ENV_KEYS = ("TASK_QUEUE_ENABLE", "PYTORCH_NPU_ALLOC_CONF", "VLLM_ASCEND_ENABLE_NZ")


def cfg_from_argv(argv: list[str], environ: dict[str, str]) -> dict:
    """Rebuild the config dict from `vllm serve` args (used by tests/fake_vllm)."""
    import json

    cfg: dict = {"server_args": {}, "env": {k: environ[k] for k in ENV_KEYS if k in environ},
                 "compilation_config": {}, "additional_config": {}}
    i = 0
    while i < len(argv):
        a = argv[i]
        if not a.startswith("--"):
            i += 1
            continue
        key = a[2:]
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        has_val = nxt is not None and not nxt.startswith("--")
        if key in ("compilation-config", "additional-config") and has_val:
            cfg[key.replace("-", "_")] = json.loads(nxt)
            i += 2
            continue
        if not has_val:
            if key.startswith("no-"):
                cfg["server_args"][key[3:]] = False
            else:
                cfg["server_args"][key] = True
            i += 1
            continue
        v: object = nxt
        for conv in (int, float):
            try:
                v = conv(nxt)
                break
            except ValueError:
                pass
        cfg["server_args"][key] = v
        i += 2
    return cfg
