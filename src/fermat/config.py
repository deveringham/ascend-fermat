"""fermat.toml loading and validation (spec §5). Unknown keys are errors."""

from __future__ import annotations

import os
import re
import tomllib
import warnings
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid")


def parse_npus(spec: str) -> list[int]:
    """'0-3' / '0,1,2,3' / '0-1,3' -> [0, 1, 2, 3]."""
    out: list[int] = []
    for part in str(spec).replace(" ", ",").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


class SessionCfg(_S):
    name: str = Field(pattern=r"^[a-z0-9-]{1,24}$")
    data_root: str = "runs"


class NodeCfg(_S):
    mode: Literal["remote", "local"] = "remote"
    anode: str = "tools/ascend-node/bin/anode"
    npus: str = "0-3"
    max_parallel: int = Field(4, ge=1, le=4)
    trial_venv: str = "~/fermat-trial-venv"
    startup_timeout_min: float = Field(20, gt=0)
    poll_seconds: float = Field(20, gt=0)

    @property
    def npu_list(self) -> list[int]:
        return parse_npus(self.npus)


_HF_SNAPSHOT = re.compile(r"(?:^|/)models--(?P<org>[^/]+?)--(?P<name>[^/]+)/snapshots/[^/]+/?$")


class ModelCfg(_S):
    path: str
    name: str = Field("", pattern=r"^[A-Za-z0-9_./-]{0,128}$")   # KB identity; "" = derived from path
    served_name: str = Field("model", pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    trust_remote_code: bool = True
    family: str = ""
    moe: bool = False
    mla: bool = False

    @property
    def display_name(self) -> str:
        """`name`, else "org/model" from a Hugging Face cache snapshot path, else the last path part."""
        if self.name:
            return self.name
        m = _HF_SNAPSHOT.search(self.path)
        if m:
            return f"{m['org']}/{m['name']}"
        return Path(self.path.rstrip("/")).name


class WorkloadCfg(_S):
    isl: int = Field(1024, ge=1)
    osl: int = Field(256, ge=1)
    concurrency: int = Field(32, ge=1)
    num_prompts: int = Field(320, ge=1)
    screen_num_prompts: int = Field(128, ge=1)
    warmup_prompts: int = Field(64, ge=1)
    seed: int = 0
    tp: int = Field(1, ge=1)
    max_model_len: int = 2048


class ObjectiveCfg(_S):
    primary: Literal["output_throughput_per_npu", "output_throughput",
                     "total_token_throughput_per_npu"] = "output_throughput_per_npu"
    slo_p99_tpot_ms: float = Field(0, ge=0)
    slo_p99_ttft_ms: float = Field(0, ge=0)


class AccuracyCfg(_S):
    policy: Literal["lossless", "lossy"] = "lossless"
    task: Literal["hellaswag", "gsm8k"] = "hellaswag"  # gsm8k suits chat models; hellaswag any model
    proxy_size: int = Field(200, ge=1, le=200)
    heldout_size: int = Field(800, ge=1, le=800)
    max_drop_points: float = Field(2.0, ge=0)
    concurrency: int = Field(16, ge=1)
    max_tokens: int = Field(512, ge=16)  # gsm8k generations only
    # Logprob divergence from stock (§11.3). Thresholds: max(floor, noise_mult x stock-vs-stock).
    logprob: bool = True
    logprob_passages: int = Field(64, ge=1, le=64)
    logprob_decode_tokens: int = Field(64, ge=8, le=256)
    # Floors calibrated on the node 2026-11-19 (OLMoE, session olmoe-calib-20261119T105321): stock-vs-stock
    # NLL <= 0.00017, decode <= 0.016; lossless candidates NLL <= 0.0004, decode <= 0.0104.
    max_nll_increase: float = Field(0.002, ge=0)  # nats per prefill token (~0.2% perplexity)
    max_decode_delta: float = Field(0.05, ge=0)  # mean |delta logprob| on the decode tokens shared with stock
    logprob_noise_mult: float = Field(3.0, ge=1)


class MeasureCfg(_S):
    benches_per_server: int = Field(2, ge=1)
    confirm_pattern: str = Field("ABBA", pattern=r"^[AB]{2,8}$")
    min_gain: float = Field(0.02, ge=0)  # the noise-study floor; OLMoE measured 2026-11-19
    # Prior for the between-instance CV in confirm CIs (§11.4), pooled with the session's own instances.
    # OLMoE noise study 0.0042 (2026-11-19); DeepSeek-V2-Lite stock-vs-stock in confirms 0.0078 (2026-11-25).
    instance_cv_prior: float = Field(0.005, gt=0)
    instance_cv_prior_df: int = Field(4, ge=0)
    screen_advance_threshold: float = 0.0
    advance_top: int = Field(2, ge=1)

    @field_validator("confirm_pattern")
    @classmethod
    def _both_arms(cls, v: str) -> str:
        if "A" not in v or "B" not in v:
            raise ValueError("confirm_pattern needs both A and B")
        return v


class ProfileCfg(_S):
    """PROFILE phase (spec 2 §6). One profile trial costs about one screen."""
    enabled: bool = False
    after_keep: bool = False
    num_prompts: int = Field(32, ge=1)
    top_ops: int = Field(25, ge=1)
    export_timeout_s: int = Field(900, ge=60)


class SweepCfg(_S):
    """Concurrency sweep after FINALIZE (spec 1 §8, spec 2 §6.4). Descriptive; never decides anything."""
    enabled: bool = False
    ladder: list[int] = [1, 4, 16, 32, 64, 128]
    num_prompts: int = Field(32, ge=1)  # per rung, at least prompt_rounds x concurrency
    prompt_rounds: int = Field(4, ge=1)


class PatchCfg(_S):
    """Stage B: source patches (spec 2 §9, §16). Off unless enabled; LLM-written code always waits for approval."""
    enabled: bool = False
    requests_per_cycle: int = Field(1, ge=0, le=3)
    require_approval: bool = True  # MUST stay true unless the user sets it false (spec 2 §16)
    approval_wait_hours: float = Field(12.0, ge=0)
    poll_seconds: int = Field(60, ge=5)
    policy: str = "space/patch_policy.toml"


class SpecialistCfg(_S):
    """Tool loop budgets of the stage B specialist (spec 2 §10.1)."""
    max_tool_calls: int = Field(40, ge=1, le=200)
    max_tokens_total: int = Field(1_500_000, ge=10_000)
    max_tool_result_chars: int = Field(20_000, ge=1000)
    max_output_tokens: int = Field(32_000, ge=1000)


class BudgetCfg(_S):
    npu_hours: float = Field(6.0, gt=0)
    wall_hours: float = Field(12.0, gt=0)
    llm_usd: float = Field(20.0, ge=0)
    max_cycles: int = Field(8, ge=1)
    plateau_cycles: int = Field(3, ge=1)
    candidates_per_cycle: int = Field(3, ge=1)


class ProposerCfg(_S):
    kind: Literal["llm", "random", "tpe"] = "llm"
    seed: int = 0  # addition: seed for random/tpe and the fake provider
    kb_warm_start: bool = True  # spec 2 §7.1: first PLAN re-tests the closest KB recipe (LLM proposer only)


class EffortCfg(_S):
    planner: str = "high"
    critic: str = "medium"
    analyst: str = "low"
    specialist: str = "high"


class PriceCfg(_S):
    input: float = 4.0
    output: float = 20.0
    cache_read: float = 0.2
    cache_write: float = 5.0  # addition: cache writes are billed above base input


class LLMCfg(_S):
    provider: Literal["anthropic", "openai_compat", "fake"] = "anthropic"
    model: str = "claude-opus-5-5"
    base_url: str = ""
    api_key_env: str = Field("ANTHROPIC_API_KEY", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    digest_max_chars: int = Field(60000, ge=2000)
    critic: bool = True
    effort: EffortCfg = EffortCfg()
    price_usd_per_mtok: PriceCfg = PriceCfg()
    fake_script: str = ""  # addition: fixture file for provider = "fake"


class Config(_S):
    session: SessionCfg
    node: NodeCfg = NodeCfg()
    model: ModelCfg
    workload: WorkloadCfg = WorkloadCfg()
    objective: ObjectiveCfg = ObjectiveCfg()
    accuracy: AccuracyCfg = AccuracyCfg()
    measure: MeasureCfg = MeasureCfg()
    budget: BudgetCfg = BudgetCfg()
    sweep: SweepCfg = SweepCfg()
    profile: ProfileCfg = ProfileCfg()
    patch: PatchCfg = PatchCfg()
    specialist: SpecialistCfg = SpecialistCfg()
    proposer: ProposerCfg = ProposerCfg()
    llm: LLMCfg = LLMCfg()

    @model_validator(mode="after")
    def _cross(self) -> "Config":
        w = self.workload
        if w.max_model_len < w.isl + w.osl:
            raise ValueError(f"workload.max_model_len ({w.max_model_len}) must be >= isl + osl ({w.isl + w.osl})")
        if w.tp > len(self.node.npu_list):
            raise ValueError(f"workload.tp ({w.tp}) exceeds the {len(self.node.npu_list)} devices in node.npus")
        if self.llm.provider == "openai_compat" and not self.llm.base_url:
            raise ValueError("llm.base_url is required for provider openai_compat")
        if self.patch.enabled and self.proposer.kind != "llm":
            raise ValueError("patch.enabled needs proposer.kind = \"llm\" (patch requests come from the planner)")
        if self.node.mode == "local" and self.llm.provider == "anthropic":
            warnings.warn("node.mode = local with the anthropic provider: the API was unreachable from the "
                          "node's region (spec §3); continuing as configured", stacklevel=2)
        return self


class ConfigError(Exception):
    pass


def read_anode_npus(project_root: Path) -> list[int] | None:
    """The project's effective anode NPU budget, with anode's precedence: the ANODE_NPUS variable (one command,
    or the outer job's devices inside a job), then .anode/config.local (per user, not synced), then .anode/config."""
    p = project_root / ".anode" / "config"
    if not p.exists():
        return None
    if os.environ.get("ANODE_NPUS", "").strip():
        return parse_npus(os.environ["ANODE_NPUS"])
    for f in (project_root / ".anode" / "config.local", p):
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            m = re.match(r"\s*npus\s*=\s*([0-9,\- ]+)\s*(#.*)?$", line)
            if m:
                return parse_npus(m.group(1))
    return [0, 1, 2, 3]  # anode default


def load(path: str | Path, project_root: Path | None = None, *, check_env: bool = True) -> Config:
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"{path}: {e}") from e
    try:
        cfg = Config.model_validate(raw)
    except ValueError as e:
        raise ConfigError(f"{path}: {e}") from e
    validate_environment(cfg, project_root or path.resolve().parent, check_env=check_env)
    return cfg


def validate_environment(cfg: Config, project_root: Path, *, check_env: bool = True) -> None:
    anode_npus = read_anode_npus(project_root)
    if anode_npus is not None and not set(cfg.node.npu_list) <= set(anode_npus):
        raise ConfigError(f"node.npus {cfg.node.npus} is not within .anode/config npus {anode_npus}")
    if check_env and cfg.llm.provider != "fake" and cfg.proposer.kind == "llm":
        if not os.environ.get(cfg.llm.api_key_env) and cfg.llm.provider == "anthropic":
            raise ConfigError(f"environment variable {cfg.llm.api_key_env} (llm.api_key_env) is not set")
