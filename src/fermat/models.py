"""Data model (spec §6). Field names are normative; additions are marked.

Everything here is serialised as JSON. Node-side code (`fermat_node`, stdlib
only) reads TrialSpec and writes TrialResult as plain dicts with the same keys.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ScalarArg = int | float | bool | str | list[int]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- candidates


class Patch(_M):
    """A source patch of an installed package (spec 2 §9.1). LLM-written code is data: it runs only after the
    user approved its exact sha256, inside a trial job, through the overlay (spec 2 §2, §9.3, §16)."""

    repo: Literal["vllm", "vllm_ascend"]  # the import package the diff applies to
    base_version: str  # installed version the diff was made against
    diff: str  # unified diff, paths relative to the package root
    sha256: str = ""  # of `diff`, set by the coordinator (never trusted from a proposer)
    origin: Literal["specialist", "upstream"] = "specialist"
    upstream: dict | None = None  # {"repo_url", "commit", "pr": int | None, "title"}
    # sha256 of each edited file's content before this diff, on the mirror after the incumbent chain's patches;
    # set by the gate, checked by the node's overlay builder (spec 2 §9.3 step 3)
    preimages: dict[str, str] = {}

    def sealed(self) -> "Patch":
        """A copy whose sha256 is recomputed from the diff."""
        return self.model_copy(update={"sha256": hashlib.sha256(self.diff.encode("utf-8")).hexdigest()})

    @property
    def key(self) -> str:
        return f"patch.{self.repo}:{self.sha256[:12]}"


class ConfigDelta(_M):
    """The tunable parts of a serving configuration (a delta or a full config)."""

    server_args: dict[str, ScalarArg] = {}
    env: dict[str, str] = {}
    compilation_config: dict[str, Any] = {}
    additional_config: dict[str, Any] = {}
    patches: list[Patch] = []  # addition (spec 2 §9.1): applied in order, after the incumbent chain's patches

    def is_empty(self) -> bool:
        return not (self.server_args or self.env or self.compilation_config or self.additional_config
                    or self.patches)

    def keys(self) -> list[str]:
        """Dotted names of every changed leaf, e.g. 'server_args.max-num-seqs'; patches as 'patch.<repo>:<sha>'."""
        out = [f"server_args.{k}" for k in self.server_args]
        out += [f"env.{k}" for k in self.env]
        for sect in ("compilation_config", "additional_config"):
            out += [f"{sect}.{k}" for k in _leaf_paths(getattr(self, sect))]
        out += [p.key for p in self.patches]
        return out


class EffectiveConfig(ConfigDelta):
    """A fully materialised configuration: stock ⊕ incumbent chain ⊕ delta (§6.1)."""

    def canonical(self) -> str:
        """Config-only digests are unchanged by the patches field; patches count by (repo, sha256)."""
        d = self.model_dump(exclude={"patches"})
        if self.patches:
            d["patches"] = [[p.repo, p.sealed().sha256] for p in self.patches]
        return json.dumps(d, sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        return hashlib.sha256(self.canonical().encode()).hexdigest()[:16]


def _leaf_paths(d: dict[str, Any], prefix: str = "") -> list[str]:
    out: list[str] = []
    for k, v in d.items():
        p = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and v:
            out += _leaf_paths(v, p)
        else:
            out.append(p)
    return out


class ChangeSet(ConfigDelta):
    id: str  # "c0007", assigned by the coordinator
    kind: Literal["config", "patch"] = "config"  # spec 2 §9.1 adds "patch"; stage C will add "kernel"
    parent: str | None = None  # incumbent id it modifies (None = stock)
    title: str = Field(max_length=80)
    hypothesis: str = Field(max_length=600)
    predicted_gain_pct: float | None = None  # calibration only
    risk: Literal["low", "medium", "high"] = "medium"
    lossy: bool = False  # set by the policy gate, never trusted from a proposer
    proposer: str  # "llm:planner", "random", "tpe"

    def delta(self) -> ConfigDelta:
        return ConfigDelta(server_args=self.server_args, env=self.env,
                           compilation_config=self.compilation_config,
                           additional_config=self.additional_config, patches=self.patches)


# ---------------------------------------------------------------- trial spec


class ServerConfig(_M):
    args: list[str]  # argv after "vllm serve <path>", built by the coordinator
    env: dict[str, str] = {}
    devices: int = 1  # tp * dp
    patches: list[Patch] = []  # addition (spec 2 §9.3): approved patches the driver overlays for this arm


class Arm(_M):
    label: str  # "stock", "incumbent", "c0007"
    server: ServerConfig
    order: list[int]  # positions in the run sequence: ABBA -> A:[0,3], B:[1,2]


class Workload(_M):
    isl: int
    osl: int
    concurrency: int
    num_prompts: int
    screen_num_prompts: int
    warmup_prompts: int
    seed: int = 0
    tp: int = 1
    max_model_len: int


class QuestionSet(_M):
    name: Literal["proxy", "heldout"]
    file: str  # relative to the code dir, e.g. data/hellaswag/proxy.jsonl
    n: int


class AccuracyPlan(_M):
    arms: list[str]  # labels of arms that run accuracy (on their first instance)
    task: Literal["hellaswag", "gsm8k"] = "gsm8k"
    sets: list[QuestionSet] = []
    refprompts_file: str | None = "data/gsm8k/refprompts.jsonl"  # degeneracy check
    ref_max_tokens: int = 64
    concurrency: int = 16
    max_tokens: int = 512  # gsm8k
    logprob_file: str | None = None  # passages for the logprob probes; None = no probes
    logprob_n: int = 64
    logprob_decode_tokens: int = 64
    logprob_all_instances: bool = False  # baseline: probes on every instance (stock noise)


class BenchPlan(_M):
    num_prompts: int
    warmup_prompts: int
    benches_per_server: int
    concurrency: list[int]  # one entry, or the sweep ladder
    # Fixed bench argv (§11.0) built by the coordinator. The node substitutes only
    # {base_url} {result_dir} {result_filename} {num_prompts} {concurrency} {seed}.
    command: list[str]
    # Prompt seeds (§11.0): the warm-up and every bench of a server get their own, so no bench re-sends prompts
    # the server has cached; bench k of every server instance uses bench_seeds[k], keeping instances paired.
    # Order: concurrency-major, as the driver runs them. Empty in specs written before 2026-11-25.
    warmup_seed: int | None = None
    bench_seeds: list[int] = []
    # Sweep: each rung sends max(num_prompts, prompt_rounds x concurrency) prompts, so high rungs reach their
    # concurrency. 0 = num_prompts for every rung.
    prompt_rounds: int = 0


class TrialSpec(_M):
    trial_id: str
    session_id: str
    kind: Literal["baseline", "screen", "confirm", "final", "noise", "profile", "sweep"]
    arms: list[Arm]
    workload: Workload
    accuracy: AccuracyPlan | None = None
    bench_plan: BenchPlan
    output_dir: str  # relative to ANODE_PROJECT_DIR: runs/<session>/trials/<trial_id>
    startup_timeout_s: int
    # additions (needed by the node driver; not in §6.2's listing)
    model_path: str
    served_name: str = "model"
    attempt: int = 0  # results whose attempt differs are stale and ignored
    check_foreign: bool = True  # §9.3 step 1
    profile: dict | None = None  # kind "profile" (spec 2 §6.1): {"top_ops", "export_timeout_s"}

    def n_instances(self) -> int:
        return sum(len(a.order) for a in self.arms)

    def devices(self) -> int:
        return max(a.server.devices for a in self.arms)


# ---------------------------------------------------------------- results


class BenchRun(_M):
    arm: str
    position: int
    server_instance: int
    concurrency: int = 0  # addition: the sweep needs it
    output_throughput: float
    total_token_throughput: float
    request_throughput: float
    mean_ttft_ms: float
    p50_ttft_ms: float
    p99_ttft_ms: float
    mean_tpot_ms: float
    p50_tpot_ms: float
    p99_tpot_ms: float
    completed: int
    failed: int
    duration_s: float


class SetOutcome(_M):
    name: str
    n: int
    ids: list[str]
    correct: list[int]  # 1/0 per question, in file order
    accuracy: float  # percent
    request_errors: int = 0
    duration_s: float = 0.0


class PrefillLogprobs(_M):
    id: str
    tokens: int  # prompt tokens, including the first (which has no logprob)
    logprobs: list[float]


class DecodeLogprobs(_M):
    id: str
    tokens: list[str]
    logprobs: list[float]


class LogprobOutcome(_M):
    prefill: list[PrefillLogprobs] = []
    decode: list[DecodeLogprobs] = []
    request_errors: int = 0
    duration_s: float = 0.0


class AccuracyOutcome(_M):
    sets: dict[str, SetOutcome] = {}
    logprob: LogprobOutcome | None = None
    logprob_repeats: list[LogprobOutcome] = []  # baseline: the other stock instances
    ref_outputs: list[str] | None = None
    degenerate: bool = False
    degenerate_reason: str | None = None
    api: str = "chat"  # addition: "completions" when the model has no chat template


ArmStatus = Literal["ok", "server_failed", "startup_timeout", "bench_failed",
                    "degenerate_output", "infra_failed", "overlay_not_loaded"]


class ArmOutcome(_M):
    arm: str
    status: ArmStatus = "ok"
    startup_s: list[float] = []
    failure_hint: str | None = None
    log_excerpt: str | None = None
    accuracy: AccuracyOutcome | None = None
    overlay: dict | None = None  # addition (spec 2 §9.3 step 5): overlay manifest and import evidence


class TrialResult(_M):
    trial_id: str
    status: Literal["ok", "partial", "infra_failed"]
    arms: list[ArmOutcome]
    benches: list[BenchRun] = []
    devices: list[int] = []
    npus_start: dict | None = None
    npus_end: dict | None = None
    foreign_processes_seen: bool = False
    profile_summary: dict | None = None  # kind "profile" (spec 2 §6.2)
    versions: dict[str, str] = {}
    started: str = ""
    ended: str = ""
    # additions
    attempt: int = 0
    complete: bool = True  # False for the partial result written after each instance
    infra_reason: str | None = None

    def arm(self, label: str) -> ArmOutcome | None:
        return next((a for a in self.arms if a.arm == label), None)


# ---------------------------------------------------------------- coordinator side

Classification = Literal["ok", "infra_failed", "server_failed", "startup_timeout",
                         "bench_failed", "degenerate_output", "accuracy_failed", "overtime", "overlay_not_loaded"]


class AttemptRecord(_M):
    """A failed attempt of a trial, kept when the trial is resubmitted (addition)."""

    attempt: int
    job_name: str | None = None
    output_dir: str
    finished: str | None = None
    anode_state: str | None = None
    anode_exit: int | None = None
    classification: str | None = None
    npu_seconds: float = 0.0
    note: str | None = None
    result: TrialResult | None = None


class TrialRecord(_M):
    spec: TrialSpec
    job_name: str | None = None
    submitted: str | None = None  # ISO time
    finished: str | None = None
    phase: Literal["planned", "submitting", "submitted", "collected"] = "planned"
    anode_state: str | None = None
    anode_exit: int | None = None
    result: TrialResult | None = None
    npu_seconds: float = 0.0
    classification: Classification | None = None
    infra_attempts: int = 0
    decision: str | None = None
    note: str | None = None
    previous_attempts: list[AttemptRecord] = []  # addition: failed attempts, oldest first


class Measurement(_M):
    """Summary of one arm's benches for the primary metric and SLO metrics."""

    metric: str
    mean: float
    instance_means: list[float]
    p99_tpot_ms: float = 0.0
    p99_ttft_ms: float = 0.0
    output_throughput: float = 0.0
    n_benches: int = 0


class CandidateRecord(_M):
    """candidates/<cid>.json: ChangeSet + validation outcome + decision (§7)."""

    change: ChangeSet
    cycle: int
    effective: EffectiveConfig | None = None
    # patch candidates (spec 2 §9.2): requested -> proposed (authored) | declined_specialist; after the gate
    # awaiting_approval -> gated (approved, screened in a later cycle) | declined_user
    stage: Literal["requested", "declined_specialist", "proposed", "vetoed", "rejected_gate", "awaiting_approval",
                   "declined_user", "gated", "screened", "confirmed", "decided"] = "proposed"
    patch_request: dict | None = None  # the planner's request (spec 2 §9.2)
    specialist: dict | None = None  # the specialist's answer without the diff, plus its llm call number
    approval: str | None = None  # approval item id (runs/<session>/approvals/<id>.json)
    gate_detail: dict | None = None  # patch candidates: the diff gate's stats and touched files
    critic: dict | None = None
    gate_reasons: list[str] = []
    feasibility: dict | None = None
    screen_trial: str | None = None
    control_trial: str | None = None
    screen_gain: float | None = None
    confirm_trial: str | None = None
    gain: float | None = None
    ci95: tuple[float, float] | None = None
    accuracy_delta_points: float | None = None
    accuracy_detail: dict | None = None
    failure_class: str | None = None
    failure_hint: str | None = None
    decision: Literal["keep", "reject", "inconclusive"] | None = None
    decision_reason: str | None = None
    outcome_summary: str | None = None
    lesson: str | None = None
    lesson_confidence: str | None = None
    measurement: Measurement | None = None
