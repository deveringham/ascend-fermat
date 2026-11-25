# Spec: ascend-fermat — an agent harness for LLM-serving optimisation on Ascend

Status: ready for implementation (stage A in full; stages B and C as reserved
interfaces) · Working title: **ascend-fermat** (after Fermat's principle of
least time) · Python package `fermat`, CLI `fermat` · Destination: a new,
empty repository · Depends on: anode 0.2.0 (`anode-0.2.md`)

## 0. How to read this spec

This document is the complete brief for implementing ascend-fermat. Sections
1–3 give purpose and context, 4–14 specify stage A (the MVP) normatively, 15–16
reserve the interfaces for stages B and C, 17–18 cover testing and milestones,
19 lists facts that must be verified on the real node during implementation.

"MUST" items are requirements; "should" items are strong defaults that may be
changed with a short justification in the PR. Where this spec names an external
API, CLI flag or file format of vLLM, vllm-ascend, torch_npu or the Claude API,
**verify it against the installed version or current documentation before
relying on it** (§19 lists the known uncertain ones). Never invent flags.

## 1. Purpose

Hand-tuning LLM serving on Ascend NPUs (serving flags, graph modes, batching,
environment variables, later framework patches and kernels) takes specialist
time and has to be repeated for every model, workload and software release.
ascend-fermat automates the loop **profile → propose → validate → keep/revert →
learn** with an LLM proposing changes and a deterministic coordinator measuring
them, in the style of AMD's Hyperloom (github.com/AMD-AGI/Hyperloom), adapted
to a shared 8×910B3 node reached through `anode`.

### MVP success criterion (stage A)

The harness control structure runs end to end on the real node: it measures a
stock baseline, an LLM proposes optimisation candidates, the coordinator
screens and confirms them on NPUs, applies a deterministic keep/revert rule
with an accuracy gate, survives interruptions, and writes a report and
knowledge-base entries. **The quality of the proposals is explicitly not part
of the MVP criterion**; tuning the agent to make good suggestions comes after.

### Non-goals for the MVP

Framework source patches (stage B), kernels (stage C), multi-node, PD
disaggregation, speculative decoding, quantisation (lossy, see §11.3), serving
frameworks other than vLLM + vllm-ascend, any web UI.

## 2. Principles (taken from Hyperloom, and from the shared-node rules)

1. **The coordinator measures; the model proposes.** No LLM ever runs a
   benchmark, reads raw numbers it could misreport into a decision, or decides
   keep/revert. Predicted gains are logged only for calibration.
2. **State lives on disk, not in a transcript.** Every LLM call is a fresh
   call seeded from a digest of the persisted state; a session can be killed at
   any point and resumed.
3. **Policy gates bound what the agent can change.** Candidates are typed data
   validated against a reviewed allowlist; no LLM-produced text reaches a shell.
4. **The workload is fixed by the coordinator.** The benchmark command, dataset,
   lengths, sampling settings and accuracy protocol cannot be changed by
   candidates (prevents metric gaming).
5. **Lossless by default.** Only changes expected to leave model outputs
   unchanged are accepted, judged against the stock baseline's accuracy.
6. **The NPUs are shared.** Use only the configured budget (devices 0–3), queue
   rather than collide, say what a session will cost before starting, never
   leave processes holding devices, and treat infrastructure failures (devices
   taken by a colleague, lost jobs) as such — never as evidence against a
   candidate.
7. **Pluggable proposers behind one evaluation pipeline** (from Huawei's
   InferOpt, arXiv 2610.04473): the LLM planner, random search and
   multi-objective TPE share the same evaluation hook, so the agent can always
   be compared against a non-LLM baseline at equal budget.

## 3. Environment and fixed facts

- **Node:** 8× Ascend 910B3 (64 GB HBM each), aarch64, shared with colleagues.
  ascend-fermat may use **devices 0–3 only** (`npus = 0-3` in the repo's
  `.anode/config`), at most 4 concurrently, and must expect any of them to be
  busy at any time.
- **Software on the node:** vllm-ascend 0.23.0, CANN toolkit 9.1.0, torch and
  torch_npu 2.10.0. An existing venv with vLLM lives in
  `~/moe-reliability-ascend/.venv` (used for the user's other experiments).
- **Access:** only through `anode` (this repo is an anode project, with
  ascend-node as a git submodule at `tools/ascend-node`). Detached jobs, queues,
  snapshots, ports, device leasing and stop semantics all come from anode 0.2.
- **Claude API reachability:** a request from the node to `api.anthropic.com`
  returned HTTP 403 from Cloudflare's Hong Kong edge, while the same request
  from elsewhere returned 404 — consistent with the API not being available
  from the node's region. Therefore **with the Anthropic provider the
  coordinator runs off the node** (the user's machine or another always-on host
  where the API is available) and drives the node with anode in remote mode.
  With a self-hosted, OpenAI-compatible model reachable from the node, the
  coordinator may run on the node in anode local mode. The code is the same;
  only `node.mode` differs (§5).
- **Models already used on the node:** OLMoE-1B-7B-0924, Qwen3.6-35B-A3B,
  GLM-4.7-Flash, Mixtral-8x7B-Instruct, DeepSeek-V2-Lite-Chat. Targets:
  - development and smoke tests: **OLMoE-1B-7B-0924**, 1 NPU (~14 GB BF16);
  - main MVP target: **DeepSeek-V2-Lite-Chat**, 1 NPU (~31 GB BF16; MLA + MoE);
  - second workload / transfer: **Qwen3.6-35B-A3B**, TP2 (~70 GB BF16).
  Model weights are already on the node; paths are configuration.

## 4. Architecture overview

```
 off-node (default)                                   node (devices 0-3)
 ┌──────────────────────────────────────┐            ┌───────────────────────────────┐
 │ fermat coordinator (Python, CPU only)│  anode     │ anode job (tmux, own snapshot) │
 │  ├ state store (session dir)         │ ─────────▶ │  fermat_node.trial (stdlib)    │
 │  ├ phase machine / budgets           │  run -t    │   ├ vllm serve <candidate>     │
 │  ├ proposers: llm | random | tpe     │  --snapshot│   ├ vllm bench serve (fixed)   │
 │  │   └ LLM roles: planner, critic,   │  --npus-any│   ├ accuracy client + probes   │
 │  │     analyst  (fresh calls)        │  --port    │   ├ profile summary (optional) │
 │  ├ policy gate + feasibility check   │  --max-time│   └ result.json                │
 │  ├ executor (anode wrapper)          │ ◀───────── │  runs/<session>/trials/<id>/   │
 │  ├ stats + keep/revert rule          │  status    └───────────────────────────────┘
 │  ├ knowledge base (jsonl)            │  --json, pull
 │  └ report writer                     │
 └──────────────────────────────────────┘
          │ HTTPS: Anthropic API, or OpenAI-compatible server
```

Two Python packages in one repository:

- **`fermat`** — the coordinator. Python ≥ 3.11. Dependencies: `pydantic>=2`,
  `anthropic`, `openai` (only for the OpenAI-compatible provider), `optuna`
  (TPE baseline), `pytest` (dev). Use `argparse` for the CLI and `tomllib` for
  config. No other runtime dependencies without justification.
- **`fermat_node`** — code that runs **on the node inside trial jobs**, under
  the trial venv's Python. **Standard library only** (it must run in a venv
  that only has vLLM's dependencies), compatible with Python ≥ 3.10.

### Repository layout

```
ascend-fermat/
├─ pyproject.toml            # uv-managed; console script `fermat`
├─ fermat.toml.example       # documented config (§5)
├─ .anode/{config,exclude,env.sh}   # npus = 0-3; exclude runs/, .fermat-outbox is NOT excluded
├─ tools/ascend-node/        # git submodule (anode >= 0.2.0)
├─ src/fermat/
│  ├─ cli.py                 # §13
│  ├─ config.py              # pydantic models for fermat.toml
│  ├─ models.py              # ChangeSet, TrialSpec, TrialResult, ... (§6)
│  ├─ state.py               # session store, events, resume (§7)
│  ├─ phases.py              # phase machine (§8)
│  ├─ executor/{base,anode,fake}.py   # §9
│  ├─ space/{allowlist,harvest,feasibility}.py   # §10
│  ├─ measure/{stats,decide}.py       # §11
│  ├─ proposers/{base,llm,random,tpe}.py          # §12
│  ├─ llm/{provider,anthropic_provider,openai_provider,fake_provider,digest,roles}.py
│  ├─ prompts/{planner,critic,analyst}.md
│  ├─ kb.py                  # §14
│  └─ report.py              # §14
├─ src/fermat_node/
│  ├─ trial.py               # trial driver (§9.3)
│  ├─ server.py              # start/health/stop vllm serve
│  ├─ bench.py               # run + parse vllm bench serve
│  ├─ accuracy.py            # task scorers (HellaSwag, GSM8K), logprob probes, reference outputs
│  ├─ profile.py             # profiler summary (milestone M4)
│  ├─ harvest.py             # dump versions, CLI args, env registries (§10.1)
│  └─ failure.py             # log pattern classifier (§9.4)
├─ space/allowlist.toml      # reviewed search space (§10.2)
├─ knowledge/ascend-notes.md # curated domain notes injected into prompts
├─ data/gsm8k/{proxy.jsonl,heldout.jsonl,refprompts.jsonl,MANIFEST}  # frozen, vendored (MIT)
├─ data/hellaswag/{proxy.jsonl,heldout.jsonl,MANIFEST,NOTICE}         # frozen, vendored (MIT)
├─ data/passages/{passages.jsonl,MANIFEST,NOTICE}  # WikiText-2 paragraphs for logprob probes (CC BY-SA 3.0)
├─ kb/experiences.jsonl      # knowledge base, git-tracked (§14)
├─ tests/                    # §17
└─ runs/                     # session data (git-ignored, anode-excluded)
```

## 5. Configuration (`fermat.toml`)

One file per optimisation target (model + workload). Loaded into pydantic
models with strict validation (unknown keys are errors). Example with defaults:

```toml
[session]
name = "dsv2lite-c32"            # prefix for session ids and anode job names: [a-z0-9-]{1,24}
data_root = "runs"               # relative to the project root (§7)

[node]
mode = "remote"                  # remote: coordinator off-node; local: coordinator on the node
anode = "tools/ascend-node/bin/anode"
npus = "0-3"                     # pool for --npus-any; must be within .anode/config npus
max_parallel = 4                 # concurrent trial jobs (also bounded by free devices / tp)
trial_venv = "~/fermat-trial-venv"   # python with vllm + vllm-ascend on the node (§9.5)
startup_timeout_min = 20
poll_seconds = 20                # how often the coordinator polls anode status

[model]
path = "~/models/DeepSeek-V2-Lite-Chat"   # on the node
served_name = "model"
trust_remote_code = true
family = "deepseek_v2"           # free text used for KB matching
moe = true
mla = true

[workload]
isl = 1024
osl = 256
concurrency = 32
num_prompts = 320                # per confirmation bench
screen_num_prompts = 128         # per screening bench
warmup_prompts = 64
seed = 0
tp = 1                           # stock baseline parallelism
max_model_len = 2048             # must be >= isl + osl

[objective]
primary = "output_throughput_per_npu"   # or output_throughput, total_token_throughput_per_npu
slo_p99_tpot_ms = 0              # 0 = no constraint
slo_p99_ttft_ms = 0

[accuracy]
policy = "lossless"              # lossless (default) | lossy (§11.3)
task = "hellaswag"               # hellaswag (any model) | gsm8k (chat models) (§11.3)
proxy_size = 200                 # items from data/<task>/proxy.jsonl
heldout_size = 800
max_drop_points = 2.0            # gate threshold vs stock, percentage points
concurrency = 16                 # fixed for all accuracy runs
max_tokens = 512                 # gsm8k generations
logprob = true                   # logprob probes vs stock (§11.3)
logprob_passages = 64
logprob_decode_tokens = 64
max_nll_increase = 0.002         # floor, nats per prefill token
max_decode_delta = 0.05          # floor, mean |delta logprob| on decode tokens shared with stock
logprob_noise_mult = 3.0         # thresholds are max(floor, mult x stock-vs-stock)

[measure]
benches_per_server = 2
confirm_pattern = "ABBA"         # incumbent/candidate server order in a confirm job
min_gain = 0.02                  # from `fermat noise` (§11.1); OLMoE: between-instance CV 0.4%
screen_advance_threshold = 0.0   # screening gain vs in-batch control needed to advance
advance_top = 2                  # max candidates confirmed per cycle

[budget]
npu_hours = 6.0                  # sum over jobs of (running time x devices)
wall_hours = 12.0
llm_usd = 20.0
max_cycles = 8
plateau_cycles = 3               # stop after this many cycles without a keep
candidates_per_cycle = 3

[proposer]
kind = "llm"                     # llm | random | tpe

[llm]
provider = "anthropic"           # anthropic | openai_compat | fake
model = "claude-opus-5-5"
base_url = ""                    # openai_compat only, e.g. http://host:8000/v1
api_key_env = "ANTHROPIC_API_KEY"   # name of the env var holding the key; never the key itself
digest_max_chars = 60000         # lower for small self-hosted models
critic = true
[llm.effort]                     # anthropic only
planner = "high"
critic = "medium"
analyst = "low"
[llm.price_usd_per_mtok]         # for the llm_usd budget; update when prices change
input = 4.0
output = 20.0
cache_read = 0.2
```

Validation MUST check: `npus` ⊆ anode config `npus`; `max_model_len ≥ isl + osl`;
`tp ≤ |npus|`; the API key env var is set (unless provider `fake`); `mode =
local` only with provider `openai_compat` or `fake` (warn, don't fail, if
`anthropic` — the user may know better).

## 6. Data model (`fermat/models.py`)

All models are pydantic v2, serialised as JSON. Field names are normative.

### 6.1 ChangeSet — a candidate

```python
class ChangeSet(BaseModel):
    id: str                          # assigned by coordinator: "c0007"
    kind: Literal["config"]          # stage B adds "patch", stage C "kernel"
    parent: str | None               # id of the incumbent it modifies (None = stock)
    server_args: dict[str, int | float | bool | str | list[int]] = {}   # "max-num-seqs": 128
    env: dict[str, str] = {}         # "TASK_QUEUE_ENABLE": "2"
    compilation_config: dict[str, Any] = {}    # merged into --compilation-config JSON
    additional_config: dict[str, Any] = {}     # merged into --additional-config JSON
    # proposal metadata (from the proposer; never used for decisions)
    title: str                       # <= 80 chars
    hypothesis: str                  # <= 600 chars: why this should help, citing profile/history
    predicted_gain_pct: float | None # for calibration only
    risk: Literal["low", "medium", "high"]
    lossy: bool = False              # set by the policy gate from the allowlist, not trusted from the LLM
    proposer: str                    # "llm:planner", "random", "tpe"
```

A ChangeSet is a **delta on top of its parent**. The coordinator materialises
the full configuration (stock ⊕ incumbent chain ⊕ delta) before validation and
execution; the stored `effective_config` of every trial is the full,
materialised form.

### 6.2 TrialSpec — what a node job executes

```python
class ServerConfig(BaseModel):       # fully materialised
    args: list[str]                  # argv after "vllm serve <path>", built by coordinator
    env: dict[str, str]
    devices: int                     # tp * dp (number of NPUs the server needs)

class TrialSpec(BaseModel):
    trial_id: str                    # "t0042"
    session_id: str
    kind: Literal["baseline", "screen", "confirm", "final", "noise", "profile", "sweep"]
    arms: list[Arm]                  # see below
    workload: Workload               # copy of [workload]
    accuracy: AccuracyPlan | None    # which question file, how many, on which arm
    bench_plan: BenchPlan            # num_prompts, warmup, benches_per_server, concurrency list (sweep)
    output_dir: str                  # relative to ANODE_PROJECT_DIR: runs/<session>/trials/<trial_id>
    startup_timeout_s: int

class Arm(BaseModel):
    label: str                       # "stock", "incumbent", "c0007"
    server: ServerConfig
    order: list[int]                 # positions in the run sequence, e.g. ABBA -> A:[0,3], B:[1,2]
```

### 6.3 TrialResult — written by the node as `result.json`

```python
class BenchRun(BaseModel):
    arm: str; position: int; server_instance: int
    output_throughput: float; total_token_throughput: float; request_throughput: float
    mean_ttft_ms: float; p50_ttft_ms: float; p99_ttft_ms: float
    mean_tpot_ms: float; p50_tpot_ms: float; p99_tpot_ms: float
    completed: int; failed: int; duration_s: float

class ArmOutcome(BaseModel):
    arm: str
    status: Literal["ok", "server_failed", "startup_timeout", "bench_failed",
                    "degenerate_output", "infra_failed"]
    startup_s: list[float]           # per server instance
    failure_hint: str | None         # from fermat_node.failure (§9.4)
    log_excerpt: str | None          # last ~80 lines of server log on failure
    accuracy: AccuracyOutcome | None # per-question correctness vector + summary

class TrialResult(BaseModel):
    trial_id: str
    status: Literal["ok", "partial", "infra_failed"]
    arms: list[ArmOutcome]
    benches: list[BenchRun]
    devices: list[int]               # from ANODE_NPUS
    npus_start: dict | None          # anode's npus-start.json content
    npus_end: dict | None
    foreign_processes_seen: bool     # any process on observed devices not belonging to this job
    versions: dict[str, str]         # vllm, vllm_ascend, torch, torch_npu, cann, python
    started: str; ended: str
```

### 6.4 Trial record (coordinator side)

`TrialRecord` = `TrialSpec` + anode job name + submission/finish timestamps +
anode state/exit + `TrialResult | None` + coordinator-derived fields
(`npu_seconds`, `classification`, `decision`).

## 7. Session state and persistence (`fermat/state.py`)

Project root = the local checkout in remote mode; `ANODE_PROJECT_DIR` in local
mode. Session directory: `<project root>/<data_root>/<session_id>/` where
`session_id = <session.name>-<UTC yyyymmddTHHMMSS>`.

```
<session_id>/
├─ config.toml          # frozen copy of fermat.toml + resolved allowlist hash
├─ state.json           # current phase, cycle, incumbent id, stock metrics, budgets used,
│                       # pending trial ids, stop_reason; rewritten atomically (write tmp + rename)
├─ events.jsonl         # append-only log of every state transition, trial event, decision, LLM call
├─ candidates/<cid>.json        # ChangeSet + validation outcome + decision
├─ trials/<tid>/        # spec.json, result.json, pulled logs (server.log tail, bench JSON)
├─ llm/<n>-<role>.json  # provider, model, digest sha256, full request (minus key), response, usage, cost, latency
├─ harvest.json         # §10.1 output used by this session
└─ report.md            # §14.2
```

Rules:

- **Crash safety.** Any write to `state.json` is atomic. `events.jsonl` is
  appended and flushed before the state change it records is considered done.
- **Resume** (`fermat resume <session_id>`, also automatic in `fermat start`
  when an unfinished session with the same name exists and `--new` is not
  given): reload state, then reconcile every pending trial with
  `anode status --json <job>`: `queued/waiting/running` → keep polling;
  `done/failed/overtime` → collect; `lost/stopped` → classify as infra failure
  (§9.4) and resubmit once. Then continue the phase machine where it stopped.
  An LLM call that was in flight is simply repeated.
- `fermat stop <session_id>` sets `stop_requested` in state; the coordinator
  finishes bookkeeping, stops running trial jobs with `anode stop`, writes the
  report with `stop_reason = "user"`.

## 8. Phase machine (`fermat/phases.py`)

```
INIT → HARVEST → BASELINE → [PROFILE] → CYCLE* → FINALIZE → [SWEEP] → REPORT → DONE
CYCLE = PLAN → REVIEW → GATE → SCREEN → CONFIRM → DECIDE → LEARN
```

| Phase | What happens | Exit |
|---|---|---|
| INIT | validate config, `fermat doctor` checks (§13), print the cost statement and require confirmation (`--yes` skips the prompt) | ok / abort |
| HARVEST | reuse `harvest.json` if one exists for the same versions; else run the harvest job (§10.1); check allowlist keys exist in the installed version (missing keys are disabled with a warning) | ok |
| BASELINE | one `baseline` trial: stock config, 3 server instances × `benches_per_server` benches, proxy **and** held-out accuracy, reference outputs, logprob probes on every instance (§11.3). If the stock server fails to start, stop with `stop_reason = "baseline_failed"` (stage A has no enablement phase) | stock metrics stored |
| PROFILE | optional (milestone M4, `--profile`): one `profile` trial of the incumbent; summary stored for the planner | ok / skipped |
| PLAN | the proposer returns up to `candidates_per_cycle` ChangeSets (§12) | ≥1 candidate, or stop (`proposer_exhausted`) |
| REVIEW | LLM proposer only, if `llm.critic`: critic approves or vetoes each candidate | approved list |
| GATE | policy validation (§10.2), materialisation, de-duplication against all previously evaluated effective configs, feasibility estimate (§10.3). Rejections with reasons are recorded and shown to the planner next cycle | gated list (may be empty → next cycle) |
| SCREEN | screening batch(es): one `screen` trial per candidate plus one control trial of the incumbent **in the same batch**, run in parallel up to `max_parallel` and free devices (§11.2) | screened gains |
| CONFIRM | for up to `advance_top` candidates with screening gain ≥ `screen_advance_threshold`, in descending order: one `confirm` trial each (serial), ABBA incumbent vs candidate, proxy accuracy + logprob probes + degeneracy check on the candidate | measured gains + CIs |
| DECIDE | deterministic rule (§11.4) → `keep` (becomes incumbent), `reject`, or `inconclusive` | |
| LEARN | analyst role (LLM proposer) or template text (others) writes an outcome summary and lesson per evaluated candidate; KB records staged | next cycle or stop |
| FINALIZE | `final` trial: ABBA stock vs incumbent with held-out accuracy and logprob probes | final numbers |
| SWEEP | optional (`--sweep`): concurrency ladder `[1, 4, 16, 32, 64, 128]` (capped by `max-num-seqs`) for stock and incumbent | table |
| REPORT | write report, commit staged KB records to `kb/experiences.jsonl` | DONE |

**Stop conditions**, checked before every PLAN and before submitting any trial:
budget exhausted (`npu_hours`, `wall_hours`, `llm_usd`, `max_cycles`),
`plateau_cycles` consecutive cycles without a keep, proposer exhausted, user
stop, or 3 consecutive infra failures of the same trial (node unusable). The
budget check is predictive: do not start a trial whose estimated NPU time
would exceed the remaining `npu_hours`; go to FINALIZE instead (FINALIZE and
REPORT are always allowed to run, and their cost is reserved: hold back the
estimated cost of one `final` trial from the start).

## 9. Execution on the node

### 9.1 Executor interface (`fermat/executor/base.py`)

```python
class JobRequest(BaseModel):
    name: str                 # anode session name: f"{session.name}-{trial_id}", [A-Za-z0-9_-]
    argv: list[str]           # command to run on the node; joined with shlex.join for anode
    npus_any: int             # devices needed
    max_time_s: int           # estimated duration x 2, at least 15 min
    port: bool = True
    snapshot: bool = True

class Executor(Protocol):
    def submit(self, req: JobRequest) -> JobHandle: ...
    def status(self, h: JobHandle) -> JobStatus: ...        # parsed `anode status --json`
    def stop(self, h: JobHandle) -> None: ...
    def fetch(self, h: JobHandle, rel_path: str) -> Path: ...  # remote: anode pull; local: path on disk
    def log_tail(self, h: JobHandle, n: int = 200) -> str: ...
    def npus(self) -> dict: ...                             # `anode npus --json` (exit 1 is not an error)
```

**`AnodeExecutor`** calls the anode CLI with `subprocess.run([...])` (argument
lists, never `shell=True`) and parses `--json` output. Submission:

```
anode run -t <name> --json --snapshot --npus-any <k> --npus <pool> --port
          --max-time <s>s --timeout <wait_min> -- <shlex.join(argv)>
```

Exit 4 (name exists) is a coordinator bug → raise. Network/ssh failures are
retried with backoff (3 tries) and then surface as infra failures.
**`FakeExecutor`** (§17.2) implements the same interface without a node.

### 9.2 Getting the trial spec to the node

Before submitting, the coordinator writes the TrialSpec to
`<project root>/.fermat-outbox/<trial_id>.json` (git-ignored, **not**
anode-excluded), so `--snapshot` carries it into the job's code tree. The job
command is:

```
env PYTHONPATH=src <trial_venv>/bin/python -m fermat_node.trial .fermat-outbox/<trial_id>.json
```

The outbox file is deleted locally once the trial is collected. In remote mode
results come back with `anode pull <data_root>/<session_id>/trials/<trial_id>`;
in local mode they are read in place. Large artefacts (profiler traces) go in a
`raw/` subdirectory that is listed in anode's `pull_exclude`.

### 9.3 Trial driver (`fermat_node/trial.py`, stdlib only)

For each server instance in the arm order (e.g. ABBA → A, B, B, A):

1. Check the `ANODE_NPUS` devices with `npu-smi info -t proc-mem`; if any
   shows a process not started by this job → `infra_failed` ("devices taken"),
   write the result and exit 0 (the coordinator decides about retrying).
2. Start `vllm serve <model.path> --served-model-name <name> --host 127.0.0.1
   --port $ANODE_PORT --seed <seed> <arm args...>` with the arm's env overlay,
   in its own process group, stdout/stderr to `server-<i>.log`. The driver MUST
   kill the server's process group on every exit path (try/finally + signal
   handlers for INT/TERM); anode's tree kill is the backstop.
3. Poll `GET /health` (then `GET /v1/models`) every 5 s until ready, the process
   exits (→ `server_failed`), or `startup_timeout_s` (→ `startup_timeout`).
   Record startup seconds.
4. Warm up: one bench run with `warmup_prompts`, discarded.
5. Run `benches_per_server` benches with **the coordinator's fixed command**
   (§11.0); parse the saved result JSON into `BenchRun`. A bench with
   `failed > 0` or `completed < num_prompts` → `bench_failed`.
6. If this is the arm's first instance and the plan requests accuracy: run the
   reference prompts (degeneracy check), the logprob probes and the task items
   (§11.3). In the baseline, the logprob probes also run on every later stock
   instance (`logprob_all_instances`), for the stock-vs-stock noise.
7. Stop the server: SIGINT the group, wait 30 s, SIGTERM, 10 s, SIGKILL; wait
   until the devices show no process from this job (max 60 s) before starting
   the next instance.

Write `result.json` atomically at the end, and a partial `result.json` after
every server instance (so a job killed by `--max-time` still yields data). The
driver exits 0 whenever it wrote a result, including failure statuses; a
non-zero exit means the driver itself crashed.

### 9.4 Failure classification (`fermat_node/failure.py` + coordinator)

Deterministic, by anode state and log patterns; the LLM never classifies.

| Class | Source | Counts against candidate? | Action |
|---|---|---|---|
| `infra_failed` | anode exit 3, 75, states `lost`/`stopped` (not by fermat), ssh failure, devices taken at start, port bind failure | no | resubmit (max 2 per trial); after 3 consecutive infra failures of anything, stop the session |
| `server_failed` | server exits before ready | yes | hint from patterns: `oom` (e.g. "out of memory", "NPU out of memory"), `graph_capture`, `unsupported_arg` (argparse "unrecognized arguments"/"invalid choice"), `config_error` (ValueError/AssertionError in engine config), `crash` (other) |
| `startup_timeout` | not ready in time | yes | |
| `bench_failed` | failed requests | yes | |
| `degenerate_output` | §11.3 | yes | |
| `accuracy_failed` | gate (§11.3) | yes | |
| `overtime` | anode exit 76 | yes if the server started; infra otherwise | |

The pattern table lives in one file, is unit-tested against captured log
fixtures, and must be extended from real logs during M1 (§19).

### 9.5 Trial venv

ascend-fermat MUST NOT install anything into `~/moe-reliability-ascend/.venv`.
`fermat setup-venv` (an anode job) creates `node.trial_venv` with the same
package versions (`uv pip freeze` of the reference venv → install into a new
venv with uv; record the freeze in `harvest.json`). If that fails (for
example because vllm-ascend was built from source), print the failure and the
documented fallback: set `trial_venv = "~/moe-reliability-ascend/.venv"`, used
read-only. The anode config key `venv` (anode 0.2, F7) MUST point at the trial
venv so vendor custom operators are found; `fermat doctor` checks that the two
agree.

## 10. Search space, policy gate, feasibility

### 10.1 Harvest (`fermat_node/harvest.py`)

An anode job that needs no NPU (no `--npus-any`) and writes `harvest.json`:

- versions: `importlib.metadata.version` for vllm, vllm-ascend (distribution
  name to verify), torch, torch_npu; CANN version from the toolkit's
  `version.cfg`/install info; Python; `npu-smi info` header.
- vLLM serve CLI options: build vLLM's argument parser in-process and dump every
  action (option strings, dest, type name, choices, default, help). The parser
  construction API moves between vLLM versions (`EngineArgs.add_cli_args` with
  `FlexibleArgumentParser`); fall back to parsing `vllm serve --help=all` text.
- environment variable registries: `vllm.envs` and `vllm_ascend.envs` (names,
  defaults, and the comment/docstring if obtainable).
- vllm-ascend `additional_config` keys: dump the source of the module that
  parses it (to be included verbatim in the planner's reference material, not
  parsed).
- model facts for feasibility (§10.3): the model's `config.json` and the total
  size of its `*.safetensors` files.

### 10.2 Allowlist (`space/allowlist.toml`) and policy gate

The allowlist is a reviewed, versioned file. Every tunable key has a type and
bounds; anything not listed cannot be changed. Format:

```toml
[server_args."max-num-seqs"]
type = "int"; min = 8; max = 512
[server_args."max-num-batched-tokens"]
type = "int"; min = 1024; max = 65536
[server_args."gpu-memory-utilization"]
type = "float"; min = 0.80; max = 0.95
[server_args."enable-chunked-prefill"]
type = "bool"
[server_args."enforce-eager"]
type = "bool"
[server_args."tensor-parallel-size"]
type = "int"; min = 1; max = 4; affects_devices = true
[server_args."enable-expert-parallel"]
type = "bool"
[compilation_config.cudagraph_mode]
type = "enum"; values = ["NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"]
[compilation_config.cudagraph_capture_sizes]
type = "int_list"; min = 1; max = 512; max_len = 64
[env.TASK_QUEUE_ENABLE]
type = "enum"; values = ["0", "1", "2"]
[env.PYTORCH_NPU_ALLOC_CONF]
type = "enum"; values = ["expandable_segments:True", "expandable_segments:False"]
[server_args."kv-cache-dtype"]
type = "enum"; values = ["auto"]; lossy_values = []     # extended only under policy = "lossy"
# additional_config.* and further env vars: to be filled in from harvest.json
# by the user during M1; each entry needs a comment citing where it is documented.
```

The entries above are an **initial proposal to be verified against
`harvest.json` for vllm-ascend 0.23.0** (§19); the implementation ships them
commented as unverified until M1 confirms each one.

**Forbidden regardless of the allowlist** (workload-defining or unsafe):
`model`, `served-model-name`, `host`, `port`, `seed`, `tokenizer`,
`chat-template`, `generation-config`, `max-model-len` below `isl + osl`,
`speculative-config`, `quantization` and dtype changes (unless lossy policy),
anything containing a path, and any env var not in the allowlist.

The **policy gate** (pure function, unit-tested) checks a materialised config:
key allowed; value type and bounds; enum membership; string values match
`^[A-Za-z0-9_.:=,+-]{0,128}$`; `lossy` keys/values rejected under the lossless
policy; JSON-valued options (`compilation_config`, `additional_config`) only
contain allowlisted leaf keys. It returns `ok` or a list of human-readable
reasons that are fed back to the planner.

### 10.3 Feasibility estimate (`fermat/space/feasibility.py`)

Pure function; rejects candidates that cannot work, before spending NPU time
(InferOpt-style deterministic pre-evaluation pruning):

- devices = tp × dp ≤ `|npus|` (and ≤ 4);
- weights per device ≈ (sum of `*.safetensors` sizes, read once by the harvest
  job and stored in `harvest.json`) / tp;
- KV bytes per token from the model's `config.json` (standard attention:
  `2 × layers × kv_heads × head_dim × dtype_bytes`; MLA: `layers ×
  (kv_lora_rank + qk_rope_head_dim) × dtype_bytes`; record which formula was
  used); required KV for the workload = `concurrency × (isl + osl) × kv_per_token / tp`;
- require `weights_per_device + required_kv + 4 GiB reserve ≤
  gpu_memory_utilization × 64 GiB`;
- `max-num-seqs ≥ workload concurrency` unless the candidate deliberately lowers
  it (allowed, but flagged to the planner as throttling the workload);
- every `cudagraph_capture_sizes` entry ≤ `max-num-seqs`;
- tp divides attention heads and (for EP) routed experts.

Output: `feasible: bool`, `reasons: list[str]`, `estimates: dict` (shown to the
planner). Unit tests use the three target models' config.json files (vendored
in `tests/fixtures/`).

## 11. Measurement, accuracy and decisions

### 11.0 Fixed benchmark command

Built only by the coordinator (and copied into the TrialSpec), never by a
proposer:

```
vllm bench serve --backend vllm --base-url http://127.0.0.1:$ANODE_PORT
  --model <served_name> --tokenizer <model.path> --dataset-name random
  --random-input-len <isl> --random-output-len <osl> --ignore-eos
  --num-prompts <n> --max-concurrency <c> --seed <seed>
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99
  --save-result --result-dir <trial dir> --result-filename bench-<i>.json
```

`--ignore-eos` fixes the output length, so candidates cannot gain by producing
shorter outputs. **Prompt seeds** (changed 2026-11-25): the warm-up uses
`seed + 10000` and the k-th bench of a server (concurrency-major order) uses
`seed + k`; every server instance gets the same list, so instances stay paired.
Prefix caching is on by default, and with one seed for all of them the warm-up
was the start of bench 0 and bench 1 replayed bench 0 entirely from cache
(DeepSeek-V2-Lite: bench 1 +18% over bench 0), which measured a cached workload
instead of the stated one. The node substitutes `{seed}` from
`bench_plan.bench_seeds` / `warmup_seed`. Verify every flag and the result JSON keys
(`output_throughput`, `total_token_throughput`, `request_throughput`,
`mean_ttft_ms`, `median_ttft_ms`, `p99_ttft_ms`, `mean_tpot_ms`, ...,
`completed`, `failed`) against the installed vLLM (§19). Per-NPU metrics divide
by the server's device count.

### 11.1 Noise study (`fermat noise`)

Runs the stock config as a `noise` trial: 4 server instances × 3 benches,
sequentially on one device lease, at two different times (two jobs ≥ 1 h
apart, or at the user's choice). Reports the coefficient of variation within an
instance, between instances, and between jobs, plus the foreign-process
snapshots, and recommends `min_gain = max(0.02, 2 × between-instance CV)`.
Writes `noise.json` for the target; `fermat start` warns if `min_gain` is
below the recommendation.

### 11.2 Screening

- One screening batch = one **control** trial (incumbent config) + up to
  `max_parallel − 1` candidate trials, submitted together so they run under the
  same node conditions. With fewer free devices, anode queues them; the batch is
  complete when all trials end.
- Each screening trial: one server instance, warmup, one bench with
  `screen_num_prompts`, no accuracy.
- `gain_screen = metric(candidate) / metric(control) − 1`. Candidates whose
  server failed are recorded with their failure class and do not advance.
- If the control itself fails (infra or otherwise), the batch is re-run once,
  then the cycle is abandoned as infra failure.

### 11.3 Accuracy gate and output checks (lossless policy)

The objective is serving efficiency; accuracy is a guardrail, never part of the
score. The benchmark (§11.0) sends random tokens and never reads the output, so
without this gate a configuration that is fast because it computes wrongly
would win. Every change must leave the model's outputs as good as stock's.

Data (vendored, frozen, checksummed in each directory's `MANIFEST`, written by
`scripts/vendor_gsm8k.py` and `scripts/vendor_accuracy_data.py`):
`data/hellaswag/` (200 proxy + 800 held-out HellaSwag validation items, fixed
seed selection, lm-evaluation-harness preprocessing), `data/gsm8k/` (200 proxy
+ 800 held-out GSM8K test questions; `refprompts.jsonl`, 16 short varied
prompts), `data/passages/passages.jsonl` (64 WikiText-2 test paragraphs of
600-1400 characters, each with a decode prefix of at most 300 characters).

**Task accuracy** (`accuracy.task`):

- `hellaswag` (default; works for base and chat models): each choice is sent
  as context + " " + choice to `/v1/completions` with `echo: true`,
  `max_tokens: 0`, `logprobs: 1`; its score is the summed logprob of the tokens
  starting at or after the end of the context, divided by the choice's length
  in characters (acc_norm). The highest score is the answer. Four prompt-only
  requests per item at concurrency `accuracy.concurrency`.
- `gsm8k` (chat models; base models score too low to measure a drop): chat
  completions, temperature 0, `max_tokens` from config, prompt: the question
  followed by an instruction to reason step by step and end with
  `#### <number>`. Score: the last number after `####` (fallback: last number in
  the text), compared numerically to the reference answer. A model without a
  chat template falls back to completions with a fixed two-shot prompt.

**Logprob probes** (`accuracy.logprob`, default on), compared with the stock
baseline's on the same server version:

- *Prefill:* each passage scored prompt-only (`echo`, `max_tokens: 0`): the
  logprob of every token after the first.
- *Decode:* a greedy continuation (temperature 0, `ignore_eos`,
  `logprob_decode_tokens` tokens, no stop) of each passage's prefix with the
  chosen tokens' logprobs, all passages sent at concurrency
  `accuracy.concurrency`, so that decode runs batched and through the captured
  graphs, where most tunables act.
- *Metrics* (candidate vs stock, `stats.logprob_compare`): `nll_increase`, the
  mean over all prefill tokens of stock logprob − candidate logprob (nats per
  token; positive = the candidate finds the text less likely); `decode_mean_abs`,
  the mean |Δ logprob| over the decode tokens up to the first token where the two
  greedy continuations differ; `decode_shared`, that common prefix's share.
  Passages whose prefill token counts differ are skipped and counted.
- *Noise:* the baseline runs the probes on each of its stock instances; the
  same metrics of every later instance against the first give the
  stock-vs-stock noise.
- *Gate:* fail if `nll_increase > max(max_nll_increase, logprob_noise_mult ×
  |stock noise|)`, or `decode_mean_abs > max(max_decode_delta, logprob_noise_mult
  × stock noise)`, or no decode token agrees with stock at all, or a probe
  request failed after one retry. Legitimate numerical changes (different
  kernels or weight layouts) move logprobs by a few hundredths of a nat and
  make greedy continuations part at near-ties; broken numerics shift them by
  tenths and part at once. The floors were calibrated on the node on
  2026-11-19 (OLMoE-1B-7B, 64 passages, 3 stock instances): stock-vs-stock
  `nll_increase` ≤ 0.00017 and `decode_mean_abs` ≤ 0.016; lossless candidates
  (weight layout, prefill token budget) ≤ 0.0004 and ≤ 0.0104. Floors 0.002
  (≈ 12 × stock noise) and 0.05 (≈ 3 × stock noise). Re-check them on each new
  model family; reports print every metric for that purpose.

**Checks and gate:**

- **Degeneracy check** (every confirm/final candidate): the 16 reference
  prompts at temperature 0, 64 tokens. Fail as `degenerate_output` if any
  completion is empty, or if more than half of the completions consist of one
  repeated token. Also record the exact-match fraction against the stock
  outputs (informational only: numerics may legitimately change greedy text).
- **Gate:** compare the candidate's per-item correctness on the proxy set
  with **the stock baseline's** (never the incumbent's, so small losses cannot
  accumulate across keeps). With `b` = items stock got right and candidate
  wrong, `c` = the reverse, `N` = items: fail if `100 × (b − c) / N >
  max_drop_points`, or if `b > c` and the exact two-sided binomial (McNemar)
  test on `b` vs `c` gives p < 0.05. The candidate also fails if the logprob
  probes fail. Both results are recorded in `accuracy_detail` (`task_passed`,
  `logprob`, `passed`).
- FINALIZE repeats the gate on the held-out set (and the logprob probes) for
  the final incumbent; a failure there is reported prominently and the report
  recommends the last incumbent that passed (all incumbents' configs are kept).

**Lossy policy** (`accuracy.policy = "lossy"`, opt-in, not used in the MVP
demo): allowlist entries marked `lossy` become available, and the gate becomes
"accuracy drop ≤ `max_drop_points`" without the significance test; the logprob
probes are recorded but do not gate (quantisation moves logprobs by design). Reports
label lossy sessions in their title.

### 11.4 Confirmation statistics and the keep rule (`fermat/measure/`)

- A confirm trial runs incumbent (A) and candidate (B) servers in the
  `confirm_pattern` order (default ABBA: four server instances), each with
  `benches_per_server` benches. Accuracy runs on the candidate's first instance.
- Estimate: `gain = mean(B) / mean(A) − 1` over bench means of the primary
  metric. **95% CI** (changed 2026-11-25): a t-interval on the difference of
  the arms' mean log instance means, `exp(d ± t(0.975, ν) · s · √(1/n_A +
  1/n_B)) − 1`. The between-instance variance `s²` pools the log sums of
  squares of (1) this trial's two arms, (2) every arm of the session's other
  measured confirm and final trials, and (3) a prior of
  `measure.instance_cv_prior_df` degrees of freedom at
  `measure.instance_cv_prior` (default 0.005 with 4 df; `fermat noise` reports
  `instance_cv` to set it); ν is the pooled degrees of freedom. The bootstrap
  over two instances per arm used before only returned the range of the
  observed combinations: stock-vs-stock instance gaps in DeepSeek confirms had
  sd 1.1%, and an explicit stock value "confirmed" at −1.35% with a CI
  excluding 0.
- **SLO constraints** (if configured): the candidate's p99 TPOT / TTFT means
  must satisfy them; otherwise `reject (slo)`.
- **Decision:**
  - `keep` if accuracy passed, SLOs hold, `gain ≥ min_gain` and the CI's lower
    bound > 0;
  - `reject` if any check failed or the CI's upper bound < `min_gain`;
  - otherwise `inconclusive` (recorded; the planner may propose it again with a
    stronger variant; it is never kept).
- Stock-relative cumulative gain is tracked by multiplying confirmed gains and
  re-measured in FINALIZE (the FINALIZE number is the one reported as headline).

## 12. Proposers and LLM roles

### 12.1 Proposer interface

```python
class Proposer(Protocol):
    name: str
    def propose(self, ctx: ProposalContext, k: int) -> list[ChangeSet]: ...
    def observe(self, record: TrialRecord) -> None: ...   # results feedback (TPE uses it)
```

`ProposalContext` holds the materialised incumbent, allowlist, feasibility
estimates, history, rejection reasons, budget remaining, KB hits and profile
summary. Implementations:

- **`RandomProposer`**: samples uniformly within allowlist bounds, 1–3 keys per
  candidate, seeded; re-samples infeasible or duplicate configs (max 50 tries).
- **`TPEProposer`**: Optuna TPE (single objective = screening gain;
  multi-objective with p99 TPOT when SLOs are set) over the allowlist space,
  using ask/tell; infeasible points are told as failed without running.
- **`LLMProposer`**: planner (+ critic) as below.

### 12.2 Provider abstraction (`fermat/llm/provider.py`)

```python
class LLMProvider(Protocol):
    def generate_structured(self, *, role: str, system: str, user: str,
                            schema: type[BaseModel], max_output_tokens: int,
                            effort: str | None = None) -> StructuredResult: ...
    # StructuredResult: parsed: BaseModel, raw_text: str, usage: Usage, cost_usd: float, latency_s: float
```

Each role is **one fresh call**: a stable system prompt (role instructions +
reference material, cacheable) and a user message containing the state digest.
No multi-turn transcripts in stage A. Implementations:

- **`AnthropicProvider`** (official `anthropic` Python SDK). Current API facts
  (verify against the SDK docs at implementation time; the API changes often):
  model id `claude-opus-5-5` by default; adaptive thinking is always on for this
  model (do not send `budget_tokens` or `thinking: disabled`), depth is set
  with `output_config={"effort": ...}`; structured output via
  `output_config.format` with a JSON schema, preferably through the SDK's
  `client.messages.parse(...)` helper with the pydantic model; **forced
  `tool_choice` is rejected by this model, so never use a forced "submit" tool
  for structured output**; do not send `temperature`/`top_p`; use streaming
  (`.get_final_message()`) when `max_output_tokens` is large; put
  `cache_control` on the system prompt; check `stop_reason` (`refusal` →
  `LLMRefusal` error, `max_tokens` → retry once with a larger limit); enable the
  server-side refusal fallback (`betas=["server-side-fallback-2026-07-01"]`,
  `fallbacks="default"`) and record which model actually answered. Map SDK
  exceptions with a most-specific-first chain (rate limit and 5xx/connection:
  retry with backoff; 4xx: fail the call).
- **`OpenAICompatProvider`** (`openai` SDK against `base_url`): Chat
  Completions with `response_format={"type": "json_schema", ...}` (vLLM and
  SGLang support guided decoding); if the server rejects that, fall back to
  `{"type": "json_object"}`, then to plain text with the schema in the prompt.
  Always validate with pydantic; on validation failure, one repair call that
  includes the validation errors. Cost = 0 unless prices are configured.
- **`FakeProvider`**: deterministic; returns scripted responses from a fixture
  file, or generates valid random candidates from the allowlist (for tests and
  for dry runs).

The API key is read from the env var named in config; it is never written to
any file, log, digest or event.

### 12.3 Roles and output schemas (`fermat/llm/roles.py`, `prompts/*.md`)

**Planner** — input digest (§12.4); output:

```python
class PlannerOutput(BaseModel):
    analysis: str                     # <= 1500 chars: bottleneck reading, what history shows
    candidates: list[ProposedChange]  # 1..k
    stop_suggestion: str | None       # e.g. "no remaining leverage in the config space"

class ProposedChange(BaseModel):     # becomes a ChangeSet after id assignment and gating
    title: str; hypothesis: str
    server_args: dict[str, int | float | bool | str | list[int]] = {}
    env: dict[str, str] = {}
    compilation_config: dict[str, Any] = {}
    additional_config: dict[str, Any] = {}
    predicted_gain_pct: float | None; risk: Literal["low", "medium", "high"]
```

Planner instructions MUST state: propose deltas on the incumbent; only
allowlisted keys; do not repeat configurations in the history (they are listed);
use the rejection reasons; prefer one idea per candidate so results are
attributable (at most 3 keys per candidate unless the keys only make sense
together, which must be explained); state a falsifiable hypothesis.

**Critic** — input: the same digest plus the proposed candidates; output per
candidate `{index, verdict: "approve" | "veto", reason, predicted_gain_pct,
risk}`. Vetoes need a concrete reason (duplicate of a tried idea, likely OOM,
contradicts a lesson, expected to change outputs). If the critic vetoes
everything, the coordinator asks the planner once more with the vetoes; if the
second set is also all vetoed, the approved set is empty and the cycle counts
toward the plateau. (Hyperloom's critic rules on keep/revert; here keep/revert
is numeric, so the critic only guards NPU time.)

**Analyst** — after DECIDE, one call per cycle with all decided candidates,
their measurements, decision reasons and (for failures) the classified hint and
log excerpt; output per candidate `{outcome_summary (<= 300 chars), lesson
(<= 300 chars), confidence: "low" | "medium" | "high"}`. Lessons go into the
digest of later cycles and into KB records. The analyst cannot change the
decision or the failure class.

Reference material in the system prompts (stable across a session, therefore
cacheable): `knowledge/ascend-notes.md` (curated by the user; starts with the
node facts from anode's CLAUDE.md §5 and vllm-ascend graph-mode notes), the
allowlist with descriptions, harvest excerpts (help texts of allowlisted
options, additional_config source excerpt), and the workload/objective
definition.

### 12.4 Digest (`fermat/llm/digest.py`)

Deterministic, bounded by `digest_max_chars` (truncate oldest history first,
never the incumbent, stock or rejection reasons). Contents in order: workload,
objective, hardware and versions; stock metrics; incumbent effective config and
metrics; budget remaining; feasibility estimates for the incumbent; profile
summary (if any); table of all evaluated candidates (id, title, delta, screen
gain, confirmed gain ± CI, decision, failure class); rejection reasons from the
last gate; lessons (latest first); KB hits (§14.1, capped at 8 records). The
digest is stored (hash in the LLM call record, full text in `llm/`).

## 13. CLI (`fermat`)

| Command | Function |
|---|---|
| `fermat init` | write `fermat.toml` from the example; check `.anode/` exists |
| `fermat doctor [-c fermat.toml]` | anode ≥ 0.2.0 present and `anode doctor` passes; node reachable; trial venv has vllm and vllm-ascend; anode `venv` key matches `trial_venv`; model path exists with config.json; `data/{gsm8k,hellaswag,passages}` checksums; `data_root` and `.fermat-outbox` handling in `.anode/exclude` correct; LLM provider reachable with a trivial structured call (skippable with `--no-llm`) |
| `fermat setup-venv` | §9.5 |
| `fermat harvest` | §10.1; prints a diff of allowlist keys vs installed options |
| `fermat noise` | §11.1 |
| `fermat trial --kind screen --change '{"server_args": {...}}'` | run a single manual trial against the stock config (debugging; same gates) |
| `fermat start [-c fermat.toml] [--proposer llm\|random\|tpe] [--profile] [--sweep] [--yes] [--new]` | run a session (foreground process; resumable) |
| `fermat resume SESSION` / `fermat stop SESSION` | §7 |
| `fermat status [SESSION]` | phase, cycle, incumbent, budgets used, running trials (from anode) |
| `fermat report SESSION` | (re)generate the report |
| `fermat kb query [--model ...] [--family ...]` | inspect KB matches |

Before any command that uses NPUs, print the cost statement, e.g.
`This session may use up to 6.0 NPU-hours on devices 0-3 (at most 4 at once), up to 12 h wall time and up to $20 of LLM calls. Continue? [y/N]`.

The coordinator is a long-running foreground process. Recommended deployment
in remote mode: run it in `tmux`/`screen` on the user's machine; if the machine
sleeps, running trials continue on the node and `fermat resume` reconciles. In
local mode, start it as an anode job:
`anode run -t fermat-<name> --snapshot 'uv run fermat start -c fermat.toml --yes'`.

## 14. Knowledge base and report

### 14.1 Knowledge base (`kb/experiences.jsonl`)

One JSON object per line, appended at REPORT time, git-tracked in this repo:

```json
{"id": "kb-2026-11-20-dsv2lite-c32-0007", "created": "...", "session_id": "...",
 "hardware": "910B3", "versions": {"cann": "9.1.0", "vllm_ascend": "0.23.0", "vllm": "...", "torch_npu": "2.10.0"},
 "model": {"name": "DeepSeek-V2-Lite-Chat", "family": "deepseek_v2", "moe": true, "mla": true, "params_b": 15.7},
 "workload": {"isl": 1024, "osl": 256, "concurrency": 32, "tp": 1},
 "change": {"server_args": {}, "env": {}, "compilation_config": {}, "additional_config": {}},
 "baseline_metric": 0.0, "candidate_metric": 0.0, "metric": "output_throughput_per_npu",
 "gain": 0.07, "ci95": [0.03, 0.11], "accuracy_delta_points": -0.5,
 "outcome": "kept", "failure_class": null, "lesson": "...", "evidence": "confirm"}
```

**Admission (strict, deterministic):** only candidates with a confirm trial
(any decision), or with a deterministic failure (`server_failed` with hint
`unsupported_arg`/`config_error`/`oom`). Never screening-only results, never
infra failures. **Retrieval:** match levels — (1) same model + workload +
versions, (2) same model + versions, (3) same family + versions, (4) same
family; within a level prefer `kept`, then by |gain|. Return at most 8.

### 14.2 Report (`report.md`)

Sections: headline (stock vs final incumbent, gain ± CI from FINALIZE,
proxy/held-out accuracy vs stock, policy); the final configuration as a
runnable `vllm serve ...` command plus env exports; budget used (NPU-hours,
wall time, LLM cost and tokens); cycle-by-cycle table of candidates
(proposer, hypothesis, screen gain, confirmed gain, decision, failure class);
predicted vs measured gains (calibration); throughput vs p99 TPOT/TTFT table
of all confirmed configs, marking the Pareto front; concurrency sweep (if run);
infra events and foreign-process observations; lessons; reproduction
instructions (session config, versions, allowlist hash).

## 15. Stage B (reserved interfaces; separate spec later)

Framework source patches, python-only first.

- `ChangeSet.kind = "patch"` with `patches: list[{repo: "vllm" | "vllm-ascend",
  base_version: str, diff: str}]`.
- **Overlay installation without rebuilding:** copy the installed package
  directory (including compiled `.so` files) from the trial venv into the
  trial's code snapshot (`overlay/vllm_ascend/`), apply the diff to `.py` files
  only, and put `overlay/` first on `PYTHONPATH` for the server. Diffs touching
  non-Python files are rejected in stage B.
- **Specialist role:** a tool-using agent loop (both providers support tool
  calling; use `tool_choice` auto, never forced) with read-only tools over the
  installed source tree (`list_files`, `read_file`, `search`), plus
  `propose_diff`; it returns a diff and a rationale, never a decision. The
  coordinator validates the diff (applies cleanly, size limit, allowed paths),
  then **pauses for user approval** (`fermat approve SESSION CANDIDATE`) before
  the first NPU run of any patch.
- First planned demo: InferOpt-style per-layer MoE top-k schedules for
  DeepSeek-V2-Lite as a vllm-ascend patch (lossy → requires
  `policy = "lossy"`), testing whether the paper's GPU TPOT gain transfers to
  Ascend's fused MoE path.

Stage A code MUST keep `ChangeSet.kind` and the trial driver's arm/server
construction open for this (no `assert kind == "config"` outside the gate).

## 16. Stage C (reserved; separate spec later)

Kernel optimisation: hot-op extraction from the profile summary (op name, input
shapes, share of device time) → kernel specialist writes a Triton-Ascend or
AscendC implementation → op-level harness on one NPU (compile, correctness vs
the torch_npu reference over a shape set with tolerances, microbenchmark) →
integration through the stage-B patch mechanism → end-to-end confirm. Stage A
MUST keep `fermat_node/profile.py` output machine-readable (top ops with
shapes where available) so stage C can consume it. Approval gate as in stage B.

## 17. Testing

### 17.1 Unit tests (no node, no network)

Pydantic models round-trip; config validation errors; policy gate (allowed,
out of bounds, forbidden keys, lossy under lossless, string sanitisation,
nested JSON keys); materialisation of delta chains and de-duplication;
feasibility on the three vendored model configs; bench result parsing from
fixture JSON; GSM8K answer extraction, HellaSwag scoring, McNemar and logprob gates (hand-computed cases);
CI t-quantiles, pooling and prior; keep/reject/inconclusive table-driven tests; failure
pattern classifier on log fixtures; digest truncation order and size bound; KB
admission and retrieval levels; state atomic writes and resume reconciliation
with a scripted executor; providers with mocked transports (Anthropic: parsed
output, refusal, max_tokens, rate-limit retry; OpenAI-compatible: json_schema →
json_object → text fallback, repair call).

### 17.2 Synthetic node (`FakeExecutor`)

Implements `Executor` with a seeded synthetic response surface so whole
sessions run in seconds:

- throughput = base × Π(effect of each key) × lognormal noise (configurable CV,
  plus a per-batch shared factor so in-batch controls make sense);
- crash regions (e.g. `gpu-memory-utilization > 0.93` with `max-num-seqs > 256`
  → `server_failed` with an OOM log line; `cudagraph_mode = FULL` with
  `enforce-eager` → `config_error`);
- an accuracy-breaking region (a specific env value flips 10% of answers);
- random infra failures (job `lost`, devices taken) at a configurable rate;
- simulated time (startup, bench duration) for budget accounting without sleeping.

Required scenario tests: random proposer session finds the planted best region
within budget; fake LLM proposer completes ≥ 2 cycles with keeps and rejects;
infra failures are retried and never produce KB records or lessons; the
accuracy-breaking change is rejected by the gate; budget exhaustion goes to
FINALIZE and reports; kill-and-resume mid-cycle (simulate by raising in the
coordinator, then resuming from disk) yields the same final state as an
uninterrupted run with the same seed.

### 17.3 Integration with anode's fake node

Using anode's test fakes (fake ssh with temp `$HOME`, fake `npu-smi`, private
tmux) plus a **fake vLLM** (`tests/fake_vllm/`: a `vllm` executable that, for
`serve`, starts a stdlib HTTP server implementing `/health`, `/v1/models` and
`/v1/chat/completions` with canned answers, and for `bench serve` writes a
result JSON from the synthetic surface): run `fermat start --proposer random`
against it through the real `AnodeExecutor` and trial driver, for both
`node.mode = remote` (fake ssh) and `local`. This exercises snapshots, ports,
device leasing, result pulling and resume for real.

### 17.4 Live LLM tests (opt-in, `pytest -m live`)

One planner call and one critic call with a small fixture digest against the
configured provider; checks schema validity and cost accounting.

### 17.5 On-node acceptance (manual, by the user)

1. `fermat doctor` passes (with the real LLM provider).
2. `fermat noise` for OLMoE-1B-7B (≈ 1 NPU-hour) → CV and recommended `min_gain`.
3. **Smoke session:** OLMoE-1B-7B, 1 NPU per trial, `npu_hours = 2`,
   `max_cycles = 2`, LLM proposer. Must complete with ≥ 1 cycle in which ≥ 2
   candidates were screened in parallel with a control and ≥ 1 was confirmed,
   a report, and KB records. **This is the MVP success criterion.**
4. Interruption: start a session, kill the coordinator during a confirm trial,
   `fermat resume`; the session completes without re-running finished trials.
5. Shared-node behaviour: during a screening batch, occupy one of devices 0–3
   with a dummy process (e.g. a small torch_npu allocation); the affected trial
   is classified `infra_failed`, retried, and not blamed.
6. **Demo session:** DeepSeek-V2-Lite-Chat, 1 NPU per trial, 4–6 NPU-hours,
   LLM proposer; then the same budget with `--proposer random` for comparison.

## 18. Milestones

| M | Content | Done when |
|---|---|---|
| M0 | anode 0.2.0 (`anode-0.2.md`) | its acceptance section passes |
| M1 | repo skeleton, config, models, state store, AnodeExecutor, trial driver, fixed bench, accuracy, failure classifier, `doctor`, `setup-venv`, `harvest`, `trial`, `noise` | baseline of OLMoE measured via `fermat trial`; `fermat noise` report; allowlist verified against harvest; §19 items resolved |
| M2 | phase machine, screening/confirm/decide, policy gate, feasibility, Random + TPE proposers, report, resume, FakeExecutor + fake-vLLM integration tests | synthetic and fake-node scenario tests pass; a random-proposer smoke session on the node completes |
| M3 | providers (Anthropic, OpenAI-compatible, fake), planner/critic/analyst, digest, LLM budget accounting, KB | on-node acceptance 1, 3, 4, 5 pass — **MVP done** |
| M4 | profiling summary, sweep, Pareto table, calibration section; demo session (acceptance 6) | demo report written |
| B, C | separate specs | |

## 19. Facts to verify during M1 (do not guess)

1. `vllm bench serve` flags and result JSON keys in the installed vLLM; how
   `--ignore-eos` interacts with vllm-ascend.
2. vLLM's in-process CLI parser construction for harvest; env var registry
   locations in `vllm` and `vllm_ascend` 0.23.0; distribution name of
   vllm-ascend for `importlib.metadata`.
3. vllm-ascend 0.23.0 `additional_config` keys and graph-mode settings relevant
   to 910B3 (start from the vllm-ascend graph-mode guide and release notes);
   which allowlist entries in §10.2 exist and are sensible.
4. Whether `/health` readiness is reliable on vllm-ascend or `/v1/models` must
   be used; typical startup times per target model (sets `startup_timeout_min`).
5. Real OOM, graph-capture and argparse error lines (extend the failure
   patterns with captured fixtures).
6. torch_npu profiler output format via vLLM's profiler hooks on vllm-ascend
   (for M4): file names and columns of the per-op and step-time tables.
7. Python version of the trial venv (≥ 3.10 assumed by `fermat_node`).
8. Whether `uv pip freeze` of `~/moe-reliability-ascend/.venv` reinstalls
   cleanly into a new venv on the node (§9.5).
