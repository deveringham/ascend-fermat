# Spec: ascend-fermat 2 — toward Hyperloom parity (stages A+, B, C)

Status: draft for review (2026-11-25) · Extends `ascend-fermat.md` (the MVP
spec, "spec 1"), whose §15–16 it replaces · Python package `fermat`, CLI
`fermat` · Depends on: anode ≥ 0.3.0, the stage A implementation as of commit
`e994ede`

## 0. How to read this spec

Spec 1 stays normative for everything this document does not change. Section
numbers here are this document's own; references to spec 1 are written
"spec 1 §N". Sections 1–3 give purpose, scope and the facts this spec builds on;
4 is the architecture delta; 5–14 specify the new features normatively, one
section per feature; 15–16 cover the sandbox and approval rules that apply to
everything an LLM writes; 17–19 cover testing, milestones and facts to verify.

"MUST" items are requirements; "should" items are strong defaults that may be
changed with a short justification in the PR. As in spec 1: **verify every
external API, CLI flag, file format and column name against the installed
version before relying on it** (§19 lists the known uncertain ones). Never
invent flags. A parser of a node-produced format (profiler tables, op-harness
output) MUST be tested against a real output captured on the node and vendored
under `tests/fixtures/`, the rule spec 1 already applies to failure patterns.

## 1. Purpose

Stage A (spec 1) tunes the serving configuration: flags, environment variables,
compilation and additional config. AMD's Hyperloom (github.com/AMD-AGI/Hyperloom,
"ROCm Hyperloom" v1.2.0, read 2026-11-25) goes further. It:

- profiles the server and gives the planner a summary;
- changes framework source, with specialist-written patches and with upstream
  fixes it discovers;
- generates and tunes kernels (GEAK and KernelForge backends);
- makes models that fail to start or fail accuracy runnable ("enablement");
- warm-starts from a recipe knowledge base;
- vetoes keeps on latency and power ceilings.

Its measurement protocol is not documented (no repeat counts, statistical test
or minimum gain found in its docs). This spec adds the same capabilities to
ascend-fermat in an order that keeps every step measurable on the shared 910B3
node, and keeps spec 1's stronger measurement discipline.

### Success criterion

ascend-fermat 2 is done when all of these hold on the node (acceptance, §17.5):

1. A session profiles the incumbent and the planner's hypotheses cite the
   profile summary.
2. A session keeps a **source patch** of vllm-ascend or vLLM (specialist-written
   or an upstream backport) after the user approved it, with the accuracy gate
   passed.
3. A session keeps a **Triton-Ascend kernel** for a hot op of a target model,
   validated at op level and end to end.
4. A model whose stock server fails to start is made runnable by the
   enablement phase, or the report says exactly which rung failed and why.

As in spec 1, the size of the gains is not part of the criterion. The
machinery must work end to end and its decisions must be sound.

### Non-goals

Multi-node serving; PD disaggregation; serving frameworks other than vLLM +
vllm-ascend (Hyperloom also covers SGLang, xDiT, llama.cpp); quantisation and
other lossy changes beyond what spec 1 §11.3 already allows under
`policy = "lossy"`; AscendC kernels (reserved, §13.6); rebuilding vllm-ascend's
compiled extensions; any web UI or dashboard (a machine-readable report is in
scope, §14.3); changing power or clock settings (Hyperloom only reads them
unless explicitly asked; we only read them).

## 2. Principles

Spec 1 §2 applies unchanged, with one amendment and three additions.

**Amended principle 3 (policy gates).** Spec 1 lets no LLM-produced text reach
a shell. Stages B and C cannot work that way, because a patch or a kernel *is*
LLM-written code that the server will run. The rule becomes:

- LLM-written text still never reaches a shell, a command line, or a
  keep/revert decision.
- LLM-written **code** (a unified diff of `.py` files, or a kernel source
  file) is data to the coordinator. The coordinator stores it, validates it
  (§15), shows it to the user, and runs it only:
  1. after the user approved that exact content hash (§16), and
  2. inside a trial job on the node, under the user's account, through the
     overlay mechanism (§9.3). It never runs on the coordinator machine.

New principles:

8. **Measure the measurement.** Every protocol change is checked against
   stock-vs-stock data before it is trusted. Each confirm trial's two stock
   instances are a free A/A test; the noise study and an A/A screening batch
   (§5.3) are explicit ones. The 2026-11-25 findings (§3.2) are why.
9. **Specialists author; the coordinator integrates.** A tool-using agent may
   read source, search it, and return a diff or kernel file with a rationale.
   It never applies, builds, runs or benchmarks anything, and never sees raw
   benchmark numbers. This is Hyperloom's split, but stricter: Hyperloom gives
   its specialist the Claude CLI with `bypassPermissions` and every built-in
   tool, and its docs say that alone is not filesystem containment.
10. **Re-measure every claimed speedup.** An op-level speedup from the kernel
    harness, or a gain an upstream PR claims, is a reason to run a trial. It is
    never evidence for a keep. Only the confirm statistics of spec 1 §11.4 keep
    anything.

## 3. Environment and fixed facts

### 3.1 Node facts verified on 2026-11-25

These were checked in the reference trial venv (`~/moe-reliability-ascend/.venv`):

- **Versions:** `triton` 3.5.0 and `triton-ascend` 3.2.2 are installed, and
  `triton/backends/` contains an `ascend` backend. `torch` 2.10.0,
  `torch_npu` 2.10.0.post4, `vllm` 0.23.0, `vllm-ascend` 0.23.0. vllm-ascend
  is installed as a regular wheel (no `direct_url.json`), not in editable mode.
- **vLLM profiling:**
  - `vllm serve --profiler-config <json>` exists. `ProfilerConfig` has
    `profiler: "torch" | "cuda" | None`, `torch_profiler_dir`,
    `torch_profiler_with_stack`, `torch_profiler_record_shapes`,
    `torch_profiler_with_memory`, `delay_iterations`, `max_iterations`,
    `warmup_iterations`, `active_iterations` (default 5) and
    `wait_iterations`.
  - The server exposes `POST /start_profile` and `POST /stop_profile`
    (`vllm/entrypoints/serve/profile/api_router.py`).
- **vllm-ascend's profiler** is `vllm_ascend/profiler/torch_npu_profiler.py`
  (`TorchNPUProfilerWrapper`):
  - it requires `profiler == "torch"` and a non-empty `torch_profiler_dir`;
  - it uses `torch_npu.profiler.profile` with CPU and NPU activities,
    `ExportType.Text`, `ProfilerLevel.Level1`, `AiCMetrics.PipeUtilization`
    and `data_simplification=True`;
  - it writes through `tensorboard_trace_handler(torch_profiler_dir,
    worker_name=...)`;
  - it refuses to run together with `MSMONITOR_USE_DAEMON`.
- **vllm-ascend patches vLLM itself at import time:**
  `vllm_ascend/patch/platform/*.py` (29 modules, e.g. `patch_fused_moe.py`,
  `patch_mla_prefill_backend.py`) and `vllm_ascend/patch/worker/*.py`
  (e.g. `patch_deepseek_v2.py`, `patch_cudagraph.py`). Many behaviours a source
  patch would target live in vllm-ascend, not in vLLM.
- **Package sizes:** `vllm_ascend` is 78 MB, including compiled parts
  (`vllm_ascend_C.cpython-312-aarch64-linux-gnu.so`, `libvllm_ascend_kernels.so`
  and `_cann_ops_custom/` vendor operators). `vllm` is 578 MB.
- **Profiling, captured 2026-11-25** (`scripts/probe_profile.py`, OLMoE, job
  `probe-profile-20261125`; fixture `tests/fixtures/profiles/olmoe-graph/`):
  - `/stop_profile` returns only after the trace is parsed (23 s in graph mode,
    35 s eager, for a 16-prompt bench), and the export writes
    `<torch_profiler_dir>/<rank>_ascend_pt/ASCEND_PROFILER_OUTPUT/analyse.done`.
    The worker logs "Incorrect schedule: Stop profiler while current state is
    RECORD", but the tables are complete.
  - `ASCEND_PROFILER_OUTPUT/` holds `op_statistic.csv` (OP Type, Core Type,
    Count, Total Time(us), Min/Avg/Max, Ratio(%)), `kernel_details.csv` (Model
    ID, Name, Type, Accelerator Core, Duration(us), Input Shapes, Input Data
    Types, …; ~49k rows), `step_trace_time.csv` (Computing,
    Communication(Not Overlapped), Free, Stage, …), `operator_details.csv`
    (85k–392k rows), `task_time.csv` and `api_statistic.csv`.
  - **Graph mode keeps per-op detail.** Ops inside captured ACL graphs are
    listed individually with the graph's Model ID (622/623); 4294967295 means
    launched outside a graph. Op totals match eager mode to within 1–5%. The
    difference is idle device time: Free 0.71 s graph vs 6.79 s eager, at equal
    Computing (1.30 s).
  - OLMoE stock decode is dominated by `GroupedMatmul` (49%, MIX_AIC),
    `FusedInferAttentionScore` (18%) and `MatMulV2` (9%).
- **CANN 9.1.0 tools:** `msprof` is on PATH (`/usr/local/Ascend/cann-9.1.0/bin`).
  `ascend-toolkit/latest/tools/` has `ascendc_tools`, `msopgen`, `msopprof`,
  `bisheng_compiler`, `mspti`, `msmemscope`, among others.

### 3.2 Measurement findings of 2026-11-25 (fixed in `e994ede`)

- **Prompt replay.** The warm-up and every bench used one `--seed`, and prefix
  caching is on by default. So the warm-up was the start of bench 0, and bench
  1 replayed bench 0 from cache. On DeepSeek-V2-Lite, bench 1 averaged +17.8%
  over bench 0 (stock instances of 10 confirm trials); on OLMoE −1.3%. Screens
  were affected too: a 64-prompt warm-up cached half of a 128-prompt screen.
  Recorded results therefore measured a partly cached workload. The
  "disable prefix caching −6.7%" lesson (dsv2lite-llm c0011) is an artefact
  of this.
- **CI.** The bootstrap over two instances per arm returned only the range of
  the observed combinations. An explicit stock `cudagraph_mode` value
  (dsv2lite-rnd-eq c0003, identical resolved engine config) "confirmed" at
  −1.35% with a CI excluding 0. The stock-vs-stock instance gap in DeepSeek
  confirms has sd 1.10%. Recomputed with the pooled t-interval (spec 1 §11.4 as
  amended), no recorded decision changes at the `min_gain` each session used,
  and intervals are 1.5–2.5× wider.
- **Screens overstate gains.** The DeepSeek LLM session's analyst noted that
  single screens overstate confirmed gains by about 3 points; c0009 screened
  +9.9% and confirmed +4.4%. Part of this is selection: the best of several
  noisy screens advances. Part may be a device or position bias between the
  control and candidate devices, which is unmeasured (§5.3).

## 4. Architecture delta

```
 coordinator (off-node)                                     node (devices 0-3)
 ┌─────────────────────────────────────────────┐           ┌─────────────────────────────────────┐
 │ phase machine  + ENABLE, PROFILE, SWEEP     │  anode    │ fermat_node.trial                   │
 │ proposers:  llm | random | tpe | kb-recipe  │ ────────▶ │  ├ overlay/ (patched vllm_ascend,   │
 │ LLM roles:  planner, critic, analyst        │           │  │   vllm) first on PYTHONPATH      │
 │   + specialist (tool loop, read-only)       │           │  ├ vllm serve [--profiler-config]   │
 │   + discovery (upstream commits)            │           │  ├ bench / accuracy / probes        │
 │   + kernel specialist (tool loop)           │           │  └ profile summary (stdlib parser)  │
 │ source mirror (installed .py, hash-checked) │           │ fermat_node.ophar (op harness;      │
 │ upstream clones (vllm, vllm-ascend git)     │ ◀──────── │  may import torch/torch_npu/triton) │
 │ diff gate · approval queue · KB recipes     │  pull     └─────────────────────────────────────┘
 └─────────────────────────────────────────────┘
```

New modules (repository layout additions):

```
src/fermat/
  profile.py            # PROFILE phase helpers, summary → digest text
  source.py             # source mirror: sync, hash verification, read-only tool backend
  upstream.py           # git clones, commit prefilter, commit → diff (deterministic)
  patching.py           # unified-diff parser/applier (shared logic, stdlib only; also imported by fermat_node)
  approval.py           # approval queue, content hashes, `fermat approve`
  llm/tools.py          # tool-loop runner for specialists (provider-neutral)
  proposers/recipe.py   # KB warm-start proposer
  enable.py             # ENABLE ladder
src/fermat_node/
  profile.py            # profiler control during a trial + table parser → profile_summary.json
  overlay.py            # build overlay/ from the trial venv, apply diffs, verify
  patching.py           # symlink or copy of src/fermat/patching.py (stdlib only; one implementation)
  ophar.py              # op-level harness for kernel candidates (stage C)
  power.py              # npu-smi power sampling (optional)
space/patch_policy.toml # which source paths patches may touch, size limits
prompts/specialist.md, discovery.md, kernel.md
tests/fixtures/profiles/  tests/fixtures/source/  tests/fixtures/upstream/
```

`fermat_node` stays standard-library-only, except `fermat_node/ophar.py`, which
MAY import `torch`, `torch_npu` and `triton` lazily, inside its functions.
These are vLLM dependencies, so they are present in every trial venv.

## 5. Measurement protocol v2 (milestone N0)

Spec 1 §11 as amended on 2026-11-25 (distinct prompt seeds; pooled
t-interval) is the base. This section adds the checks that validate it.

### 5.1 Re-run the noise studies

`fermat noise` MUST be re-run for each target model with the new seeds before
its next session. The output's `instance_cv` sets
`measure.instance_cv_prior`. `fermat start` warns when the configured prior is
below the noise study's value (implemented).

### 5.2 Mark records made under protocol v1

KB records and reports made before `e994ede` measured a partly cached workload
with too-narrow CIs. Each KB record MUST carry `"protocol": 1 | 2`; records
without the field are protocol 1. KB retrieval (spec 1 §14.1) MUST rank
protocol-2 records above protocol-1 records at the same match level, and the
digest MUST label protocol-1 lessons "(protocol 1: cached-prompt workload)".
`fermat kb mark-protocol` adds the field to existing records in place
(`"protocol": 1`).

### 5.3 A/A screening batch

`fermat aa [-c fermat.toml] [--batches N]` runs N (default 3) screening batches
in which every trial is the stock config, on `max_parallel` devices. Output:
`<name>-aa.json` with:

- per-batch gains of each non-control trial against the control;
- their mean, by device position and by device id;
- the 95th percentile of |gain|.

The coordinator SHOULD set `screen_advance_threshold` to at least that 95th
percentile, and warn when the configured value is lower. If a device id or
position shows a mean bias above 1%, the report and `fermat doctor` say so.
Cost: N × `max_parallel` short trials, about 0.5 NPU-hours for N = 3 on 2
devices with OLMoE.

### 5.4 Screen shrinkage in the digest

The planner sees screen gains next to confirmed gains, and has learned that
screens overstate (§3.2). The digest MUST also show each screen gain's 95%
interval from the A/A spread (screen gain ± the A/A 95th percentile), so the
planner reads screens with their noise. This is display only: screens still
only decide which candidates advance (spec 1 §8).

## 6. Profiling (milestone N1; completes spec 1 M4)

### 6.1 Profile trial

`kind = "profile"` (the Literal already exists in `TrialSpec`). One server
instance of the given effective config. The run:

1. Start the server with the candidate's args plus `--profiler-config`
   `{"profiler": "torch", "torch_profiler_dir": "<raw dir>",
   "torch_profiler_with_stack": false, "torch_profiler_record_shapes": true}`.
   The iteration-schedule fields stay unset: `/start_profile` … `/stop_profile`
   captures the whole bench (verified, §3.1).
2. Run the normal warm-up (its own seed, §3.2).
3. `POST /start_profile`.
4. Run one bench of `profile.num_prompts` (default 32) at workload
   concurrency, with its own seed.
5. `POST /stop_profile`.
6. The export completes inside `/stop_profile` (verified, §3.1). The POST's
   timeout is `profile.export_timeout_s` (default 900).
7. Parse the tables (§6.2), write `profile_summary.json` into the trial
   directory, stop the server.

The raw trace goes under `raw/<session>/<trial>/`, which is pull-excluded
(`.anode/config` `pull_exclude = raw/`). Only the summary comes back with
`runs/`.

A profile trial's bench numbers MUST NOT enter any measurement or decision:
profiling perturbs timing. The profiler argument is added by the driver from
`spec.kind`; it is not part of the effective config, so it never reaches the
gate, the KB or the report's final command.

**Graph mode** keeps per-op detail (verified, §3.1), so one instance of the
effective config is enough. The summary reports `graph_share`: the share of
kernel time with a graph Model ID.

### 6.2 Summary format (`fermat_node/profile.py`, stdlib)

`profile_summary.json`:

```json
{"schema": 1, "graph_share": 0.0, "device_total_us": 0, "ranks": 1,
 "step": {"compute_us": 0, "communication_us": 0, "free_us": 0, "stage_us": 0, "steps": 0},
 "top_ops": [{"op_type": "MatMulV2", "name": "...", "core": "AI_CORE",
              "count": 0, "total_us": 0, "share": 0.0,
              "shapes": [{"input_shapes": "...", "count": 0, "total_us": 0}]}],
 "by_core": {"AI_CORE": 0.0, "AI_VECTOR_CORE": 0.0, "AI_CPU": 0.0, "other": 0.0},
 "coverage": 0.0, "files": ["op_statistic.csv", "kernel_details.csv", "step_trace_time.csv"],
 "warnings": []}
```

- `top_ops` holds at most `profile.top_ops` entries (default 25), by total
  device time; each has its 3 most expensive input-shape groups.
- `coverage` is the share of device time inside `top_ops`.
- Column names are matched by header text, never by position, and every
  column the parser reads is listed in a constant. A missing column becomes a
  warning, not a crash.
- The parser MUST be tested against at least one real profile captured on the
  node per target model family, vendored as trimmed CSVs under
  `tests/fixtures/profiles/<model>/`.

### 6.3 Phase integration

- **PROFILE** runs after BASELINE (stock) when `--profile` or `profile.enabled`
  is set, and again after each keep if `profile.after_keep = true`
  (default false; one profile trial costs about one screen).
- The digest's "profile summary" slot (spec 1 §12.4) holds a rendered table:
  the top 12 ops with share, core and dominant shape, the step split, and the
  coverage.
- The planner prompt MUST ask hypotheses to cite the profile where they rely on
  it ("decode is 61% MatMul on AI_CORE"). The critic MAY veto a candidate whose
  hypothesis contradicts the profile.
- Stage C reads `top_ops` directly (§13).

### 6.4 Sweep

**SWEEP** (spec 1 §8) is implemented as specified there:

- concurrency ladder `[1, 4, 16, 32, 64, 128]`, capped by `max-num-seqs`;
- one trial per arm (stock, incumbent), one instance, `benches_per_server = 1`;
- each rung uses its own prompt seed (`bench_seeds`, §3.2);
- report table: throughput, p50/p99 TPOT and TTFT per rung.

The sweep is descriptive and never decides anything.

## 7. Knowledge-base warm start and machine-readable report (milestone N1)

### 7.1 Recipe proposer (`proposers/recipe.py`)

Hyperloom's RecipeKB warm-starts a session from the closest past recipe. Here:

- At the first PLAN, if `proposer.kb_warm_start = true` (default true), the
  coordinator looks up `kept` KB records at spec 1 §14.1 match levels 1–3 with
  protocol 2.
- It builds at most 2 candidates (`proposer: "kb:recipe"`): the full kept
  stack of the best-matching session, and its single largest change.
- They go through REVIEW, GATE, SCREEN and CONFIRM like any candidate. A
  recipe is a hypothesis, not a result (principle 10).
- Recipe candidates count toward `candidates_per_cycle`.
- With `--proposer random|tpe` the warm start is off, so the baselines stay
  pure.

### 7.2 `report.json`

Written next to `report.md`, with the same content as data: headline, final
config, budget, every candidate with its decision and numbers, profile summary
reference, sweep, infra events. Schema version 1. It is the stable contract for
any later dashboard; `report.md` stays the human view.

## 8. Source mirror (milestone N2, prerequisite of stage B)

The specialist and the diff gate need the exact installed source, locally.

- `fermat source sync`:
  1. runs a small node job that tars the `.py` files of `vllm` and
     `vllm_ascend` from `node.trial_venv`, plus each distribution's
     `dist-info/RECORD`;
  2. pulls the tar to `data_root/source/<vllm>-<vllm_ascend>/` and unpacks it;
  3. verifies every file's sha256 against RECORD.

  A mismatch fails the sync (an edited venv is not the installed version).
- The mirror is read-only to everything in fermat. The specialist's tools
  (§10.2) read only below it.
- `fermat doctor` checks that a mirror exists for the trial venv's versions
  once any `patch.*` feature is enabled.

## 9. Stage B: source patches (milestones N2–N3)

### 9.1 ChangeSet

```python
class Patch(BaseModel):
    repo: Literal["vllm", "vllm_ascend"]   # the import package the diff applies to
    base_version: str                      # installed version the diff was made against
    diff: str                              # unified diff, paths relative to the package root
    sha256: str                            # of `diff`, set by the coordinator
    origin: Literal["specialist", "upstream"]
    upstream: dict | None = None           # {"repo_url", "commit", "pr": int | None, "title"}

class ChangeSet(BaseModel):  # spec 1 §6.1, extended
    kind: Literal["config", "patch", "kernel"]
    patches: list[Patch] = []              # kind "patch" and "kernel"
    kernel: KernelSource | None = None     # kind "kernel" (§13.2)
    # config fields unchanged; a patch candidate MAY also carry config changes
    # that only make sense with the patch (explained in the hypothesis)
```

The effective config (spec 1 §6.1) gains `patches: list[Patch]`. Patches
compose along the incumbent chain in order. A new patch MUST apply on top of
the incumbent's patches. The coordinator checks this against the mirror (§9.4)
before anything else.

### 9.2 Flow inside a cycle

```
PLAN ─┬─ config candidates ─────────────────────────────▶ REVIEW → GATE → SCREEN …
      └─ patch requests ─▶ AUTHOR ─▶ REVIEW(diff) ─▶ GATE(diff) ─▶ APPROVAL queue
                                                                   │ approved (any later cycle)
                                                                   ▼
                                                        SCREEN → CONFIRM → DECIDE
```

- The planner MAY return a **patch request** instead of a config candidate:
  `{title, hypothesis, target: {repo, paths_hint[], symbols_hint[]}, risk,
  predicted_gain_pct}`, at most `patch.requests_per_cycle` (default 1).
- **AUTHOR:** the specialist (§10.2) turns a request into a `Patch` and a
  rationale, or declines with a reason. A decline is recorded like a gate
  rejection and shown to the planner.
- **REVIEW:** the critic sees the diff, the request and the digest, and
  approves or vetoes it as in spec 1 §12.3.
- **GATE:** the diff gate (§15) and de-duplication by diff hash.
- **APPROVAL:** gated patch candidates wait in the approval queue (§16). The
  cycle continues with its config candidates, so it does not block.
- An approved patch enters SCREEN in the next cycle that starts after the
  approval, ahead of new candidates.
- Patch candidates follow spec 1's screen, confirm and decide rules unchanged,
  including the accuracy gate. The confirm trial puts the patched overlay only
  on the candidate arm.

### 9.3 Overlay on the node (`fermat_node/overlay.py`)

For an arm whose effective config has patches, the driver:

1. Creates `<job dir>/overlay/` and, for each patched package, mirrors the
   trial venv's package directory into it. Directories are created; every file
   is hard-linked when the venv and the job dir are on one filesystem, and
   copied otherwise.
2. Applies each diff with `patching.apply` (§9.5). Every touched file is
   written as a new file (`os.replace` of a temporary), never through the
   hard link, so the venv is never modified.
3. Verifies:
   - the sha256 of each file the diff touches matches the expected
     pre-image (from the mirror) before applying, and
   - each patched file `compile()`s (syntax check only; nothing is executed).
4. Prepends `overlay/` to the server's `PYTHONPATH`, keeping `src/` and CANN's
   entries (CLAUDE.md job-command rule).
5. Records in `result.json` the overlay's file list and hashes, and a
   start-up line proving the patched module was imported: the server log must
   show `vllm_ascend.__file__` (or `vllm.__file__`) under `overlay/`, which
   the driver checks after readiness. If the import came from site-packages,
   the arm fails as `overlay_not_loaded`, a new failure class that the
   coordinator classifies as a candidate failure, not infra.

Compiled files (`*.so`, `_cann_ops_custom/`) are linked unchanged. Whether they
load from the overlay copy is §19.3.

### 9.4 Coordinator-side checks before submission

On the local mirror, the coordinator MUST apply the full patch chain
(incumbent patches, then the new patch) with the same `patching.apply`. It
rejects at GATE if:

- the diff does not apply exactly;
- it touches a non-`.py` file or a path outside `space/patch_policy.toml`'s
  allowed globs;
- it exceeds `patch.max_lines` (default 400 changed lines) or `patch.max_files`
  (default 8);
- a patched file fails `compile()`;
- or it changes any file under the policy's `deny` globs. Defaults: the
  benchmark client (`vllm/benchmarks/`), the OpenAI entrypoints' request
  handling (`vllm/entrypoints/openai/`), sampling parameter parsing, and
  anything that reads the request's `seed`, `ignore_eos`, `max_tokens` or
  `logprobs`. This blocks gaming the fixed benchmark or the accuracy protocol
  from inside the server (spec 1 principle 4).

### 9.5 Diff format and applier (`patching.py`, stdlib)

- Unified diff, `--- a/<path>` / `+++ b/<path>`, paths relative to the package
  root.
- Hunks must match their context exactly: no fuzz, no offset search beyond the
  stated line numbers ± 0.
- File creation is allowed (`--- /dev/null`), limited to `patch.max_new_files`
  (default 2). File deletion is rejected.
- No `git apply` and no `patch(1)`: nothing LLM-written reaches a shell.
- One implementation, imported by both packages. `fermat_node/patching.py` is a
  symlink to it, since rsync preserves symlinks and the snapshot copies them;
  verify, else a generated copy with a test that the two are identical.

### 9.6 Upstream discovery (milestone N3)

Hyperloom's discovery specialist finds merged upstream fixes. Here it runs in
four stages.

**1. Clones (`upstream.py`, deterministic).** The coordinator keeps git clones
of `https://github.com/vllm-project/vllm` and
`https://github.com/vllm-project/vllm-ascend` under
`~/.cache/fermat/upstream/` on the coordinator machine. `fermat upstream fetch`
updates them; nothing fetches during a session.

**2. Prefilter (deterministic).** It lists commits in
`<installed tag>..origin/main`. The tag mapping is §19.7. It keeps commits that:

- touch `.py` files under the patch policy's allowed globs, and
- match keywords from the target: the model family and architecture names
  from `config.json`, profile `top_ops` names, MoE/MLA flags, and failure hints
  from the session.

It also drops reverts and commits larger than `patch.max_lines`, and caps the
list at `upstream.max_commits` (default 60) by recency.

**3. Discovery role (LLM, plain structured call, no tools).**
- Input: the digest plus the prefiltered list (hash, title, files, first 20
  lines of the message).
- Output: at most 3 `{commit, why}` picks.
- Each `commit` MUST match `^[0-9a-f]{7,40}$` and exist in the prefiltered
  list. Anything else is dropped.

**4. Backport (deterministic, then the specialist if needed).**
- The coordinator runs `git show --format= --no-color <commit> -- <allowed
  .py paths>` with the commit as a validated argument (argv list, no shell). It
  rewrites paths to package-relative form and tries `patching.apply` on the
  mirror plus the incumbent chain.
- **Clean apply:** a `Patch` with `origin = "upstream"` and provenance.
- **Conflict:** the specialist gets the upstream diff and the conflict report
  as a patch request ("adapt this commit"); its result is
  `origin = "specialist"` with `upstream` provenance kept.
- Upstream patches go through REVIEW, GATE and APPROVAL like any other.

A kept upstream patch is a strong signal that the installed version should be
upgraded. The report lists such patches under "Upstream fixes worth taking".

### 9.7 Exporting a kept patch

`fermat export-patch SESSION CANDIDATE` writes `patches/<session>-<cid>.diff`
plus a Markdown note:

- the hypothesis and rationale;
- confirm and FINALIZE numbers with CIs;
- the accuracy and logprob results;
- versions, and upstream provenance if any.

The output is ready for a human to turn into an upstream PR. fermat never
opens PRs itself.

## 10. LLM roles added

### 10.1 Tool loop (`llm/tools.py`)

- Provider-neutral. Both providers support tool calling; use `tool_choice`
  auto, never forced (spec 1 §15).
- Each loop has budgets: `specialist.max_tool_calls` (default 40),
  `specialist.max_tokens_total`, and the session's `llm_usd`. Its cost counts
  like any LLM call.
- Every call, tool request and tool result is stored under `llm/` (spec 1
  principle 2), so a loop can be audited and a killed session resumed. Resume
  restarts an unfinished loop from the start; it does not replay it.
- Tool results are truncated to `specialist.max_tool_result_chars` (default
  20 000) with a marker.

### 10.2 Specialist (stage B author)

Tools, all read-only over the source mirror (§8):

- `list_files(dir, glob)`
- `read_file(path, start_line, end_line)` (≤ 400 lines per call)
- `search(regex, path_glob)` (≤ 200 matches)
- `read_profile()` (the profile summary)
- `read_upstream_commit(commit)` (only commits from the current prefilter list)

Final output (a forced final structured message, not a tool):
`{"status": "diff" | "decline", "diff": str, "rationale": str (<= 1500
chars), "touches": [paths], "expected_effect": str, "risks": str}`.

The prompt (`prompts/specialist.md`) contains:
- the patch policy;
- the reminder that vllm-ascend monkeypatches vLLM (§3.1), so the specialist
  must check `vllm_ascend/patch/` before patching vLLM;
- the lossless rule;
- the note that the diff must apply exactly to the mirror plus the given
  incumbent patches (supplied in full).

### 10.3 Kernel specialist (stage C author)

The same tools, plus `read_op_reference(op_type)`, which returns:
- the Python call sites of that op type in the mirror, found by a
  coordinator-built index from the profile's op names;
- the shapes from `top_ops`.

Output: a `KernelSource` (§13.2) plus an integration `Patch` that routes the
call site to the kernel for the shapes it supports, falling back to the
original op otherwise.

### 10.4 Planner, critic, analyst changes

- **Planner** output schema gains `patch_requests: [...]` and
  `kernel_requests: [...]`, each with the request fields of §9.2 and §13.1. The
  config `candidates` list is unchanged. The planner sees the approval queue's
  state (pending, approved, declined by the user, with the user's note).
- **Critic** reviews diffs and kernels. Additional veto reasons: touches
  benchmark-relevant behaviour; not lossless; duplicates a pending patch; the
  rationale does not match the diff.
- **Analyst:** unchanged, plus `patch_lesson` for patch and kernel candidates
  (which code path, which effect). KB records for patches store the diff hash
  and provenance, not the diff text; the diff stays in the session directory.

## 11. Enablement (milestone N4)

Spec 1 stops with `baseline_failed` when stock cannot start. Hyperloom climbs a
ladder instead. Here **ENABLE** runs between HARVEST and BASELINE when the
stock baseline trial fails as `server_failed`, `startup_timeout`,
`degenerate_output` or `accuracy_failed`, and `enable.enabled = true`
(default true). Infra failures do not trigger it.

| Rung | Change | Who writes it |
|---|---|---|
| 0 | allowlisted config only (e.g. `enforce-eager`, smaller `max-model-len`, `block-size`, graph mode off, `trust-remote-code` per model config) | planner (enablement prompt) or a deterministic table of known remedies keyed by failure hint |
| 1 | source patch (§9), with the failure log excerpt and hint as the request | specialist |
| 2 | upstream backport (§9.6), prefiltered by the failure's module and message | discovery + coordinator |

- Each attempt is an `enable` trial: one instance, readiness, degeneracy check,
  and proxy accuracy.
- **No stock reference exists**, so the accuracy check uses an absolute floor:
  `enable.accuracy_floor` from config. For HellaSwag acc_norm it defaults to
  the model card value minus 5 points when given, and must otherwise be set by
  the user. Without a floor, enablement stops after rung 0 with a report.
- The first passing config becomes the session's **reference** in place of
  stock: BASELINE runs on it, and the report says
  "baseline = enabled config <cid>, not stock" at the top.
- Its accuracy is the reference for every later gate.
- Patches from rungs 1–2 need approval like any patch.
- Budget: `enable.npu_hours` (default 1.0) out of the session's budget, and
  at most `enable.max_attempts` (default 6).

## 12. Workloads and limits (milestone N6)

- **Dataset workload:**
  - `workload.dataset = "random" | "jsonl"`; `jsonl` uses a vendored,
    checksummed prompt file (`data/workloads/<name>/`, MANIFEST as in spec 1
    §11.3) with vLLM's custom dataset loader (§19.8);
  - output lengths are fixed per prompt with `--ignore-eos`;
  - a **shared-prefix** workload (N system prompts × M user turns) is the
    first one to add, because prefix caching then matters for real.
- **Latency limits:** spec 1's SLO check is unchanged; `slo.*` is documented as
  a keep veto, as Hyperloom's `--max-latency-ms` is.
- **Power** (`fermat_node/power.py`, optional):
  - samples `npu-smi info -t power -i <d>` every 5 s during benches (§19.6);
  - reports mean and peak W per arm;
  - `slo.max_power_w` vetoes a keep when the candidate's mean exceeds it.
  - Read-only: fermat never changes power or clock settings.

## 13. Stage C: kernels (milestone N5)

### 13.1 Kernel request

From the planner, or deterministically from the profile:

- An op type in `top_ops` with `share ≥ kernel.min_share` (default 0.08) on
  AI_CORE or AI_VECTOR_CORE becomes eligible.
- Request: `{op_type, shapes (from the profile), hypothesis, target_speedup}`.
- At most `kernel.requests_per_cycle` (default 1).

### 13.2 KernelSource

```python
class KernelSource(BaseModel):
    language: Literal["triton-ascend"]     # "ascendc" reserved (§13.6)
    module: str                            # file name, e.g. "fermat_k_moe_gating.py"
    source: str                            # the kernel module text
    entry: str                             # function name the integration patch calls
    reference: str                         # dotted name of the op it replaces, for the harness
    shapes: list[dict]                     # shape set from the profile, plus edge shapes
    dtypes: list[str]
    sha256: str
```

The kernel module is installed by the integration patch as a new file under
`vllm_ascend/fermat_kernels/`; this is one of the `patch.max_new_files`.

### 13.3 Op harness trial (`kind = "op"`, `fermat_node/ophar.py`)

One NPU, no server. For each shape and dtype in the set:

1. **Compile:** import the kernel module from the overlay. Triton JIT happens
   on first call. `TRITON_CACHE_DIR` points into the job dir (§19.4). A
   compile failure becomes `kernel_compile_failed`.
2. **Correctness:** run the kernel and the reference on the same random inputs
   (fixed seed), compare with `torch.allclose`. Tolerances per dtype from
   `kernel.tolerances` (defaults: bf16 rtol 1.6e-2 atol 1e-2; fp16 rtol 1e-3
   atol 1e-3; fp32 rtol 1e-5 atol 1e-6). Also check the max abs error and
   NaN/Inf equality. Any failing shape fails the candidate as
   `kernel_incorrect`.
3. **Microbenchmark:** for kernel and reference, 20 warm-up and 200 timed
   iterations with `torch.npu.synchronize()` around each block of 10, 5 blocks,
   interleaved (ABAB…). Record the median per-call µs per side and the speedup.

Output: `op_result.json` (per shape: pass, errors, µs, speedup) and the
geometric-mean speedup weighted by each shape's profiled time.

**Advance rule:** the weighted speedup must be ≥ `kernel.min_op_speedup`
(default 1.15). The integration patch then enters the normal SCREEN, CONFIRM
and DECIDE path with the accuracy gate (principle 10).

### 13.4 Approval and iteration

- The kernel and its integration patch need one approval, covering both hashes.
- A failed harness run goes back to the kernel specialist once, with the
  harness output (errors per shape, µs), for one revision. A revision changes
  the hash and needs new approval unless `kernel.revisions_need_approval =
  false`, which is allowed only together with `patch.require_approval = false`
  (§16).

### 13.5 What the profile must provide

The op harness needs input shapes and a callable reference. §6.2 records
shapes. The call-site index (§10.3) maps profile op names (e.g. `MatMulV2`,
`GroupedMatmul`, `MoeGatingTopKSoftmax`) to Python call sites. The mapping
heuristics are built from the captured profile fixtures and tested against
them; ops without a found call site are not eligible.

### 13.6 AscendC (reserved)

`language = "ascendc"`: compiled with the CANN toolchain (`ascendc_tools`,
`bisheng_compiler`) in an `op` trial, registered as a custom op through
`ASCEND_CUSTOM_OPP_PATH`. Interfaces only. Its spec follows once the
Triton-Ascend path has a kept kernel.

## 14. CLI, KB and report additions

### 14.1 CLI

| Command | Function |
|---|---|
| `fermat aa [-c] [--batches N]` | A/A screening batch (§5.3) |
| `fermat kb mark-protocol` | add `"protocol": 1` to old KB records (§5.2) |
| `fermat source sync [-c]` | build the source mirror (§8) |
| `fermat upstream fetch` | update the upstream clones (§9.6) |
| `fermat approvals [SESSION]` | list pending approvals with diffs and kernel sources |
| `fermat approve SESSION ID [--note TEXT]` / `fermat decline SESSION ID [--note TEXT]` | §16 |
| `fermat export-patch SESSION CANDIDATE` | §9.7 |
| `fermat profile [-c] [--change JSON]` | one manual profile trial (debugging) |
| `fermat start ... [--profile] [--sweep]` | now honoured (they print "ignored" today) |

### 14.2 KB

Records gain `protocol` (§5.2), `kind` (config, patch or kernel), and for
patches and kernels: diff/kernel hashes, `origin`, `upstream` provenance and
`op_speedup`. Admission is unchanged: confirm evidence, or deterministic
failures. Kernel and patch failures with the deterministic classes
`kernel_compile_failed`, `kernel_incorrect` and `overlay_not_loaded` are
admissible.

### 14.3 Report

New sections:
- profile summary;
- sweep table (spec 1 already lists it);
- patches and kernels: diff stats, provenance, op-harness table, approval
  record;
- upstream fixes worth taking;
- enablement ladder, if run;
- protocol note: "measured under protocol 2"; KB lessons from protocol 1 are
  flagged.

`report.json` mirrors all of it (§7.2).

## 15. Diff and kernel gate (`approval.py`, `patching.py`)

Applied to every `Patch` and `KernelSource`, coordinator-side, before approval:

1. **Format:** the diff parses as a unified diff (§9.5); the kernel source
   parses with `ast.parse`.
2. **Paths:** only `.py`; only `allow` globs, no `deny` globs
   (`space/patch_policy.toml`); a new file only under allowed new-file
   directories.
3. **Size** limits (§9.4).
4. **Applies** exactly on the mirror plus the incumbent chain; `compile()`
   passes.
5. **Static red flags** (AST scan of added code). Any of these makes the
   candidate `gate_rejected` with the finding, unless the policy explicitly
   allows that module for that path:
   - imports of `subprocess`, `socket`, `ctypes`, `shutil`, `os.system`,
     `importlib`, `urllib`, `http`;
   - calls to `eval`, `exec`, `compile`, `open` in write modes, or `os.remove`;
   - network access.

   This blocks the obvious accidents; it is not a sandbox (§16).
6. **Lossless check** for `policy = "lossless"`: the critic's verdict must not
   be `"changes outputs"`, and the accuracy gate still runs.

## 16. Approval and sandboxing

**Approval.**
- `patch.require_approval = true` is the default and MUST stay so unless the
  user sets it false in their config. `fermat start` then prints a warning in
  the cost statement.
- Pending items live in `runs/<session>/approvals/<id>.json`, with the diff or
  kernel, its hashes, the gate findings, the critic's verdict and the
  specialist's rationale.
- `fermat approve` records the approving user and time, and the exact hashes
  approved. A changed hash is a new item.
- Declines with a note are shown to the planner.
- A session with nothing left to do but pending approvals waits, polling
  every `poll_seconds`, up to `patch.approval_wait_hours` (default 12). It then
  goes to FINALIZE. The wait is wall time only; its NPU cost is zero.

**Sandboxing.**
- Approved code runs in the vLLM server or op harness inside an anode job,
  under the user's account on the node. That is the same trust level as
  vLLM's own code, and it is not contained: a malicious patch could do
  anything the user can.
- The protections are:
  - the gate (§15);
  - the human approval of the exact content;
  - no network tools for the specialist;
  - the overlay, so the venv is never modified;
  - per-job directories.
- The report and `fermat approvals` MUST say this plainly.
- Running jobs under a separate account or in a container is out of scope.
  Neither exists on the shared node.

## 17. Testing

### 17.1 Unit tests (no node, no network)

- Diff applier: exact-context hunks, rejection of fuzz/offset, creation,
  deletion refused, CRLF, missing newline at EOF, multiple files, chain
  application.
- Gate: every path/size/AST rule with a passing and a failing case; the
  `deny` globs for benchmark and request handling.
- Profile parser against `tests/fixtures/profiles/*` (real captures, trimmed):
  - top ops, shares, coverage and step split match hand-computed values;
  - a missing column gives a warning.
- Recipe proposer: match levels, protocol-2 preference, at most 2 candidates.
- A/A analysis: bias by position/device, 95th percentile.
- Upstream prefilter on a fixture git repo (`tests/fixtures/upstream/`,
  created by a script): commit selection, hash validation, path rewriting.
- Op-harness result parsing and the advance rule. The harness itself cannot
  run locally (no torch_npu).
- `KernelSource`/`Patch` hashing, approval state transitions, resume with a
  pending approval.

### 17.2 Synthetic node (`FakeExecutor`)

Extend the simulation:

- **Patch arms** with an effect table keyed by diff hash.
- **`overlay_not_loaded`** failures.
- **`op` trials** with scripted results.
- **`profile` trials** returning a fixture summary.
- **`enable` trials** with a scripted ladder, where stock fails and rung 1
  passes.

Scenarios:
- patch request → author (fake provider script) → approval wait → approve →
  keep;
- a decline loop;
- kernel request → harness fail → revision → pass → confirm reject;
- enablement success and failure;
- warm start from a fixture KB.

### 17.3 Fake vLLM and anode fake node

- `tests/fake_vllm/vllm`:
  - accepts `--profiler-config`, serves `/start_profile` and `/stop_profile`,
    and writes the fixture CSVs into the profiler dir;
  - logs `vllm_ascend.__file__` from `PYTHONPATH` resolution, so the overlay
    check is exercised.
- A fake `vllm_ascend` package fixture for overlay tests. The driver builds
  the overlay, applies a diff, and the fake server reports the patched value.
- The anode integration test runs one patch candidate end to end on the fake
  node.

### 17.4 Live LLM tests (opt-in)

- The specialist produces an applicable diff for a canned request against the
  fixture mirror.
- The discovery role returns only listed hashes.

### 17.5 On-node acceptance (manual, by the user)

1. **N0:**
   - `fermat noise` on OLMoE and DeepSeek-V2-Lite with protocol 2: bench-to-bench
     differences within an instance are below 3%, i.e. no cache effect
     (protocol 1: +18% on DeepSeek);
   - `fermat aa` with 3 batches gives the screen noise band and any
     device/position bias.
2. **N1:**
   - `fermat profile` on OLMoE and DeepSeek-V2-Lite: the summary covers ≥ 80%
     of device time, and its top ops are plausible (MatMul/GroupedMatmul,
     attention, MoE routing);
   - a session with `--profile --sweep` completes, with planner hypotheses
     citing the profile;
   - a warm-start session re-confirms a KB recipe.
3. **N2:**
   - `fermat source sync` verifies all hashes;
   - a session with patch requests produces a gated, approved patch that is
     screened and confirmed with the overlay loaded, kept or rejected on its
     numbers;
   - a deliberately broken patch (staged) fails as a candidate, not infra.
4. **N3:** an upstream vllm-ascend commit after 0.23.0 is backported cleanly,
   approved and confirmed.
5. **N4:** a staged start-up failure (e.g. a model config needing
   `trust_remote_code`, or `max-model-len` above the KV budget) is enabled at
   rung 0. A real unsupported-model case is attempted, and the report names
   the failing rung.
6. **N5:** a Triton-Ascend kernel for a DeepSeek-V2-Lite hot op passes the op
   harness, is approved, and reaches a confirm decision with the accuracy gate.
   **Success criterion 3** additionally needs a keep.
7. **N6:** a shared-prefix dataset session completes, with power recorded per
   arm.

## 18. Milestones

| M | Content | Done when |
|---|---|---|
| N0 | protocol v2: seeds + pooled CI (done, `e994ede`), noise re-runs, `protocol` field in KB, `fermat aa`, screen intervals in the digest | acceptance 1 |
| N1 | profile trial + parser + summary in digest, SWEEP, KB recipe warm start, `report.json` | acceptance 2; success criterion 1 |
| N2 | source mirror, `Patch` model, diff applier, patch policy + gate, overlay, specialist tool loop, approval queue, export-patch | acceptance 3 |
| N3 | upstream clones, prefilter, discovery role, backport path | acceptance 4; with N2, success criterion 2 |
| N4 | ENABLE ladder | acceptance 5; success criterion 4 |
| N5 | kernel requests, kernel specialist, op harness, Triton-Ascend integration | acceptance 6; success criterion 3 |
| N6 | dataset and shared-prefix workloads, power sampling, power veto | acceptance 7 |

Order: N0 → N1 → N2 → N3 → N5, with N4 and N6 schedulable after N2. N1 comes
first because its profile feeds both the planner and stage C, and its parser
work is independent of the stage B security design.

## 19. Facts to verify (do not guess)

1. ~~**Profiler control:**~~ **resolved 2026-11-25** (§3.1). Kept for the
   record:
   - the semantics of `delay_iterations`, `max_iterations`, `warmup_iterations`,
     `active_iterations` and `wait_iterations` in vLLM 0.23.0, and whether
     `/start_profile` … `/stop_profile` captures everything between them
     regardless of those fields;
   - how `TorchNPUProfilerWrapper` behaves when stopped;
   - how long the Text export takes after `/stop_profile`, and what signals
     completion (a file, a log line, or the response returning only after
     export);
   - the output layout under `torch_profiler_dir` (expected
     `*_ascend_pt/ASCEND_PROFILER_OUTPUT/` with `op_statistic.csv`,
     `kernel_details.csv` and `step_trace_time.csv`; verify names and columns
     at `ProfilerLevel.Level1` with `data_simplification=True`).
2. ~~**Graph mode:**~~ **resolved 2026-11-25:** ops in captured graphs appear
   individually (§3.1).
3. **Overlay:**
   - whether a `PYTHONPATH` entry ahead of site-packages makes the server and
     its spawned EngineCore/worker processes import `vllm_ascend` and `vllm`
     from the overlay, including the platform-plugin entry point (resolved via
     the site-packages dist-info);
   - whether the hard-linked compiled extensions (`vllm_ascend_C*.so`,
     `libvllm_ascend_kernels.so`) load from the overlay path (RPATH, relative
     lookups);
   - whether `_cann_ops_custom` must stay on `ASCEND_CUSTOM_OPP_PATH` from the
     venv (anode's `venv` key) or may point into the overlay;
   - whether the venv and the job dir share a filesystem (hard links).
4. **Triton:**
   - which package `import triton` resolves to with both `triton` 3.5.0 and
     `triton-ascend` 3.2.2 installed;
   - whether a minimal `@triton.jit` kernel compiles and runs on a 910B3, and
     how long it takes;
   - where the compile cache goes, and whether `TRITON_CACHE_DIR` is honoured.
5. **Symlinks:** whether anode's rsync and `--snapshot` preserve the
   `fermat_node/patching.py` symlink.
6. **Power:** `npu-smi info -t power -i <d>` output format on this node, and
   its sampling cost.
7. **Upstream tags:** the vllm-ascend git tag that matches the installed
   `0.23.0` wheel, and whether its `.py` files hash-match the RECORD; the same
   for vLLM `v0.23.0`.
8. **Datasets:** which `vllm bench serve` dataset (`custom` JSONL or another)
   reads a local prompt file in vLLM 0.23.0 with fixed output lengths, and its
   exact flags.
9. **Profile op names:** profile op names for MoE routing and grouped matmul
   on DeepSeek-V2-Lite and OLMoE, for the call-site index (§13.5).
