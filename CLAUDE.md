## Execution environment

This machine has **no Ascend NPUs**. Everything that touches hardware runs on
the shared node through `anode`; read and follow its guide:

@tools/ascend-node/CLAUDE.md

Project specifics:

- NPU budget: devices 0-3 (`npus` in `.anode/config`); at most 4 at once. Colleagues use the others.
- Outputs: `anode pull` brings back `runs/`; `raw/` (profiler traces) stays on the node unless pulled with `-a`.
- First commands in a new session: `anode doctor`, then `anode status`.

## ascend-fermat

The spec is `ascend-fermat.md` (normative). Stage A (config tuning) is implemented. `ascend-fermat-2.md`
(draft, 2026-11-25) extends it toward Hyperloom parity: protocol v2, profiling, source patches (stage B),
kernels (stage C), enablement; it replaces spec 1 §15-16. Milestones N0-N6 are in its §18.

- `src/fermat/` — coordinator (Python >= 3.11; pydantic, anthropic, openai, optuna).
  `phases.py` is the phase machine; `session.py` wires it; `cli.py` is the `fermat` command.
- `src/fermat_node/` — runs on the node inside trial jobs. **Standard library only, Python >= 3.10.**
- `space/allowlist.toml` — the reviewed search space. Every entry cites its source and has a status.
- Tests: `uv run pytest` (unit, synthetic node, fake-vLLM driver, anode fake-node integration; ~2 min).
  `uv run pytest -m live` calls the real LLM provider (needs the API key).

Rules:

- The coordinator measures; proposers propose. No LLM output reaches a shell or a keep/revert decision.
- The fixed benchmark command and the accuracy protocol are built only in `trials.py`.
- `src/fermat_node/failure.py` classifies the whole server log of an instance. Every pattern comes from
  a real node log captured in `tests/fixtures/logs/` with its own test; unmatched failures get `crash`.
  Infra hints (`devices_busy`, `env_broken`, `port_busy`) make the trial `infra_failed` (retried, never blamed).
  Add patterns only with a captured log (`scripts/probe_failures.py` provokes start-up failures on the node).
- Accuracy is a guardrail, not the objective (spec §11.3): a HellaSwag (default) or GSM8K McNemar gate vs
  stock, plus logprob probes (prefill NLL on WikiText passages, greedy-decode logprob agreement) whose
  thresholds are max(floor, 3 x stock-vs-stock noise). The floors (0.002 / 0.05) were calibrated on OLMoE
  on 2026-11-19; re-check them on each new model family. Vendored data is frozen with MANIFEST checksums
  (`scripts/vendor_accuracy_data.py`).
- Job commands: `executor/base.py:job_command` prepends `src/` to PYTHONPATH (never replace it: CANN's
  pyACL lives there) and keeps `~/` expandable; everything else is shell-quoted.

Facts verified on the node (2026-11-16, vllm 0.23.0 / vllm-ascend 0.23.0 / torch_npu 2.10.0.post4 / CANN 9.1.0,
trial venv Python 3.12.14): all `vllm bench serve` flags of §11.0 exist and the result JSON has the keys we
parse (`median_*` for p50); `/health` then `/v1/models` is a reliable readiness check (OLMoE stock: ~91 s);
the distribution name is `vllm-ascend`; vLLM's parser is built in-process with
`vllm.entrypoints.openai.cli_args.make_arg_parser`; env registries are `vllm.envs.environment_variables`
and `vllm_ascend.envs.env_variables`; OLMoE-1B-7B-0924 has no chat template (accuracy falls back to
completions with a two-shot prompt and a stop sequence) and scores 5.5% on GSM8K that way, too low to
gate on; an idle 910B3 reports 60.6 of 60.96 GiB free at vLLM start-up. From the vLLM 0.23.0 source (not
yet exercised live): `/v1/completions` accepts `echo` with `max_tokens: 0` (prompt-only scoring),
`logprobs`, `prompt_logprobs` and `ignore_eos`, and returns `tokens`, `token_logprobs`, `text_offset`.
