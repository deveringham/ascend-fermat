## Execution environment

This machine has **no Ascend NPUs**. Everything that touches hardware runs on
the shared node through `anode`; read and follow its guide:

@tools/ascend-node/CLAUDE.md

Project specifics:

- NPU budget: devices 0-3 (`npus` in `.anode/config`); at most 4 at once. Colleagues use the others.
- Outputs: `anode pull` brings back `runs/`; `raw/` (profiler traces) stays on the node unless pulled with `-a`.
- First commands in a new session: `anode doctor`, then `anode status`.

## ascend-fermat

The spec is `ascend-fermat.md` (normative). Stage A (config tuning) is implemented; stages B/C are
reserved interfaces.

- `src/fermat/` — coordinator (Python >= 3.11; pydantic, anthropic, openai, optuna).
  `phases.py` is the phase machine; `session.py` wires it; `cli.py` is the `fermat` command.
- `src/fermat_node/` — runs on the node inside trial jobs. **Standard library only, Python >= 3.10.**
- `space/allowlist.toml` — the reviewed search space. Every entry cites its source and has a status.
- Tests: `uv run pytest` (unit, synthetic node, fake-vLLM driver, anode fake-node integration; ~2 min).
  `uv run pytest -m live` calls the real LLM provider (needs the API key).

Rules:

- The coordinator measures; proposers propose. No LLM output reaches a shell or a keep/revert decision.
- The fixed benchmark command and the accuracy protocol are built only in `trials.py`.
- `src/fermat_node/failure.py`'s pattern table is still an empty stub (every server failure gets the
  generic hint `crash`). Fill it from real node logs (spec §9.4, §19 item 5); captured logs go in
  `tests/fixtures/logs/` with one test per hint.
- Job commands: `executor/base.py:job_command` prepends `src/` to PYTHONPATH (never replace it: CANN's
  pyACL lives there) and keeps `~/` expandable; everything else is shell-quoted.

Facts verified on the node (2026-11-16, vllm 0.23.0 / vllm-ascend 0.23.0 / torch_npu 2.10.0.post4 / CANN 9.1.0,
trial venv Python 3.12.14): all `vllm bench serve` flags of §11.0 exist and the result JSON has the keys we
parse (`median_*` for p50); `/health` then `/v1/models` is a reliable readiness check (OLMoE stock: ~91 s);
the distribution name is `vllm-ascend`; vLLM's parser is built in-process with
`vllm.entrypoints.openai.cli_args.make_arg_parser`; env registries are `vllm.envs.environment_variables`
and `vllm_ascend.envs.env_variables`; OLMoE-1B-7B-0924 has no chat template (accuracy falls back to
completions with a two-shot prompt and a stop sequence).
