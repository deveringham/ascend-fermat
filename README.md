# ascend-fermat

An agent harness for LLM-serving optimisation on a shared Ascend 910B3 node: **profile → propose →
validate → keep/revert → learn**, with an LLM (or random search, or TPE) proposing vLLM / vllm-ascend
configuration changes and a deterministic coordinator measuring them through
[`anode`](tools/ascend-node). Spec: [`ascend-fermat.md`](ascend-fermat.md).

## Set-up

```bash
git submodule update --init           # tools/ascend-node (anode >= 0.2.0)
uv sync
uv run fermat init                    # writes fermat.toml from fermat.toml.example; edit it
uv run fermat doctor                  # local, node and LLM checks
uv run fermat harvest                 # versions, vllm serve options, env registries -> runs/harvest/
uv run fermat noise                   # noise study -> recommended measure.min_gain
```

The Anthropic API is not reachable from the node's region, so with `llm.provider = "anthropic"` the
coordinator runs off the node (`node.mode = "remote"`, the default) and drives the node with anode.

## Running

```bash
uv run fermat trial --change '{"server_args": {"max-num-seqs": 128}}'   # one manual trial vs stock
uv run fermat start -c fermat.toml                     # a session (foreground; run it in tmux)
uv run fermat start -c fermat.toml --proposer random   # the non-LLM baseline at equal budget
uv run fermat status [SESSION]
uv run fermat stop SESSION                             # stops trials, writes the report
uv run fermat resume SESSION                           # after a crash or a sleeping laptop
uv run fermat report SESSION
uv run fermat kb query --family deepseek_v2
```

Every NPU-using command states its cost first and asks for confirmation (`--yes` skips the prompt).
Sessions live in `runs/<session_id>/` (state, events, candidates, trials, LLM calls, `report.md`);
knowledge-base records are appended to `kb/experiences.jsonl` at the end of each session.

## Tests

```bash
uv run pytest            # unit, synthetic node, fake-vLLM trial driver, anode fake-node integration
uv run pytest -m live    # one planner + critic call against the configured provider
```
