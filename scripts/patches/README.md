# Staged patches for on-node checks (spec 2 §17.5 N2, §19.3)

User-authored diffs against vllm-ascend 0.23.0, made from the verified source mirror. Run them with
`fermat trial --patch vllm_ascend:scripts/patches/<file>` (the diff gate applies; approval does not, since the
user runs the trial).

- `overlay-probe.diff`: a comment in `vllm_ascend/worker/worker.py`. Proves that the server and its EngineCore
  and worker processes import vllm_ascend from the overlay (fermat-overlay markers in the server log, compiled
  extensions in /proc/<pid>/maps), and that start-up and throughput are unchanged.
- `staged-broken.diff`: raises at import of the same module. The arm must fail as the candidate's fault
  (`server_failed`, failure class `crash`), never as infra.
