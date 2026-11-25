Real torch_npu profile of OLMoE-1B-7B-0924 on a 910B3 (vLLM 0.23.0 / vllm-ascend 0.23.0 / torch_npu 2.10.0.post4 /
CANN 9.1.0), stock graph mode (FULL_AND_PIECEWISE), captured 2026-11-25 by `scripts/probe_profile.py` (job
probe-profile-20261125): /start_profile, 16 prompts isl 1024 / osl 64 at concurrency 8, /stop_profile.
Files from `<torch_profiler_dir>/*_ascend_pt/ASCEND_PROFILER_OUTPUT/`:

- `op_statistic.csv`, `step_trace_time.csv`: complete, verbatim.
- `kernel_details.csv`: trimmed to rows 20001-21500 (of 49280) and to the columns the parser reads; the full
  header line is in `kernel_details.header.csv`. Model ID 4294967295 = launched outside a captured graph;
  622/623 = inside captured ACL graphs (ops are still listed individually).
