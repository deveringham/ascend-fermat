# Ascend notes (curated by the user; injected into every planner/critic/analyst prompt)

Keep this file short and factual. Add entries with their source and date.

## Node facts (from anode's CLAUDE.md §5 and fermat M1, 2026-11-16)

- 8x Ascend 910B3, 64 GB HBM each, aarch64; shared with colleagues. fermat uses devices 0-3.
- Software: vllm 0.23.0, vllm-ascend 0.23.0, torch 2.10.0, torch_npu 2.10.0.post4, CANN 9.1.0, Python 3.12.
- Device selection is ASCEND_RT_VISIBLE_DEVICES; npu-smi is the nvidia-smi equivalent.
- Neighbouring jobs perturb timing: every comparison is made against an in-batch or interleaved (ABBA) control.

## vLLM 0.23.0 on vllm-ascend defaults (from harvest and the stock OLMoE server log, 2026-11-16)

- gpu-memory-utilization defaults to 0.92.
- Stock compilation: mode VLLM_COMPILE with the AscendCompiler backend, cudagraph_mode FULL_AND_PIECEWISE,
  cudagraph_capture_sizes 1,2,4,8,16,24,...,256 (max_cudagraph_capture_size 256), chunked prefill and
  prefix caching on by default.
- additional_config.ascend_compilation_config.enable_npugraph_ex defaults to True; enable_static_kernel
  defaults to False and requires npugraph_ex.

## Measured on this node

- OLMoE-1B-7B-0924, 1 NPU, stock: server ready in ~91 s; ~1760 output tok/s at concurrency 32,
  isl 1024 / osl 256 (single screening bench, 2026-11-16).

## Graph mode (vllm-ascend)

- To be filled in from the vllm-ascend graph-mode guide and release notes for 0.23.0 (spec §19 item 3).
