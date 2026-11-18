"""Failure hints from server logs (spec §9.4). Stdlib only.

Every pattern comes from a real log captured on the node (vllm 0.23.0 / vllm-ascend 0.23.0 /
torch_npu 2.10.0.post4 / CANN 9.1.0) and has a fixture in tests/fixtures/logs/ with its own test.
Unmatched failures get the generic hint "crash", which counts against the candidate. Add a pattern
only together with the captured log that motivated it.

`classify` is given the whole server log of one instance, not just its tail: vLLM prints the root
cause in the worker's traceback, often a few hundred lines before the API server's final
"Engine core initialization failed. See root cause above".
"""

from __future__ import annotations

import re

# Hints that mean the node, not the candidate, is at fault (the trial becomes infra_failed).
#   devices_busy  another process holds memory on our device (a colleague started after our check)
#   env_broken    the job environment is incomplete (CANN/NNAL/pyACL not on the library/python path);
#                 no allowlisted change can cause this (anode CLAUDE.md §5)
#   port_busy     another process bound the job's port (anode picked it free) before the server did
INFRA_HINTS: frozenset[str] = frozenset({"devices_busy", "env_broken", "port_busy"})

# An idle 910B3 reports "Free memory on device (60.6/60.96 GiB) on startup" (stock OLMoE server,
# 2026-11-16): 0.994 free. Below this fraction someone else holds memory on the device. The allowlist
# caps gpu-memory-utilization at 0.95, so on an idle device a candidate cannot trip the check.
IDLE_FREE_FRACTION_MIN = 0.97

# vLLM's start-up memory check ("Free memory on device (4.31/60.96 GiB) on startup is less than
# desired GPU memory utilization (0.7, 42.67 GiB)"). Fixtures: devices_busy_free_memory.log, and
# devices_busy_olmoe_trial.log (a colleague took our device between two instances of a confirm trial).
_FREE_MEMORY = re.compile(
    r"Free memory on device \((?P<free>[\d.]+)/(?P<total>[\d.]+) GiB\) on startup is less than desired")

# (hint, compiled regex) in priority order: the first pattern that matches anywhere in the log wins,
# so infra causes come before candidate-attributable ones.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # NNAL not sourced: "OSError: libatb.so: cannot open shared object file" (env_libatb_missing.log).
    # OSError only: multi-process workers log "ImportError: libtorch_cuda.so: cannot open shared object
    # file" as a harmless WARNING on every Ascend start-up (also in env_libopapi_missing.log).
    ("env_broken", re.compile(r"OSError: \S+\.so(?:\.\d+)*: cannot open shared object file")),
    # Loader problem, not a CANN version problem (anode §5): "aclnnAddRmsNormBias or
    # aclnnAddRmsNormBiasGetWorkspaceSize not in libopapi.so, or libopapi.sonot found."
    # (env_libopapi_missing.log)
    ("env_broken", re.compile(r"not in libopapi\.so")),
    # PYTHONPATH replaced instead of prepended, hiding CANN's pyACL (missing_acl_pythonpath.log).
    ("env_broken", re.compile(r"ModuleNotFoundError: No module named 'acl'")),
    # The API server cannot bind its port (spec §9.4: port bind failure is infra): "sock.bind(addr)" in
    # setup_server, then "OSError: [Errno 98] Address already in use" (port_busy_address_in_use.log:
    # another process listening on the job's port, OLMoE, 2026-11-18). OSError only: ZMQ's internal
    # sockets report "zmq.error.ZMQError: Address already in use" instead.
    ("port_busy", re.compile(r"OSError: \[Errno 98\] Address already in use")),
    # torch_npu caching allocator: "torch.OutOfMemoryError: NPU out of memory. Tried to allocate
    # 258.00 MiB (NPU 0; 60.96 GiB total capacity; ...)" (oom_npu_alloc.log).
    ("oom", re.compile(r"NPU out of memory|torch\.OutOfMemoryError")),
    # The weights fill the memory budget: "ValueError: No available memory for the cache blocks. Try
    # increasing `gpu_memory_utilization`" after "Available KV cache memory: -0.34 GiB"
    # (oom_no_kv_cache_room.log: --gpu-memory-utilization 0.21, OLMoE, 2026-11-17).
    ("oom", re.compile(r"No available memory for the cache blocks")),
    # Failure inside NPU graph capture (after oom: running out of memory while capturing is an oom).
    # "RuntimeError: Do not support TASK_QUEUE_ENABLE = 2 during NPU graph capture, please export
    # TASK_QUEUE_ENABLE=1/0." raised from torch_npu's NPUGraph.capture_begin, followed by "ERR00007 PTA
    # feature not supported" (graph_capture_task_queue_2.log: candidate env TASK_QUEUE_ENABLE=2, stock
    # graph mode, OLMoE, 2026-11-16).
    ("graph_capture", re.compile(r"during NPU graph capture|\bcapture_begin\(")),
    # vLLM's argparse rejects the command line (exit 2): "vllm: error: unrecognized arguments:
    # --no-such-flag" (unsupported_arg_unknown_flag.log) and "vllm serve: error: argument
    # --kv-cache-dtype: invalid choice: 'bogus'" (unsupported_arg_invalid_choice.log).
    ("unsupported_arg", re.compile(r"\berror: (?:unrecognized arguments: |argument [^:\s]+: invalid choice: )")),
    # Engine config validation (pydantic wraps the ValueError/AssertionError): "ValidationError: 1
    # validation error for SchedulerConfig" then "Value error, max_num_batched_tokens (1024) is smaller
    # than max_model_len (2048)..." (config_error_batched_tokens.log), or "... for VllmConfig" then
    # "Assertion failed, Static kernel generation requires npugraph_ex to be enabled."
    # (config_error_static_kernel.log). The deciding line is the reason, on the line after.
    ("config_error", re.compile(r"ValidationError: \d+ validation errors? for \w*Config\r?\n(?P<line>[^\n]*)")),
]


def diagnose(log_text: str) -> tuple[str, str | None]:
    """(hint, the log line that decided it, or None for the generic "crash")."""
    m = _FREE_MEMORY.search(log_text)
    if m:
        free, total = float(m["free"]), float(m["total"])
        hint = "devices_busy" if total > 0 and free / total < IDLE_FREE_FRACTION_MIN else "oom"
        return hint, _line_at(log_text, m.start())
    for hint, rx in PATTERNS:
        m = rx.search(log_text)
        if m:
            return hint, _line_at(log_text, m.start("line") if "line" in rx.groupindex else m.start())
    return "crash", None


def classify(log_text: str) -> str:
    return diagnose(log_text)[0]


def is_infra(hint: str | None) -> bool:
    return hint in INFRA_HINTS


def _line_at(text: str, pos: int) -> str:
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    return text[start:end if end >= 0 else len(text)].strip()[:500]
