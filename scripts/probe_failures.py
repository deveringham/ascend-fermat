"""Provoke vLLM start-up failures on the node to capture real logs for fermat_node/failure.py
(spec §9.4, §19 item 5). Stdlib only; runs inside an anode job with one NPU and a port:

    anode run -t probe-failures --snapshot --npus-any 1 --port --max-time 90m \\
      'export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"; \\
       "$HOME"/moe-reliability-ascend/.venv/bin/python scripts/probe_failures.py MODEL_PATH [CASE...]'

Each case starts `vllm serve MODEL_PATH --max-model-len 2048 ...` with deliberately bad or
exploratory arguments, waits until it is ready, exits or times out, stops it, and writes
<ANODE_PROJECT_DIR>/runs/probe-failures-<UTC>/<case>.log plus summary.json (status, start-up time,
and the hint the current classifier gives). Cases that come up healthy are stopped immediately.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time

from fermat_node import failure
from fermat_node.server import Server, device_processes, tool_path, wait_devices_clear

# name -> (extra serve args, what it is meant to show)
CASES: dict[str, tuple[list[str], str]] = {
    "unknown_flag": (["--no-such-flag"], "argparse: unrecognized arguments"),
    "invalid_choice": (["--kv-cache-dtype", "bogus"], "argparse: invalid choice"),
    "batched_tokens_below_model_len": (["--no-enable-chunked-prefill", "--max-num-batched-tokens", "1024"],
                                       "engine config ValueError (batched tokens < max_model_len)"),
    "kv_cache_no_room": (["--gpu-memory-utilization", "0.21"], "weights fill the budget: no KV cache"),
    "util_above_idle_free": (["--gpu-memory-utilization", "0.999"], "start-up free-memory check on an idle device"),
    "static_kernel_without_npugraph_ex": (
        ["--additional-config", '{"ascend_compilation_config": {"enable_npugraph_ex": false, '
                                '"enable_static_kernel": true}}'],
        "vllm-ascend: enable_static_kernel requires npugraph_ex"),
    "full_graph_with_eager": (["--enforce-eager", "--compilation-config", '{"cudagraph_mode": "FULL"}'],
                              "cudagraph_mode FULL together with enforce-eager"),
    "capture_sizes_above_max_seqs": (["--max-num-seqs", "8", "--compilation-config",
                                      '{"cudagraph_capture_sizes": [512]}'],
                                     "capture sizes larger than max-num-seqs"),
    "full_graph": (["--compilation-config", '{"cudagraph_mode": "FULL"}'], "exploratory: full graph capture"),
    "port_in_use": ([], "the job's port is already bound by another process"),
}


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    model, names = argv[0], argv[1:] or list(CASES)
    unknown = [n for n in names if n not in CASES]
    if unknown:
        print(f"unknown cases: {unknown}; known: {list(CASES)}", file=sys.stderr)
        return 2
    port = int(os.environ["ANODE_PORT"])
    devices = [int(x) for x in os.environ.get("ANODE_NPUS", "").split(",") if x.strip()]
    out = os.path.join(os.environ.get("ANODE_PROJECT_DIR", "."), "runs",
                       time.strftime("probe-failures-%Y%m%dT%H%M%S", time.gmtime()))
    os.makedirs(out, exist_ok=True)
    summary = []
    for name in names:
        extra, purpose = CASES[name]
        busy = {d: p for d, p in device_processes(devices).items() if p}
        if busy:
            print(f"{name}: skipped, devices taken {busy}", flush=True)
            summary.append({"case": name, "status": "skipped", "devices_taken": {str(k): v for k, v in busy.items()}})
            continue
        blocker = None
        if name == "port_in_use":
            # SO_REUSEADDR: the previous case's server leaves the port in TIME_WAIT, and a plain bind then
            # fails with EADDRINUSE (probe-failures-20261117 died here). A live listener still blocks it.
            blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                blocker.bind(("127.0.0.1", port))
            except OSError as e:
                blocker.close()
                print(f"{name}: skipped, cannot bind the port first: {e}", flush=True)
                summary.append({"case": name, "status": "skipped", "error": str(e)})
                continue
            blocker.listen(1)
        log = os.path.join(out, f"{name}.log")
        args = [tool_path("vllm"), "serve", model, "--served-model-name", "model", "--host", "127.0.0.1",
                "--port", str(port), "--max-model-len", "2048", "--trust-remote-code"] + extra
        srv = Server(args, {}, log, port)
        try:
            srv.start()
            status, secs = srv.wait_ready(900)
        finally:
            srv.stop()
            if blocker:
                blocker.close()
        hint, line = failure.diagnose(srv.log_text())
        row = {"case": name, "purpose": purpose, "args": extra, "status": status, "seconds": round(secs, 1),
               "exit": srv.proc.returncode if srv.proc else None, "hint": hint if status != "ok" else None,
               "decided_by": line}
        summary.append(row)
        print(json.dumps(row), flush=True)
        if devices:
            wait_devices_clear(devices)
        with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:  # also records trailing skips
        json.dump(summary, f, indent=1)
    print(f"probe_failures: {len(summary)} cases -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
