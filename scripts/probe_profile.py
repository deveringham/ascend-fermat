"""Probe vLLM/vllm-ascend profiling on the node (spec 2 §19.1-19.2). Stdlib only; run under the trial venv:

    anode run -t probe-profile --npus-any 1 --port --max-time 40m \
        '~/moe-reliability-ascend/.venv/bin/python scripts/probe_profile.py MODEL_PATH'

For each mode (graph = stock, eager = --enforce-eager): start `vllm serve` with --profiler-config, warm up,
POST /start_profile, run a short bench, POST /stop_profile (timed), wait for the export to settle, then print
the output tree, the CSV headers and first rows, and the share of kernel rows that look like graph launches.
Traces go to raw/probe-profile/<mode>/ (pull-excluded); the printed log is the result.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
import urllib.request

MODEL = sys.argv[1]
PORT = int(os.environ.get("ANODE_PORT", "23456"))
BASE = f"http://127.0.0.1:{PORT}"
OUT = os.path.join(os.environ.get("ANODE_PROJECT_DIR", "."), "raw", "probe-profile")
VLLM = os.path.join(os.path.dirname(sys.executable), "vllm")


def post(path: str, timeout: float = 1800) -> tuple[int, float]:
    t = time.time()
    req = urllib.request.Request(BASE + path, data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, time.time() - t


def ready(timeout: float = 900) -> float:
    t = time.time()
    while time.time() - t < timeout:
        try:
            with urllib.request.urlopen(BASE + "/v1/models", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t
        except OSError:
            pass
        time.sleep(3)
    raise SystemExit("server not ready")


def bench(n: int, conc: int, seed: int, log) -> None:
    subprocess.run([VLLM, "bench", "serve", "--backend", "vllm", "--base-url", BASE, "--model", "model",
                    "--tokenizer", MODEL, "--dataset-name", "random", "--random-input-len", "1024",
                    "--random-output-len", "64", "--ignore-eos", "--num-prompts", str(n), "--max-concurrency",
                    str(conc), "--seed", str(seed)], stdout=log, stderr=subprocess.STDOUT, check=True)


def tree(root: str) -> list[str]:
    out = []
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            out.append(f"{os.path.getsize(p):>12}  {os.path.relpath(p, root)}")
    return sorted(out)


def settle(root: str, quiet_s: float = 30, limit_s: float = 900) -> float:
    """Seconds until no file under root changed for quiet_s."""
    t0, last, sig = time.time(), time.time(), None
    while time.time() - t0 < limit_s:
        cur = tuple(tree(root))
        if cur != sig:
            sig, last = cur, time.time()
        elif time.time() - last >= quiet_s:
            return last - t0
        time.sleep(5)
    return -1.0


def show_csvs(root: str) -> None:
    for d, _, files in os.walk(root):
        for f in sorted(files):
            if not f.endswith(".csv"):
                continue
            p = os.path.join(d, f)
            with open(p, newline="", encoding="utf-8", errors="replace") as fh:
                rows = list(csv.reader(fh))
            print(f"\n--- {os.path.relpath(p, root)}: {len(rows) - 1} rows")
            for r in rows[:6]:
                print("   ", json.dumps(r)[:600])
            if f == "kernel_details.csv" and rows:
                hdr = rows[0]
                name_i = next((i for i, h in enumerate(hdr) if h.strip().lower() == "name"), None)
                type_i = next((i for i, h in enumerate(hdr) if h.strip().lower() == "type"), None)
                if name_i is not None:
                    names = [r[name_i] for r in rows[1:] if len(r) > name_i]
                    graphish = [n for n in names if "graph" in n.lower() or "model_" in n.lower()]
                    print(f"    kernel rows {len(names)}, graph-like names {len(graphish)}: {sorted(set(graphish))[:8]}")
                if type_i is not None:
                    counts: dict[str, int] = {}
                    for r in rows[1:]:
                        if len(r) > type_i:
                            counts[r[type_i]] = counts.get(r[type_i], 0) + 1
                    top = sorted(counts.items(), key=lambda kv: -kv[1])[:15]
                    print(f"    top types by count: {top}")


def run(mode: str) -> None:
    pdir = os.path.join(OUT, mode)
    os.makedirs(pdir, exist_ok=True)
    pcfg = {"profiler": "torch", "torch_profiler_dir": pdir, "torch_profiler_with_stack": False,
            "torch_profiler_record_shapes": True}
    args = [VLLM, "serve", MODEL, "--served-model-name", "model", "--host", "127.0.0.1", "--port", str(PORT),
            "--max-model-len", "2048", "--profiler-config", json.dumps(pcfg)]
    if mode == "eager":
        args.append("--enforce-eager")
    print(f"\n===== mode {mode}: {' '.join(args[1:])}", flush=True)
    log = open(os.path.join(pdir, "server.log"), "wb")
    srv = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        print(f"ready after {ready():.0f} s", flush=True)
        blog = open(os.path.join(pdir, "bench.log"), "wb")
        bench(16, 8, 10000, blog)
        print("start_profile:", post("/start_profile"), flush=True)
        bench(16, 8, 0, blog)
        st, secs = post("/stop_profile")
        print(f"stop_profile: status {st}, returned after {secs:.1f} s", flush=True)
        print(f"export settled {settle(pdir):.0f} s after stop_profile returned", flush=True)
    finally:
        os.killpg(srv.pid, 15)
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, 9)
    print("\n".join(tree(pdir)[:80]))
    show_csvs(pdir)
    with open(os.path.join(pdir, "server.log"), errors="replace") as fh:
        prof = [ln.rstrip() for ln in fh if "rofil" in ln][:20]
    print("\nserver log lines mentioning profiling:\n" + "\n".join(prof))


if __name__ == "__main__":
    for m in ("graph", "eager"):
        run(m)
