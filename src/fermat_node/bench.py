"""Run the coordinator's fixed `vllm bench serve` command and parse its JSON (§11.0). Stdlib only."""

from __future__ import annotations

import json
import os
import subprocess

from .server import tool_path

PLACEHOLDERS = ("base_url", "result_dir", "result_filename", "num_prompts", "concurrency", "seed")


def render(command: list[str], **values: object) -> list[str]:
    """Substitute only the known placeholders; everything else is passed verbatim."""
    out = []
    for tok in command:
        for k in PLACEHOLDERS:
            if k in values:
                tok = tok.replace("{" + k + "}", str(values[k]))
        out.append(tok)
    if out and out[0] == "vllm":
        out[0] = tool_path("vllm")
    return out


def _f(d: dict, *keys: str) -> float:
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return 0.0


def parse_result(doc: dict) -> dict:
    """Map vLLM's result JSON to BenchRun metric fields (vLLM writes median_*, we store p50_*)."""
    return {
        "output_throughput": _f(doc, "output_throughput"),
        "total_token_throughput": _f(doc, "total_token_throughput"),
        "request_throughput": _f(doc, "request_throughput"),
        "mean_ttft_ms": _f(doc, "mean_ttft_ms"),
        "p50_ttft_ms": _f(doc, "median_ttft_ms", "p50_ttft_ms"),
        "p99_ttft_ms": _f(doc, "p99_ttft_ms"),
        "mean_tpot_ms": _f(doc, "mean_tpot_ms"),
        "p50_tpot_ms": _f(doc, "median_tpot_ms", "p50_tpot_ms"),
        "p99_tpot_ms": _f(doc, "p99_tpot_ms"),
        "completed": int(_f(doc, "completed")),
        "failed": int(_f(doc, "failed")),
        "duration_s": _f(doc, "duration"),
    }


def run_bench(command: list[str], *, base_url: str, result_dir: str, result_filename: str,
              num_prompts: int, concurrency: int, seed: int, log_path: str,
              timeout_s: float) -> tuple[dict | None, str]:
    """Return (parsed metrics or None, error text)."""
    argv = render(command, base_url=base_url, result_dir=result_dir, result_filename=result_filename,
                  num_prompts=num_prompts, concurrency=concurrency, seed=seed)
    path = os.path.join(result_dir, result_filename)
    if os.path.exists(path):
        os.remove(path)
    with open(log_path, "ab") as log:
        try:
            p = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return None, f"bench timed out after {timeout_s:.0f}s"
        except OSError as e:
            return None, f"bench could not start: {e}"
    if p.returncode != 0:
        return None, f"bench exited {p.returncode}"
    try:
        with open(path, encoding="utf-8") as f:
            return parse_result(json.load(f)), ""
    except (OSError, ValueError) as e:
        return None, f"bench result unreadable: {e}"
