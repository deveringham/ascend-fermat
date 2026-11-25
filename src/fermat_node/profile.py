"""Profiling during a trial and the profile summary (spec 2 §6). Standard library only.

vLLM 0.23.0 + vllm-ascend: `vllm serve --profiler-config '{"profiler": "torch", "torch_profiler_dir": D}'`,
then POST /start_profile and /stop_profile. vllm-ascend's TorchNPUProfilerWrapper parses the trace
synchronously inside /stop_profile (23 s graph mode, 35 s eager for a short OLMoE bench, measured 2026-11-25)
and writes `D/<rank>_ascend_pt/ASCEND_PROFILER_OUTPUT/` with an `analyse.done` marker. Ops inside captured
ACL graphs are still listed individually (their Model ID is the graph's; 4294967295 = not in a graph).

Columns are matched by header text (constants below), never by position. A missing file or column is a
warning in the summary, not a crash. Tested against the real capture in tests/fixtures/profiles/.
"""

from __future__ import annotations

import csv
import glob
import json
import os

SCHEMA = 1
NOT_IN_GRAPH = "4294967295"

# op_statistic.csv
OP_TYPE, OP_CORE, OP_COUNT, OP_TOTAL, OP_RATIO = "OP Type", "Core Type", "Count", "Total Time(us)", "Ratio(%)"
# kernel_details.csv
K_TYPE, K_NAME, K_CORE, K_DUR, K_SHAPES, K_DTYPES, K_MODEL = (
    "Type", "Name", "Accelerator Core", "Duration(us)", "Input Shapes", "Input Data Types", "Model ID")
# step_trace_time.csv
S_COMPUTE, S_COMM, S_FREE, S_STAGE = "Computing", "Communication(Not Overlapped)", "Free", "Stage"


def output_dirs(root: str) -> list[str]:
    return sorted(glob.glob(os.path.join(root, "**", "ASCEND_PROFILER_OUTPUT"), recursive=True))


def _rows(path: str, warnings: list[str], need: tuple[str, ...]) -> list[dict]:
    if not os.path.exists(path):
        warnings.append(f"missing {os.path.basename(path)}")
        return []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rd = csv.DictReader(f)
        hdr = [h.strip() for h in (rd.fieldnames or [])]
        rd.fieldnames = hdr
        missing = [c for c in need if c not in hdr]
        if missing:
            warnings.append(f"{os.path.basename(path)}: missing columns {missing}")
        return list(rd)


def _num(v) -> float:
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return 0.0


def summarize(root: str, *, top_ops: int = 25, shapes_per_op: int = 3) -> dict:
    """profile_summary.json content for the trace(s) under `root` (spec 2 §6.2)."""
    warnings: list[str] = []
    dirs = output_dirs(root)
    if not dirs:
        return {"schema": SCHEMA, "top_ops": [], "step": None, "by_core": {}, "coverage": 0.0, "graph_share": None,
                "files": [], "ranks": 0, "warnings": ["no ASCEND_PROFILER_OUTPUT directory found"]}
    if len(dirs) > 1:
        warnings.append(f"{len(dirs)} ranks profiled; the summary uses the first ({os.path.basename(os.path.dirname(dirs[0]))})")
    d = dirs[0]
    if not os.path.exists(os.path.join(d, "analyse.done")):
        warnings.append("analyse.done marker missing: the export may be incomplete")

    ops = _rows(os.path.join(d, "op_statistic.csv"), warnings, (OP_TYPE, OP_CORE, OP_COUNT, OP_TOTAL))
    total = sum(_num(r.get(OP_TOTAL)) for r in ops)
    agg: dict[str, dict] = {}
    for r in ops:
        t = (r.get(OP_TYPE) or "").strip()
        a = agg.setdefault(t, {"op_type": t, "core": (r.get(OP_CORE) or "").strip(), "count": 0, "total_us": 0.0})
        a["count"] += int(_num(r.get(OP_COUNT)))
        a["total_us"] += _num(r.get(OP_TOTAL))
    ranked = sorted(agg.values(), key=lambda a: -a["total_us"])
    by_core: dict[str, float] = {}
    for a in ranked:
        a["share"] = a["total_us"] / total if total else 0.0
        by_core[a["core"] or "other"] = by_core.get(a["core"] or "other", 0.0) + a["share"]

    kern = _rows(os.path.join(d, "kernel_details.csv"), warnings, (K_TYPE, K_DUR, K_SHAPES))
    shapes: dict[str, dict[tuple, list[float]]] = {}
    in_graph = k_total = 0.0
    for r in kern:
        dur = _num(r.get(K_DUR))
        k_total += dur
        if (r.get(K_MODEL) or NOT_IN_GRAPH).strip() != NOT_IN_GRAPH:
            in_graph += dur
        key = ((r.get(K_SHAPES) or "").strip().strip('"'), (r.get(K_DTYPES) or "").strip())
        s = shapes.setdefault((r.get(K_TYPE) or "").strip(), {}).setdefault(key, [0, 0.0])
        s[0] += 1
        s[1] += dur
    top = []
    for a in ranked[:top_ops]:
        groups = sorted(shapes.get(a["op_type"], {}).items(), key=lambda kv: -kv[1][1])[:shapes_per_op]
        top.append(dict(a, total_us=round(a["total_us"], 3), share=round(a["share"], 5),
                        shapes=[{"input_shapes": k[0], "dtypes": k[1], "count": v[0], "total_us": round(v[1], 3)}
                                for k, v in groups]))

    step = None
    st = _rows(os.path.join(d, "step_trace_time.csv"), warnings, (S_COMPUTE, S_FREE))
    if st:
        step = {"compute_us": sum(_num(r.get(S_COMPUTE)) for r in st),
                "communication_us": sum(_num(r.get(S_COMM)) for r in st),
                "free_us": sum(_num(r.get(S_FREE)) for r in st), "stage_us": sum(_num(r.get(S_STAGE)) for r in st),
                "steps": len(st)}
    return {"schema": SCHEMA, "top_ops": top, "step": step,
            "by_core": {k: round(v, 5) for k, v in sorted(by_core.items(), key=lambda kv: -kv[1])},
            "coverage": round(sum(a["share"] for a in ranked[:top_ops]), 5),
            "graph_share": round(in_graph / k_total, 5) if k_total else None,
            "device_total_us": round(total, 3), "files": sorted(os.listdir(d)), "ranks": len(dirs),
            "warnings": warnings}


def render(summary: dict, n: int = 12) -> str:
    """The digest's profile slot (spec 2 §6.3): a compact table for the planner."""
    if not summary or not summary.get("top_ops"):
        return "(no profile: " + "; ".join((summary or {}).get("warnings") or ["not run"]) + ")"
    lines = ["| op type | core | share of device time | calls | dominant input shapes (dtypes) |", "|---|---|---|---|---|"]
    for a in summary["top_ops"][:n]:
        sh = a["shapes"][0] if a.get("shapes") else None
        dom = f"{sh['input_shapes']} ({sh['dtypes']})" if sh else "-"
        lines.append(f"| {a['op_type']} | {a['core']} | {a['share']:.1%} | {a['count']} | {dom[:120]} |")
    s = summary.get("step")
    if s and s.get("stage_us"):
        lines.append(f"Device time split over the profiled window: computing {s['compute_us'] / s['stage_us']:.0%}, "
                     f"communication (not overlapped) {s['communication_us'] / s['stage_us']:.0%}, "
                     f"idle {s['free_us'] / s['stage_us']:.0%}.")
    if summary.get("graph_share") is not None:
        lines.append(f"{summary['graph_share']:.0%} of kernel time ran inside captured graphs.")
    lines.append(f"The table covers {summary.get('coverage', 0):.0%} of device op time.")
    return "\n".join(lines)


def write(root: str, out_path: str, **kw) -> dict:
    s = summarize(root, **kw)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)
    return s
