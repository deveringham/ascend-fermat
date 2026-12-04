"""State digest for LLM calls (spec §12.4). Deterministic and bounded.

Order: workload, objective, hardware/versions; stock metrics; incumbent config and metrics;
budget remaining; feasibility estimates; profile summary; table of evaluated candidates;
rejection reasons from the last gate; lessons (latest first); KB hits (max 8).
Truncation removes the oldest history rows first, then the oldest lessons, then KB hits;
never the incumbent, stock or rejection reasons.
"""

from __future__ import annotations

import hashlib
import json

from ..models import CandidateRecord, EffectiveConfig, Measurement


def _fmt_delta(rec: CandidateRecord) -> str:
    d = rec.change.delta().model_dump(exclude={"patches"})
    out = json.dumps({k: v for k, v in d.items() if v}, sort_keys=True, separators=(",", ":"))
    if rec.change.patches:  # the diff itself is long; the digest names it, the approval item holds it
        out += " + " + ", ".join(f"patch {p.repo} {p.sha256[:12]}" for p in rec.change.patches)
    elif rec.change.kind == "patch":
        out += " + patch (" + rec.stage + ")"
    return out


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:+.1%}"


def history_row(r: CandidateRecord, screen_band: float | None = None) -> str:
    ci = f"[{r.ci95[0]:+.1%},{r.ci95[1]:+.1%}]" if r.ci95 else "-"
    fail = r.failure_class or ""
    if r.failure_hint and r.failure_class not in (None, "ok"):
        fail += f" ({r.failure_hint})"
    if r.failure_class == "accuracy_failed" and r.accuracy_detail:
        why = list((r.accuracy_detail.get("logprob") or {}).get("reasons") or [])
        if r.accuracy_detail.get("task_passed") is False:
            why.insert(0, f"task drop {r.accuracy_detail.get('drop_points', 0):.1f} points")
        if why:
            fail += " (" + "; ".join(why)[:200] + ")"
    if r.stage == "rejected_gate":
        fail = "gate: " + "; ".join(r.gate_reasons)[:200]
    if r.stage == "vetoed":
        fail = "critic veto: " + ((r.critic or {}).get("reason") or "")[:200]
    screen = _pct(r.screen_gain)
    if screen_band is not None and r.screen_gain is not None:
        screen += f" (±{screen_band:.1%})"
    return (f"| {r.change.id} | c{r.cycle} | {r.change.title} | {_fmt_delta(r)} | {screen} | "
            f"{_pct(r.gain)} {ci} | {r.decision or r.stage} | {fail} |")


def _measure(m: Measurement | None) -> str:
    if m is None:
        return "(not measured)"
    return (f"{m.metric} = {m.mean:.1f} (instances {[round(x, 1) for x in m.instance_means]}), "
            f"output tok/s {m.output_throughput:.1f}, p99 TPOT {m.p99_tpot_ms:.1f} ms, p99 TTFT {m.p99_ttft_ms:.1f} ms")


def build(*, cfg, versions: dict, stock: Measurement | None, stock_accuracy: dict | None,
          incumbent_id: str | None, incumbent: EffectiveConfig, incumbent_measurement: Measurement | None,
          cumulative_gain: float, budget_remaining: dict, feasibility: dict | None,
          profile_summary: dict | None, history: list[CandidateRecord], rejection_reasons: list[str],
          lessons: list[dict], kb_hits: list[dict], max_chars: int, screen_band: float | None = None) -> str:
    w, o = cfg.workload, cfg.objective
    head = [
        "## Workload (fixed by the coordinator; cannot be changed)",
        f"vllm bench serve, random dataset, isl {w.isl}, osl {w.osl} (--ignore-eos), concurrency {w.concurrency}, "
        f"{w.num_prompts} prompts per confirmation bench, seed {w.seed}; max-model-len {w.max_model_len}; "
        f"stock tensor parallel {w.tp}.",
        f"Model: {cfg.model.family or 'unknown family'} (moe={cfg.model.moe}, mla={cfg.model.mla}).",
        "## Objective",
        f"maximise {o.primary}; SLOs: p99 TPOT <= {o.slo_p99_tpot_ms or 'none'} ms, "
        f"p99 TTFT <= {o.slo_p99_ttft_ms or 'none'} ms. Accuracy policy {cfg.accuracy.policy}: {cfg.accuracy.task} proxy accuracy "
        f"may drop at most {cfg.accuracy.max_drop_points} points vs stock (and not significantly)"
        + ("; token logprobs on fixed passages (prefill) and greedy continuations (decode) must stay within "
           "stock's run-to-run noise or small floors" if cfg.accuracy.logprob and cfg.accuracy.policy == "lossless"
           else "") + ". "
        f"Keep rule: confirmed gain >= {cfg.measure.min_gain:.1%} with 95% CI lower bound > 0.",
        "## Hardware and versions",
        f"Ascend 910B3 (64 GB HBM), devices {cfg.node.npus}; "
        + ", ".join(f"{k} {v}" for k, v in sorted(versions.items()) if not k.endswith("_dist")),
        "## Stock (vLLM defaults)",
        _measure(stock),
    ]
    if stock_accuracy:
        head.append("stock accuracy: " + ", ".join(f"{k} {v:.1f}%" for k, v in stock_accuracy.items()))
    head += [
        "## Incumbent",
        f"id {incumbent_id or 'stock'}; cumulative confirmed gain vs stock {cumulative_gain:+.1%}",
        "effective config: " + incumbent.canonical(),
        _measure(incumbent_measurement),
        "## Budget remaining",
        json.dumps(budget_remaining, sort_keys=True),
    ]
    if feasibility:
        head += ["## Feasibility estimates for the incumbent", json.dumps(feasibility, sort_keys=True)]
    if profile_summary:
        from fermat_node.profile import render  # stdlib-only module shared with the node
        head += ["## Profile summary (torch_npu profiler, one server of the incumbent)", render(profile_summary)]

    rej = ["## Rejections from the last gate (fix these)"] + ([f"- {r}" for r in rejection_reasons] or ["(none)"])
    rows = [history_row(r, screen_band) for r in history]
    lesson_lines = [f"- [{x.get('cid')}, cycle {x.get('cycle')}, {x.get('confidence')}] {x.get('lesson')}"
                    for x in reversed(lessons)]
    kb_lines = [f"- [{h.get('outcome')}, gain {h.get('gain')}, level {h.get('_level')}"
                f"{'' if h.get('protocol', 1) >= 2 else ', protocol 1: cached-prompt workload, CI too narrow'}] "
                f"{json.dumps(h.get('change'), sort_keys=True)}: {h.get('lesson')}" for h in kb_hits[:8]]

    def render(rows_, lessons_, kb_) -> str:
        parts = list(head)
        if screen_band is not None:
            parts += [f"Screen gains are single runs; stock-vs-stock screens (A/A study) differ by up to "
                      f"±{screen_band:.1%} (95th percentile), so treat a screen gain inside that band as noise."]
        parts += ["## Evaluated candidates (do not repeat these configurations)",
                  "| id | cycle | title | delta | screen gain | confirmed gain [95% CI] | decision | failure |",
                  "|---|---|---|---|---|---|---|---|"]
        if len(rows_) < len(rows):
            parts.append(f"| ... | {len(rows) - len(rows_)} older rows omitted | | | | | | |")
        parts += rows_ or ["| (none yet) | | | | | | | |"]
        parts += rej
        parts += ["## Lessons (latest first)"] + (lessons_ or ["(none yet)"])
        parts += ["## Knowledge base hits"] + (kb_ or ["(none)"])
        return "\n".join(parts) + "\n"

    r, ls, kb = list(rows), list(lesson_lines), list(kb_lines)
    text = render(r, ls, kb)
    while len(text) > max_chars and r:
        r.pop(0)
        text = render(r, ls, kb)
    while len(text) > max_chars and ls:
        ls.pop()
        text = render(r, ls, kb)
    while len(text) > max_chars and kb:
        kb.pop()
        text = render(r, ls, kb)
    return text


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
