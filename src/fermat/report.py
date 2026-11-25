"""report.md (spec §14.2)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from . import trials as T
from .state import SessionState, SessionStore, effective_of


def _pct(x) -> str:
    return "-" if x is None else f"{x:+.2%}"


def _ci(ci) -> str:
    return "-" if not ci else f"[{ci[0]:+.2%}, {ci[1]:+.2%}]"


def pareto(points: list[tuple[str, float, float]]) -> set[str]:
    """Maximise throughput, minimise latency."""
    front = set()
    for cid, tp, lat in points:
        if not any(t2 >= tp and l2 <= lat and (t2 > tp or l2 < lat) for _, t2, l2 in points):
            front.add(cid)
    return front


def _lp_summary(d: dict) -> str:
    if d.get("skipped"):
        return d["skipped"]

    def f(x, spec):
        return "-" if x is None else format(x, spec)
    s = (f"NLL {f(d.get('nll_increase'), '+.4f')} (≤ {f(d.get('threshold_nll'), '.4f')}), decode abs Δ "
         f"{f(d.get('decode_mean_abs'), '.4f')} (≤ {f(d.get('threshold_decode'), '.4f')}), decode shared "
         f"{f(d.get('decode_shared'), '.0%')}, stock noise NLL {f(d.get('noise_nll'), '.4f')} / decode "
         f"{f(d.get('noise_decode'), '.4f')} → {'PASS' if d.get('passed') else '**FAIL**'}")
    if d.get("reasons"):
        s += " (" + "; ".join(d["reasons"]) + ")"
    return s


def write_report(store: SessionStore, cfg, st: SessionState, allow, *, versions: dict) -> Path:
    cands = store.candidates()
    trials = store.trials()
    lossy = cfg.accuracy.policy == "lossy"
    L: list[str] = []
    title = f"# fermat report: {st.session_id}" + (" (LOSSY policy)" if lossy else "")
    L += [title, ""]
    L += [f"Model `{cfg.model.path}` · workload isl {cfg.workload.isl} / osl {cfg.workload.osl} / "
          f"concurrency {cfg.workload.concurrency} / tp {cfg.workload.tp} · objective `{cfg.objective.primary}` · "
          f"proposer `{cfg.proposer.kind}` · stop reason **{st.stop_reason}**", ""]

    # ------------------------------------------------------------ headline
    L += ["## Headline", ""]
    f = st.final or {}
    if st.stock is None:
        L += ["No stock baseline was measured (" + (st.stop_reason or "?") + "); nothing to report.", ""]
    elif f.get("gain") is not None and f.get("stock"):
        L += [f"- stock: {f['stock']['mean']:.1f} {st.stock.metric}",
              f"- final incumbent `{st.incumbent}`: {f['incumbent_measurement']['mean']:.1f}",
              f"- **gain {_pct(f['gain'])} (95% CI {_ci(f.get('ci95'))})**, measured in FINALIZE (ABBA, fresh servers)",
              f"- chained estimate from confirm trials: {_pct(st.cumulative_gain)}"]
        g = f.get("heldout_gate")
        if g:
            task_ok = g.get("task_passed", g["passed"])
            L.append(f"- held-out {g.get('task', 'gsm8k')} accuracy: stock {g['stock_accuracy']:.1f}%, incumbent "
                     f"{g['candidate_accuracy']:.1f}% (b={g['b']}, c={g['c']}, p={g['p_value']:.3f}) → "
                     f"{'PASS' if task_ok else '**FAIL**'}")
            if g.get("logprob"):
                L.append(f"- logprob probes vs stock: {_lp_summary(g['logprob'])}")
        if f.get("recommendation"):
            L.append(f"- **{f['recommendation']}**")
    else:
        L.append(f"- stock: {st.stock.mean:.1f} {st.stock.metric}")
        L.append(f"- {f.get('skipped') or 'no final measurement'}")
        if st.incumbent:
            L.append(f"- incumbent `{st.incumbent}` (chained confirm estimate {_pct(st.cumulative_gain)}; "
                     "not re-measured in FINALIZE)")
    a = cfg.accuracy
    probes = (f"; logprob probes: prefill NLL increase <= max({a.max_nll_increase}, {a.logprob_noise_mult:g} x stock "
              f"noise) nats/token, decode mean abs Δ logprob <= max({a.max_decode_delta}, {a.logprob_noise_mult:g} x stock noise)"
              if a.logprob else "")
    L += [f"- accuracy policy: {a.policy}; task {a.task} (max drop {a.max_drop_points} points vs stock){probes}", ""]

    # ------------------------------------------------------------ final config
    inc = effective_of(store, st.incumbent)
    sc = T.server_config(inc, cfg)
    cmd = ["vllm", "serve", cfg.model.path, "--served-model-name", cfg.model.served_name] + sc.args
    L += ["## Final configuration", "", "```bash"]
    L += [f"export {k}={shlex.quote(v)}" for k, v in sorted(sc.env.items())]
    L += [shlex.join(cmd), "```", ""]

    # ------------------------------------------------------------ budget
    b = st.budgets
    L += ["## Budget used", "",
          f"- NPU-hours: {b.npu_seconds / 3600:.2f} of {cfg.budget.npu_hours}",
          f"- wall time: {b.wall_seconds / 3600:.2f} h of {cfg.budget.wall_hours}",
          f"- LLM: ${b.llm_usd:.2f} of ${cfg.budget.llm_usd} · {b.llm_calls} calls · tokens in {b.llm_input_tokens} "
          f"(cache read {b.llm_cache_read_tokens}, write {b.llm_cache_write_tokens}) / out {b.llm_output_tokens}",
          f"- cycles: {st.cycle}", ""]

    # ------------------------------------------------------------ cycle table
    L += ["## Candidates", "",
          "| cycle | id | proposer | title | hypothesis | screen | confirmed [95% CI] | acc Δ | decision | failure |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in cands:
        fail = r.failure_class if r.failure_class not in (None, "ok") else ""
        if r.failure_hint and fail:
            fail += f" ({r.failure_hint})"
        if r.stage == "rejected_gate":
            fail = "gate: " + "; ".join(r.gate_reasons)
        if r.stage == "vetoed":
            fail = "veto: " + str((r.critic or {}).get("reason"))
        acc = "-" if r.accuracy_delta_points is None else f"{r.accuracy_delta_points:+.1f}"
        hyp = r.change.hypothesis.replace("|", "/").replace("\n", " ")[:160]
        L.append(f"| {r.cycle} | {r.change.id} | {r.change.proposer} | {r.change.title.replace('|', '/')} | {hyp} | "
                 f"{_pct(r.screen_gain)} | {_pct(r.gain)} {_ci(r.ci95)} | {acc} | {r.decision or r.stage} | "
                 f"{fail.replace('|', '/')[:200]} |")
    L.append("")
    probed = [r for r in cands if r.accuracy_detail and r.accuracy_detail.get("logprob")]
    if probed:
        L += ["## Accuracy probes (vs stock)", "",
              "| id | task acc Δ | logprob probes |", "|---|---|---|"]
        for r in probed:
            acc = "-" if r.accuracy_delta_points is None else f"{r.accuracy_delta_points:+.1f}"
            L.append(f"| {r.change.id} | {acc} | {_lp_summary(r.accuracy_detail['logprob'])} |")
        L.append("")

    # ------------------------------------------------------------ calibration
    cal = [(r.change.id, r.change.predicted_gain_pct, r.gain) for r in cands
           if r.change.predicted_gain_pct is not None and r.gain is not None]
    L += ["## Predicted vs measured gain (calibration)", ""]
    if cal:
        L += ["| id | predicted | measured |", "|---|---|---|"]
        L += [f"| {c} | {p:+.1f}% | {_pct(g)} |" for c, p, g in cal]
    else:
        L.append("(no confirmed candidates with predictions)")
    L.append("")

    # ------------------------------------------------------------ pareto
    conf = [r for r in cands if r.measurement and r.confirm_trial]
    L += ["## Throughput vs latency (confirmed configs)", ""]
    if conf:
        pts = [(r.change.id, r.measurement.mean, r.measurement.p99_tpot_ms) for r in conf]
        if st.stock:
            pts.append(("stock", st.stock.mean, st.stock.p99_tpot_ms))
        front = pareto(pts)
        L += ["| config | metric | p99 TPOT ms | p99 TTFT ms | Pareto |", "|---|---|---|---|---|"]
        if st.stock:
            L.append(f"| stock | {st.stock.mean:.1f} | {st.stock.p99_tpot_ms:.1f} | {st.stock.p99_ttft_ms:.1f} | "
                     f"{'*' if 'stock' in front else ''} |")
        for r in conf:
            m = r.measurement
            L.append(f"| {r.change.id} | {m.mean:.1f} | {m.p99_tpot_ms:.1f} | {m.p99_ttft_ms:.1f} | "
                     f"{'*' if r.change.id in front else ''} |")
    else:
        L.append("(none)")
    L.append("")

    # ------------------------------------------------------------ infra events
    infra = [t for t in trials if t.infra_attempts or t.classification == "infra_failed"]
    foreign = [t for t in trials if any(r and r.foreign_processes_seen
                                        for r in [t.result] + [p.result for p in t.previous_attempts])]
    L += ["## Infrastructure events", ""]
    if not infra and not foreign:
        L.append("(none)")
    for t in infra:
        line = (f"- {t.spec.trial_id} ({t.spec.kind}): {t.infra_attempts} resubmission(s), final classification "
                f"{t.classification}, anode state {t.anode_state}")
        reason = t.result.infra_reason if t.result else t.note
        if reason:
            line += f"; {reason}"
        for p in t.previous_attempts:
            why = (p.result.infra_reason if p.result else None) or p.note or f"anode state {p.anode_state}"
            line += f"; attempt {p.attempt} ({p.job_name}): {p.classification}, {why} [{p.output_dir}]"
        L.append(line)
    for t in foreign:
        L.append(f"- {t.spec.trial_id}: foreign processes seen on its devices")
    L.append("")

    # ------------------------------------------------------------ lessons
    L += ["## Lessons", ""]
    L += [f"- [{x['cid']}, cycle {x['cycle']}, {x['confidence']}] {x['lesson']}" for x in st.lessons] or ["(none)"]
    L.append("")

    # ------------------------------------------------------------ warnings and reproduction
    if st.warnings:
        L += ["## Warnings", ""] + [f"- {w}" for w in st.warnings] + [""]
    L += ["## Reproduction", "",
          f"- session config: `{store.root / 'config.toml'}`",
          f"- versions: {json.dumps({k: v for k, v in versions.items() if not k.endswith('_dist')}, sort_keys=True)}",
          f"- allowlist hash: `{allow.hash}`",
          f"- `fermat report {st.session_id}` regenerates this file", ""]
    path = store.root / "report.md"
    path.write_text("\n".join(L))
    return path
