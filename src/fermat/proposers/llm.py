"""LLMProposer (spec §12.3): planner + critic, plus the analyst used in LEARN.

Every call is a fresh call: system = role instructions + session reference
material (stable, cacheable), user = state digest. Calls are numbered from
persisted state; a completed call's record in llm/ is reused on resume, an
in-flight call is simply repeated.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..llm import digest as digest_mod
from ..llm.provider import LLMError, LLMRefusal
from ..llm.roles import AnalystOutput, CriticOutput, PlannerOutput, prompt, to_proposal
from ..models import CandidateRecord
from .base import Proposal, ProposalContext


class LLMBudgetExceeded(Exception):
    pass


class LLMSession:
    """Numbered, recorded, budgeted LLM calls."""

    def __init__(self, provider, *, store, state, cfg, save_state):
        self.provider, self.store, self.state, self.cfg = provider, store, state, cfg
        self.save_state = save_state

    def call(self, role: str, system: str, user: str, schema, *, max_tokens: int):
        st = self.state
        n = st.next_llm_call
        rec = self.store.load_llm(n, role)
        if rec and rec.get("response_json") is not None and rec.get("digest_sha256") == digest_mod.sha256(user):
            parsed = schema.model_validate(json.loads(rec["response_json"]))
            st.next_llm_call = n + 1
            self.save_state()
            return parsed
        if st.budgets.llm_usd >= self.cfg.budget.llm_usd and self.provider.name != "fake":
            raise LLMBudgetExceeded(f"llm_usd budget {self.cfg.budget.llm_usd} exhausted")
        if hasattr(self.provider, "call_number"):
            self.provider.call_number = n
        effort = getattr(self.cfg.llm.effort, role, None) if self.cfg.llm.provider == "anthropic" else None
        self.store.event("llm_call_start", n=n, role=role, digest_sha256=digest_mod.sha256(user))
        try:
            res = self.provider.generate_structured(role=role, system=system, user=user, schema=schema,
                                                    max_output_tokens=max_tokens, effort=effort)
        except (LLMError, LLMRefusal) as e:
            self.store.save_llm(n, role, {"n": n, "role": role, "provider": self.provider.name,
                                          "model": self.provider.model, "error": str(e),
                                          "digest_sha256": digest_mod.sha256(user), "system": system, "user": user})
            st.next_llm_call = n + 1
            self.save_state()
            self.store.event("llm_call_failed", n=n, role=role, error=str(e))
            raise
        u = res.usage
        b = st.budgets
        b.llm_usd += res.cost_usd
        b.llm_input_tokens += u.input_tokens
        b.llm_output_tokens += u.output_tokens
        b.llm_cache_read_tokens += u.cache_read_tokens
        b.llm_cache_write_tokens += u.cache_write_tokens
        b.llm_calls += 1
        self.store.save_llm(n, role, {
            "n": n, "role": role, "provider": self.provider.name, "model_requested": self.provider.model,
            "model_answered": res.model, "digest_sha256": digest_mod.sha256(user), "system": system,
            "user": user, "request": _scrub(res.request), "response_json": res.parsed.model_dump_json(),
            "raw_text": res.raw_text, "usage": vars(u), "cost_usd": res.cost_usd, "latency_s": res.latency_s,
            "notes": res.notes})
        st.next_llm_call = n + 1
        self.save_state()
        self.store.event("llm_call", n=n, role=role, model=res.model, cost_usd=round(res.cost_usd, 4),
                         tokens_in=u.input_tokens, tokens_out=u.output_tokens)
        return res.parsed


def _scrub(req: dict) -> dict:
    """Request as logged: drop the (large, already stored) system/user text; never contains the key."""
    out = {k: v for k, v in req.items() if k not in ("system", "messages")}
    return out


def reference_material(*, allowlist, harvest: dict | None, notes_path: Path | None, cfg) -> str:
    parts = []
    if notes_path and notes_path.exists():
        parts += ["# Ascend notes (curated)", notes_path.read_text()]
    parts += ["# Allowlist (the only keys you may change)", allowlist.describe()]
    if harvest:
        opts = {s: o for o in harvest.get("serve_options", {}).get("options", []) for s in o["option_strings"]}
        helps = []
        for e in allowlist.active():
            if e.section == "server_args" and f"--{e.key}" in opts:
                o = opts[f"--{e.key}"]
                helps.append(f"--{e.key}: default {o.get('default')!r}. {(o.get('help') or '').strip()[:400]}")
        if helps:
            parts += ["# vllm serve help for allowlisted options (installed version)", "\n".join(helps)]
        ac = (harvest.get("additional_config_source") or {}).get("source")
        if ac:
            parts += ["# vllm_ascend/ascend_config.py (source excerpt; parses --additional-config)", ac[:20000]]
    return "\n\n".join(parts)


def digest_for(ctx: ProposalContext, dctx) -> str:
    dctx = dctx() if callable(dctx) else dctx
    return digest_mod.build(history=ctx.history, rejection_reasons=ctx.rejection_reasons, lessons=ctx.lessons,
                            kb_hits=ctx.kb_hits, incumbent_id=ctx.incumbent_id, incumbent=ctx.incumbent,
                            budget_remaining=ctx.budget_remaining, feasibility=ctx.feasibility,
                            profile_summary=ctx.profile_summary, screen_band=ctx.screen_band, **dctx)


class LLMProposer:
    name = "llm:planner"

    def __init__(self, session: LLMSession, *, reference: str, digest_ctx: dict, max_chars: int):
        self.session = session
        self.reference = reference
        self.dctx = dict(digest_ctx, max_chars=max_chars)  # or a callable returning it (see session.py)
        self.last_analysis: str | None = None
        self.last_stop_suggestion: str | None = None
        self.rejected_at_parse: list[str] = []

    def propose(self, ctx: ProposalContext, k: int) -> list[Proposal]:
        user = digest_for(ctx, self.dctx)
        if ctx.vetoes:
            user += "\n## The critic vetoed all of your previous candidates\n" + "\n".join(f"- {v}" for v in ctx.vetoes)
        user += f"\n## Task\nPropose up to {k} candidates. PROPOSE_K={k}\n"
        out: PlannerOutput = self.session.call("planner", prompt("planner") + "\n\n" + self.reference, user,
                                               PlannerOutput, max_tokens=32000)
        self.last_analysis, self.last_stop_suggestion = out.analysis, out.stop_suggestion
        props: list[Proposal] = []
        self.rejected_at_parse = []
        for pc in out.candidates[:k]:
            p, errs = to_proposal(pc)
            if p is None:
                self.rejected_at_parse.append(f"'{pc.title}': " + "; ".join(errs))
            else:
                props.append(p)
        return props

    def review(self, ctx: ProposalContext, proposals: list[tuple[str, Proposal]]) -> dict[str, dict]:
        """Critic: {cid: {verdict, reason, predicted_gain_pct, risk}}."""
        user = digest_for(ctx, self.dctx) + "\n## Candidates to review\n"
        for i, (cid, p) in enumerate(proposals):
            user += (f"\n### candidate {i} ({cid})\ntitle: {p.title}\nhypothesis: {p.hypothesis}\n"
                     f"delta: {p.delta.model_dump_json()}\npredicted gain: {p.predicted_gain_pct}\n")
        out: CriticOutput = self.session.call("critic", prompt("critic") + "\n\n" + self.reference, user,
                                              CriticOutput, max_tokens=16000)
        res: dict[str, dict] = {}
        by_index = {v.index: v for v in out.verdicts}
        for i, (cid, _p) in enumerate(proposals):
            v = by_index.get(i)
            if v is None:  # no verdict: approve (the critic only guards NPU time)
                res[cid] = {"verdict": "approve", "reason": "no verdict returned", "predicted_gain_pct": None,
                            "risk": None}
            elif v.verdict == "veto" and not v.reason.strip():
                res[cid] = {"verdict": "approve", "reason": "veto without a reason ignored",
                            "predicted_gain_pct": v.predicted_gain_pct, "risk": v.risk}
            else:
                res[cid] = v.model_dump(exclude={"index"})
        return res

    def observe(self, record) -> None:
        pass


def analyst(session: LLMSession, *, reference: str, digest_text: str,
            decided: list[CandidateRecord], logs: dict[str, str]) -> dict[str, dict]:
    user = digest_text + "\n## Candidates decided this cycle\n"
    for r in decided:
        user += (f"\n### candidate {r.change.id}\ntitle: {r.change.title}\nhypothesis: {r.change.hypothesis}\n"
                 f"delta: {r.change.delta().model_dump_json()}\npredicted gain: {r.change.predicted_gain_pct}\n"
                 f"screen gain: {r.screen_gain}\nconfirmed gain: {r.gain} ci95: {r.ci95}\n"
                 f"decision: {r.decision} ({r.decision_reason})\nfailure class: {r.failure_class} "
                 f"hint: {r.failure_hint}\naccuracy: {json.dumps(r.accuracy_detail)}\n")
        if logs.get(r.change.id):
            user += "log excerpt:\n```\n" + logs[r.change.id][-3000:] + "\n```\n"
    out: AnalystOutput = session.call("analyst", prompt("analyst") + "\n\n" + reference, user, AnalystOutput,
                                      max_tokens=8000)
    return {i.candidate_id: i.model_dump() for i in out.items}


def template_lesson(r: CandidateRecord) -> dict:
    """LEARN for non-LLM proposers: deterministic text."""
    if r.failure_class and r.failure_class != "ok":
        s = f"{r.change.id} failed: {r.failure_class}" + (f" ({r.failure_hint})" if r.failure_hint else "")
        lesson = f"Avoid {', '.join(r.change.delta().keys())} as configured: {r.failure_class}."
    elif r.gain is not None:
        s = f"{r.change.id}: confirmed gain {r.gain:+.1%}, decision {r.decision}."
        lesson = f"{', '.join(r.change.delta().keys())}: {r.gain:+.1%} ({r.decision})."
    else:
        s = f"{r.change.id}: screen gain {r.screen_gain}."
        lesson = f"{', '.join(r.change.delta().keys())}: screen gain {r.screen_gain}."
    return {"candidate_id": r.change.id, "outcome_summary": s[:300], "lesson": lesson[:300], "confidence": "low"}


