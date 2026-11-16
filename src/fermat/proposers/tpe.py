"""TPEProposer (spec §12.1): Optuna TPE over the allowlist space via ask/tell.

Stateless across calls (resume-safe): every propose() builds a fresh study with
a seed derived from (seed, cycle) and replays the history with add_trial.
The search space is the full allowlist relative to stock; "unset" means the
vLLM default, so a sampled point is a complete effective config.
Single objective = screening gain vs the in-batch control (stock-relative
gains chain through the incumbent's cumulative gain); multi-objective with
p99 TPOT when SLOs are set. Infeasible points are told as failed without running.
"""

from __future__ import annotations

import json
import logging

from ..models import CandidateRecord, ConfigDelta, EffectiveConfig
from ..space.allowlist import Allowlist, Entry, _flatten, gate, materialize
from .base import Proposal, ProposalContext
from .random import set_leaf

UNSET = "__default__"


def _param_name(e: Entry) -> str:
    return e.name


def _distribution(e: Entry, policy: str):
    import optuna.distributions as d

    if e.type == "bool":
        return d.CategoricalDistribution([UNSET, "true", "false"])
    if e.type == "enum":
        vals = list(e.values) + (list(e.lossy_values) if policy == "lossy" else [])
        return d.CategoricalDistribution([UNSET] + vals)
    if e.type == "int":
        lo, hi = int(e.min), int(e.max)
        return d.IntDistribution(lo, hi, log=hi / max(lo, 1) >= 8)
    if e.type == "float":
        return d.FloatDistribution(float(e.min), float(e.max))
    if e.type == "int_list":  # a few canned shapes; free-form lists are not searchable by TPE
        return d.CategoricalDistribution([UNSET, "[1,2,4,8,16,32]", "[1,8,16,24,32,48,64]",
                                          "[1,2,4,8,16,32,64,128]"])
    raise ValueError(e.type)


def _to_value(e: Entry, raw):
    if raw == UNSET:
        return UNSET
    if e.type == "bool":
        return raw == "true"
    if e.type == "int_list":
        return json.loads(raw)
    return raw


def _from_config(eff: EffectiveConfig, allow: Allowlist, policy: str) -> dict:
    """Effective config -> params dict (keys not set -> UNSET); None if not representable."""
    flat = {}
    for s in ("server_args", "env", "compilation_config", "additional_config"):
        for k, v in _flatten(getattr(eff, s)).items():
            flat[f"{s}.{k}"] = v
    params = {}
    for e in allow.active():
        if e.lossy and policy != "lossy":
            continue
        v = flat.pop(e.name, UNSET)
        if v is UNSET or v == UNSET:
            params[_param_name(e)] = UNSET
        elif e.type == "bool":
            params[_param_name(e)] = "true" if v else "false"
        elif e.type == "int_list":
            s = json.dumps(v, separators=(",", ":"))
            dist = _distribution(e, policy)
            if s not in dist.choices:
                return None
            params[_param_name(e)] = s
        elif e.type == "enum":
            params[_param_name(e)] = str(v)
        else:
            params[_param_name(e)] = v
    return params if not flat else None


class TPEProposer:
    name = "tpe"

    def __init__(self, multi_objective: bool = False):
        self.multi = multi_objective

    def _objective(self, rec: CandidateRecord, incumbent_gain: dict[str, float]):
        """Stock-relative screening value, or None if not measured."""
        if rec.screen_gain is None:
            return None
        base = incumbent_gain.get(rec.change.parent or "", 0.0)
        return (1 + base) * (1 + rec.screen_gain) - 1

    def propose(self, ctx: ProposalContext, k: int) -> list[Proposal]:
        import optuna

        optuna.logging.set_verbosity(logging.WARNING)
        dists = {_param_name(e): _distribution(e, ctx.policy) for e in ctx.allowlist.active()
                 if not (e.lossy and ctx.policy != "lossy")}
        sampler = optuna.samplers.TPESampler(seed=hash((ctx.seed, ctx.cycle)) & 0x7FFFFFFF,
                                             n_startup_trials=8, multivariate=True)
        directions = ["maximize", "minimize"] if self.multi else ["maximize"]
        study = optuna.create_study(sampler=sampler, directions=directions)
        # cumulative gains of incumbents, for chaining screen gains to stock
        inc_gain: dict[str, float] = {"": 0.0}
        for r in ctx.history:
            if r.decision == "keep" and r.gain is not None:
                inc_gain[r.change.id] = (1 + inc_gain.get(r.change.parent or "", 0.0)) * (1 + r.gain) - 1
        for r in ctx.history:
            if r.effective is None:
                continue
            params = _from_config(r.effective, ctx.allowlist, ctx.policy)
            if params is None:
                continue
            val = self._objective(r, inc_gain)
            state = optuna.trial.TrialState.COMPLETE if val is not None else optuna.trial.TrialState.FAIL
            values = None
            if val is not None:
                values = [val, r.measurement.p99_tpot_ms if (self.multi and r.measurement) else 0.0][:len(directions)]
            try:
                study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, values=values,
                                                          state=state))
            except ValueError:
                continue
        out: list[Proposal] = []
        seen = set(ctx.seen_configs)
        tries = 0
        while len(out) < k and tries < 50:
            tries += 1
            t = study.ask(dists)
            d: dict = {}
            for e in ctx.allowlist.active():
                name = _param_name(e)
                if name not in t.params:
                    continue
                v = _to_value(e, t.params[name])
                if v != UNSET:
                    set_leaf(d, e.section, e.key, v)
            full = materialize(ConfigDelta(**d))  # absolute config (stock-relative)
            reasons, _ = gate(full, ctx.allowlist, policy=ctx.policy)
            feas_ok = True
            if ctx.is_feasible is not None and not reasons:
                feas_ok, _ = ctx.is_feasible(full)
            if reasons or not feas_ok or full.digest() in seen:
                study.tell(t, state=optuna.trial.TrialState.FAIL)
                continue
            seen.add(full.digest())
            study.tell(t, state=optuna.trial.TrialState.PRUNED)  # pending; real value arrives next cycle
            delta = _delta_from_incumbent(ctx.incumbent, full)
            if delta.is_empty():
                continue
            out.append(Proposal(delta=delta, title=f"tpe: {', '.join(delta.keys())}"[:80],
                                hypothesis="TPE sample (non-LLM baseline proposer).", risk="medium"))
        return out

    def observe(self, record) -> None:
        pass


def _delta_from_incumbent(inc: EffectiveConfig, full: EffectiveConfig) -> ConfigDelta:
    """Delta that turns the incumbent into `full`. Keys set in the incumbent but unset in `full`
    cannot be expressed as a delta (no 'unset' operation), so they keep the incumbent value."""
    d: dict = {}
    for s in ("server_args", "env", "compilation_config", "additional_config"):
        fi, ff = _flatten(getattr(inc, s)), _flatten(getattr(full, s))
        for k, v in ff.items():
            if fi.get(k, object()) != v:
                set_leaf(d, s, k, v)
    return ConfigDelta(**d)
