"""RandomProposer (spec §12.1): uniform within allowlist bounds, 1-3 keys per candidate, seeded.

Stateless: the RNG is derived from (seed, cycle) on every call, so a resumed
session proposes exactly what an uninterrupted one would.
"""

from __future__ import annotations

import random

from ..models import ConfigDelta
from ..space.allowlist import Allowlist, Entry, gate, materialize
from .base import Proposal, ProposalContext

MAX_TRIES = 50


def sample_value(e: Entry, rng: random.Random, policy: str = "lossless"):
    if e.type == "bool":
        return rng.random() < 0.5
    if e.type == "int":
        lo, hi = int(e.min if e.min is not None else 1), int(e.max if e.max is not None else 1024)
        if hi / max(lo, 1) >= 8:  # log-uniform over wide integer ranges
            import math

            return int(round(math.exp(rng.uniform(math.log(max(lo, 1)), math.log(hi)))))
        return rng.randint(lo, hi)
    if e.type == "float":
        return round(rng.uniform(float(e.min), float(e.max)), 3)
    if e.type == "enum":
        vals = list(e.values) + (list(e.lossy_values) if policy == "lossy" else [])
        return rng.choice(vals)
    if e.type == "int_list":
        hi = int(e.max or 256)
        n = rng.randint(1, min(8, int(e.max_len or 8)))
        return sorted({rng.randint(int(e.min or 1), hi) for _ in range(n)})
    raise ValueError(f"cannot sample type {e.type}")


def set_leaf(delta: dict, section: str, key: str, value) -> None:
    sect = delta.setdefault(section, {})
    if section in ("compilation_config", "additional_config"):
        parts = key.split(".")
        d = sect
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = value
    else:
        sect[key] = value


def sample_delta(allow: Allowlist, rng: random.Random, policy: str, n_keys: int | None = None) -> ConfigDelta:
    entries = [e for e in allow.active() if not (e.lossy and policy != "lossy")]
    n = n_keys or rng.randint(1, 3)
    chosen = rng.sample(entries, min(n, len(entries)))
    d: dict = {}
    for e in chosen:
        set_leaf(d, e.section, e.key, sample_value(e, rng, policy))
    return ConfigDelta(**d)


class RandomProposer:
    name = "random"

    def propose(self, ctx: ProposalContext, k: int) -> list[Proposal]:
        rng = random.Random(f"random|{ctx.seed}|{ctx.cycle}|{len(ctx.history)}")
        out: list[Proposal] = []
        seen = set(ctx.seen_configs)
        for _ in range(k):
            for _try in range(MAX_TRIES):
                delta = sample_delta(ctx.allowlist, rng, ctx.policy)
                eff = materialize(ctx.incumbent, delta)
                if eff.digest() in seen:
                    continue
                reasons, _ = gate(eff, ctx.allowlist, policy=ctx.policy)
                if reasons:
                    continue
                if ctx.is_feasible is not None:
                    ok, _why = ctx.is_feasible(eff)
                    if not ok:
                        continue
                seen.add(eff.digest())
                keys = ", ".join(delta.keys())
                out.append(Proposal(delta=delta, title=f"random: {keys}"[:80],
                                    hypothesis="Uniform random sample within the allowlist (baseline proposer).",
                                    risk="medium"))
                break
        return out

    def observe(self, record) -> None:  # noqa: D401 - stateless
        pass
