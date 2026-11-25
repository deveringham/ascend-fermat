"""KB warm start (spec 2 §7.1): at the first PLAN, re-test the closest past recipe.

Hyperloom's RecipeKB warm-starts a session from the closest past recipe. Here a recipe is a hypothesis, not a
result: its candidates go through REVIEW, GATE, SCREEN and CONFIRM like any other (spec 2 principle 10).
Only `kept` records of the current measurement protocol at match levels 1-3 (same model or family, same
versions) qualify. At most two candidates: the best-matching session's full kept stack, and its single largest
kept change.
"""

from __future__ import annotations

from ..kb import PROTOCOL, protocol_of
from ..models import ConfigDelta
from .base import Proposal

NAME = "kb:recipe"
SECTIONS = ("server_args", "env", "compilation_config", "additional_config")


def _delta(change: dict) -> ConfigDelta:
    return ConfigDelta(**{k: dict(change.get(k) or {}) for k in SECTIONS})


def _merge(deltas: list[ConfigDelta]) -> ConfigDelta:
    out: dict = {k: {} for k in SECTIONS}
    for d in deltas:
        for k in SECTIONS:
            out[k].update(getattr(d, k))
    return ConfigDelta(**out)


def _empty(d: ConfigDelta) -> bool:
    return not any(getattr(d, k) for k in SECTIONS)


def proposals(kb_hits: list[dict], *, max_n: int = 2) -> list[Proposal]:
    kept = [h for h in kb_hits if h.get("outcome") == "kept" and (h.get("_level") or 9) <= 3
            and protocol_of(h) >= PROTOCOL]
    if not kept or max_n <= 0:
        return []
    best = kept[0]  # KB.query order: level, protocol, kept, |gain|
    sid, level = best.get("session_id"), best.get("_level")
    stack = sorted((h for h in kept if h.get("session_id") == sid), key=lambda h: (h.get("created") or "", h["id"]))
    full = _merge([_delta(h.get("change") or {}) for h in stack])
    top = max(stack, key=lambda h: h.get("gain") or 0.0)
    out: list[Proposal] = []
    if not _empty(full):
        gains = ", ".join(f"{h.get('gain', 0):+.1%}" for h in stack)
        out.append(Proposal(delta=full, title=f"KB recipe: kept stack of {sid}"[:80],
                            hypothesis=(f"Session {sid} (KB match level {level}) kept {len(stack)} change(s) "
                                        f"({gains}) on this model or family with the same versions. Re-test the "
                                        f"stack here before exploring.")[:600],
                            predicted_gain_pct=None, risk="low", proposer=NAME))
    single = _delta(top.get("change") or {})
    if len(stack) > 1 and not _empty(single) and single != full:
        out.append(Proposal(delta=single, title=f"KB recipe: largest kept change of {sid}"[:80],
                            hypothesis=(f"{top.get('lesson') or ''} Kept at {top.get('gain', 0):+.1%} in {sid} "
                                        f"(KB match level {level}).").strip()[:600],
                            predicted_gain_pct=None, risk="low", proposer=NAME))
    return out[:max_n]
