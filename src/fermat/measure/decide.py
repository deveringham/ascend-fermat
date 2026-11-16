"""The deterministic keep / reject / inconclusive rule (spec §11.4)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    decision: str  # keep | reject | inconclusive
    reason: str


def decide(*, gain: float, ci: tuple[float, float], min_gain: float, accuracy_passed: bool,
           slo_ok: bool, slo_reason: str = "") -> Decision:
    if not accuracy_passed:
        return Decision("reject", "accuracy gate failed")
    if not slo_ok:
        return Decision("reject", f"slo: {slo_reason}")
    if gain >= min_gain and ci[0] > 0:
        return Decision("keep", f"gain {gain:+.2%} >= min_gain {min_gain:.2%} and CI lower bound {ci[0]:+.2%} > 0")
    if ci[1] < min_gain:
        return Decision("reject", f"CI upper bound {ci[1]:+.2%} < min_gain {min_gain:.2%}")
    return Decision("inconclusive", f"gain {gain:+.2%}, CI [{ci[0]:+.2%}, {ci[1]:+.2%}] vs min_gain {min_gain:.2%}")


def slo_check(p99_tpot_ms: float, p99_ttft_ms: float, *, slo_tpot: float, slo_ttft: float) -> tuple[bool, str]:
    bad = []
    if slo_tpot > 0 and p99_tpot_ms > slo_tpot:
        bad.append(f"p99 TPOT {p99_tpot_ms:.1f} ms > {slo_tpot:g} ms")
    if slo_ttft > 0 and p99_ttft_ms > slo_ttft:
        bad.append(f"p99 TTFT {p99_ttft_ms:.1f} ms > {slo_ttft:g} ms")
    return (not bad), "; ".join(bad)
