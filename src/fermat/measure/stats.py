"""Measurement statistics (spec §11.3, §11.4). Pure functions."""

from __future__ import annotations

import math
import random
from statistics import mean

from ..models import BenchRun, Measurement, SetOutcome

PER_NPU = {"output_throughput_per_npu": "output_throughput",
           "total_token_throughput_per_npu": "total_token_throughput"}


def metric_value(b: BenchRun, metric: str, devices: int) -> float:
    if metric in PER_NPU:
        return getattr(b, PER_NPU[metric]) / max(1, devices)
    return getattr(b, metric)


def measure(benches: list[BenchRun], arm: str, metric: str, devices: int) -> Measurement | None:
    bs = [b for b in benches if b.arm == arm]
    if not bs:
        return None
    by_inst: dict[int, list[float]] = {}
    for b in bs:
        by_inst.setdefault(b.server_instance, []).append(metric_value(b, metric, devices))
    return Measurement(
        metric=metric, mean=mean(metric_value(b, metric, devices) for b in bs),
        instance_means=[mean(v) for _, v in sorted(by_inst.items())],
        p99_tpot_ms=mean(b.p99_tpot_ms for b in bs), p99_ttft_ms=mean(b.p99_ttft_ms for b in bs),
        output_throughput=mean(b.output_throughput for b in bs), n_benches=len(bs))


def gain(a: float, b: float) -> float:
    return b / a - 1.0 if a > 0 else float("nan")


def bootstrap_ci(a_inst: list[float], b_inst: list[float], *, n: int = 2000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    """95% CI of mean(B)/mean(A) - 1, resampling server instances within each arm."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        ra = [rng.choice(a_inst) for _ in a_inst]
        rb = [rng.choice(b_inst) for _ in b_inst]
        vals.append(mean(rb) / mean(ra) - 1.0)
    vals.sort()
    lo = vals[int(math.floor((1 - level) / 2 * n))]
    hi = vals[min(n - 1, int(math.ceil((1 + level) / 2 * n)) - 1)]
    return lo, hi


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value for k successes of n at p = 0.5 (McNemar exact)."""
    if n == 0:
        return 1.0
    pk = math.comb(n, k) / 2**n
    p = sum(math.comb(n, i) / 2**n for i in range(n + 1) if math.comb(n, i) / 2**n <= pk * (1 + 1e-9))
    return min(1.0, p)


def accuracy_gate(stock: SetOutcome, cand: SetOutcome, *, max_drop_points: float,
                  policy: str = "lossless") -> tuple[bool, dict]:
    """Compare per-question correctness against the stock baseline (§11.3)."""
    s = dict(zip(stock.ids, stock.correct))
    pairs = [(s[i], c) for i, c in zip(cand.ids, cand.correct) if i in s]
    n = len(pairs)
    b = sum(1 for x, y in pairs if x == 1 and y == 0)  # stock right, candidate wrong
    c = sum(1 for x, y in pairs if x == 0 and y == 1)
    drop = 100.0 * (b - c) / n if n else 0.0
    p = binom_two_sided(min(b, c), b + c) if b + c else 1.0
    passed = drop <= max_drop_points
    if policy == "lossless" and b > c and p < 0.05:
        passed = False
    detail = {"n": n, "b": b, "c": c, "drop_points": drop, "p_value": p,
              "stock_accuracy": stock.accuracy, "candidate_accuracy": cand.accuracy, "passed": passed}
    if n < len(cand.ids):
        detail["unmatched"] = len(cand.ids) - n
    return passed, detail


def cv(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))
    return sd / m if m else 0.0
