"""Measurement statistics (spec §11.3, §11.4). Pure functions."""

from __future__ import annotations

import math
import random
from statistics import mean

from ..models import BenchRun, LogprobOutcome, Measurement, SetOutcome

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


def logprob_compare(ref: LogprobOutcome, other: LogprobOutcome) -> dict:
    """Divergence of `other` from `ref` on the same passages (§11.3).

    nll_increase: mean over all prefill tokens of ref logprob - other logprob (nats/token; > 0 means
    `other` finds the text less likely). prefill_mean_abs: mean |delta| over those tokens.
    decode_mean_abs: mean |delta| of the chosen-token logprobs over the decode tokens both produced
    identically (the common prefix of the two greedy continuations); decode_shared: that prefix's
    share of the reference tokens.
    """
    rp = {x.id: x for x in ref.prefill}
    diffs: list[float] = []
    mismatched = 0
    for x in other.prefill:
        r = rp.get(x.id)
        if r is None:
            continue
        if len(r.logprobs) != len(x.logprobs):
            mismatched += 1  # tokenisation differs: not comparable token by token
            continue
        diffs += [a - b for a, b in zip(r.logprobs, x.logprobs)]
    rd = {x.id: x for x in ref.decode}
    ddiffs: list[float] = []
    shared = total = 0
    for x in other.decode:
        r = rd.get(x.id)
        if r is None:
            continue
        n = 0
        for ta, tb in zip(r.tokens, x.tokens):
            if ta != tb:
                break
            n += 1
        ddiffs += [abs(a - b) for a, b in zip(r.logprobs[:n], x.logprobs[:n])]
        shared += n
        total += len(r.tokens)
    return {"prefill_tokens": len(diffs), "prefill_mismatched_passages": mismatched,
            "nll_increase": sum(diffs) / len(diffs) if diffs else None,
            "prefill_mean_abs": sum(abs(d) for d in diffs) / len(diffs) if diffs else None,
            "decode_tokens_shared": shared,
            "decode_shared": shared / total if total else None,
            "decode_mean_abs": sum(ddiffs) / len(ddiffs) if ddiffs else None,
            "request_errors": other.request_errors}


def logprob_gate(ref: LogprobOutcome, cand: LogprobOutcome, *, stock_repeats: list[LogprobOutcome],
                 max_nll_increase: float, max_decode_delta: float, noise_mult: float,
                 policy: str = "lossless") -> tuple[bool, dict]:
    """Lossless policy: fail if the candidate's prefill NLL increase or decode |delta| exceeds
    max(floor, noise_mult x the largest stock-vs-stock value), or if a probe request failed.
    Lossy policy: recorded, never fails (quantisation moves logprobs by design)."""
    m = logprob_compare(ref, cand)
    noise = [logprob_compare(ref, o) for o in stock_repeats]
    n_nll = max((abs(x["nll_increase"]) for x in noise if x["nll_increase"] is not None), default=0.0)
    n_dec = max((x["decode_mean_abs"] for x in noise if x["decode_mean_abs"] is not None), default=0.0)
    thr_nll = max(max_nll_increase, noise_mult * n_nll)
    thr_dec = max(max_decode_delta, noise_mult * n_dec)
    reasons = []
    if m["request_errors"]:
        reasons.append(f"{m['request_errors']} probe requests failed")
    if m["nll_increase"] is None:
        reasons.append("no comparable prefill tokens")
    elif m["nll_increase"] > thr_nll:
        reasons.append(f"prefill NLL +{m['nll_increase']:.4f} nats/token > {thr_nll:.4f}")
    if m["decode_mean_abs"] is not None and m["decode_mean_abs"] > thr_dec:
        reasons.append(f"decode mean abs delta logprob {m['decode_mean_abs']:.4f} > {thr_dec:.4f}")
    if m["decode_tokens_shared"] == 0 and cand.decode:
        reasons.append("no decode token agrees with stock")
    passed = not reasons or policy == "lossy"
    detail = dict(m, noise_nll=n_nll, noise_decode=n_dec, noise_instances=len(noise),
                  threshold_nll=thr_nll, threshold_decode=thr_dec, reasons=reasons, passed=passed)
    return passed, detail


def cv(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))
    return sd / m if m else 0.0
