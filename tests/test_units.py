"""Unit tests (spec §17.1): models, config, gate, materialisation, feasibility, parsing, stats, digest, KB."""

import json
import math

import pytest

from conftest import FIX, ROOT, make_cfg, model_fixture
from fermat.config import ConfigError, load
from fermat.kb import KB, admissible
from fermat.llm import digest
from fermat.measure.decide import decide, slo_check
from fermat.measure.stats import accuracy_gate, binom_two_sided, gain, instance_ci, logprob_gate, t_quantile
from fermat.models import (CandidateRecord, ChangeSet, ConfigDelta, EffectiveConfig, Measurement, SetOutcome,
                           TrialResult, TrialSpec)
from fermat.space import feasibility as feas
from fermat.space.allowlist import gate, materialize
from fermat_node import accuracy, bench, failure

# ------------------------------------------------------------------ models


def test_models_round_trip():
    cfg = make_cfg()
    from fermat import trials as T

    s = T.confirm_spec(cfg, "s", "t0001", "stock", EffectiveConfig(), "c0001",
                       materialize(ConfigDelta(server_args={"max-num-seqs": 128})))
    assert TrialSpec.model_validate_json(s.model_dump_json()) == s
    ch = ChangeSet(id="c0001", title="t", hypothesis="h", proposer="random", server_args={"max-num-seqs": 64})
    assert ChangeSet.model_validate_json(ch.model_dump_json()) == ch
    assert s.arms[0].order == [0, 3] and s.arms[1].order == [1, 2]


def test_server_args_rendering():
    from fermat import trials as T

    cfg = make_cfg()
    eff = materialize(ConfigDelta(server_args={"enforce-eager": True, "enable-prefix-caching": False,
                                               "max-num-seqs": 64},
                                  compilation_config={"cudagraph_mode": "PIECEWISE"}, env={"TASK_QUEUE_ENABLE": "2"}))
    sc = T.server_config(eff, cfg)
    assert "--enforce-eager" in sc.args and "--no-enable-prefix-caching" in sc.args
    assert sc.args[sc.args.index("--compilation-config") + 1] == '{"cudagraph_mode":"PIECEWISE"}'
    assert sc.env == {"TASK_QUEUE_ENABLE": "2"}
    cmd = T.bench_command(cfg)
    assert "--ignore-eos" in cmd and "{base_url}" in cmd  # fixed workload command


# ------------------------------------------------------------------ config


@pytest.mark.parametrize("path,name,want", [
    ("/home/u/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots/6d84c48581ece794365f2b8e9cfb043c68ade9c5",
     "", "allenai/OLMoE-1B-7B-0924"),
    ("/home/u/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V2-Lite-Chat/snapshots/8586474/", "",
     "deepseek-ai/DeepSeek-V2-Lite-Chat"),
    ("~/models/DeepSeek-V2-Lite-Chat/", "", "DeepSeek-V2-Lite-Chat"),
    ("/any/snapshot/abc123", "OLMoE-1B-7B-0924", "OLMoE-1B-7B-0924"),
])
def test_model_display_name_for_kb(path, name, want):
    # The KB matches records by model name; a snapshot hash would never match across snapshots.
    assert make_cfg(model={"path": path, "name": name}).model.display_name == want


def test_config_validation_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    (tmp_path / ".anode").mkdir()
    (tmp_path / ".anode" / "config").write_text("npus = 0-3\n")
    p = tmp_path / "f.toml"
    base = '[session]\nname = "x"\n[model]\npath = "/m"\n[llm]\nprovider = "fake"\n'
    p.write_text(base)
    assert load(p, tmp_path).session.name == "x"
    for bad in ['[workload]\nmax_model_len = 100\n', '[node]\nnpus = "0-5"\n', '[bogus]\nx = 1\n',
                '[workload]\ntp = 8\n', '[session]\n']:
        p.write_text(base + bad if not bad.startswith("[session]") else bad + 'name = "BAD NAME"\n')
        with pytest.raises(ConfigError):
            load(p, tmp_path)
    p.write_text(base.replace('"fake"', '"anthropic"'))
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        load(p, tmp_path)


def test_example_config_is_valid(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    cfg = load(ROOT / "fermat.toml.example", ROOT)
    assert cfg.workload.max_model_len >= cfg.workload.isl + cfg.workload.osl


# ------------------------------------------------------------------ gate


def test_gate_allows_and_rejects(allowlist):
    ok = materialize(ConfigDelta(server_args={"max-num-seqs": 128}, env={"TASK_QUEUE_ENABLE": "2"},
                                 compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"}))
    assert gate(ok, allowlist) == ([], False)
    cases = {
        "above maximum": ConfigDelta(server_args={"max-num-seqs": 4096}),
        "forbidden": ConfigDelta(server_args={"port": 1}),
        "not in the allowlist": ConfigDelta(env={"LD_PRELOAD": "x"}),
        "not one of": ConfigDelta(compilation_config={"cudagraph_mode": "BOGUS"}),
        "expected bool": ConfigDelta(server_args={"enforce-eager": "yes"}),
        "path": ConfigDelta(env={"TASK_QUEUE_ENABLE": "/etc/passwd"}),
        "characters outside": ConfigDelta(env={"PYTORCH_NPU_ALLOC_CONF": "a;rm -rf"}),
    }
    for needle, delta in cases.items():
        reasons, _ = gate(materialize(delta), allowlist)
        assert any(needle in r for r in reasons), (needle, reasons)


def test_gate_lossy_and_nested(allowlist):
    lossy = materialize(ConfigDelta(server_args={"kv-cache-dtype": "fp8"}))
    reasons, is_lossy = gate(lossy, allowlist, policy="lossless")
    assert is_lossy and any("lossy" in r for r in reasons)
    assert gate(lossy, allowlist, policy="lossy") == ([], True)
    nested_ok = materialize(ConfigDelta(additional_config={"ascend_compilation_config": {"enable_npugraph_ex": False}}))
    assert gate(nested_ok, allowlist)[0] == []
    nested_bad = materialize(ConfigDelta(additional_config={"ascend_compilation_config": {"secret": 1}}))
    assert any("not in the allowlist" in r for r in gate(nested_bad, allowlist)[0])


def test_materialize_chain_and_dedupe():
    a = ConfigDelta(server_args={"max-num-seqs": 128}, additional_config={"x": {"a": 1}})
    b = ConfigDelta(server_args={"max-num-seqs": 64}, additional_config={"x": {"b": 2}})
    eff = materialize(a, b)
    assert eff.server_args == {"max-num-seqs": 64} and eff.additional_config == {"x": {"a": 1, "b": 2}}
    same = materialize(ConfigDelta(server_args={"max-num-seqs": 64}, additional_config={"x": {"b": 2, "a": 1}}))
    assert eff.digest() == same.digest()


def test_harvest_disables_missing_keys(allowlist, harvest):
    h = json.loads(json.dumps(harvest))
    h["serve_options"]["options"] = [o for o in h["serve_options"]["options"] if "--async-scheduling" not in o["option_strings"]]
    warns = allowlist.apply_harvest(h)
    assert any("async-scheduling" in w for w in warns)
    assert allowlist.get("server_args", "async-scheduling") is None


def test_allowlist_matches_installed_version(allowlist, harvest):
    assert allowlist.apply_harvest(harvest) == []


# ------------------------------------------------------------------ feasibility


@pytest.mark.parametrize("name,tp,ok,formula", [
    ("olmoe-1b-7b", 1, True, "standard"), ("deepseek-v2-lite-chat", 1, True, "mla"),
    ("qwen3.6-35b-a3b", 1, False, "full-attention"), ("qwen3.6-35b-a3b", 2, True, "full-attention")])
def test_feasibility_models(name, tp, ok, formula):
    m = model_fixture(name)
    f = feas.check(EffectiveConfig(server_args={"tensor-parallel-size": tp}), model_cfg=m["config"],
                   weights_bytes=m["safetensors_bytes"], isl=1024, osl=256, concurrency=32, default_tp=1, n_npus=4)
    assert f.feasible is ok and formula in f.estimates["kv_formula"]


def test_feasibility_rules():
    m = model_fixture("olmoe-1b-7b")
    kw = dict(model_cfg=m["config"], weights_bytes=m["safetensors_bytes"], isl=1024, osl=256, concurrency=32,
              default_tp=1, n_npus=4)
    f = feas.check(EffectiveConfig(server_args={"max-num-seqs": 16},
                                   compilation_config={"cudagraph_capture_sizes": [8, 32]}), **kw)
    assert not f.feasible and any("exceed max-num-seqs" in r for r in f.reasons)
    assert any("throttles" in w for w in f.warnings)
    f = feas.check(EffectiveConfig(server_args={"enable-expert-parallel": True}), **kw)
    assert not f.feasible
    f = feas.check(EffectiveConfig(server_args={"tensor-parallel-size": 8}), **kw)
    assert not f.feasible
    # measured on the node: level-2 task queue fails inside NPU graph capture (stock graph mode)
    f = feas.check(EffectiveConfig(env={"TASK_QUEUE_ENABLE": "2"}), **kw)
    assert not f.feasible and any("graph capture" in r for r in f.reasons)
    assert feas.check(EffectiveConfig(env={"TASK_QUEUE_ENABLE": "2"}, server_args={"enforce-eager": True}),
                      **kw).feasible
    assert feas.check(EffectiveConfig(env={"TASK_QUEUE_ENABLE": "2"},
                                      compilation_config={"cudagraph_mode": "NONE"}), **kw).feasible
    assert feas.check(EffectiveConfig(env={"TASK_QUEUE_ENABLE": "1"}), **kw).feasible


# ------------------------------------------------------------------ node-side parsing


def test_bench_result_parsing_real_fixture():
    doc = json.loads((FIX / "bench_result_vllm0230.json").read_text())
    p = bench.parse_result(doc)
    assert p["completed"] == 128 and p["failed"] == 0
    assert p["p50_tpot_ms"] == doc["median_tpot_ms"] and p["output_throughput"] > 1000
    rendered = bench.render(["vllm", "bench", "--base-url", "{base_url}", "--x", "{nope}"], base_url="http://h:1")
    assert rendered[3] == "http://h:1" and rendered[5] == "{nope}"


@pytest.mark.parametrize("text,ans", [
    ("so 3+4 = 7\n#### 7", 7.0), ("#### $1,234.50", 1234.5), ("the answer is 12 then 15", 15.0),
    ("#### -3", -3.0), ("no number", None), ("#### 42\nQuestion: next 99", 42.0)])
def test_gsm8k_extraction(text, ans):
    assert accuracy.extract_answer(text) == ans


# One case per captured node log (tests/fixtures/logs/); see the comments in fermat_node/failure.py.
@pytest.mark.parametrize("fixture,hint,infra,decided_by", [
    ("devices_busy_free_memory.log", "devices_busy", True, "Free memory on device (4.31/60.96 GiB)"),
    # a colleague took our device between two server instances of a confirm trial (olmoe-smoke, t0009)
    ("devices_busy_olmoe_trial.log", "devices_busy", True, "Free memory on device (30.58/60.96 GiB)"),
    ("env_libatb_missing.log", "env_broken", True, "OSError: libatb.so: cannot open shared object file"),
    ("env_libopapi_missing.log", "env_broken", True, "not in libopapi.so"),
    ("missing_acl_pythonpath.log", "env_broken", True, "No module named 'acl'"),
    ("oom_npu_alloc.log", "oom", False, "NPU out of memory. Tried to allocate 258.00 MiB"),
    ("graph_capture_task_queue_2.log", "graph_capture", False, "capture_begin("),
    # scripts/probe_failures.py on OLMoE, 2026-11-17 (runs/probe-failures-20261117T181754)
    ("unsupported_arg_unknown_flag.log", "unsupported_arg", False, "unrecognized arguments: --no-such-flag"),
    ("unsupported_arg_invalid_choice.log", "unsupported_arg", False, "argument --kv-cache-dtype: invalid choice"),
    ("config_error_batched_tokens.log", "config_error", False,
     "Value error, max_num_batched_tokens (1024) is smaller than max_model_len (2048)"),
    ("config_error_static_kernel.log", "config_error", False,
     "Assertion failed, Static kernel generation requires npugraph_ex"),
    ("oom_no_kv_cache_room.log", "oom", False, "No available memory for the cache blocks"),
    # the start-up free-memory check on an idle device (60.6 of 60.96 GiB free): the candidate asked too much
    ("oom_util_above_idle_free.log", "oom", False, "Free memory on device (60.6/60.96 GiB)"),
    # another process listening on the job's port (runs/probe-failures-20261118T120122)
    ("port_busy_address_in_use.log", "port_busy", True, "OSError: [Errno 98] Address already in use"),
])
def test_failure_classifier_on_node_logs(fixture, hint, infra, decided_by):
    log = (FIX / "logs" / fixture).read_text(encoding="utf-8", errors="replace")
    got, line = failure.diagnose(log)
    assert got == hint and failure.classify(log) == hint
    assert failure.is_infra(got) is infra
    assert decided_by in line


def test_failure_classifier_ignores_healthy_startup_noise():
    # A healthy stock start-up logs Triton import ERRORs and "Free memory on device (60.6/60.96 GiB)
    # on startup" (INFO).
    log = (FIX / "logs" / "ok_stock_olmoe_startup.log").read_text(encoding="utf-8", errors="replace")
    assert "Free memory on device" in log and "Failed to import Triton kernels" in log
    assert failure.diagnose(log) == ("crash", None)
    # Multi-process (TP) workers log "ImportError: libtorch_cuda.so: cannot open shared object file"
    # as a WARNING on every Ascend start-up; it is not an environment failure.
    tp_log = (FIX / "logs" / "env_libopapi_missing.log").read_text(encoding="utf-8", errors="replace")
    warnings = "\n".join(ln for ln in tp_log.splitlines() if "libtorch_cuda.so" in ln)
    assert "WARNING" in warnings and "cannot open shared object file" in warnings
    assert failure.diagnose(warnings) == ("crash", None)


def test_failure_free_memory_check_blames_candidate_only_on_an_idle_device():
    msg = ("ValueError: Free memory on device ({free}/60.96 GiB) on startup is less than desired GPU memory "
           "utilization ({util}, {want} GiB). Decrease GPU memory utilization or reduce GPU memory used by "
           "other processes.")
    # someone else holds ~22 GiB: the node's fault, whatever the candidate asked for
    assert failure.classify(msg.format(free="38.70", util="0.92", want="56.08")) == "devices_busy"
    # an idle device (0.994 free) that still cannot satisfy the request: the candidate asked for too much
    assert failure.classify(msg.format(free="60.60", util="0.999", want="60.90")) == "oom"
    assert not failure.is_infra("oom") and not failure.is_infra("crash")


# ------------------------------------------------------------------ statistics


def test_mcnemar_hand_computed():
    assert binom_two_sided(0, 0) == 1.0
    assert math.isclose(binom_two_sided(0, 5), 2 / 32)
    assert math.isclose(binom_two_sided(1, 10), 22 / 1024)
    assert math.isclose(binom_two_sided(5, 10), 1.0)


def _so(correct, ids=None):
    ids = ids or [f"q{i}" for i in range(len(correct))]
    return SetOutcome(name="proxy", n=len(correct), ids=ids, correct=correct,
                      accuracy=100 * sum(correct) / len(correct))


def test_accuracy_gate_cases():
    stock = _so([1] * 60 + [0] * 40)
    ok, d = accuracy_gate(stock, _so([1] * 60 + [0] * 40), max_drop_points=2.0)
    assert ok and d["b"] == 0
    # 3 lost of 100 -> 3 points > 2
    ok, d = accuracy_gate(stock, _so([0] * 3 + [1] * 57 + [0] * 40), max_drop_points=2.0)
    assert not ok and d["drop_points"] == 3.0
    # drop within threshold but significant (b=8, c=7 -> drop 1 point, not significant) -> pass
    cand = [0] * 8 + [1] * 52 + [1] * 7 + [0] * 33
    ok, d = accuracy_gate(stock, _so(cand), max_drop_points=2.0)
    assert ok and (d["b"], d["c"]) == (8, 7)
    # b=6, c=0 on N=400 -> 1.5 points but p = 2/64 < 0.05 -> fail under lossless, pass under lossy
    stock4 = _so([1] * 200 + [0] * 200)
    cand4 = _so([0] * 6 + [1] * 194 + [0] * 200)
    assert not accuracy_gate(stock4, cand4, max_drop_points=2.0)[0]
    assert accuracy_gate(stock4, cand4, max_drop_points=2.0, policy="lossy")[0]


def _lp(shift=0.0, noise=0.0, seed=0, decode_break=None, errors=0):
    """A LogprobOutcome over 8 passages x 50 tokens and 8 decodes x 16 tokens."""
    import random

    from fermat.models import LogprobOutcome
    rnd = random.Random(seed)
    base = random.Random(42)
    pre = []
    for p in range(8):
        lps = [-base.uniform(0.1, 4.0) for _ in range(50)]
        pre.append({"id": f"p{p}", "tokens": 51, "logprobs": [x + shift + rnd.uniform(-noise, noise) for x in lps]})
    dec = []
    for p in range(8):
        toks = [f" t{p}-{i}" for i in range(16)]
        if decode_break is not None:
            toks = toks[:decode_break] + [" other"] * (16 - decode_break)
        lps = [-base.uniform(0.1, 2.0) for _ in range(16)]
        dec.append({"id": f"p{p}", "tokens": toks, "logprobs": [x + shift + rnd.uniform(-noise, noise) for x in lps]})
    return LogprobOutcome.model_validate({"prefill": pre, "decode": dec, "request_errors": errors})


def test_logprob_gate_cases():
    ref = _lp()
    reps = [_lp(noise=0.002, seed=1), _lp(noise=0.002, seed=2)]
    kw = dict(stock_repeats=reps, max_nll_increase=0.02, max_decode_delta=0.10, noise_mult=3.0)
    ok, d = logprob_gate(ref, _lp(noise=0.005, seed=3), **kw)  # numerics: small symmetric noise
    assert ok and d["decode_shared"] == 1.0 and d["noise_instances"] == 2 and d["threshold_nll"] == 0.02
    ok, d = logprob_gate(ref, _lp(shift=-0.05, seed=4), **kw)  # candidate finds text less likely
    assert not ok and d["nll_increase"] > 0.04 and any("prefill NLL" in r for r in d["reasons"])
    assert logprob_gate(ref, _lp(shift=-0.05, seed=4), **kw, policy="lossy")[0]  # recorded only
    ok, d = logprob_gate(ref, _lp(shift=0.05, seed=5), **kw)  # more likely: not a loss, but decode moved
    assert d["nll_increase"] < 0 and not any("prefill" in r for r in d["reasons"])
    ok, d = logprob_gate(ref, _lp(decode_break=0), **kw)  # decode diverges at once everywhere
    assert not ok and d["decode_shared"] == 0 and "no decode token agrees with stock" in d["reasons"]
    ok, d = logprob_gate(ref, _lp(decode_break=4), **kw)  # diverging later is legitimate
    assert ok and d["decode_shared"] == 0.25
    assert not logprob_gate(ref, _lp(errors=1), **kw)[0]
    # noisy stock widens the thresholds: 3 x stock-vs-stock
    noisy = [_lp(shift=-0.01, seed=6)]
    ok, d = logprob_gate(ref, _lp(shift=-0.025, seed=7), **dict(kw, stock_repeats=noisy))
    assert ok and abs(d["threshold_nll"] - 0.03) < 1e-9


@pytest.mark.parametrize("df,q", [(1, 12.706), (2, 4.303), (4, 2.776), (10, 2.228), (30, 2.042), (200, 1.972)])
def test_t_quantile(df, q):
    assert abs(t_quantile(0.975, df) - q) < 2e-3


def test_instance_ci_dsv2_stock_vs_stock():
    """dsv2lite-rnd-eq t0008 (explicit stock cudagraph_mode vs stock, 2026-11-20): the bootstrap gave
    [-1.83%, -0.86%]; with the trial's own 2 degrees of freedom the CI includes 0."""
    a, b = [1020.95, 1013.40], [1002.25, 1004.65]
    lo, hi = instance_ci(a, b, prior_cv=0.005, prior_df=0)
    assert -0.035 < lo < -0.025 and 0.0 < hi < 0.006
    g = gain(sum(a) / 2, sum(b) / 2)
    assert lo < g < hi


def test_instance_ci_pooling_and_prior():
    a, b = [100.0, 101.0], [104.0, 105.5]
    alone = instance_ci(a, b, prior_cv=0.005, prior_df=0)
    pooled = instance_ci(a, b, pool=(10 * 0.005 ** 2, 10), prior_cv=0.005, prior_df=0)
    prior = instance_ci(a, b, prior_cv=0.005, prior_df=10)
    assert pooled == prior  # a pool of 10 df at cv 0.005 is the same evidence as the prior
    assert alone[1] - alone[0] > pooled[1] - pooled[0] > 0  # more degrees of freedom: narrower
    assert pooled[0] > 0  # +4.5% with cv 0.5%: clearly positive
    assert instance_ci([100.0], [101.0], prior_cv=0.005, prior_df=0) == (float("-inf"), float("inf"))
    lo, hi = instance_ci([100.0], [101.0], prior_cv=0.005, prior_df=4)  # one instance per arm: prior only
    assert lo < 0.01 < hi


def test_bench_seeds_distinct_and_paired():
    from fermat import trials as T
    warm, seeds = T.bench_seeds(7, [8, 32], 3)
    assert seeds == [7, 8, 9, 10, 11, 12] and warm not in seeds
    cfg = make_cfg(measure={"benches_per_server": 2})
    spec = T.confirm_spec(cfg, "s", "t0001", "stock", EffectiveConfig(), "c0001", EffectiveConfig())
    bp = spec.bench_plan
    assert "{seed}" in bp.command and len(set(bp.bench_seeds + [bp.warmup_seed])) == 3


@pytest.mark.parametrize("g,ci,acc,slo,expect", [
    (0.05, (0.01, 0.09), True, True, "keep"),
    (0.05, (-0.01, 0.09), True, True, "inconclusive"),
    (0.01, (-0.01, 0.025), True, True, "reject"),
    (0.02, (0.01, 0.035), True, True, "inconclusive"),  # gain < min_gain but CI not below
    (0.08, (0.05, 0.11), False, True, "reject"),
    (0.08, (0.05, 0.11), True, False, "reject"),
])
def test_decide_table(g, ci, acc, slo, expect):
    assert decide(gain=g, ci=ci, min_gain=0.03, accuracy_passed=acc, slo_ok=slo).decision == expect


def test_slo_check():
    assert slo_check(50, 300, slo_tpot=0, slo_ttft=0) == (True, "")
    ok, why = slo_check(50, 300, slo_tpot=40, slo_ttft=0)
    assert not ok and "TPOT" in why


# ------------------------------------------------------------------ digest


def _cand(i: int) -> CandidateRecord:
    ch = ChangeSet(id=f"c{i:04d}", title=f"idea {i}", hypothesis="h" * 100, proposer="random",
                   server_args={"max-num-seqs": 8 + i})
    return CandidateRecord(change=ch, cycle=i, stage="decided", screen_gain=0.01, decision="reject")


def test_digest_truncation_order_and_bound():
    cfg = make_cfg()
    m = Measurement(metric="output_throughput_per_npu", mean=1000, instance_means=[1000])
    kw = dict(cfg=cfg, versions={"vllm": "0.23.0"}, stock=m, stock_accuracy={"proxy": 60.0}, incumbent_id="c0001",
              incumbent=EffectiveConfig(server_args={"max-num-seqs": 9}), incumbent_measurement=m,
              cumulative_gain=0.05, budget_remaining={"npu_hours": 3}, feasibility=None, profile_summary=None,
              rejection_reasons=["c0099: REJECTION-MARKER"], lessons=[{"cid": "c1", "cycle": 1, "lesson": "L" * 50,
                                                                      "confidence": "low"}] * 20,
              kb_hits=[])
    hist = [_cand(i) for i in range(1, 200)]
    full = digest.build(history=hist, max_chars=10**7, **kw)
    small = digest.build(history=hist, max_chars=8000, **kw)
    assert len(small) <= 8000 < len(full)
    assert "REJECTION-MARKER" in small and "Incumbent" in small and "Stock" in small
    assert "c0199" in small and "| c0001 |" not in small  # oldest rows dropped first
    assert digest.build(history=hist, max_chars=8000, **kw) == small  # deterministic
    banded = digest.build(history=hist[:3], max_chars=10**7, screen_band=0.024, **kw)
    assert "+1.0% (±2.4%)" in banded and "A/A study" in banded  # spec 2 §5.4
    assert "(±" not in digest.build(history=hist[:3], max_chars=10**7, **kw)


# ------------------------------------------------------------------ KB


def test_kb_admission_and_levels(tmp_path):
    ch = ChangeSet(id="c1", title="t", hypothesis="h", proposer="random", server_args={"max-num-seqs": 64})
    assert admissible(CandidateRecord(change=ch, cycle=1, confirm_trial="t1", decision="reject"))
    assert not admissible(CandidateRecord(change=ch, cycle=1, screen_gain=0.05))
    assert not admissible(CandidateRecord(change=ch, cycle=1, failure_class="infra_failed", confirm_trial="t1",
                                          decision="reject"))
    assert admissible(CandidateRecord(change=ch, cycle=1, failure_class="server_failed", failure_hint="oom"))
    assert not admissible(CandidateRecord(change=ch, cycle=1, failure_class="server_failed", failure_hint="crash"))
    v = {"cann": "9.1.0", "vllm_ascend": "0.23.0", "vllm": "0.23.0", "torch_npu": "2.10.0"}
    wl = {"isl": 1024, "osl": 256, "concurrency": 32, "tp": 1}
    recs = [
        {"id": "a", "model": {"name": "M", "family": "f"}, "workload": wl, "versions": v, "outcome": "rejected", "gain": 0.01},
        {"id": "b", "model": {"name": "M", "family": "f"}, "workload": {**wl, "concurrency": 64}, "versions": v,
         "outcome": "kept", "gain": 0.05},
        {"id": "c", "model": {"name": "N", "family": "f"}, "workload": wl, "versions": v, "outcome": "kept", "gain": 0.2},
        {"id": "d", "model": {"name": "N", "family": "f"}, "workload": wl, "versions": {**v, "cann": "8"},
         "outcome": "kept", "gain": 0.3},
        {"id": "e", "model": {"name": "Z", "family": "g"}, "workload": wl, "versions": v, "outcome": "kept", "gain": 0.9},
    ]
    kb = KB(tmp_path / "kb.jsonl")
    assert kb.append(recs) == 5 and kb.append(recs) == 0
    hits = kb.query(model="M", family="f", workload=wl, versions=v)
    assert [h["id"] for h in hits] == ["a", "b", "c", "d"]
    assert [h["_level"] for h in hits] == [1, 2, 3, 4]


def test_kb_protocol_ranking_and_marking(tmp_path):
    """Spec 2 §5.2: protocol-1 records (cached-prompt workload) rank below protocol-2 ones at the same level."""
    wl = {"isl": 1024, "osl": 256, "concurrency": 32, "tp": 1}
    base = {"model": {"name": "M", "family": "f"}, "workload": wl, "versions": {}}
    kb = KB(tmp_path / "kb.jsonl")
    kb.append([dict(base, id="old", outcome="kept", gain=0.3), dict(base, id="new", outcome="rejected", gain=0.0,
                                                                     protocol=2)])
    assert [h["id"] for h in kb.query(model="M")] == ["new", "old"]
    assert kb.mark_protocol() == 1 and kb.mark_protocol() == 0
    assert {r["id"]: r["protocol"] for r in kb.all()} == {"old": 1, "new": 2}
    cfg = make_cfg()
    m = Measurement(metric="output_throughput_per_npu", mean=1000, instance_means=[1000])
    text = digest.build(cfg=cfg, versions={}, stock=m, stock_accuracy=None, incumbent_id=None,
                        incumbent=EffectiveConfig(), incumbent_measurement=m, cumulative_gain=0.0,
                        budget_remaining={}, feasibility=None, profile_summary=None, rejection_reasons=[],
                        lessons=[], kb_hits=kb.query(model="M"), history=[], max_chars=10**6)
    old_line = next(ln for ln in text.splitlines() if "kept" in ln and "gain 0.3" in ln)
    assert "protocol 1: cached-prompt workload" in old_line
    assert "protocol 1" not in next(ln for ln in text.splitlines() if "rejected" in ln and "gain 0.0" in ln)


def test_trial_result_parses_driver_output(tmp_path):
    # the stdlib driver writes plain dicts; the coordinator must parse them
    doc = {"trial_id": "t1", "status": "ok", "attempt": 0, "arms": [
        {"arm": "stock", "status": "ok", "startup_s": [90.0], "failure_hint": None, "log_excerpt": None,
         "accuracy": {"sets": {}, "ref_outputs": None, "degenerate": False, "degenerate_reason": None,
                      "api": "completions"}}],
        "benches": [], "devices": [2], "npus_start": None, "npus_end": None, "foreign_processes_seen": False,
        "versions": {}, "started": "", "ended": "", "complete": True, "infra_reason": None}
    r = TrialResult.model_validate(doc)
    assert r.arm("stock").accuracy.api == "completions"


def test_job_command_quoting():
    from fermat.executor.base import JobRequest, job_command

    cmd = job_command(JobRequest(name="x", argv=["~/venv/bin/python", "-m", "m", "a b", "$(rm -rf /)"]))
    assert cmd.startswith('export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"; ')
    assert '"$HOME"/venv/bin/python' in cmd and "'a b'" in cmd and "'$(rm -rf /)'" in cmd


def test_hellaswag_scoring_counts_only_the_choice_tokens_and_normalises_by_length():
    import re

    class Stub:
        def score(self, prompt):
            toks = [m.group(0) for m in re.finditer(r"\s*\S+", prompt)]
            offs = [m.start() for m in re.finditer(r"\s*\S+", prompt)]
            ctx_end = prompt.index("|") + 1
            # context tokens are very unlikely: they must not decide; "good" words are likely
            lps = [None] + [(-9.0 if off < ctx_end else (-0.2 if "good" in t else -1.5)) for t, off in zip(toks[1:], offs[1:])]
            return toks, lps, offs

    rows = [{"id": "h1", "context": "Some context |", "choices": ["bad", "good good good good", "bad bad", "x"],
             "label": 1},
            {"id": "h2", "context": "Other |", "choices": ["bad bad bad bad bad", "bad", "good", "bad bad"],
             "label": 0}]
    out = accuracy.run_choices(Stub(), rows, name="proxy", concurrency=2)
    assert out["correct"] == [1, 0] and out["request_errors"] == 0 and out["accuracy"] == 50.0


def test_vendored_accuracy_data():
    from fermat import cli
    for sub in cli.DATA_DIRS:
        ok, label, why = cli._manifest_ok(ROOT / "data" / sub)
        assert ok, (label, why)
    hs = {n: [json.loads(x) for x in (ROOT / "data" / "hellaswag" / f"{n}.jsonl").read_text().splitlines()]
          for n in ("proxy", "heldout")}
    assert len(hs["proxy"]) == 200 and len(hs["heldout"]) == 800
    assert not {r["id"] for r in hs["proxy"]} & {r["id"] for r in hs["heldout"]}
    assert all(len(r["choices"]) == 4 and 0 <= r["label"] < 4 and r["context"] == r["context"].strip()
               for r in hs["proxy"] + hs["heldout"])
    ps = [json.loads(x) for x in (ROOT / "data" / "passages" / "passages.jsonl").read_text().splitlines()]
    assert len(ps) == 64 and all(p["text"].startswith(p["prefix"]) and 100 < len(p["prefix"]) <= 300 for p in ps)


def test_start_refuses_a_budget_that_stops_before_the_first_trial():
    from fermat import cli
    from fermat import trials as T

    base, final = (s / 3600 for s in T.startup_npu_seconds(make_cfg()))
    assert base > 0 and final > 0
    with pytest.raises(SystemExit, match="FINALIZE reserve"):
        cli.check_startup_budget(make_cfg(budget={"npu_hours": round(base + final - 0.05, 2)}))
    cli.check_startup_budget(make_cfg(budget={"npu_hours": round(base + final + 0.05, 2)}))


def test_outbox_names_carry_the_session_id():
    # two coordinators in one checkout (two sessions, or a session and `fermat noise`) reuse trial ids
    from fermat import trials as T
    from fermat.models import EffectiveConfig

    cfg = make_cfg()
    a = T.screen_spec(cfg, "dsv2-llm-20261119T130000", "t0001", "c", EffectiveConfig())
    b = T.screen_spec(cfg, "dsv2-rnd-20261119T130000", "t0001", "c", EffectiveConfig())
    assert T.outbox_rel(a) != T.outbox_rel(b)
    assert T.outbox_rel(a.model_copy(update={"attempt": 1})).endswith("-t0001-a1.json")


def test_recipe_proposals_filtering():
    from fermat.proposers import recipe
    ch = {"server_args": {}, "env": {"A": "1"}, "compilation_config": {}, "additional_config": {}}
    hit = {"id": "x", "session_id": "s", "outcome": "kept", "_level": 2, "protocol": 2, "gain": 0.04, "change": ch}
    assert [p.title for p in recipe.proposals([hit])] == ["KB recipe: kept stack of s"]  # one change: no single
    assert recipe.proposals([dict(hit, _level=4)]) == []  # family without matching versions
    assert recipe.proposals([dict(hit, protocol=1)]) == [] and recipe.proposals([dict(hit, outcome="rejected")]) == []
    assert recipe.proposals([hit], max_n=0) == []


# ------------------------------------------------------------------ profile summary (spec 2 §6.2)


def _profile_tree(tmp_path, files=("op_statistic.csv", "kernel_details.csv", "step_trace_time.csv"), done=True):
    import shutil
    d = tmp_path / "prof" / "dp0_pp0_tp0_rank0_1_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
    d.mkdir(parents=True)
    for f in files:
        shutil.copy(FIX / "profiles" / "olmoe-graph" / f, d / f)
    if done:
        (d / "analyse.done").write_text("")
    return tmp_path / "prof"


def test_profile_summary_real_olmoe_capture(tmp_path):
    from fermat_node import profile
    s = profile.summarize(str(_profile_tree(tmp_path)))
    assert s["warnings"] == [] and s["ranks"] == 1
    top = {a["op_type"]: a for a in s["top_ops"]}
    assert s["top_ops"][0]["op_type"] == "GroupedMatmul" and top["GroupedMatmul"]["core"] == "MIX_AIC"
    assert abs(top["GroupedMatmul"]["share"] - 0.49413) < 5e-4  # op_statistic.csv Ratio(%) 49.413
    assert abs(top["FusedInferAttentionScore"]["share"] - 0.18216) < 5e-4
    assert top["GroupedMatmul"]["shapes"] and top["GroupedMatmul"]["shapes"][0]["total_us"] > 0
    assert 0.9 < s["coverage"] <= 1.0
    assert abs(s["step"]["compute_us"] - 1299779.141) < 1 and abs(s["step"]["free_us"] - 705813.03) < 1
    assert 0.7 < s["graph_share"] < 1.0  # most decode kernels of the slice ran in captured graphs
    text = profile.render(s)
    assert "| GroupedMatmul | MIX_AIC | 49.4% |" in text and "idle 35%" in text


def test_profile_summary_columns_match_full_header():
    """The trimmed fixture keeps the parser's columns; the full header proves they exist in the real file."""
    from fermat_node import profile
    hdr = (FIX / "profiles" / "olmoe-graph" / "kernel_details.header.csv").read_text().strip().split(",")
    for c in (profile.K_TYPE, profile.K_NAME, profile.K_CORE, profile.K_DUR, profile.K_SHAPES, profile.K_DTYPES,
              profile.K_MODEL):
        assert c in hdr


def test_profile_summary_missing_pieces_warn(tmp_path):
    from fermat_node import profile
    s = profile.summarize(str(_profile_tree(tmp_path, files=("op_statistic.csv",), done=False)))
    assert s["top_ops"] and s["step"] is None and s["graph_share"] is None
    assert any("analyse.done" in w for w in s["warnings"]) and any("kernel_details" in w for w in s["warnings"])
    empty = profile.summarize(str(tmp_path / "nothing"))
    assert empty["top_ops"] == [] and "no ASCEND_PROFILER_OUTPUT" in empty["warnings"][0]
    assert profile.render(empty).startswith("(no profile")
