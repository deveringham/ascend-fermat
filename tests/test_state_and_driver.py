"""State store, resume reconciliation with a scripted executor, and the node trial driver with fake vLLM."""

import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import FIX, ROOT, make_cfg, open_synthetic
from fermat import trials as T
from fermat.executor.base import JobStatus
from fermat.executor.fake import FakeExecutor
from fermat.models import ConfigDelta, EffectiveConfig, TrialRecord
from fermat.space.allowlist import materialize
from fermat.state import SessionState, SessionStore, atomic_write


def test_atomic_write_leaves_no_partial(tmp_path, monkeypatch):
    p = tmp_path / "state.json"
    atomic_write(p, "old")
    real_replace = os.replace

    def boom(a, b):
        raise OSError("crash during rename")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        atomic_write(p, "new")
    monkeypatch.setattr(os, "replace", real_replace)
    assert p.read_text() == "old"


def test_stop_marker_survives_state_writes(tmp_path):
    store = SessionStore(tmp_path / "s")
    st = SessionState(session_id="s", name="s")
    store.create(st, "x", "h")
    store.request_stop()
    store.save_state(st)  # the running coordinator rewrites state.json
    assert store.load_state().stop_requested


class ScriptedExecutor(FakeExecutor):
    """FakeExecutor whose job outcomes can be overridden per job name."""

    def __init__(self, *a, outcomes=None, **kw):
        super().__init__(*a, **kw)
        self.outcomes = outcomes or {}

    def status(self, h):
        st = super().status(h)
        o = self.outcomes.get(h.name)
        if st is not None and o and st.finished:
            return JobStatus(state=o, exit=None, started=st.started, ended=st.ended, npus=st.npus)
        return st


@pytest.mark.parametrize("state", ["lost", "stopped", "timeout"])
def test_reconcile_lost_or_stopped_is_infra_and_resubmitted(workdir, harvest, state):
    cfg = make_cfg(budget={"max_cycles": 1, "npu_hours": 20.0})
    ex = ScriptedExecutor(code_root=workdir, data_root=workdir, seed=1)
    c, _ = open_synthetic(cfg, workdir, harvest, executor=ex)
    sid = c.state.session_id
    ex.outcomes[f"{sid}-t0001"] = state  # the baseline's first attempt
    st = c.run()
    rec = c.store.load_trial("t0001")
    assert rec.infra_attempts == 1 and rec.spec.attempt == 1 and rec.classification == "ok"
    assert f"{sid}-t0001-r1" in ex.submissions
    assert st.stock is not None


class ForeignOnceExecutor(FakeExecutor):
    """FakeExecutor whose named jobs end infra_failed with a foreign process on their device."""

    def __init__(self, *a, foreign_jobs=(), **kw):
        super().__init__(*a, **kw)
        self.foreign_jobs = set(foreign_jobs)

    def _simulate(self, spec, name, j):
        r = super()._simulate(spec, name, j)
        if name in self.foreign_jobs:
            r.update(status="infra_failed", infra_reason="devices taken: {0: [4242]}", benches=[],
                     foreign_processes_seen=True)
            for a in r["arms"]:
                a.update(status="infra_failed", accuracy=None)
        return r


def test_infra_retry_keeps_failed_attempt(workdir, harvest):
    """A retried trial keeps the failed attempt's result (own directory, record, report line)."""
    cfg = make_cfg(budget={"max_cycles": 1, "npu_hours": 20.0})
    ex = ForeignOnceExecutor(code_root=workdir, data_root=workdir, seed=1)
    c, _ = open_synthetic(cfg, workdir, harvest, executor=ex)
    sid = c.state.session_id
    ex.foreign_jobs.add(f"{sid}-t0001")
    c.run()
    rec = c.store.load_trial("t0001")
    assert rec.classification == "ok" and rec.spec.attempt == 1
    assert rec.spec.output_dir.endswith(f"{sid}/trials/t0001/a1")
    [prev] = rec.previous_attempts
    assert prev.attempt == 0 and prev.job_name == f"{sid}-t0001" and prev.classification == "infra_failed"
    assert prev.output_dir.endswith(f"{sid}/trials/t0001")
    assert prev.result.foreign_processes_seen and prev.result.infra_reason == "devices taken: {0: [4242]}"
    first = json.loads((workdir / prev.output_dir / "result.json").read_text())
    assert first["status"] == "infra_failed" and first["attempt"] == 0  # not overwritten by the retry
    assert json.loads((workdir / rec.spec.output_dir / "result.json").read_text())["status"] == "ok"
    report = next(workdir.rglob(f"{sid}/report.md")).read_text()
    assert f"attempt 0 ({sid}-t0001): infra_failed, devices taken: {{0: [4242]}}" in report
    assert "- t0001: foreign processes seen on its devices" in report


def test_retry_spec_directories():
    spec = T.TrialSpec.model_construct(attempt=0, output_dir="runs/s/trials/t0003")
    s1 = T.retry_spec(spec)
    s2 = T.retry_spec(s1)
    assert (s1.attempt, s1.output_dir) == (1, "runs/s/trials/t0003/a1")
    assert (s2.attempt, s2.output_dir) == (2, "runs/s/trials/t0003/a2")


def test_reconcile_adopts_job_submitted_before_crash(workdir, harvest):
    """Crash between `anode run` and recording it: resume adopts the running job instead of resubmitting."""
    cfg = make_cfg(budget={"max_cycles": 1, "npu_hours": 20.0})
    ex = FakeExecutor(code_root=workdir, data_root=workdir, seed=1)
    c, _ = open_synthetic(cfg, workdir, harvest, executor=ex)
    c.p_init()
    c.p_harvest()
    c.state.stock_trial = c.new_tid()
    spec = T.baseline_spec(cfg, c.state.session_id, c.state.stock_trial, EffectiveConfig())
    rec = TrialRecord(spec=spec, job_name=f"{c.state.session_id}-t0001", phase="submitting")
    (workdir / ".fermat-outbox").mkdir(exist_ok=True)
    (workdir / ".fermat-outbox" / "t0001-a0.json").write_text(spec.model_dump_json())
    from fermat.executor.base import JobRequest

    ex.submit(JobRequest(name=rec.job_name, argv=["py", ".fermat-outbox/t0001-a0.json"], npus_any=1))
    c.store.save_trial(rec)
    c.save()
    n = len(ex.submissions)
    c.run()
    assert ex.submissions[n:].count(rec.job_name) == 0  # adopted, not resubmitted
    assert c.store.load_trial("t0001").phase == "collected"


def test_fake_executor_queues_on_devices(workdir, harvest):
    cfg = make_cfg()
    ex = FakeExecutor(code_root=workdir, data_root=workdir, devices=[0, 1])
    (workdir / ".fermat-outbox").mkdir()
    from fermat.executor.base import JobHandle, JobRequest

    for i in range(3):
        s = T.screen_spec(cfg, "s", f"t{i}", "stock", EffectiveConfig())
        (workdir / f".fermat-outbox/t{i}.json").write_text(s.model_dump_json())
        ex.submit(JobRequest(name=f"j{i}", argv=["py", f".fermat-outbox/t{i}.json"], npus_any=1))
    states = [ex.status(JobHandle(name=f"j{i}")).state for i in range(3)]
    assert states.count("running") == 2 and states.count("waiting") == 1
    ex.sleep(10_000)
    assert all(ex.status(JobHandle(name=f"j{i}")).state == "done" for i in range(3))


# ------------------------------------------------------------------ trial driver with fake vLLM


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_driver(tmp_path: Path, spec, env_extra=None) -> dict:
    spec.output_dir = "out/" + spec.trial_id
    spec.check_foreign = False
    spec.startup_timeout_s = 30
    (tmp_path / "data").exists() or __import__("shutil").copytree(ROOT / "data", tmp_path / "data")
    sp = tmp_path / "spec.json"
    sp.write_text(spec.model_dump_json())
    env = dict(os.environ, PATH=f"{ROOT / 'tests' / 'fake_vllm'}:{os.environ['PATH']}",
               PYTHONPATH=str(ROOT / "src"), ANODE_PORT=str(_free_port()), ANODE_CODE_DIR=str(tmp_path),
               ANODE_PROJECT_DIR=str(tmp_path), FAKE_VLLM_STARTUP="0.2", FAKE_VLLM_DATA=str(tmp_path / "data" / "gsm8k"))
    env.pop("ANODE_NPUS", None)
    env.update(env_extra or {})
    p = subprocess.run([sys.executable, "-m", "fermat_node.trial", str(sp)], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=180)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads((tmp_path / spec.output_dir / "result.json").read_text())


def test_driver_confirm_abba_with_accuracy(tmp_path):
    cfg = make_cfg(accuracy={"proxy_size": 20}, workload={"num_prompts": 20, "warmup_prompts": 2})
    cand = materialize(ConfigDelta(env={"TASK_QUEUE_ENABLE": "1"}))
    spec = T.confirm_spec(cfg, "s", "t0001", "stock", EffectiveConfig(), "c0001", cand)
    r = _run_driver(tmp_path, spec)
    assert r["status"] == "ok" and r["complete"]
    assert [b["position"] for b in r["benches"]] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert [b["arm"] for b in r["benches"][::2]] == ["stock", "c0001", "c0001", "stock"]
    for i in range(4):  # warm-up and each bench on its own prompts, the same seeds on every instance (§11.0)
        log = (tmp_path / spec.output_dir / f"bench-{i}.log").read_text()
        assert re.findall(r"fake bench: seed (\d+)", log) == ["10000", "0", "1"]
    acc = r["arms"][1]["accuracy"]
    assert acc["sets"]["proxy"]["n"] == 20 and not acc["degenerate"] and acc["api"] == "completions"
    assert acc["sets"]["proxy"]["request_errors"] == 0 and acc["sets"]["proxy"]["accuracy"] > 30  # hellaswag
    lp = acc["logprob"]
    assert len(lp["prefill"]) == 64 and len(lp["decode"]) == 64 and lp["request_errors"] == 0
    assert len(lp["decode"][0]["tokens"]) == 64 and lp["prefill"][0]["tokens"] == len(lp["prefill"][0]["logprobs"]) + 1
    assert r["arms"][0]["accuracy"] is None


def test_driver_logprob_gate_stock_noise_and_broken_candidate(tmp_path):
    """Baseline probes every stock instance; a numerically broken candidate fails the gate, a
    harmless one passes (thresholds from the stock-vs-stock noise, §11.3)."""
    from fermat.measure import stats
    from fermat.models import TrialResult

    cfg = make_cfg(accuracy={"proxy_size": 8, "heldout_size": 8},
                   workload={"num_prompts": 8, "warmup_prompts": 1}, measure={"benches_per_server": 1})
    base = TrialResult.model_validate(_run_driver(tmp_path, T.baseline_spec(cfg, "s", "t0001", EffectiveConfig())))
    stock = base.arm("stock").accuracy
    assert stock.logprob is not None and len(stock.logprob_repeats) == 2
    kw = dict(stock_repeats=stock.logprob_repeats, max_nll_increase=0.02, max_decode_delta=0.10, noise_mult=3.0)
    verdicts = {}
    for tid, env in (("t0002", {"TASK_QUEUE_ENABLE": "1"}), ("t0003", {"VLLM_ASCEND_ENABLE_NZ": "2"})):
        spec = T.manual_spec(cfg, "s", tid, "confirm", "cand", materialize(ConfigDelta(env=env)), with_accuracy=True)
        r = TrialResult.model_validate(_run_driver(tmp_path, spec))
        verdicts[tid] = stats.logprob_gate(stock.logprob, r.arm("cand").accuracy.logprob, **kw)
    ok, d = verdicts["t0002"]
    assert ok and d["noise_instances"] == 2 and 0 < d["noise_nll"] < 0.01 and d["decode_shared"] == 1.0
    ok, d = verdicts["t0003"]
    assert not ok and d["nll_increase"] > 0.25 and any("prefill NLL" in x for x in d["reasons"])


def test_driver_completions_fallback_for_base_models(tmp_path):
    cfg = make_cfg(accuracy={"proxy_size": 10, "task": "gsm8k", "logprob": False},
                   workload={"num_prompts": 10, "warmup_prompts": 2})
    spec = T.manual_spec(cfg, "s", "t0002", "screen", "stock", EffectiveConfig(), with_accuracy=True)
    r = _run_driver(tmp_path, spec, {"FAKE_VLLM_NO_CHAT": "1"})
    assert r["arms"][0]["accuracy"]["api"] == "completions"
    assert r["arms"][0]["accuracy"]["sets"]["proxy"]["accuracy"] > 30  # fake answers ~60% correctly


def test_driver_profile_trial(tmp_path):
    """Spec 2 §6.1: the driver adds --profiler-config, brackets the bench with /start_profile and /stop_profile,
    keeps the raw trace under raw/<session>/<trial>/ and writes profile_summary.json into the trial dir."""
    cfg = make_cfg(workload={"warmup_prompts": 2}, profile={"num_prompts": 4, "top_ops": 5})
    spec = T.profile_spec(cfg, "s", "t0009", "stock", EffectiveConfig())
    r = _run_driver(tmp_path, spec)
    assert r["status"] == "ok" and r["complete"]
    ps = r["profile_summary"]
    assert ps["top_ops"][0]["op_type"] == "GroupedMatmul" and len(ps["top_ops"]) == 5 and not ps["warnings"]
    assert (tmp_path / spec.output_dir / "profile_summary.json").exists()
    assert list((tmp_path / "raw" / "s" / "t0009").glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT/analyse.done"))
    log = (tmp_path / spec.output_dir / "server-0.log").read_text()
    assert "profiler-config" not in json.dumps(json.loads(log.split("config ", 1)[1].splitlines()[0]))


def test_driver_server_failure_recorded(tmp_path):
    cfg = make_cfg(workload={"num_prompts": 10, "warmup_prompts": 2})
    bad = materialize(ConfigDelta(server_args={"gpu-memory-utilization": 0.95, "max-num-seqs": 512}))
    spec = T.screen_spec(cfg, "s", "t0003", "c0009", bad)
    r = _run_driver(tmp_path, spec)
    a = r["arms"][0]
    assert r["status"] == "partial" and a["status"] == "server_failed"
    assert "out of memory" in a["log_excerpt"] and a["failure_hint"] == "oom"


def test_driver_classifies_root_cause_far_above_the_tail(tmp_path):
    # A real NNAL-not-sourced failure: the last root-cause line is ~165 lines above the end of the log,
    # and the vLLM traceback after it is generic. The driver must classify from the whole log.
    cfg = make_cfg(workload={"num_prompts": 10, "warmup_prompts": 2})
    spec = T.screen_spec(cfg, "s", "t0004", "c0010", materialize(ConfigDelta()))
    log = FIX / "logs" / "env_libatb_missing.log"
    r = _run_driver(tmp_path, spec, {"FAKE_VLLM_FAIL_LOG": str(log)})
    a = r["arms"][0]
    assert r["status"] == "infra_failed" and r["infra_reason"] == "env_broken during start-up"
    assert a["status"] == "server_failed" and a["failure_hint"] == "env_broken"
    assert a["log_excerpt"].startswith("[fermat: env_broken decided by] ") and "libatb.so" in a["log_excerpt"]


# ------------------------------------------------------------------ overlay (spec 2 §9.3)


def _fake_venv(tmp_path: Path) -> Path:
    site = tmp_path / "site"
    (site / "vllm_ascend" / "ops").mkdir(parents=True)
    (site / "vllm_ascend" / "__init__.py").write_text("from .ops.speed import FAKE_SPEEDUP\n")
    (site / "vllm_ascend" / "ops" / "__init__.py").write_text("")
    (site / "vllm_ascend" / "ops" / "speed.py").write_text("FAKE_SPEEDUP = 1.0\n")
    return site


def _speed_patch(new="1.25", old="1.0"):
    import hashlib

    from fermat.models import Patch
    diff = f"--- a/ops/speed.py\n+++ b/ops/speed.py\n@@ -1 +1 @@\n-FAKE_SPEEDUP = {old}\n+FAKE_SPEEDUP = {new}\n"
    pre = {"ops/speed.py": hashlib.sha256(f"FAKE_SPEEDUP = {old}\n".encode()).hexdigest()}
    return Patch(repo="vllm_ascend", base_version="0.23.0", diff=diff, preimages=pre).sealed()


def test_driver_screen_with_patch_runs_on_the_overlay(tmp_path):
    site = _fake_venv(tmp_path)
    before = (site / "vllm_ascend" / "ops" / "speed.py").read_text()
    cfg = make_cfg(workload={"screen_num_prompts": 8, "warmup_prompts": 1})
    eff = materialize(ConfigDelta(patches=[_speed_patch()]))
    spec = T.confirm_spec(cfg, "s", "t0001", "stock", EffectiveConfig(), "c0001", eff)
    spec.bench_plan.num_prompts = 8
    r = _run_driver(tmp_path, spec, {"PYTHONPATH": f"{ROOT / 'src'}:{site}", "ANODE_JOB_DIR": str(tmp_path / "job")})
    assert r["status"] == "ok", r["arms"]
    cand = r["arms"][1]
    assert cand["overlay"]["evidence"]["problems"] == []
    marks = cand["overlay"]["evidence"]["markers"]["vllm_ascend"]
    assert len({m["pid"] for m in marks}) >= 2 and all(m["overlay"] for m in marks)  # server + "EngineCore"
    assert r["arms"][0].get("overlay") is None  # the stock arm runs the venv
    tput = {a: [b["output_throughput"] for b in r["benches"] if b["arm"] == a] for a in ("stock", "c0001")}
    assert min(tput["c0001"]) > 1.15 * max(tput["stock"])
    assert (site / "vllm_ascend" / "ops" / "speed.py").read_text() == before
    assert (tmp_path / "job" / "overlay" / "c0001" / "vllm_ascend" / "ops" / "speed.py").read_text() == \
        "FAKE_SPEEDUP = 1.25\n"


def test_driver_overlay_not_loaded_fails_the_arm(tmp_path):
    from fermat.models import TrialResult
    site = _fake_venv(tmp_path)
    cfg = make_cfg(workload={"screen_num_prompts": 8, "warmup_prompts": 1})
    spec = T.screen_spec(cfg, "s", "t0002", "c0002", materialize(ConfigDelta(patches=[_speed_patch()])))
    r = _run_driver(tmp_path, spec, {"PYTHONPATH": f"{ROOT / 'src'}:{site}", "FAKE_VLLM_IGNORE_OVERLAY": "1",
                                     "ANODE_JOB_DIR": str(tmp_path / "job")})
    res = TrialResult.model_validate(r)
    a = res.arm("c0002")
    assert res.status == "partial" and a.status == "overlay_not_loaded" and not res.benches
    assert "no process logged importing the overlay copy" in a.failure_hint


def test_driver_preimage_mismatch_is_infra(tmp_path):
    site = _fake_venv(tmp_path)
    (site / "vllm_ascend" / "ops" / "speed.py").write_text("FAKE_SPEEDUP = 1.0  # edited venv\n")
    cfg = make_cfg(workload={"screen_num_prompts": 8, "warmup_prompts": 1})
    spec = T.screen_spec(cfg, "s", "t0003", "c0003", materialize(ConfigDelta(patches=[_speed_patch()])))
    r = _run_driver(tmp_path, spec, {"PYTHONPATH": f"{ROOT / 'src'}:{site}", "ANODE_JOB_DIR": str(tmp_path / "job")})
    assert r["status"] == "infra_failed" and "differs from the coordinator's mirror" in r["infra_reason"]


def test_anode_budget_follows_anodes_precedence(tmp_path, monkeypatch):
    """node.npus must lie within the effective anode budget: ANODE_NPUS, then config.local, then config."""
    from fermat.config import read_anode_npus
    (tmp_path / ".anode").mkdir()
    (tmp_path / ".anode" / "config").write_text("project = x\nnpus = 0-3   # budget\n")
    monkeypatch.delenv("ANODE_NPUS", raising=False)
    assert read_anode_npus(tmp_path) == [0, 1, 2, 3]
    (tmp_path / ".anode" / "config.local").write_text("npus = 2,3\n")
    assert read_anode_npus(tmp_path) == [2, 3]
    monkeypatch.setenv("ANODE_NPUS", "4,5,6")
    assert read_anode_npus(tmp_path) == [4, 5, 6]
