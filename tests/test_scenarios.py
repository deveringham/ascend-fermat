"""Synthetic-node scenario tests (spec §17.2). Whole sessions in seconds on FakeExecutor."""

import json

import pytest

from conftest import make_cfg, open_synthetic
from fermat.executor.fake import FakeExecutor
from fermat.state import SessionStore


def _summary(c):
    st = c.state
    cands = {r.change.id: (r.decision, r.failure_class, r.stage, r.change.delta().model_dump_json())
             for r in c.store.candidates()}
    return {"incumbent": st.incumbent, "chain": st.incumbent_chain, "cycle": st.cycle, "stop": st.stop_reason,
            "cands": cands, "final_gain": (st.final or {}).get("gain")}


def test_random_session_finds_planted_region(workdir, harvest):
    cfg = make_cfg(budget={"max_cycles": 8, "npu_hours": 20.0, "plateau_cycles": 8, "candidates_per_cycle": 3})
    c, _ = open_synthetic(cfg, workdir, harvest, seed=1)
    st = c.run()
    assert st.done and st.stop_reason in ("max_cycles", "budget_npu_hours")
    assert st.incumbent is not None, "random search should keep at least one planted improvement"
    eff = c.store.load_candidate(st.incumbent).effective
    planted = (eff.env.get("TASK_QUEUE_ENABLE") == "1" or eff.server_args.get("async-scheduling") is True
               or eff.compilation_config.get("cudagraph_mode") in ("FULL_DECODE_ONLY", "FULL")
               or eff.server_args.get("max-num-seqs", 256) <= 192)
    assert planted, eff
    # A single planted region is worth +4-6%; FINALIZE re-measures it with noise (seed 1 keeps
    # cudagraph_mode FULL, +4% planted, and FINALIZE measures +2.7%).
    assert st.final["gain"] > 0.02
    assert (c.store.root / "report.md").exists()
    doc = json.loads((c.store.root / "report.json").read_text())  # spec 2 §7.2
    assert doc["schema"] == 1 and doc["protocol"] == 2 and doc["session_id"] == st.session_id
    assert doc["final"]["gain"] == st.final["gain"] and doc["incumbent"] == st.incumbent
    assert {x["id"] for x in doc["candidates"]} == {r.change.id for r in c.store.candidates()}
    assert doc["final_command"]["argv"][:2] == ["vllm", "serve"]


def test_fake_llm_two_cycles_keep_and_reject(workdir, harvest):
    cfg = make_cfg(proposer={"kind": "llm"}, budget={"max_cycles": 3, "npu_hours": 20.0, "plateau_cycles": 5})
    script = {"planner": [
        {"analysis": "a", "stop_suggestion": None, "candidates": [
            {"title": "task queue 1", "hypothesis": "h", "predicted_gain_pct": 5, "risk": "low",
             "changes": [{"key": "env.TASK_QUEUE_ENABLE", "value_json": "\"1\""}]},
            {"title": "eager", "hypothesis": "h", "predicted_gain_pct": -5, "risk": "low",
             "changes": [{"key": "server_args.enforce-eager", "value_json": "true"}]}]},
        {"analysis": "b", "stop_suggestion": None, "candidates": [
            {"title": "async", "hypothesis": "h", "predicted_gain_pct": 4, "risk": "low",
             "changes": [{"key": "server_args.async-scheduling", "value_json": "true"}]},
            {"title": "bad key", "hypothesis": "h", "predicted_gain_pct": 1, "risk": "low",
             "changes": [{"key": "server_args.port", "value_json": "1"}]}]},
        {"analysis": "c", "stop_suggestion": None, "candidates": [
            {"title": "nz2", "hypothesis": "h", "predicted_gain_pct": 1, "risk": "low",
             "changes": [{"key": "env.VLLM_ASCEND_ENABLE_NZ", "value_json": "\"2\""}]}]}]}
    sp = workdir / "script.json"
    sp.write_text(json.dumps(script))
    cfg.llm.fake_script = str(sp)
    c, _ = open_synthetic(cfg, workdir, harvest, seed=2, cv=0.005)
    st = c.run()
    assert st.cycle >= 2
    decisions = {r.change.title: r for r in c.store.candidates()}
    assert decisions["task queue 1"].decision == "keep"
    assert decisions["eager"].decision in ("reject", None)  # screened far below control: never confirmed
    assert decisions["bad key"].stage == "rejected_gate"
    assert "forbidden" in " ".join(decisions["bad key"].gate_reasons)
    assert decisions["async"].change.parent == decisions["task queue 1"].change.id
    assert decisions["nz2"].failure_class == "accuracy_failed" and decisions["nz2"].decision == "reject"
    llm_files = sorted(p.name for p in (c.store.root / "llm").iterdir())
    assert any("planner" in f for f in llm_files) and any("critic" in f for f in llm_files)
    assert any("analyst" in f for f in llm_files)
    assert all(r.lesson for r in c.store.candidates() if r.decision)


def test_infra_failures_retried_and_never_learned(workdir, harvest):
    cfg = make_cfg(budget={"max_cycles": 3, "npu_hours": 20.0, "plateau_cycles": 5})
    c, ex = open_synthetic(cfg, workdir, harvest, seed=3, infra_rate=0.25)
    st = c.run()
    trials = c.store.trials()
    assert any(t.infra_attempts for t in trials), "expected some resubmissions at a 25% infra rate"
    retried_names = [n for n in ex.submissions if "-r1" in n or "-r2" in n]
    assert retried_names
    for r in c.store.candidates():
        if r.failure_class == "infra_failed":
            assert r.lesson is None and r.decision is None
    kb = [json.loads(line) for line in (workdir / "kb.jsonl").read_text().splitlines()] \
        if (workdir / "kb.jsonl").exists() else []
    assert all(k["failure_class"] != "infra_failed" for k in kb)
    assert st.done


def test_accuracy_breaking_change_rejected(workdir, harvest):
    cfg = make_cfg(proposer={"kind": "llm"}, budget={"max_cycles": 1, "npu_hours": 20.0})
    script = {"planner": [{"analysis": "", "stop_suggestion": None, "candidates": [
        {"title": "nz", "hypothesis": "h", "predicted_gain_pct": 3, "risk": "low",
         "changes": [{"key": "env.VLLM_ASCEND_ENABLE_NZ", "value_json": "\"2\""}]}]}]}
    (workdir / "s.json").write_text(json.dumps(script))
    cfg.llm.fake_script = str(workdir / "s.json")
    cfg.measure.screen_advance_threshold = -1.0  # make sure it reaches confirmation
    c, _ = open_synthetic(cfg, workdir, harvest, seed=4)
    c.run()
    r = c.store.load_candidate("c0001")
    assert r.failure_class == "accuracy_failed" and r.decision == "reject"
    assert r.accuracy_detail["b"] > r.accuracy_detail["c"] and r.accuracy_detail["task"] == "hellaswag"
    lp = r.accuracy_detail["logprob"]  # the logprob probes catch it too, with noise from 2 stock repeats
    assert not lp["passed"] and lp["nll_increase"] > 0.25 and lp["noise_instances"] == 2


def test_logprob_gate_rejects_a_numerics_break(workdir, harvest):
    """With a lenient task threshold the logprob probes still reject a change that shifts every
    token's logprob (§11.3)."""
    cfg = make_cfg(proposer={"kind": "llm"}, budget={"max_cycles": 1, "npu_hours": 20.0},
                   accuracy={"max_drop_points": 100.0})
    script = {"planner": [{"analysis": "", "stop_suggestion": None, "candidates": [
        {"title": "nz", "hypothesis": "h", "predicted_gain_pct": 3, "risk": "low",
         "changes": [{"key": "env.VLLM_ASCEND_ENABLE_NZ", "value_json": "\"2\""}]}]}]}
    (workdir / "s.json").write_text(json.dumps(script))
    cfg.llm.fake_script = str(workdir / "s.json")
    cfg.measure.screen_advance_threshold = -1.0
    c, _ = open_synthetic(cfg, workdir, harvest, seed=4)
    c.run()
    r = c.store.load_candidate("c0001")
    assert r.failure_class == "accuracy_failed" and r.decision == "reject"
    assert any("prefill NLL" in x for x in r.accuracy_detail["logprob"]["reasons"])


def test_budget_exhaustion_goes_to_finalize(workdir, harvest):
    cfg = make_cfg(budget={"max_cycles": 50, "npu_hours": 2.5, "plateau_cycles": 50})
    c, _ = open_synthetic(cfg, workdir, harvest, seed=5)
    st = c.run()
    assert st.stop_reason == "budget_npu_hours"
    phases = [e["phase"] for e in c.store.events() if e["event"] == "phase"]
    assert "REPORT" in phases and phases[-1] == "DONE"
    if st.incumbent:
        assert "FINALIZE" in phases and st.final.get("classification") == "ok"
    # the final trial's cost was reserved: total stays within the budget (+ estimate slack)
    assert st.budgets.npu_seconds <= 2.5 * 3600 * 1.15


class Crash(Exception):
    pass


@pytest.mark.parametrize("point,nth", [("after_submit", 9), ("after_collect", 7), ("after_confirm", 1)])
def test_kill_and_resume_matches_uninterrupted(tmp_path, harvest, point, nth):
    import shutil

    from conftest import ROOT

    cfg = make_cfg(budget={"max_cycles": 3, "npu_hours": 20.0, "plateau_cycles": 5})

    def fresh(d):
        d.mkdir()
        shutil.copytree(ROOT / "data", d / "data")
        return d

    a = fresh(tmp_path / "a")
    ca, _ = open_synthetic(cfg, a, harvest, seed=7)
    ca.run()
    ref = _summary(ca)

    b = fresh(tmp_path / "b")
    count = {"n": 0}

    def hook(p):
        if p == point:
            count["n"] += 1
            if count["n"] == nth:
                raise Crash(p)

    ex = FakeExecutor(code_root=b, data_root=b, seed=7, cv=0.01)
    cb, _ = open_synthetic(cfg, b, harvest, executor=ex, crash_hook=hook)
    with pytest.raises(Crash):
        cb.run()
    sid = cb.state.session_id
    collected_before = {t.spec.trial_id for t in SessionStore(cb.store.root).trials() if t.phase == "collected"}
    submissions_before = len(ex.submissions)
    # "restart the coordinator": new process state, same node (executor) and disk
    cr, _ = open_synthetic(cfg, b, harvest, executor=ex, session_id=sid)
    cr.run()
    assert _summary(cr) == ref
    # finished trials were not re-run
    resubmitted = ex.submissions[submissions_before:]
    for tid in collected_before:
        assert not any(n.endswith(f"-{tid}") for n in resubmitted), tid


def test_user_stop_writes_report(workdir, harvest):
    cfg = make_cfg(budget={"max_cycles": 5, "npu_hours": 20.0})
    holder = {}

    def hook(p):
        if p == "after_submit" and holder["c"].state.cycle == 2:
            holder["c"].store.request_stop()

    c, ex = open_synthetic(cfg, workdir, harvest, seed=8, crash_hook=hook)
    holder["c"] = c
    st = c.run()
    assert st.stop_reason == "user" and st.done
    assert (c.store.root / "report.md").exists()
    assert any(j["state"] == "stopped" for j in ex.jobs.values())


def test_tpe_session_runs(workdir, harvest):
    cfg = make_cfg(proposer={"kind": "tpe"}, budget={"max_cycles": 3, "npu_hours": 20.0, "plateau_cycles": 5})
    c, _ = open_synthetic(cfg, workdir, harvest, seed=9)
    st = c.run()
    assert st.done and st.cycle == 3
    assert len(c.store.candidates()) >= 6


def test_baseline_failure_stops(workdir, harvest, monkeypatch):
    from fermat.executor import surface

    monkeypatch.setattr(surface, "failure", lambda cfg: ("server_failed", "boom"))
    cfg = make_cfg()
    c, _ = open_synthetic(cfg, workdir, harvest)
    st = c.run()
    assert st.stop_reason == "baseline_failed" and st.done


def test_kb_warm_start_retests_recipe(workdir, harvest):
    """Spec 2 §7.1: the first PLAN adds the closest protocol-2 KB recipe (full kept stack, largest change)."""
    cfg = make_cfg(proposer={"kind": "llm"}, budget={"max_cycles": 1, "npu_hours": 20.0})
    script = {"planner": [{"analysis": "", "stop_suggestion": None, "candidates": [
        {"title": "planner idea", "hypothesis": "h", "predicted_gain_pct": 1, "risk": "low",
         "changes": [{"key": "server_args.max-num-seqs", "value_json": "128"}]}]}]}
    (workdir / "s.json").write_text(json.dumps(script))
    cfg.llm.fake_script = str(workdir / "s.json")
    c, _ = open_synthetic(cfg, workdir, harvest, seed=2, cv=0.005)
    wl = {"isl": cfg.workload.isl, "osl": cfg.workload.osl, "concurrency": cfg.workload.concurrency,
          "tp": cfg.workload.tp}
    base = {"session_id": "past-1", "model": {"name": c.model_name, "family": cfg.model.family}, "workload": wl,
            "versions": c.versions(), "outcome": "kept", "protocol": 2}
    empty = {"server_args": {}, "env": {}, "compilation_config": {}, "additional_config": {}}
    c.kb.append([
        dict(base, id="k1", created="2026-11-01T00:00:00Z", gain=0.05, lesson="task queue helps",
             change=dict(empty, env={"TASK_QUEUE_ENABLE": "1"})),
        dict(base, id="k2", created="2026-11-01T01:00:00Z", gain=0.02,
             change=dict(empty, server_args={"async-scheduling": True})),
        dict(base, id="k3", created="2026-11-01T02:00:00Z", gain=0.30, protocol=1, session_id="old",
             change=dict(empty, env={"VLLM_ASCEND_ENABLE_NZ": "2"}))])  # protocol 1: never a recipe
    c.run()
    by = {r.change.title: r for r in c.store.candidates()}
    stack, single = by["KB recipe: kept stack of past-1"], by["KB recipe: largest kept change of past-1"]
    assert stack.change.proposer == single.change.proposer == "kb:recipe"
    assert stack.change.env == {"TASK_QUEUE_ENABLE": "1"} and stack.change.server_args == {"async-scheduling": True}
    assert single.change.env == {"TASK_QUEUE_ENABLE": "1"} and not single.change.server_args
    assert "planner idea" in by and len(by) == 3  # candidates_per_cycle 3 = 2 recipes + 1 planner candidate
    assert not any("ENABLE_NZ" in str(r.change.env) for r in by.values())
    assert stack.screen_gain is not None  # went through the normal screen like any candidate


def test_sweep_after_finalize(workdir, harvest):
    """Spec 2 §6.4: SWEEP runs stock and the incumbent over the ladder capped by max-num-seqs; report table."""
    cfg = make_cfg(budget={"max_cycles": 2, "npu_hours": 30.0, "plateau_cycles": 5},
                   sweep={"enabled": True, "ladder": [1, 16, 64, 512]})
    c, ex = open_synthetic(cfg, workdir, harvest, seed=1)
    st = c.run()
    assert st.done and st.sweep and not st.sweep.get("skipped")
    rows = st.sweep["rows"]
    arms = {"stock"} | ({"incumbent"} if st.incumbent else set())
    assert {r["arm"] for r in rows} == arms
    assert sorted(r["concurrency"] for r in rows if r["arm"] == "stock") == [1, 16, 64]  # 512 > max-num-seqs 256
    sweep_specs = [c.store.load_trial(t).spec for t in st.sweep_trials.values()]
    assert all(s.kind == "sweep" and s.bench_plan.prompt_rounds == 4 for s in sweep_specs)
    assert len(set(sweep_specs[0].bench_plan.bench_seeds)) == 3  # each rung on its own prompts
    report = (c.store.root / "report.md").read_text()
    assert "## Concurrency sweep" in report and "| stock | 64 |" in report
    assert json.loads((c.store.root / "report.json").read_text())["sweep"]["rows"] == rows


def test_sweep_skipped_when_budget_short(workdir, harvest):
    cfg = make_cfg(budget={"max_cycles": 1, "npu_hours": 20.0}, sweep={"enabled": True})
    c, ex = open_synthetic(cfg, workdir, harvest, seed=1)
    est = c.est
    c.est = lambda spec: 1e9 if spec.kind == "sweep" else est(spec)  # a sweep that cannot fit
    st = c.run()
    assert st.done and st.sweep["skipped"].startswith("sweep skipped") and not st.sweep_trials
    assert all(t.spec.kind != "sweep" for t in c.store.trials())
    assert "Skipped: sweep skipped" in (c.store.root / "report.md").read_text()


def test_profile_phase_feeds_digest_and_reprofiles_after_keep(workdir, harvest):
    """Spec 2 §6.3: PROFILE after BASELINE; after_keep re-profiles a new incumbent; the planner's digest has the
    rendered profile table; profile trials never enter a measurement."""
    cfg = make_cfg(proposer={"kind": "llm"}, budget={"max_cycles": 2, "npu_hours": 30.0, "plateau_cycles": 5},
                   profile={"enabled": True, "after_keep": True})
    script = {"planner": [{"analysis": "", "stop_suggestion": None, "candidates": [
        {"title": "task queue 1", "hypothesis": "h", "predicted_gain_pct": 5, "risk": "low",
         "changes": [{"key": "env.TASK_QUEUE_ENABLE", "value_json": "\"1\""}]}]}] * 2}
    (workdir / "s.json").write_text(json.dumps(script))
    cfg.llm.fake_script = str(workdir / "s.json")
    c, _ = open_synthetic(cfg, workdir, harvest, seed=2, cv=0.005)
    st = c.run()
    assert "stock" in st.profile_trials and c.store.load_trial(st.profile_trials["stock"]).spec.kind == "profile"
    if st.incumbent:
        assert st.incumbent in st.profile_trials and st.profile_for in (st.incumbent, "stock")
    assert st.profile_summary["top_ops"][0]["op_type"] == "GroupedMatmul"
    digests = [p.read_text() for p in (c.store.root / "llm").rglob("*planner*")]
    assert any("| GroupedMatmul | MIX_AIC | 49.0% |" in d for d in digests)
    assert all(t.spec.kind != "profile" for t in c.store.trials() if t.spec.trial_id == st.stock_trial)
    assert "## Profile summary" in (c.store.root / "report.md").read_text()
    assert json.loads((c.store.root / "report.json").read_text())["profile"]["summary"] == st.profile_summary


# ---------------------------------------------------------------- stage B: source patches (spec 2 §17.2)

MOE_SRC = "def fused_moe(x, w):\n    y = x.clone()\n    return y @ w\n"
PATCH_DIFF = ("--- a/ops/fused_moe.py\n+++ b/ops/fused_moe.py\n@@ -1,3 +1,3 @@\n def fused_moe(x, w):\n"
              "-    y = x.clone()\n+    y = x\n     return y @ w\n")


def _mirror(workdir):
    root = workdir / "runs" / "source" / "0.23.0-0.23.0"
    (root / "vllm_ascend" / "ops").mkdir(parents=True)
    (root / "vllm_ascend" / "ops" / "fused_moe.py").write_text(MOE_SRC)
    (root / "vllm" / "model_executor").mkdir(parents=True)
    (root / "vllm" / "model_executor" / "__init__.py").write_text("")
    (root / "mirror.json").write_text(json.dumps({"versions": {"vllm": "0.23.0", "vllm_ascend": "0.23.0"}}))


def _patch_script(diff_status="diff", n_config_cycles=2):
    req = {"title": "drop a copy in fused_moe", "hypothesis": "x.clone() copies activations every layer",
           "target": {"repo": "vllm_ascend", "paths_hint": ["vllm_ascend/ops/"], "symbols_hint": ["fused_moe"]},
           "risk": "low", "predicted_gain_pct": 5}
    tq = {"title": "task queue 1", "hypothesis": "h", "predicted_gain_pct": 5, "risk": "low",
          "changes": [{"key": "env.TASK_QUEUE_ENABLE", "value_json": "\"1\""}]}
    eager = {"title": "eager", "hypothesis": "h", "predicted_gain_pct": -5, "risk": "low",
             "changes": [{"key": "server_args.enforce-eager", "value_json": "true"}]}
    final = {"status": diff_status, "diff": PATCH_DIFF if diff_status == "diff" else "",
             "rationale": "the clone is never written to" if diff_status == "diff" else "not lossless",
             "touches": ["vllm_ascend/ops/fused_moe.py"], "expected_effect": "one copy less", "risks": "none"}
    return {"planner": [{"analysis": "a", "stop_suggestion": None, "candidates": [tq], "patch_requests": [req]},
                        {"analysis": "b", "stop_suggestion": None, "candidates": [eager], "patch_requests": []}],
            "specialist": [[{"tool_calls": [{"name": "search", "args": {"regex": "clone", "path_glob": "vllm_ascend/**"}},
                                            {"name": "read_file", "args": {"path": "vllm_ascend/ops/fused_moe.py"}}]},
                            {"final": final}]]}


def _patch_session(workdir, harvest, script, *, approve=True, note="", effect=1.08, **budget):
    import hashlib

    from fermat.approval import ApprovalQueue

    _mirror(workdir)
    (workdir / "s.json").write_text(json.dumps(script))
    cfg = make_cfg(proposer={"kind": "llm", "kb_warm_start": False}, patch={"enabled": True},
                   budget=dict({"max_cycles": 2, "npu_hours": 20.0, "plateau_cycles": 5}, **budget))
    cfg.llm.fake_script = str(workdir / "s.json")
    c, ex = open_synthetic(cfg, workdir, harvest, seed=2, cv=0.005)
    ex.patch_effects[hashlib.sha256(PATCH_DIFF.encode()).hexdigest()] = effect
    decided = []
    real_sleep = ex.sleep

    def sleep(sec):  # the user answers while the coordinator waits on the approval queue
        q = ApprovalQueue(c.store.root)
        for it in q.items():
            if it.state == "pending" and c.state.approval_wait_started is not None:
                q.decide(it.id, approve, note=note, user="tester")
                decided.append(it.id)
        real_sleep(sec)

    ex.sleep = sleep
    return c, ex, decided


def test_patch_request_author_approve_keep(workdir, harvest):
    c, ex, decided = _patch_session(workdir, harvest, _patch_script())
    st = c.run()
    by = {r.change.title: r for r in c.store.candidates()}
    p = by["drop a copy in fused_moe"]
    assert decided == ["a0001"] and p.approval == "a0001"
    assert p.change.kind == "patch" and p.change.patches[0].preimages  # sealed by the gate
    assert p.specialist["status"] == "diff" and "diff" not in p.specialist
    assert p.cycle == 3 and p.change.parent == by["task queue 1"].change.id  # re-based on the new incumbent
    assert p.decision == "keep", (p.decision, p.decision_reason, p.screen_gain, p.gain)
    assert st.incumbent == p.change.id and st.stop_reason == "max_cycles"
    # the confirm trial overlays the patch only on the candidate arm
    t = c.store.load_trial(p.confirm_trial)
    arms = {a.label: a for a in t.spec.arms}
    assert arms[p.change.id].server.patches and not arms[by["task queue 1"].change.id].server.patches
    # the final trial carries the incumbent's patch, the stock arm none
    fin = c.store.load_trial(st.final_trial)
    assert {a.label: bool(a.server.patches) for a in fin.spec.arms} == {"stock": False, "incumbent": True}
    # the specialist's loop is recorded step by step
    steps = (c.store.root / "llm").glob("*-specialist.steps.jsonl")
    events = [json.loads(x) for f in steps for x in f.read_text().splitlines()]
    assert [e["name"] for e in events if e["event"] == "tool"] == ["search", "read_file"]
    report = (c.store.root / "report.md").read_text()
    assert "## Source patches" in report and "not contained" in report and "approved by tester" in report
    kb = [json.loads(x) for x in (workdir / "kb.jsonl").read_text().splitlines()]
    rec = next(r for r in kb if r["kind"] == "patch")
    assert rec["change"]["patches"][0]["sha256"] == p.change.patches[0].sha256 and "diff" not in rec["change"]["patches"][0]


def test_patch_declined_by_user_reaches_the_planner(workdir, harvest):
    c, ex, decided = _patch_session(workdir, harvest, _patch_script(), approve=False, note="touches the MoE path")
    st = c.run()
    p = next(r for r in c.store.candidates() if r.change.kind == "patch")
    assert decided == ["a0001"] and p.stage == "declined_user" and "touches the MoE path" in p.decision_reason
    assert p.screen_trial is None  # never measured
    assert any("user's note: touches the MoE path" in x for x in c.patch_state())
    assert st.stop_reason == "max_cycles"


def test_specialist_decline_is_recorded_and_nothing_queued(workdir, harvest):
    c, ex, decided = _patch_session(workdir, harvest, _patch_script(diff_status="decline"))
    c.run()
    p = next(r for r in c.store.candidates() if r.change.kind == "patch")
    assert p.stage == "declined_specialist" and p.specialist["rationale"] == "not lossless"
    assert decided == [] and not (c.store.root / "approvals").exists()
    planner_user = c.proposer.session.provider.last_user["planner"]
    assert "declined_specialist; specialist: not lossless" in planner_user


def test_overlay_not_loaded_rejects_the_patch(workdir, harvest):
    c, ex, decided = _patch_session(workdir, harvest, _patch_script(), effect="overlay_not_loaded")
    c.run()
    p = next(r for r in c.store.candidates() if r.change.kind == "patch")
    assert p.failure_class == "overlay_not_loaded" and p.decision == "reject"
    from fermat.kb import admissible
    assert admissible(p)


def test_approval_wait_expires_then_finalizes(workdir, harvest):
    c, ex, decided = _patch_session(workdir, harvest, _patch_script())
    ex.sleep = type(ex).sleep.__get__(ex)  # nobody answers
    c.cfg.patch.approval_wait_hours = 0.5
    t0 = ex.now()
    st = c.run()
    p = next(r for r in c.store.candidates() if r.change.kind == "patch")
    assert p.stage == "awaiting_approval" and st.stop_reason == "max_cycles" and st.done
    ev = [e["event"] for e in c.store.events()]
    assert "approval_wait" in ev and "approval_wait_expired" in ev
    assert ex.now() - t0 >= 1800


def test_export_patch(workdir, harvest, monkeypatch):
    from argparse import Namespace

    from fermat import cli

    c, ex, decided = _patch_session(workdir, harvest, _patch_script())
    st = c.run()
    monkeypatch.setattr(cli, "project_root", lambda: workdir)
    pid = st.incumbent
    assert cli.cmd_export_patch(Namespace(session=st.session_id, candidate=pid, out="patches", any=False,
                                          data_root="runs")) == 0
    diff = (workdir / "patches" / f"{st.session_id}-{pid}.diff").read_text()
    assert diff.startswith("--- a/vllm_ascend/ops/fused_moe.py\n+++ b/vllm_ascend/ops/fused_moe.py\n")
    note = (workdir / "patches" / f"{st.session_id}-{pid}.md").read_text()
    assert "confirmed gain: +" in note and "approved by tester" in note and "FINALIZE" in note
    with pytest.raises(SystemExit, match="bad candidate id"):
        cli.cmd_export_patch(Namespace(session=st.session_id, candidate="../x", out="p", any=False, data_root="runs"))
    tq = next(r.change.id for r in c.store.candidates() if r.change.kind == "config")
    with pytest.raises(SystemExit, match="carries no source patch"):
        cli.cmd_export_patch(Namespace(session=st.session_id, candidate=tq, out="p", any=False, data_root="runs"))


def test_resume_with_pending_approval(workdir, harvest):
    """Killed while waiting on the approval queue; the user approves while nothing runs; resume keeps it."""
    from fermat.approval import ApprovalQueue

    c, ex, decided = _patch_session(workdir, harvest, _patch_script())

    class Killed(Exception):
        pass

    real = type(ex).sleep.__get__(ex)

    def die(sec):
        if c.state.approval_wait_started is not None:
            raise Killed
        real(sec)

    ex.sleep = die
    with pytest.raises(Killed):
        c.run()
    assert c.state.approval_wait_started is not None
    sid = c.state.session_id
    q = ApprovalQueue(c.store.root)
    q.decide("a0001", True, user="tester")
    ex.sleep = type(ex).sleep.__get__(ex)
    c2, _ = open_synthetic(c.cfg, workdir, harvest, executor=ex, session_id=sid)
    c2.outbox = workdir
    st = c2.run()
    p = next(r for r in c2.store.candidates() if r.change.kind == "patch")
    assert p.decision == "keep" and st.incumbent == p.change.id and st.approval_wait_started is None


def test_cost_statement_mentions_approval_and_sandbox():
    from fermat.cli import session_cost_statement

    cfg = make_cfg(proposer={"kind": "llm"}, patch={"enabled": True})
    t = session_cost_statement(cfg)
    assert "waits for your approval" in t and "not contained" in t
    cfg.patch.require_approval = False
    assert "WITHOUT your review" in session_cost_statement(cfg)
    assert "Source patches" not in session_cost_statement(make_cfg())


def test_carried_patch_is_not_its_own_duplicate(workdir, harvest):
    """An approved patch is re-gated in the next cycle. With the incumbent unchanged, its effective config is
    the one saved when it was queued, so the gate's duplicate check must not see it as an earlier candidate:
    dsv2lite-p2c-20261207T134200 lost c0011 that way, one approval and four cycles in."""
    script = _patch_script()
    # Both config candidates measure worse (enforce-eager 0.6x, TASK_QUEUE_ENABLE=0 0.97x), so the incumbent
    # is still stock when the approved patch is re-gated in the cycle after the one that queued it.
    script["planner"][0]["candidates"] = [script["planner"][1]["candidates"][0]]
    script["planner"][1]["candidates"] = [{"title": "task queue off", "hypothesis": "h", "risk": "low",
                                           "predicted_gain_pct": -3,
                                           "changes": [{"key": "env.TASK_QUEUE_ENABLE", "value_json": "\"0\""}]}]
    c, ex, decided = _patch_session(workdir, harvest, script)
    st = c.run()
    p = next(r for r in c.store.candidates() if r.change.kind == "patch")
    assert decided == ["a0001"] and p.approval == "a0001"
    assert st.incumbent == p.change.id, (p.stage, p.gate_reasons, p.decision_reason)
    assert p.stage != "rejected_gate" and not p.gate_reasons
    assert p.screen_trial and p.confirm_trial and p.decision == "keep"
