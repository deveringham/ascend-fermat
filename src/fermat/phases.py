"""Phase machine (spec §8). The coordinator measures; proposers propose.

INIT → HARVEST → BASELINE → [PROFILE] → CYCLE* → FINALIZE → [SWEEP] → REPORT → DONE
CYCLE = PLAN → [AUTHOR] → REVIEW → GATE → SCREEN → CONFIRM → DECIDE → LEARN

Stage B (spec 2 §9.2): the planner may also request source patches; AUTHOR runs the specialist, REVIEW the
critic, GATE the diff gate, and a gated patch waits in the approval queue. An approved patch is carried into the
next cycle's SCREEN; LLM-written code never runs without the user's approval of its exact sha256.

Every step persists its plan before acting, so a killed coordinator resumes
where it stopped (`fermat resume`): pending trials are reconciled with anode,
collected trials are never re-run, completed LLM calls are reused.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from . import trials as T
from .config import Config
from .executor.base import InfraError, JobHandle, JobRequest, JobStatus
from .kb import KB
from .measure import stats
from .measure.decide import decide, slo_check
from .models import (AttemptRecord, CandidateRecord, ChangeSet, EffectiveConfig, Measurement, SetOutcome, TrialRecord,
                     TrialResult, TrialSpec)
from .proposers import recipe
from .proposers.base import Proposal, ProposalContext
from .proposers.llm import LLMBudgetExceeded, LLMProposer, LLMSession, analyst, template_lesson
from .space import feasibility as feas
from .space.allowlist import Allowlist, coerce_enum_types, gate, materialize
from .state import CycleState, SessionState, SessionStore, effective_of, utcnow_iso
from .approval import ApprovalQueue

MAX_INFRA_RETRIES = 2  # resubmissions per trial (§9.4)
NODE_UNUSABLE_AFTER = 3  # consecutive infra failures


class StopSession(Exception):
    def __init__(self, reason: str, *, finalize: bool = True):
        super().__init__(reason)
        self.reason = reason
        self.finalize = finalize


class Coordinator:
    def __init__(self, cfg: Config, *, store: SessionStore, state: SessionState, executor, allowlist: Allowlist,
                 harvest: dict, proposer, llm_session: LLMSession | None = None, reference: str = "",
                 kb: KB | None = None, trial_python: str | None = None, model_name: str = "",
                 crash_hook: Callable[[str], None] | None = None, log: Callable[[str], None] = print,
                 code_root: Path | None = None):
        self.cfg, self.store, self.state, self.ex = cfg, store, state, executor
        self.allow, self.harvest, self.proposer = allowlist, harvest, proposer
        self.llm, self.reference, self.kb = llm_session, reference, kb
        self.python = trial_python or (cfg.node.trial_venv.rstrip("/") + "/bin/python")
        self.model_name = model_name or cfg.model.display_name
        self.crash_hook = crash_hook or (lambda point: None)
        self.log = log
        self.metric = cfg.objective.primary
        self.outbox = Path(getattr(executor, "code_root", Path(".")))
        mf = (harvest.get("models") or {}).get(cfg.model.path) or {}
        self.model_cfg = mf.get("config") or {}
        self.weights_bytes = int(mf.get("safetensors_bytes") or 0)
        self.code_root = Path(code_root) if code_root else Path(".")
        self._mirror = None
        self._policy = None

    # ================================================================ plumbing

    def save(self) -> None:
        self.store.save_state(self.state)

    def event(self, _event: str, **data) -> None:
        self.store.event(_event, **data)

    def set_phase(self, phase: str) -> None:
        self.event("phase", phase=phase, previous=self.state.phase)
        self.state.phase = phase
        self.save()

    def new_tid(self) -> str:
        tid = f"t{self.state.next_trial:04d}"
        self.state.next_trial += 1
        return tid

    def new_cid(self) -> str:
        cid = f"c{self.state.next_candidate:04d}"
        self.state.next_candidate += 1
        return cid

    def wall_used(self) -> float:
        return max(0.0, self.ex.now() - self.state.budgets.wall_start)

    # ================================================================ budgets and stop conditions

    def est(self, spec: TrialSpec) -> float:
        e = self.state.est
        return T.estimate_seconds(spec, startup_s=e.get("startup_s", 300.0), out_tok_s=e.get("out_tok_s"),
                                  acc_s_per_q=e.get("acc_s_per_q", 1.0))

    def final_reserve(self) -> float:
        """NPU-seconds held back for FINALIZE (one final trial)."""
        if self.state.final_trial or self.state.phase in ("FINALIZE", "SWEEP", "REPORT", "DONE"):
            return 0.0
        spec = T.final_reserve_spec(self.cfg)
        return self.est(spec) * spec.devices()

    def budget_remaining(self) -> dict:
        b, B = self.state.budgets, self.cfg.budget
        return {"npu_hours": round(B.npu_hours - b.npu_seconds / 3600, 3),
                "wall_hours": round(B.wall_hours - self.wall_used() / 3600, 3),
                "llm_usd": round(B.llm_usd - b.llm_usd, 2),
                "cycles": B.max_cycles - self.state.cycle}

    def check_stop(self, *, before_plan: bool = False) -> None:
        st, B = self.state, self.cfg.budget
        if self.store.stop_marker() or st.stop_requested:
            st.stop_requested = True
            raise StopSession("user", finalize=False)
        if st.consecutive_infra >= NODE_UNUSABLE_AFTER:
            raise StopSession("node_unusable")
        if st.budgets.npu_seconds + self.final_reserve() >= B.npu_hours * 3600:
            raise StopSession("budget_npu_hours")
        if self.wall_used() >= B.wall_hours * 3600:
            raise StopSession("budget_wall_hours")
        if st.budgets.llm_usd >= B.llm_usd and self.cfg.proposer.kind == "llm" and self.cfg.llm.provider != "fake":
            raise StopSession("budget_llm_usd")
        if before_plan:
            if st.cycle >= B.max_cycles:
                raise StopSession("max_cycles")
            if st.cycles_without_keep >= B.plateau_cycles:
                raise StopSession("plateau")

    def check_trial_budget(self, specs: list[TrialSpec]) -> None:
        """Predictive: do not start trials whose estimated NPU time exceeds what remains (§8)."""
        need = sum(self.est(s) * s.devices() for s in specs)
        left = self.cfg.budget.npu_hours * 3600 - self.state.budgets.npu_seconds - self.final_reserve()
        if need > left:
            raise StopSession("budget_npu_hours")

    # ================================================================ running trials

    def job_name(self, spec: TrialSpec) -> str:
        n = f"{spec.session_id}-{spec.trial_id}"
        return n if spec.attempt == 0 else f"{n}-r{spec.attempt}"

    def _submit(self, rec: TrialRecord) -> None:
        spec = rec.spec
        rel = T.outbox_rel(spec)
        path = self.outbox / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(spec.model_dump_json(indent=1))
        name = self.job_name(spec)
        est = self.est(spec)
        rec.job_name, rec.phase = name, "submitting"
        self.store.save_trial(rec)
        wait_min = max(10, int((self.cfg.budget.wall_hours * 3600 - self.wall_used()) / 60))
        req = JobRequest(name=name, argv=[self.python, "-m", "fermat_node.trial", rel],
                         npus_any=spec.devices(), max_time_s=int(max(900, 2 * est)), port=True, snapshot=True,
                         wait_timeout_min=min(wait_min, 1440))
        try:
            self.ex.submit(req)
        except InfraError as e:
            rec.phase, rec.note = "planned", f"submit failed (infra): {e}"
            self.store.save_trial(rec)
            raise
        rec.phase, rec.submitted = "submitted", utcnow_iso(self.ex.now())
        self.store.save_trial(rec)
        self.event("trial_submitted", trial=spec.trial_id, job=name, trial_kind=spec.kind, attempt=spec.attempt,
                   est_s=round(est))
        self.crash_hook("after_submit")

    def _reconcile_submitting(self, rec: TrialRecord) -> None:
        """A crash during submit: adopt the job if anode has it, else submit again."""
        st = self.ex.status(JobHandle(name=rec.job_name))
        if st is None:
            rec.phase = "planned"
            self._submit(rec)
        else:
            rec.phase = "submitted"
            self.store.save_trial(rec)

    def _classify(self, rec: TrialRecord, st) -> tuple[str, TrialResult | None]:
        spec = rec.spec
        result = None
        try:
            p = self.ex.fetch(JobHandle(name=rec.job_name), spec.output_dir) / "result.json"
            if p.exists():
                result = TrialResult.model_validate_json(p.read_text())
                if result.attempt != spec.attempt:
                    result = None  # stale file from an earlier attempt
        except (InfraError, ValueError, OSError) as e:
            rec.note = f"fetch failed: {e}"
            result = None
        state = st.state
        if state in ("lost", "stopped", "timeout", "unknown") or st.exit in (3, 75):
            return "infra_failed", result
        if state == "overtime":
            started = result is not None and any(a.startup_s for a in result.arms)
            return ("overtime" if started else "infra_failed"), result
        if result is None:
            return "infra_failed", None  # driver crashed or wrote nothing: never the candidate's fault
        if result.status == "infra_failed":
            return "infra_failed", result
        if spec.kind in ("confirm", "final") and result.arms and result.arms[0].status != "ok":
            return "infra_failed", result  # the reference arm worked before: not the candidate's fault
        if state == "failed" and not result.complete:
            return "infra_failed", result
        bad = [a for a in result.arms if a.status != "ok"]
        return (bad[0].status if bad else "ok"), result

    def _collect(self, rec: TrialRecord, st) -> bool:
        """Collect a finished job. Return True if final (False = resubmitted after infra failure)."""
        spec = rec.spec
        devices = len(st.npus) or spec.devices()
        npu_s = self.ex.running_seconds(st) * devices
        rec.npu_seconds += npu_s
        self.state.budgets.npu_seconds += npu_s
        cls, result = self._classify(rec, st)
        rec.anode_state, rec.anode_exit, rec.finished = st.state, st.exit, utcnow_iso(self.ex.now())
        rec.result, rec.classification = result, cls
        outbox = self.outbox / T.outbox_rel(spec)
        outbox.unlink(missing_ok=True)
        self.event("trial_finished", trial=spec.trial_id, job=rec.job_name, state=st.state, exit=st.exit,
                   classification=cls, npu_s=round(npu_s), foreign=bool(result and result.foreign_processes_seen))
        if cls == "infra_failed":
            self.state.consecutive_infra += 1
            if rec.infra_attempts < MAX_INFRA_RETRIES and self.state.consecutive_infra < NODE_UNUSABLE_AFTER:
                rec.infra_attempts += 1
                rec.previous_attempts.append(AttemptRecord(
                    attempt=spec.attempt, job_name=rec.job_name, output_dir=spec.output_dir, finished=rec.finished,
                    anode_state=st.state, anode_exit=st.exit, classification=cls, npu_seconds=npu_s,
                    note=rec.note, result=result))
                rec.spec = T.retry_spec(spec)
                rec.phase, rec.result, rec.classification, rec.note = "planned", None, None, None
                self.store.save_trial(rec)
                self.save()
                self.event("trial_retry", trial=spec.trial_id, attempt=rec.spec.attempt)
                return False
        else:
            self.state.consecutive_infra = 0
            if result:
                self._learn_estimates(spec, result)
        rec.phase = "collected"
        self.store.save_trial(rec)
        if spec.trial_id in self.state.pending_trials:
            self.state.pending_trials.remove(spec.trial_id)
        self.save()
        self.crash_hook("after_collect")
        return True

    def _learn_estimates(self, spec: TrialSpec, r: TrialResult) -> None:
        e = self.state.est
        starts = [s for a in r.arms for s in a.startup_s if a.status == "ok"]
        if starts:
            e["startup_s"] = round(0.5 * e.get("startup_s", starts[0]) + 0.5 * (sum(starts) / len(starts)), 1)
        rates = [b.output_throughput for b in r.benches if b.concurrency == spec.workload.concurrency]
        if rates:
            e["out_tok_s"] = round(min(rates), 1)  # conservative
        for a in r.arms:
            if a.accuracy:
                for so in a.accuracy.sets.values():
                    if so.n:
                        e["acc_s_per_q"] = round(so.duration_s * spec.accuracy.concurrency / so.n / 16, 3) \
                            if spec.accuracy else e.get("acc_s_per_q", 1.0)

    def run_trials(self, specs: list[TrialSpec]) -> dict[str, TrialRecord]:
        """Submit (or resume) a set of trials and wait for all of them."""
        recs: dict[str, TrialRecord] = {}
        fresh: list[TrialSpec] = []
        for s in specs:
            rec = self.store.load_trial(s.trial_id)
            if rec is None:
                rec = TrialRecord(spec=s)
                self.store.save_trial(rec)
                fresh.append(s)
            recs[s.trial_id] = rec
            if rec.phase != "collected" and s.trial_id not in self.state.pending_trials:
                self.state.pending_trials.append(s.trial_id)
        self.save()
        if fresh:
            self.check_trial_budget(fresh)
        while True:
            open_ = [r for r in recs.values() if r.phase != "collected"]
            if not open_:
                return recs
            if self.store.stop_marker():
                for r in open_:
                    if r.phase == "submitted" and r.job_name:
                        self.ex.stop(JobHandle(name=r.job_name))
                    r.note = "stopped by user"
                    self.store.save_trial(r)
                self.state.stop_requested = True
                raise StopSession("user", finalize=False)
            for r in open_:
                if r.phase == "planned":
                    try:
                        self._submit(r)
                    except InfraError:
                        self.state.consecutive_infra += 1
                        if self.state.consecutive_infra >= NODE_UNUSABLE_AFTER:
                            raise StopSession("node_unusable")
                elif r.phase == "submitting":
                    self._reconcile_submitting(r)
            self.ex.sleep(self.cfg.node.poll_seconds)
            for r in [x for x in recs.values() if x.phase == "submitted"]:
                try:
                    st = self.ex.status(JobHandle(name=r.job_name))
                except InfraError as e:
                    self.event("status_failed", trial=r.spec.trial_id, error=str(e))
                    continue
                if st is None:  # anode does not know the job: lost
                    st = JobStatus(state="lost")
                if st.finished:
                    self._collect(r, st)
            if self.state.consecutive_infra >= NODE_UNUSABLE_AFTER:
                for r in [x for x in recs.values() if x.phase == "submitted" and x.job_name]:
                    self.ex.stop(JobHandle(name=r.job_name))
                raise StopSession("node_unusable")
            self.state.budgets.wall_seconds = self.wall_used()

    # ================================================================ measurements

    def measure(self, rec: TrialRecord, label: str) -> Measurement | None:
        if rec.result is None:
            return None
        arm = next((a for a in rec.spec.arms if a.label == label), None)
        if arm is None:
            return None
        return stats.measure(rec.result.benches, label, self.metric, arm.server.devices)

    def noise_pool(self, exclude: str) -> tuple[float, int]:
        """Log sums of squares and degrees of freedom of the instance means of every arm of the session's
        measured confirm and final trials except `exclude` (§11.4: the between-instance noise estimate)."""
        ss, df = 0.0, 0
        for t in self.store.trials():
            if t.spec.trial_id == exclude or t.spec.kind not in ("confirm", "final") or t.classification != "ok":
                continue
            for arm in t.spec.arms:
                m = self.measure(t, arm.label)
                if m is not None:
                    s, d = stats.log_ss(m.instance_means)
                    ss, df = ss + s, df + d
        return ss, df

    def gain_ci(self, rec: TrialRecord, ma: Measurement, mb: Measurement) -> tuple[float, float]:
        mc = self.cfg.measure
        return stats.instance_ci(ma.instance_means, mb.instance_means, pool=self.noise_pool(rec.spec.trial_id),
                                 prior_cv=mc.instance_cv_prior, prior_df=mc.instance_cv_prior_df)

    def stock_accuracy(self):
        rec = self.store.load_trial(self.state.stock_trial) if self.state.stock_trial else None
        if rec is None or rec.result is None:
            return None
        a = rec.result.arm("stock")
        return a.accuracy if a else None

    def stock_sets(self) -> dict[str, SetOutcome]:
        acc = self.stock_accuracy()
        return dict(acc.sets) if acc else {}

    def logprob_check(self, arm) -> tuple[bool, dict | None]:
        """The logprob part of the accuracy gate (§11.3) for an arm's first instance."""
        a = self.cfg.accuracy
        if not a.logprob:
            return True, None
        stock = self.stock_accuracy()
        if stock is None or stock.logprob is None:
            return True, {"skipped": "the baseline has no stock logprobs", "passed": True}
        if arm is None or arm.accuracy is None or arm.accuracy.logprob is None:
            return False, {"passed": False, "reasons": ["no logprob result"]}
        return stats.logprob_gate(stock.logprob, arm.accuracy.logprob, stock_repeats=stock.logprob_repeats,
                                  max_nll_increase=a.max_nll_increase, max_decode_delta=a.max_decode_delta,
                                  noise_mult=a.logprob_noise_mult, policy=a.policy)

    # ================================================================ phases

    def run(self) -> SessionState:
        handlers = {"INIT": self.p_init, "HARVEST": self.p_harvest, "BASELINE": self.p_baseline,
                    "PROFILE": self.p_profile, "CYCLE": self.p_cycle, "FINALIZE": self.p_finalize,
                    "SWEEP": self.p_sweep, "REPORT": self.p_report}
        while self.state.phase != "DONE":
            try:
                handlers[self.state.phase]()
            except StopSession as s:
                self.on_stop(s)
            except LLMBudgetExceeded:
                self.on_stop(StopSession("budget_llm_usd"))
        return self.state

    def on_stop(self, s: StopSession) -> None:
        st = self.state
        if st.stop_reason is None:
            st.stop_reason = s.reason
        self.event("stop", reason=s.reason, phase=st.phase)
        if st.phase in ("FINALIZE", "SWEEP", "REPORT"):
            if st.phase == "FINALIZE" and s.reason == "user":
                self.set_phase("REPORT")
            elif st.phase == "FINALIZE":
                # budget exhausted during FINALIZE itself (reserve was too small): report what we have
                st.final = st.final or {"skipped": f"finalize stopped: {s.reason}"}
                self.set_phase("REPORT")
            else:
                self.set_phase("REPORT")
            return
        if st.phase == "BASELINE" or st.stock is None:
            self.set_phase("REPORT")
            return
        self.set_phase("FINALIZE" if s.finalize else "REPORT")

    def p_init(self) -> None:
        self.state.budgets.wall_start = self.state.budgets.wall_start or self.ex.now()
        self.set_phase("HARVEST")

    def p_harvest(self) -> None:
        for w in self.allow.apply_harvest(self.harvest):
            self.state.warnings.append(w)
            self.log("warning: " + w)
        (self.store.root / "harvest.json").write_text(json.dumps(self.harvest, indent=1))
        self.set_phase("BASELINE")

    def p_baseline(self) -> None:
        st = self.state
        if st.stock_trial is None:
            st.stock_trial = self.new_tid()
            self.save()
        spec = T.baseline_spec(self.cfg, st.session_id, st.stock_trial, EffectiveConfig())
        self.check_stop()
        rec = self.run_trials([spec])[spec.trial_id]
        arm = rec.result.arm("stock") if rec.result else None
        if rec.classification != "ok" or arm is None or arm.status != "ok":
            st.stop_reason = "baseline_failed"
            self.event("baseline_failed", classification=rec.classification,
                       hint=arm.failure_hint if arm else None)
            self.log(f"baseline failed: {rec.classification}" + (f" ({arm.failure_hint})" if arm else ""))
            self.set_phase("REPORT")
            return
        st.stock = self.measure(rec, "stock")
        st.incumbent_measurement = st.stock
        self.log(f"baseline: {st.stock.metric} {st.stock.mean:.1f} "
                 f"(instances {[round(x, 1) for x in st.stock.instance_means]})")
        self.set_phase("PROFILE")

    def p_profile(self) -> None:
        """Profile the incumbent (stock here) once before the first cycle (spec 2 §6.3)."""
        if self.cfg.profile.enabled:
            self.run_profile()
        self.set_phase("CYCLE")

    def run_profile(self) -> None:
        """One profile trial of the incumbent; its summary feeds the digest. Never a measurement; a failure only
        costs the profile (a warning), never the session."""
        st = self.state
        key = st.incumbent or "stock"
        if st.profile_for == key:
            return
        eff = effective_of(self.store, st.incumbent) if st.incumbent else EffectiveConfig()
        if key not in st.profile_trials:
            probe = T.profile_spec(self.cfg, st.session_id, "t0000", key, eff)
            try:
                self.check_trial_budget([probe])
            except StopSession:
                st.warnings.append(f"profile of {key} skipped: not enough NPU budget")
                st.profile_for = key
                self.save()
                return
            st.profile_trials[key] = self.new_tid()
            self.save()
        spec = T.profile_spec(self.cfg, st.session_id, st.profile_trials[key], key, eff)
        rec = self.run_trials([spec])[spec.trial_id]
        summary = rec.result.profile_summary if rec.result is not None else None
        if rec.classification == "ok" and summary and summary.get("top_ops"):
            st.profile_summary = summary
            self.event("profiled", config=key, trial=spec.trial_id, coverage=summary.get("coverage"))
        else:
            st.warnings.append(f"profile of {key} ({spec.trial_id}) gave no summary: {rec.classification}"
                               + (f"; {'; '.join(summary.get('warnings') or [])}" if summary else ""))
        st.profile_for = key
        self.save()

    def p_sweep(self) -> None:
        """Concurrency ladder for stock and the incumbent (spec 1 §8, spec 2 §6.4); descriptive only."""
        st = self.state
        if not self.cfg.sweep.enabled or st.stock is None or st.sweep is not None:
            self.set_phase("REPORT")
            return
        arms = [("stock", EffectiveConfig())] + ([("incumbent", effective_of(self.store, st.incumbent))]
                                                 if st.incumbent else [])
        if not st.sweep_trials:
            specs = [T.sweep_spec(self.cfg, st.session_id, "t0000", label, eff) for label, eff in arms]
            need = sum(self.est(s) * s.devices() for s in specs)
            left = self.cfg.budget.npu_hours * 3600 - st.budgets.npu_seconds
            if need > left:
                st.warnings.append(f"sweep skipped: needs ~{need / 3600:.2f} NPU-h, {max(0, left) / 3600:.2f} left")
                st.sweep = {"skipped": st.warnings[-1], "rows": []}
                self.save()
                self.set_phase("REPORT")
                return
            st.sweep_trials = {label: self.new_tid() for label, _ in arms}
            self.save()
        specs = [T.sweep_spec(self.cfg, st.session_id, st.sweep_trials[label], label, eff) for label, eff in arms]
        if self.store.stop_marker():
            raise StopSession("user", finalize=False)
        recs = self.run_trials(specs)
        rows, failed = [], {}
        for label, _ in arms:
            rec = recs[st.sweep_trials[label]]
            if rec.classification != "ok" or rec.result is None:
                failed[label] = rec.classification
                continue
            dev = rec.spec.arms[0].server.devices
            for b in sorted(rec.result.benches, key=lambda b: b.concurrency):
                rows.append({"arm": label, "concurrency": b.concurrency,
                             "metric": stats.metric_value(b, self.metric, dev), "output_throughput": b.output_throughput,
                             "p50_tpot_ms": b.p50_tpot_ms, "p99_tpot_ms": b.p99_tpot_ms,
                             "p50_ttft_ms": b.p50_ttft_ms, "p99_ttft_ms": b.p99_ttft_ms})
        st.sweep = {"rows": rows, "failed": failed, "trials": dict(st.sweep_trials), "metric": self.metric}
        self.save()
        self.set_phase("REPORT")

    # ---------------------------------------------------------------- cycle

    def p_cycle(self) -> None:
        st = self.state
        if st.cycle_state is None:
            carry_only = False
            carried = self.sync_approvals() if self.patches_on else []
            if st.approval_wait_started is not None and (carried or not self.pending_approvals()):
                st.approval_wait_started = None  # a wait interrupted by a restart ended while nothing ran
                self.save()
            try:
                self.check_stop(before_plan=True)
            except StopSession as s:
                if not (self.patches_on and s.reason in ("max_cycles", "plateau", "proposer_exhausted")):
                    raise
                if not carried and self.pending_approvals():
                    self.check_stop()  # hard limits still apply while waiting
                    carried = self.wait_for_approvals()
                if not carried:
                    raise
                carry_only = True  # screen what the user approved, then stop as planned
                self.log(f"{s.reason}: one more cycle only to screen approved patches {carried}")
            if self.cfg.profile.enabled and self.cfg.profile.after_keep and st.incumbent:
                self.run_profile()  # re-profile a new incumbent (spec 2 §6.3); no-op if already profiled
            st.cycle += 1
            st.cycle_state = CycleState(cycle=st.cycle, carried=carried, carry_only=carry_only,
                                        step="GATE" if carry_only else "PLAN")
            self.save()
            self.event("cycle_start", cycle=st.cycle)
            self.log(f"cycle {st.cycle}")
        cs = st.cycle_state
        steps = {"PLAN": self.c_plan, "AUTHOR": self.c_author, "REVIEW": self.c_review, "GATE": self.c_gate, "SCREEN": self.c_screen,
                 "CONFIRM": self.c_confirm, "DECIDE": self.c_decide, "LEARN": self.c_learn}
        while st.cycle_state is not None:
            steps[cs.step]()
            cs = st.cycle_state

    def next_step(self, step: str) -> None:
        self.state.cycle_state.step = step
        self.save()
        self.event("cycle_step", cycle=self.state.cycle, step=step)

    def context(self, vetoes: list[str] | None = None) -> ProposalContext:
        st = self.state
        inc = effective_of(self.store, st.incumbent)
        hist = [r for r in self.store.candidates() if r.stage != "proposed"]
        seen = {r.effective.digest() for r in self.store.candidates() if r.effective is not None}
        seen.add(inc.digest())
        seen.add(EffectiveConfig().digest())
        kb_hits = []
        if self.kb:
            kb_hits = self.kb.query(model=self.model_name, family=self.cfg.model.family,
                                    workload={"isl": self.cfg.workload.isl, "osl": self.cfg.workload.osl,
                                              "concurrency": self.cfg.workload.concurrency, "tp": self.cfg.workload.tp},
                                    versions=self.versions())
        return ProposalContext(
            cycle=st.cycle, seed=self.cfg.proposer.seed, incumbent_id=st.incumbent, incumbent=inc,
            allowlist=self.allow, history=hist, seen_configs=seen, rejection_reasons=list(st.last_gate_rejections),
            budget_remaining=self.budget_remaining(), feasibility=self.feasibility(inc).estimates,
            kb_hits=kb_hits, lessons=list(st.lessons), vetoes=vetoes or [], profile_summary=st.profile_summary,
            is_feasible=lambda e: (lambda f: (f.feasible, f.reasons))(self.feasibility(e)),
            policy=self.cfg.accuracy.policy, screen_band=self.screen_band(),
            patch_requests_k=self.cfg.patch.requests_per_cycle if self.patches_on else 0,
            patch_state=self.patch_state() if self.patches_on else [])

    def screen_band(self) -> float | None:
        """The A/A screen noise band (spec 2 §5.4) from `fermat aa`, written next to the session directories."""
        p = self.store.root.parent / f"{self.cfg.session.name}-aa.json"
        try:
            return float(json.loads(p.read_text())["p95_abs_gain"])
        except (OSError, ValueError, KeyError):
            return None

    def versions(self) -> dict:
        return dict((self.harvest.get("versions") or {}))

    def feasibility(self, eff: EffectiveConfig) -> feas.Feasibility:
        w = self.cfg.workload
        return feas.check(eff, model_cfg=self.model_cfg, weights_bytes=self.weights_bytes, isl=w.isl, osl=w.osl,
                          concurrency=w.concurrency, default_tp=w.tp, n_npus=len(self.cfg.node.npu_list))

    # ================================================================ stage B: source patches (spec 2 §9)

    @property
    def patches_on(self) -> bool:
        return self.cfg.patch.enabled and isinstance(self.proposer, LLMProposer) and self.llm is not None

    def approvals(self) -> ApprovalQueue:
        return ApprovalQueue(self.store.root)

    def mirror(self):
        from .source import find_mirror

        if self._mirror is None:
            self._mirror = find_mirror(self.store.root.parent / "source", self.versions())
        return self._mirror

    def patch_policy(self):
        from .space.patches import PatchPolicy

        if self._policy is None:
            p = Path(self.cfg.patch.policy)
            self._policy = PatchPolicy.load(p if p.is_absolute() else self.code_root / p)
        return self._policy

    def patch_state(self) -> list[str]:
        """What the planner sees about patch candidates (spec 2 §10.4)."""
        out = []
        q = self.approvals()
        for r in self.store.candidates():
            if r.change.kind != "patch":
                continue
            line = f"{r.change.id} ({r.change.title}): {r.stage}"
            if r.stage == "declined_specialist":
                line += f"; specialist: {(r.specialist or {}).get('rationale', '')[:300]}"
            if r.stage == "rejected_gate":
                line += f"; gate: {'; '.join(r.gate_reasons)[:300]}"
            item = q.get(r.approval) if r.approval else None
            if item and item.decision and item.decision.note:
                line += f"; user's note: {item.decision.note[:300]}"
            if r.decision:
                line += f"; decision {r.decision} ({r.decision_reason})"
            out.append(line)
        return out

    def sync_approvals(self) -> list[str]:
        """Apply the user's decisions to awaiting candidates; return the ids newly approved (spec 2 §16)."""
        q, approved = self.approvals(), []
        for r in self.store.candidates():
            if r.stage != "awaiting_approval":
                continue
            status = q.status(r.change.id, r.change.patches)
            if status == "approved":
                approved.append(r.change.id)
            elif status == "declined":
                r.stage = "declined_user"
                item = q.get(r.approval) if r.approval else None
                r.decision_reason = "declined by the user" + (f": {item.decision.note}" if item and item.decision
                                                              and item.decision.note else "")
                self.store.save_candidate(r)
                self.event("patch_declined_by_user", cid=r.change.id)
        return approved

    def pending_approvals(self) -> list[str]:
        return [r.change.id for r in self.store.candidates() if r.stage == "awaiting_approval"]

    def wait_for_approvals(self) -> list[str]:
        """Nothing left to do but pending approvals: poll until one is decided or the wait expires (spec 2 §16).
        Returns newly approved candidate ids ([] when the wait ended without an approval)."""
        st, P = self.state, self.cfg.patch
        if st.approval_wait_started is None:
            st.approval_wait_started = self.ex.now()
            self.save()
            self.log(f"waiting up to {P.approval_wait_hours} h for approvals: {self.pending_approvals()} "
                     f"(fermat approvals {st.session_id})")
            self.event("approval_wait", pending=self.pending_approvals())
        while True:
            approved = self.sync_approvals()
            if approved or not self.pending_approvals():
                st.approval_wait_started = None
                self.save()
                return approved
            if self.store.stop_marker():
                raise StopSession("user", finalize=False)
            if self.ex.now() - st.approval_wait_started >= P.approval_wait_hours * 3600:
                self.event("approval_wait_expired", pending=self.pending_approvals())
                st.approval_wait_started = None
                self.save()
                return []
            self.ex.sleep(P.poll_seconds)

    def c_author(self) -> None:
        """AUTHOR (spec 2 §9.2): the specialist turns each patch request into a diff or declines."""
        from .llm import specialist as S
        from .llm.roles import prompt
        from .proposers.llm import digest_for

        st, cs = self.state, self.state.cycle_state
        todo = [cid for cid in cs.candidates if self.store.load_candidate(cid).stage == "requested"]
        mirror = self.mirror()
        inc = effective_of(self.store, st.incumbent)
        for cid in todo:
            r = self.store.load_candidate(cid)
            if mirror is None:
                r.stage = "declined_specialist"
                r.specialist = {"rationale": "no verified source mirror for the installed versions "
                                             "(run `fermat source sync`)"}
                self.store.save_candidate(r)
                continue
            self.check_stop()
            req = S.PatchRequest.model_validate(r.patch_request)
            declined = [x for x in self.patch_state() if "user's note" in x]
            user = S.user_message(request=req, chain=list(inc.patches), versions=self.versions(),
                                  policy_text=self.patch_policy().describe(),
                                  digest_excerpt=digest_for(self.context(), self.proposer.dctx)[:20000],
                                  declined_notes=declined)
            from fermat_node.profile import render as render_profile

            tools = S.mirror_tools(mirror, render_profile(st.profile_summary, n=40) if st.profile_summary else None,
                                   chain=list(inc.patches), policy=self.patch_policy(), versions=self.versions(),
                                   repo_hint=req.target.repo)
            n = st.next_llm_call
            try:
                out, _rec = self.llm.tool_loop("specialist", prompt("specialist"), user, tools, S.SpecialistOutput,
                                               loop_cfg=self.cfg.specialist)
            except LLMBudgetExceeded:
                raise
            except Exception as e:  # a failed loop declines this request; it never blocks the session
                r.stage = "declined_specialist"
                r.specialist = {"rationale": f"specialist failed: {e}"[:1500], "llm_call": n}
                self.store.save_candidate(r)
                self.event("specialist_failed", cid=cid, error=str(e))
                continue
            info = out.model_dump(exclude={"diff"})
            info["llm_call"] = n
            patch, why = S.to_patch(out, req.target.repo, self.versions())
            if patch is None:
                r.stage = "declined_specialist"
                info["rationale"] = why if out.status == "diff" else out.rationale
                r.specialist = info
            else:
                r.specialist = info
                r.change = r.change.model_copy(update={"patches": [patch]})
                r.stage = "proposed"
            self.store.save_candidate(r)
            self.event("authored", cid=cid, status=r.stage, sha256=patch.sha256 if patch else None)
        self.next_step("REVIEW")

    def gate_patch_candidate(self, r: CandidateRecord, inc: EffectiveConfig) -> list[str]:
        """The diff gate against the mirror plus the incumbent chain (spec 2 §9.4, §15). Seals the patches with
        their pre-images on success."""
        from .space.patches import gate_patch

        mirror = self.mirror()
        if mirror is None:
            return ["no verified source mirror for the installed versions (run `fermat source sync`)"]
        reasons, sealed = [], []
        chain = list(inc.patches)
        for p in r.change.patches:
            g = gate_patch(p, chain, mirror, self.patch_policy())
            reasons += g.reasons
            if g.ok:
                p = p.sealed().model_copy(update={"preimages": g.preimages})
                sealed.append(p)
                chain.append(p)
            r.gate_detail = {"stats": g.stats, "files": sorted(g.files)}
        if not reasons:
            r.change = r.change.model_copy(update={"patches": sealed})
        return reasons

    def queue_for_approval(self, r: CandidateRecord) -> None:
        item = self.approvals().add(session=self.state.session_id, candidate=r.change.id, patches=r.change.patches,
                                    title=r.change.title, hypothesis=r.change.hypothesis,
                                    rationale=(r.specialist or {}).get("rationale", ""),
                                    request=r.patch_request or {},
                                    gate={"reasons": [], "stats": (r.gate_detail or {}).get("stats", {})},
                                    critic=r.critic or {})
        r.approval, r.stage = item.id, "awaiting_approval"
        self.event("approval_queued", cid=r.change.id, approval=item.id)
        self.log(f"patch candidate {r.change.id} awaits approval: fermat approvals {self.state.session_id}")

    def regate_carried(self, cid: str, inc: EffectiveConfig, seen: dict) -> list[str]:
        """An approved patch from an earlier cycle, re-based on the current incumbent. The approved diffs must still
        apply unchanged; otherwise it is rejected (a new request is needed)."""
        r = self.store.load_candidate(cid)
        approved = [p.sha256 for p in r.change.patches]
        reasons = self.gate_patch_candidate(r, inc)
        if not reasons and [p.sha256 for p in r.change.patches] != approved:
            reasons.append("internal: the gated diff differs from the approved one")
        eff = materialize(inc, r.change.delta())
        if not reasons:
            dig = eff.digest()
            if dig in seen:
                reasons.append(f"duplicate of {seen[dig]} (same effective configuration)")
            seen[dig] = cid
        r.change = r.change.model_copy(update={"parent": self.state.incumbent})
        r.effective = eff
        if reasons:
            r.stage, r.gate_reasons = "rejected_gate", ["after approval: " + x for x in reasons]
        else:
            r.stage, r.cycle = "gated", self.state.cycle
        self.store.save_candidate(r)
        return reasons

    def c_plan(self) -> None:
        st, cs = self.state, self.state.cycle_state
        vetoes = []
        if cs.replanned:
            vetoes = [f"{cid}: {(self.store.load_candidate(cid).critic or {}).get('reason')}" for cid in cs.candidates]
        self.check_stop()
        ctx = self.context(vetoes)
        k = self.cfg.budget.candidates_per_cycle
        recipes = []
        if (st.cycle == 1 and not cs.replanned and self.cfg.proposer.kb_warm_start
                and isinstance(self.proposer, LLMProposer)):  # random/tpe baselines stay pure (spec 2 §7.1)
            recipes = recipe.proposals(ctx.kb_hits, max_n=min(2, k))
        proposals = recipes + (self.proposer.propose(ctx, k - len(recipes)) if k > len(recipes) else [])
        parse_rej = getattr(self.proposer, "rejected_at_parse", [])
        if parse_rej:
            st.last_gate_rejections = [f"malformed candidate {x}" for x in parse_rej]
        new_ids = []
        for p in proposals[:k]:
            cid = self.new_cid()
            p.delta = coerce_enum_types(p.delta, self.allow)
            ch = ChangeSet(id=cid, kind="config", parent=st.incumbent, title=p.title[:80],
                           hypothesis=p.hypothesis[:600], predicted_gain_pct=p.predicted_gain_pct,
                           risk=p.risk if p.risk in ("low", "medium", "high") else "medium",
                           proposer=p.proposer or self.proposer.name, **p.delta.model_dump())
            self.store.save_candidate(CandidateRecord(change=ch, cycle=st.cycle))
            new_ids.append(cid)
        patch_ids = []
        if self.patches_on and not cs.replanned:
            for req in getattr(self.proposer, "last_patch_requests", [])[: self.cfg.patch.requests_per_cycle]:
                cid = self.new_cid()
                ch = ChangeSet(id=cid, kind="patch", parent=st.incumbent, title=req.title[:80],
                               hypothesis=req.hypothesis[:600], predicted_gain_pct=req.predicted_gain_pct,
                               risk=req.risk, proposer="llm:planner")
                self.store.save_candidate(CandidateRecord(change=ch, cycle=st.cycle, stage="requested",
                                                          patch_request=req.model_dump()))
                patch_ids.append(cid)
        new_ids += patch_ids
        cs.candidates += new_ids
        self.event("planned", cycle=st.cycle, candidates=new_ids, patch_requests=patch_ids,
                   analysis=getattr(self.proposer, "last_analysis", None))
        if not new_ids:
            if cs.replanned:  # the re-plan after an all-veto produced nothing usable
                cs.approved = []
                self.next_step("GATE")
                return
            st.cycle_state = None
            st.cycles_without_keep += 1
            self.save()
            raise StopSession("proposer_exhausted")
        self.next_step("AUTHOR" if patch_ids else "REVIEW")

    def c_review(self) -> None:
        st, cs = self.state, self.state.cycle_state
        live = [cid for cid in cs.candidates if self.store.load_candidate(cid).stage in ("proposed", "vetoed")]
        reviewed = {cid for cid in live if self.store.load_candidate(cid).critic is not None}
        todo = [cid for cid in live if cid not in reviewed]
        if not (isinstance(self.proposer, LLMProposer) and self.cfg.llm.critic) or not todo:
            cs.approved = [cid for cid in live
                           if (self.store.load_candidate(cid).critic or {}).get("verdict", "approve") == "approve"]
            self.next_step("GATE")
            return
        ctx = self.context()
        props = []
        for cid in todo:
            r = self.store.load_candidate(cid)
            note = ""
            if r.change.kind == "patch":
                note = (f"planner's patch request: {json.dumps(r.patch_request)}\n"
                        f"specialist's answer: {json.dumps(r.specialist)}")
            props.append((cid, Proposal(delta=r.change.delta(), title=r.change.title, hypothesis=r.change.hypothesis,
                                        predicted_gain_pct=r.change.predicted_gain_pct, risk=r.change.risk,
                                        note=note)))
        verdicts = self.proposer.review(ctx, props)
        approved = []
        for cid in todo:
            r = self.store.load_candidate(cid)
            r.critic = verdicts[cid]
            if verdicts[cid]["verdict"] == "veto":
                r.stage = "vetoed"
            else:
                approved.append(cid)
            self.store.save_candidate(r)
        self.event("reviewed", cycle=st.cycle, approved=approved, vetoed=[c for c in todo if c not in approved])
        if not approved and not cs.replanned:
            cs.replanned = True
            self.save()
            self.next_step("PLAN")
            return
        cs.approved = approved
        self.next_step("GATE")

    def c_gate(self) -> None:
        st, cs = self.state, self.state.cycle_state
        inc = effective_of(self.store, st.incumbent)
        seen: dict[str, str] = {EffectiveConfig().digest(): "stock", inc.digest(): st.incumbent or "stock"}
        # A candidate being gated now must not count as its own earlier self: `approved` holds this cycle's,
        # `carried` the approved patches of earlier cycles, whose `effective` was saved when they were queued.
        regating = set(cs.approved) | set(cs.carried)
        for r in self.store.candidates():
            if r.effective is not None and r.change.id not in regating:
                seen.setdefault(r.effective.digest(), r.change.id)
        rejections, gated, queued = [], [], []
        for cid in cs.carried:  # approved patches from earlier cycles go first (spec 2 §9.2)
            if self.store.load_candidate(cid).stage != "awaiting_approval":
                continue
            why = self.regate_carried(cid, inc, seen)
            if why:
                rejections += [f"{cid}: {x}" for x in why]
            else:
                gated.append(cid)
        for cid in cs.approved:
            r = self.store.load_candidate(cid)
            patch_reasons = self.gate_patch_candidate(r, inc) if r.change.kind == "patch" else []
            eff = materialize(inc, r.change.delta())
            reasons, lossy = gate(eff, self.allow, policy=self.cfg.accuracy.policy,
                                  min_model_len=self.cfg.workload.isl + self.cfg.workload.osl)
            r.change = r.change.model_copy(update={"lossy": lossy})
            reasons = patch_reasons + reasons
            if r.change.delta().is_empty():
                reasons.append("empty change")
            dig = eff.digest()
            if not reasons and dig in seen:
                reasons.append(f"duplicate of {seen[dig]} (same effective configuration)")
            f = self.feasibility(eff)
            r.feasibility = f.as_dict()
            if not reasons and not f.feasible:
                reasons += [f"infeasible: {x}" for x in f.reasons]
            r.effective = eff
            if reasons:
                r.stage, r.gate_reasons = "rejected_gate", reasons
                rejections += [f"{cid} ({r.change.title}): {x}" for x in reasons]
            elif r.change.kind == "patch" and self.cfg.patch.require_approval:
                seen[dig] = cid
                self.queue_for_approval(r)
                queued.append(cid)
            else:
                r.stage = "gated"
                seen[dig] = cid
                gated.append(cid)
            self.store.save_candidate(r)
        st.last_gate_rejections = rejections + [x for x in st.last_gate_rejections if x.startswith("malformed")]
        cs.gated = gated
        self.event("gated", cycle=st.cycle, gated=gated, rejected=len(rejections), awaiting_approval=queued)
        self.next_step("SCREEN" if gated else "LEARN")

    def c_screen(self) -> None:
        st, cs = self.state, self.state.cycle_state
        inc_label = st.incumbent or "stock"
        inc = effective_of(self.store, st.incumbent)
        size = max(1, self.cfg.node.max_parallel - 1)
        if not cs.screen_batches:
            for i in range(0, len(cs.gated), size):
                cs.screen_batches.append({"control": None, "trials": {c: None for c in cs.gated[i:i + size]},
                                          "rerun": False, "done": False})
            self.save()
        for b in cs.screen_batches:
            if b["done"]:
                continue
            if b["control"] is None:
                b["control"] = self.new_tid()
                for c in b["trials"]:
                    b["trials"][c] = self.new_tid()
                self.save()
            specs = [T.screen_spec(self.cfg, st.session_id, b["control"], inc_label, inc)]
            for cid, tid in b["trials"].items():
                specs.append(T.screen_spec(self.cfg, st.session_id, tid, cid, effective_of(self.store, cid)))
            self.check_stop()
            recs = self.run_trials(specs)
            ctrl = recs[b["control"]]
            if ctrl.classification != "ok":
                if not b["rerun"]:
                    b["rerun"], b["control"] = True, None
                    self.event("screen_control_failed", cycle=st.cycle, classification=ctrl.classification)
                    self.save()
                    return  # re-enter: the batch is re-planned with new trial ids
                cs.abandoned = f"screening control failed twice ({ctrl.classification})"
                for cid in b["trials"]:
                    r = self.store.load_candidate(cid)
                    r.failure_class = "infra_failed"
                    r.stage = "screened"
                    self.store.save_candidate(r)
                b["done"] = True
                self.save()
                continue
            m_ctrl = self.measure(ctrl, inc_label)
            for cid, tid in b["trials"].items():
                rec, r = recs[tid], self.store.load_candidate(cid)
                r.screen_trial, r.control_trial, r.stage = tid, b["control"], "screened"
                r.failure_class = rec.classification
                arm = rec.result.arm(cid) if rec.result else None
                if arm is not None and arm.status != "ok":
                    r.failure_hint = arm.failure_hint
                if rec.classification == "ok":
                    m = self.measure(rec, cid)
                    r.screen_gain = stats.gain(m_ctrl.mean, m.mean)
                    r.measurement = m
                self.store.save_candidate(r)
            b["done"] = True
            self.save()
        thr = self.cfg.measure.screen_advance_threshold
        ranked = sorted((self.store.load_candidate(c) for c in cs.gated), key=lambda r: -(r.screen_gain or -1e9))
        cs.to_confirm = [r.change.id for r in ranked if r.failure_class == "ok" and r.screen_gain is not None
                         and r.screen_gain >= thr][: self.cfg.measure.advance_top]
        self.event("screened", cycle=st.cycle, gains={c: self.store.load_candidate(c).screen_gain for c in cs.gated},
                   advance=cs.to_confirm)
        self.next_step("CONFIRM" if cs.to_confirm else "DECIDE")

    def c_confirm(self) -> None:
        st, cs = self.state, self.state.cycle_state
        inc_label = st.incumbent or "stock"
        inc = effective_of(self.store, st.incumbent)
        stock_sets = self.stock_sets()
        for cid in cs.to_confirm:
            r = self.store.load_candidate(cid)
            if r.stage in ("confirmed", "decided"):
                continue
            if cid not in cs.confirm_trials:
                cs.confirm_trials[cid] = self.new_tid()
                self.save()
            tid = cs.confirm_trials[cid]
            spec = T.confirm_spec(self.cfg, st.session_id, tid, inc_label, inc, cid, r.effective)
            self.check_stop()
            rec = self.run_trials([spec])[tid]
            r.confirm_trial = tid
            r.failure_class = rec.classification
            arm = rec.result.arm(cid) if rec.result else None
            if arm is not None and arm.status != "ok":
                r.failure_hint = arm.failure_hint
            if rec.classification == "ok":
                ma, mb = self.measure(rec, inc_label), self.measure(rec, cid)
                r.measurement = mb
                r.gain = stats.gain(ma.mean, mb.mean)
                r.ci95 = self.gain_ci(rec, ma, mb)
                cand_set = arm.accuracy.sets.get("proxy") if arm and arm.accuracy else None
                if cand_set is not None and "proxy" in stock_sets:
                    ok, detail = stats.accuracy_gate(stock_sets["proxy"], cand_set,
                                                     max_drop_points=self.cfg.accuracy.max_drop_points,
                                                     policy=self.cfg.accuracy.policy)
                    detail["ref_exact_match"] = self._ref_match(arm)
                    detail["task"] = self.cfg.accuracy.task
                    lp_ok, lp = self.logprob_check(arm)
                    if lp is not None:
                        detail["logprob"] = lp
                    detail["task_passed"], detail["passed"] = ok, ok and lp_ok
                    r.accuracy_detail = detail
                    r.accuracy_delta_points = cand_set.accuracy - stock_sets["proxy"].accuracy
                    if not (ok and lp_ok):
                        r.failure_class = "accuracy_failed"
                else:
                    r.accuracy_detail = {"passed": False, "reason": "no accuracy result"}
                    r.failure_class = "accuracy_failed"
            r.stage = "confirmed"
            self.store.save_candidate(r)
            self.crash_hook("after_confirm")
        self.next_step("DECIDE")

    def _ref_match(self, arm) -> float | None:
        rec = self.store.load_trial(self.state.stock_trial)
        s = rec.result.arm("stock") if rec and rec.result else None
        a, b = (s.accuracy.ref_outputs if s and s.accuracy else None), (arm.accuracy.ref_outputs if arm.accuracy else None)
        if not a or not b:
            return None
        return sum(1 for x, y in zip(a, b) if x == y) / max(1, min(len(a), len(b)))

    def c_decide(self) -> None:
        st, cs = self.state, self.state.cycle_state
        o = self.cfg.objective
        keeps: list[CandidateRecord] = []
        for cid in cs.gated:
            r = self.store.load_candidate(cid)
            if r.decision is not None or r.stage == "decided":
                continue
            if r.stage == "confirmed":
                if r.failure_class in ("ok", "accuracy_failed") and r.gain is not None:
                    slo_ok, slo_why = slo_check(r.measurement.p99_tpot_ms, r.measurement.p99_ttft_ms,
                                                slo_tpot=o.slo_p99_tpot_ms, slo_ttft=o.slo_p99_ttft_ms)
                    d = decide(gain=r.gain, ci=r.ci95, min_gain=self.cfg.measure.min_gain,
                               accuracy_passed=r.failure_class != "accuracy_failed", slo_ok=slo_ok, slo_reason=slo_why)
                    r.decision, r.decision_reason = d.decision, d.reason
                elif r.failure_class == "infra_failed":
                    r.decision_reason = "confirm trial failed for infrastructure reasons; not decided"
                else:
                    r.decision, r.decision_reason = "reject", f"confirm failed: {r.failure_class}"
                r.stage = "decided"
            elif r.stage == "screened" and r.failure_class not in ("ok", "infra_failed", None):
                r.decision, r.decision_reason, r.stage = "reject", f"screen failed: {r.failure_class}", "decided"
            if r.decision == "keep":
                keeps.append(r)
            self.store.save_candidate(r)
        if keeps:
            best = max(keeps, key=lambda r: r.gain)
            for r in keeps:
                if r is not best:
                    r.decision = "inconclusive"
                    r.decision_reason = (f"superseded: {best.change.id} kept in the same cycle with a larger gain; "
                                         "re-propose on top of the new incumbent")
                    self.store.save_candidate(r)
            st.incumbent = best.change.id
            st.incumbent_chain.append(best.change.id)
            st.incumbent_measurement = best.measurement
            st.cumulative_gain = (1 + st.cumulative_gain) * (1 + best.gain) - 1
            cs.keep = best.change.id
            st.cycles_without_keep = 0
            self.log(f"keep {best.change.id}: {best.decision_reason}")
        else:
            st.cycles_without_keep += 1
        cs.decided = [c for c in cs.gated if self.store.load_candidate(c).decision is not None]
        self.event("decided", cycle=st.cycle, keep=cs.keep,
                   decisions={c: self.store.load_candidate(c).decision for c in cs.gated})
        self.next_step("LEARN")

    def c_learn(self) -> None:
        st, cs = self.state, self.state.cycle_state
        decided = [self.store.load_candidate(c) for c in cs.decided]
        decided = [r for r in decided if r.lesson is None and r.failure_class != "infra_failed"]
        if decided:
            items: dict[str, dict] = {}
            if isinstance(self.proposer, LLMProposer) and self.llm is not None:
                ctx = self.context()
                from .proposers.llm import digest_for

                logs = {}
                for r in decided:
                    if r.failure_class not in (None, "ok", "accuracy_failed"):
                        tid = r.confirm_trial or r.screen_trial
                        trec = self.store.load_trial(tid) if tid else None
                        a = trec.result.arm(r.change.id) if trec and trec.result else None
                        if a and a.log_excerpt:
                            logs[r.change.id] = a.log_excerpt
                try:
                    items = analyst(self.llm, reference=self.reference,
                                    digest_text=digest_for(ctx, self.proposer.dctx), decided=decided, logs=logs)
                except LLMBudgetExceeded:
                    raise
                except Exception as e:  # analyst failure never blocks the session
                    self.event("analyst_failed", error=str(e))
            for r in decided:
                it = items.get(r.change.id) or template_lesson(r)
                r.outcome_summary, r.lesson = it["outcome_summary"], it["lesson"]
                r.lesson_confidence = it.get("confidence", "low")
                self.store.save_candidate(r)
                st.lessons.append({"cid": r.change.id, "cycle": st.cycle, "lesson": r.lesson,
                                   "confidence": r.lesson_confidence})
        self.event("cycle_end", cycle=st.cycle, keep=cs.keep, abandoned=cs.abandoned)
        st.cycle_state = None
        self.save()

    # ---------------------------------------------------------------- finalize / report

    def p_finalize(self) -> None:
        st = self.state
        if st.incumbent is None:
            st.final = {"skipped": "no candidate was kept; the stock configuration is the result",
                        "gain": 0.0}
            self.set_phase("SWEEP")
            return
        if st.final_trial is None:
            st.final_trial = self.new_tid()
            self.save()
        inc = effective_of(self.store, st.incumbent)
        spec = T.confirm_spec(self.cfg, st.session_id, st.final_trial, "stock", EffectiveConfig(), "incumbent", inc,
                              kind="final", acc_sets=("heldout",))
        if self.store.stop_marker():
            raise StopSession("user", finalize=False)
        rec = self.run_trials([spec])[spec.trial_id]
        final: dict = {"trial": spec.trial_id, "incumbent": st.incumbent, "classification": rec.classification}
        if rec.classification == "ok":
            ma, mb = self.measure(rec, "stock"), self.measure(rec, "incumbent")
            final.update(stock=ma.model_dump(), incumbent_measurement=mb.model_dump(), gain=stats.gain(ma.mean, mb.mean),
                         ci95=self.gain_ci(rec, ma, mb))
            arm = rec.result.arm("incumbent")
            ss = self.stock_sets()
            if arm and arm.accuracy and "heldout" in arm.accuracy.sets and "heldout" in ss:
                ok, detail = stats.accuracy_gate(ss["heldout"], arm.accuracy.sets["heldout"],
                                                 max_drop_points=self.cfg.accuracy.max_drop_points,
                                                 policy=self.cfg.accuracy.policy)
                lp_ok, lp = self.logprob_check(arm)
                if lp is not None:
                    detail["logprob"] = lp
                detail["task"], detail["task_passed"], detail["passed"] = self.cfg.accuracy.task, ok, ok and lp_ok
                ok = ok and lp_ok
                final["heldout_gate"] = detail
                if not ok:
                    prev = st.incumbent_chain[-2] if len(st.incumbent_chain) > 1 else None
                    final["recommendation"] = (f"the final incumbent {st.incumbent} FAILED the held-out accuracy "
                                               f"gate; recommend {prev or 'stock'} (last incumbent that passed the "
                                               "proxy gate before it) and re-run FINALIZE for it")
        st.final = final
        self.save()
        self.set_phase("SWEEP")

    def p_report(self) -> None:
        from .report import write_report

        st = self.state
        records = self.kb_records()
        n = self.kb.append(records) if self.kb is not None else 0
        st.done = True
        if st.stop_reason is None:
            st.stop_reason = "completed"
        st.budgets.wall_seconds = self.wall_used()
        self.save()
        path = write_report(self.store, self.cfg, st, self.allow, versions=self.versions())
        self.event("report", path=str(path), kb_records=n)
        self.log(f"report: {path} ({n} KB records)")
        self.set_phase("DONE")

    def kb_records(self) -> list[dict]:
        from .kb import admissible, make_record

        out = []
        params = None
        st = self.state
        for r in self.store.candidates():
            if admissible(r):
                out.append(make_record(r, session_id=st.session_id, cfg=self.cfg, versions=self.versions(),
                                       model_name=self.model_name, params_b=params, metric=self.metric,
                                       baseline_metric=st.stock.mean if st.stock else None))
        return out

