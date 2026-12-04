"""Session state and persistence (spec §7).

state.json is rewritten atomically (tmp + fsync + rename). events.jsonl is
appended and fsynced before the change it records counts as done. A user stop
is a marker file (`stop_requested`) so that the running coordinator's own
state writes cannot overwrite it.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .models import CandidateRecord, ChangeSet, EffectiveConfig, Measurement, TrialRecord


def utcnow_iso(t: float | None = None) -> str:
    dt = datetime.fromtimestamp(t, tz=timezone.utc) if t is not None else datetime.now(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Budgets(BaseModel):
    npu_seconds: float = 0.0
    llm_usd: float = 0.0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_cache_read_tokens: int = 0
    llm_cache_write_tokens: int = 0
    llm_calls: int = 0
    wall_start: float = 0.0  # executor clock
    wall_seconds: float = 0.0


class CycleState(BaseModel):
    """Per-cycle working state, so a resumed coordinator continues mid-cycle."""

    cycle: int
    step: str = "PLAN"  # PLAN [AUTHOR] REVIEW GATE SCREEN CONFIRM DECIDE LEARN
    carried: list[str] = []  # approved patch candidates from earlier cycles, screened ahead of new ones (spec 2 §9.2)
    carry_only: bool = False  # a cycle started only to screen approved patches (no PLAN)
    candidates: list[str] = []  # all ids proposed this cycle
    approved: list[str] = []
    gated: list[str] = []
    screen_batches: list[dict] = []  # [{"control": tid, "trials": {cid: tid}, "rerun": bool}]
    to_confirm: list[str] = []
    confirm_trials: dict[str, str] = {}  # cid -> tid
    decided: list[str] = []
    replanned: bool = False  # the planner was asked once more after an all-veto
    keep: str | None = None
    abandoned: str | None = None  # reason, when the cycle was abandoned as infra failure


class SessionState(BaseModel):
    session_id: str
    name: str
    phase: str = "INIT"
    cycle: int = 0
    cycle_state: CycleState | None = None
    incumbent: str | None = None  # candidate id; None = stock
    incumbent_chain: list[str] = []  # ids of all keeps, in order
    stock: Measurement | None = None
    stock_trial: str | None = None
    incumbent_measurement: Measurement | None = None
    cumulative_gain: float = 0.0
    budgets: Budgets = Budgets()
    pending_trials: list[str] = []
    next_candidate: int = 1
    next_trial: int = 1
    next_llm_call: int = 1
    cycles_without_keep: int = 0
    consecutive_infra: int = 0
    last_gate_rejections: list[str] = []
    lessons: list[dict] = []  # [{"cid", "cycle", "lesson", "confidence"}], latest last
    final_trial: str | None = None
    final: dict | None = None
    sweep_trials: dict[str, str] = {}  # arm label -> trial id (spec 2 §6.4)
    profile_trials: dict[str, str] = {}  # profiled config ("stock" or candidate id) -> trial id (spec 2 §6.3)
    profile_for: str | None = None  # the config the current profile_summary describes
    profile_summary: dict | None = None
    sweep: dict | None = None
    stop_requested: bool = False
    stop_reason: str | None = None
    est: dict = {}  # learned estimates: startup_s, out_tok_s, acc_s_per_q
    warnings: list[str] = []
    approval_wait_started: float | None = None  # executor clock; spec 2 §16 wait for pending approvals
    done: bool = False


class SessionStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    # ---------------------------------------------------------------- paths

    @property
    def state_path(self) -> Path:
        return self.root / "state.json"

    def trial_dir(self, tid: str) -> Path:
        return self.root / "trials" / tid

    def exists(self) -> bool:
        return self.state_path.exists()

    def create(self, state: SessionState, config_text: str, allowlist_hash: str) -> None:
        if self.root.exists() and any(self.root.iterdir()):
            raise FileExistsError(f"session directory {self.root} already exists")
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in ("candidates", "trials", "llm"):
            (self.root / sub).mkdir(exist_ok=True)
        atomic_write(self.root / "config.toml",
                     config_text.rstrip() + f"\n\n# frozen by fermat\n# allowlist_hash = \"{allowlist_hash}\"\n")
        self.save_state(state)
        self.event("session_created", session_id=state.session_id)

    # ---------------------------------------------------------------- state

    def load_state(self) -> SessionState:
        st = SessionState.model_validate_json(self.state_path.read_text())
        if (self.root / "stop_requested").exists():
            st.stop_requested = True
        return st

    def save_state(self, st: SessionState) -> None:
        atomic_write(self.state_path, st.model_dump_json(indent=1))

    def request_stop(self) -> None:
        atomic_write(self.root / "stop_requested", utcnow_iso() + "\n")
        self.event("stop_requested")

    def stop_marker(self) -> bool:
        return (self.root / "stop_requested").exists()

    # ---------------------------------------------------------------- events

    def event(self, _event: str, **data: Any) -> None:
        rec = {"time": utcnow_iso(), "event": _event, **data}
        with open(self.root / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def events(self) -> list[dict]:
        p = self.root / "events.jsonl"
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]

    # ---------------------------------------------------------------- candidates

    def save_candidate(self, rec: CandidateRecord) -> None:
        atomic_write(self.root / "candidates" / f"{rec.change.id}.json", rec.model_dump_json(indent=1))

    def load_candidate(self, cid: str) -> CandidateRecord:
        return CandidateRecord.model_validate_json((self.root / "candidates" / f"{cid}.json").read_text())

    def candidates(self) -> list[CandidateRecord]:
        d = self.root / "candidates"
        if not d.exists():
            return []
        return [CandidateRecord.model_validate_json(p.read_text()) for p in sorted(d.glob("c*.json"))]

    # ---------------------------------------------------------------- trials

    def save_trial(self, rec: TrialRecord) -> None:
        d = self.trial_dir(rec.spec.trial_id)
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "spec.json").exists():
            atomic_write(d / "spec.json", rec.spec.model_dump_json(indent=1))
        atomic_write(d / "record.json", rec.model_dump_json(indent=1))

    def load_trial(self, tid: str) -> TrialRecord | None:
        p = self.trial_dir(tid) / "record.json"
        return TrialRecord.model_validate_json(p.read_text()) if p.exists() else None

    def trials(self) -> list[TrialRecord]:
        d = self.root / "trials"
        if not d.exists():
            return []
        return [TrialRecord.model_validate_json(p.read_text()) for p in sorted(d.glob("t*/record.json"))]

    # ---------------------------------------------------------------- llm

    def save_llm(self, n: int, role: str, doc: dict) -> Path:
        p = self.root / "llm" / f"{n:04d}-{role}.json"
        atomic_write(p, json.dumps(doc, indent=1, default=str))
        return p

    def load_llm(self, n: int, role: str) -> dict | None:
        p = self.root / "llm" / f"{n:04d}-{role}.json"
        return json.loads(p.read_text()) if p.exists() else None


def new_session_id(name: str, t: float | None = None) -> str:
    dt = datetime.fromtimestamp(t, tz=timezone.utc) if t is not None else datetime.now(timezone.utc)
    return f"{name}-{dt.strftime('%Y%m%dT%H%M%S')}"


def find_unfinished(data_root: Path, name: str) -> str | None:
    """Most recent session with this name whose state is not done."""
    if not data_root.exists():
        return None
    rx = re.compile(rf"^{re.escape(name)}-\d{{8}}T\d{{6}}$")
    for d in sorted((p for p in data_root.iterdir() if p.is_dir() and rx.match(p.name)), reverse=True):
        sp = d / "state.json"
        if sp.exists():
            try:
                if not json.loads(sp.read_text()).get("done"):
                    return d.name
            except ValueError:
                continue
    return None


def effective_of(store: SessionStore, cid: str | None) -> EffectiveConfig:
    if cid is None:
        return EffectiveConfig()
    rec = store.load_candidate(cid)
    assert rec.effective is not None
    return rec.effective


def change_of(store: SessionStore, cid: str) -> ChangeSet:
    return store.load_candidate(cid).change
