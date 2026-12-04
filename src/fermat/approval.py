"""Approval queue for LLM-written code (spec 2 §16).

Every gated patch candidate waits in `runs/<session>/approvals/<id>.json` until the user approves or declines it
with `fermat approve` / `fermat decline`. An approval records who approved, when, and the exact sha256 of every
diff; the coordinator runs a candidate only if the hashes it would run equal the approved ones (a changed hash
is a new item). The files are the interface between the user and a running or resumable session: the
coordinator only reads decisions, and only `fermat approve` / `fermat decline` write them.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .models import Patch

SANDBOX_NOTE = (
    "Approved code runs inside the vLLM server of a trial job on the node, under your account. It is not "
    "contained: a malicious patch could do anything you can do there. The protections are the diff gate, your "
    "approval of the exact content, the specialist's lack of network tools, the overlay (the venv is never "
    "modified) and per-job directories (spec 2 §16)."
)


class Decision(BaseModel):
    by: str
    at: str
    note: str = ""
    hashes: list[str]


class ApprovalItem(BaseModel):
    id: str  # "a0001"
    session: str
    candidate: str  # candidate id, e.g. "c0012"
    kind: Literal["patch"] = "patch"
    created: str
    state: Literal["pending", "approved", "declined"] = "pending"
    title: str = ""
    hypothesis: str = ""
    rationale: str = ""  # the specialist's
    request: dict = {}  # the planner's patch request
    patches: list[Patch]
    gate: dict = {}  # {"reasons": [], "stats": {...}}
    critic: dict = {}  # {"verdict": ..., "notes": ...}
    decision: Decision | None = None

    def hashes(self) -> list[str]:
        return [hashlib.sha256(p.diff.encode("utf-8")).hexdigest() for p in self.patches]


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ApprovalQueue:
    def __init__(self, session_root: Path):
        self.root = session_root / "approvals"

    def _path(self, aid: str) -> Path:
        if not (aid.startswith("a") and aid[1:].isdigit()):
            raise ValueError(f"bad approval id {aid!r}")
        return self.root / f"{aid}.json"

    def _write(self, item: ApprovalItem) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self._path(item.id)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(item.model_dump_json(indent=1))
        os.replace(tmp, p)

    def items(self) -> list[ApprovalItem]:
        if not self.root.exists():
            return []
        return [ApprovalItem.model_validate_json(p.read_text()) for p in sorted(self.root.glob("a*.json"))]

    def get(self, aid: str) -> ApprovalItem:
        p = self._path(aid)
        if not p.exists():
            raise KeyError(aid)
        return ApprovalItem.model_validate_json(p.read_text())

    def for_candidate(self, cid: str) -> ApprovalItem | None:
        hits = [i for i in self.items() if i.candidate == cid]
        return hits[-1] if hits else None

    def add(self, *, session: str, candidate: str, patches: list[Patch], title: str = "", hypothesis: str = "",
            rationale: str = "", request: dict | None = None, gate: dict | None = None,
            critic: dict | None = None) -> ApprovalItem:
        items = self.items()
        same = [i for i in items if i.candidate == candidate and i.hashes() == [p.sealed().sha256 for p in patches]]
        if same:
            return same[-1]
        aid = f"a{len(items) + 1:04d}"
        item = ApprovalItem(id=aid, session=session, candidate=candidate, created=_now(), title=title,
                            hypothesis=hypothesis, rationale=rationale, request=request or {},
                            patches=[p.sealed() for p in patches], gate=gate or {}, critic=critic or {})
        self._write(item)
        return item

    def decide(self, aid: str, approve: bool, *, note: str = "", user: str | None = None) -> ApprovalItem:
        item = self.get(aid)
        if item.state != "pending":
            raise ValueError(f"{aid} is already {item.state}")
        hashes = item.hashes()
        if any(h != p.sha256 for h, p in zip(hashes, item.patches)):
            raise ValueError(f"{aid}: a diff no longer matches its recorded sha256; not deciding on altered content")
        item.state = "approved" if approve else "declined"
        item.decision = Decision(by=user or getpass.getuser(), at=_now(), note=note, hashes=hashes)
        self._write(item)
        return item

    def status(self, cid: str, patches: list[Patch]) -> str:
        """'approved' only if the candidate's current diffs are exactly the approved ones; else the item's state
        ('pending', 'declined') or 'missing'."""
        item = self.for_candidate(cid)
        if item is None:
            return "missing"
        want = [p.sealed().sha256 for p in patches]
        if item.state == "approved":
            return "approved" if item.decision and item.decision.hashes == want == item.hashes() else "pending"
        return item.state


def render(item: ApprovalItem, *, diffs: bool = True) -> str:
    lines = [f"[{item.id}] {item.state.upper()}  candidate {item.candidate}  ({item.session})",
             f"  title: {item.title}", f"  hypothesis: {item.hypothesis}"]
    if item.rationale:
        lines.append(f"  specialist's rationale: {item.rationale}")
    if item.critic:
        lines.append(f"  critic: {item.critic.get('verdict')} {item.critic.get('notes', '')}".rstrip())
    st = item.gate.get("stats") or {}
    lines.append(f"  gate: passed; {st.get('changed_lines', '?')} changed lines in {st.get('files', '?')}")
    for p in item.patches:
        prov = f", upstream {p.upstream.get('commit')}" if p.upstream else ""
        lines.append(f"  patch {p.repo} {p.base_version} sha256 {p.sha256} ({p.origin}{prov})")
        if diffs:
            lines += ["    " + x for x in p.diff.rstrip("\n").split("\n")]
    if item.decision:
        d = item.decision
        lines.append(f"  decided by {d.by} at {d.at}" + (f": {d.note}" if d.note else ""))
    return "\n".join(lines)


def to_json(item: ApprovalItem) -> str:
    return json.dumps(item.model_dump(), indent=1)
