"""Knowledge base (spec §14.1): kb/experiences.jsonl, appended at REPORT time, git-tracked.

Admission is strict and deterministic: candidates with a confirm trial (any decision), or with a
deterministic failure (server_failed with hint unsupported_arg / config_error / oom). Never
screening-only results, never infra failures.
Retrieval levels: (1) same model + workload + versions, (2) same model + versions,
(3) same family + versions, (4) same family; within a level current-protocol records first (spec 2 §5.2),
then kept, then by |gain|. Max 8.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .models import CandidateRecord

DETERMINISTIC_HINTS = {"unsupported_arg", "config_error", "oom"}
# Measurement protocol (spec 2 §5.2). 1: one prompt seed for warm-up and all benches (partly cached workload)
# and a two-instance bootstrap CI; records without the field are protocol 1. 2: from commit e994ede.
PROTOCOL = 2
VERSION_KEYS = ("cann", "vllm_ascend", "vllm", "torch_npu")


def admissible(r: CandidateRecord) -> bool:
    if r.failure_class == "infra_failed":
        return False
    if r.confirm_trial and r.decision is not None:
        return True
    if r.failure_class == "overlay_not_loaded":  # deterministic for a patch (spec 2 §14.2)
        return True
    return r.failure_class == "server_failed" and r.failure_hint in DETERMINISTIC_HINTS


def make_record(r: CandidateRecord, *, session_id: str, cfg, versions: dict, model_name: str,
                params_b: float | None, metric: str, baseline_metric: float | None) -> dict:
    created = datetime.now(timezone.utc)
    outcome = {"keep": "kept", "reject": "rejected", "inconclusive": "inconclusive"}.get(r.decision or "", "failed")
    d = r.change.delta().model_dump(exclude={"patches"})
    if r.change.patches:  # spec 2 §10.4: hashes and provenance only; the diff stays in the session directory
        d["patches"] = [{"repo": p.repo, "base_version": p.base_version, "sha256": p.sha256, "origin": p.origin,
                         "upstream": p.upstream} for p in r.change.patches]
    cand_metric = r.measurement.mean if r.measurement else None
    return {
        "id": f"kb-{created:%Y-%m-%d}-{session_id}-{r.change.id}",
        "created": created.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": session_id,
        "hardware": "910B3",
        "versions": {k: versions.get(k) for k in VERSION_KEYS},
        "model": {"name": model_name, "family": cfg.model.family, "moe": cfg.model.moe, "mla": cfg.model.mla,
                  "params_b": params_b},
        "workload": {"isl": cfg.workload.isl, "osl": cfg.workload.osl, "concurrency": cfg.workload.concurrency,
                     "tp": cfg.workload.tp},
        "change": d, "baseline_metric": baseline_metric, "candidate_metric": cand_metric, "metric": metric,
        "gain": r.gain, "ci95": list(r.ci95) if r.ci95 else None,
        "accuracy_delta_points": r.accuracy_delta_points,
        "outcome": outcome, "failure_class": r.failure_class if r.failure_class not in (None, "ok") else None,
        "lesson": r.lesson or "", "evidence": "confirm" if r.confirm_trial else "deterministic_failure",
        "protocol": PROTOCOL, "kind": r.change.kind,
    }


class KB:
    def __init__(self, path: Path):
        self.path = Path(path)

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def append(self, records: list[dict]) -> int:
        existing = {r["id"] for r in self.all()}
        new = [r for r in records if r["id"] not in existing]
        if new:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                for r in new:
                    f.write(json.dumps(r, sort_keys=True) + "\n")
        return len(new)

    def query(self, *, model: str | None = None, family: str | None = None, workload: dict | None = None,
              versions: dict | None = None, limit: int = 8) -> list[dict]:
        def vmatch(r):
            return versions is not None and all(r.get("versions", {}).get(k) == versions.get(k) for k in VERSION_KEYS)

        def level(r) -> int | None:
            same_model = model is not None and r.get("model", {}).get("name") == model
            same_family = family and r.get("model", {}).get("family") == family
            same_wl = workload is not None and r.get("workload") == workload
            if same_model and same_wl and vmatch(r):
                return 1
            if same_model and vmatch(r):
                return 2
            if same_family and vmatch(r):
                return 3
            if same_family or (same_model and versions is None):
                return 4
            return None

        scored = []
        for r in self.all():
            lv = level(r)
            if lv is not None:
                scored.append((lv, 0 if protocol_of(r) >= PROTOCOL else 1, 0 if r.get("outcome") == "kept" else 1,
                               -abs(r.get("gain") or 0.0), r["id"], dict(r, _level=lv)))
        scored.sort(key=lambda t: t[:5])
        return [t[5] for t in scored[:limit]]

    def mark_protocol(self) -> int:
        """Add "protocol": 1 to records written before the field existed (spec 2 §5.2). Returns how many."""
        recs = self.all()
        n = sum(1 for r in recs if "protocol" not in r)
        if n:
            text = "".join(json.dumps(dict(r, protocol=protocol_of(r)), sort_keys=True) + "\n" for r in recs)
            tmp = self.path.with_suffix(".jsonl.tmp")
            tmp.write_text(text)
            tmp.replace(self.path)
        return n


def protocol_of(r: dict) -> int:
    return int(r.get("protocol", 1))
