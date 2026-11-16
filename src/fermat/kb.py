"""Knowledge base (spec §14.1): kb/experiences.jsonl, appended at REPORT time, git-tracked.

Admission is strict and deterministic: candidates with a confirm trial (any decision), or with a
deterministic failure (server_failed with hint unsupported_arg / config_error / oom). Never
screening-only results, never infra failures.
Retrieval levels: (1) same model + workload + versions, (2) same model + versions,
(3) same family + versions, (4) same family; within a level kept first, then by |gain|. Max 8.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .models import CandidateRecord

DETERMINISTIC_HINTS = {"unsupported_arg", "config_error", "oom"}
VERSION_KEYS = ("cann", "vllm_ascend", "vllm", "torch_npu")


def admissible(r: CandidateRecord) -> bool:
    if r.failure_class == "infra_failed":
        return False
    if r.confirm_trial and r.decision is not None:
        return True
    return r.failure_class == "server_failed" and r.failure_hint in DETERMINISTIC_HINTS


def make_record(r: CandidateRecord, *, session_id: str, cfg, versions: dict, model_name: str,
                params_b: float | None, metric: str, baseline_metric: float | None) -> dict:
    created = datetime.now(timezone.utc)
    outcome = {"keep": "kept", "reject": "rejected", "inconclusive": "inconclusive"}.get(r.decision or "", "failed")
    d = r.change.delta().model_dump()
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
                scored.append((lv, 0 if r.get("outcome") == "kept" else 1, -abs(r.get("gain") or 0.0), r["id"],
                               dict(r, _level=lv)))
        scored.sort(key=lambda t: t[:4])
        return [t[4] for t in scored[:limit]]
