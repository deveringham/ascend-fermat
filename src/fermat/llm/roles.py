"""LLM roles and output schemas (spec §12.3).

The wire schema for a proposed change is a list of {key, value_json} pairs
instead of free-form maps: strict JSON schemas (Anthropic structured outputs,
vLLM guided decoding) handle closed objects far better than open maps. The
coordinator converts it into the spec's ProposedChange / ChangeSet form.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator

from ..models import ConfigDelta
from .specialist import PatchRequest
from ..proposers.base import Proposal
from ..proposers.random import set_leaf

SECTIONS = ("server_args", "env", "compilation_config", "additional_config")


def _trunc(n: int):
    """A str that is truncated (not rejected) when the model exceeds the length limit."""
    return Annotated[str, BeforeValidator(lambda v: v[:n] if isinstance(v, str) else v)]


class ChangeItem(BaseModel):
    key: str  # dotted: "server_args.max-num-seqs", "env.TASK_QUEUE_ENABLE", "compilation_config.cudagraph_mode"
    value_json: str  # JSON-encoded value: "128", "true", "\"FULL_DECODE_ONLY\"", "[1,2,4,8]"


class ProposedChange(BaseModel):
    title: _trunc(80)
    hypothesis: _trunc(600)
    changes: list[ChangeItem]
    predicted_gain_pct: float | None
    risk: Literal["low", "medium", "high"]



class PlannerOutput(BaseModel):
    analysis: _trunc(1500)
    candidates: list[ProposedChange]
    stop_suggestion: str | None



class PlannerOutputWithPatches(PlannerOutput):
    """Planner schema when stage B is enabled (spec 2 §10.4)."""
    patch_requests: list["PatchRequest"] = []


class CriticVerdict(BaseModel):
    index: int
    verdict: Literal["approve", "veto"]
    reason: str
    predicted_gain_pct: float | None
    risk: Literal["low", "medium", "high"]


class CriticOutput(BaseModel):
    verdicts: list[CriticVerdict]


class AnalystItem(BaseModel):
    candidate_id: str
    outcome_summary: _trunc(300)
    lesson: _trunc(300)
    confidence: Literal["low", "medium", "high"]



class AnalystOutput(BaseModel):
    items: list[AnalystItem]


def to_proposal(pc: ProposedChange) -> tuple[Proposal | None, list[str]]:
    """Convert a planner candidate into a Proposal; return (None, reasons) if malformed."""
    d: dict = {}
    errs: list[str] = []
    for item in pc.changes:
        section, _, key = item.key.partition(".")
        if section not in SECTIONS or not key:
            errs.append(f"{item.key}: key must start with one of {SECTIONS}")
            continue
        try:
            v = json.loads(item.value_json)
        except ValueError:
            errs.append(f"{item.key}: value_json is not valid JSON: {item.value_json[:60]!r}")
            continue
        if section == "env":
            v = v if isinstance(v, str) else json.dumps(v)
        if isinstance(v, dict):
            errs.append(f"{item.key}: nested objects must be given as separate dotted keys")
            continue
        set_leaf(d, section, key, v)
    if errs or not d:
        return None, errs or ["candidate has no changes"]
    return Proposal(delta=ConfigDelta(**d), title=pc.title, hypothesis=pc.hypothesis,
                    predicted_gain_pct=pc.predicted_gain_pct, risk=pc.risk), []


def delta_to_items(delta: ConfigDelta) -> list[dict]:
    from ..space.allowlist import _flatten

    out = []
    for s in SECTIONS:
        for k, v in _flatten(getattr(delta, s)).items():
            out.append({"key": f"{s}.{k}", "value_json": json.dumps(v)})
    return out


def prompt(name: str) -> str:
    return resources.files("fermat.prompts").joinpath(f"{name}.md").read_text()


PlannerOutputWithPatches.model_rebuild()
