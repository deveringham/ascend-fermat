"""Proposer interface (spec §12.1). All proposers share one evaluation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..models import CandidateRecord, ConfigDelta, EffectiveConfig, TrialRecord
from ..space.allowlist import Allowlist


@dataclass
class ProposalContext:
    cycle: int
    seed: int
    incumbent_id: str | None
    incumbent: EffectiveConfig
    allowlist: Allowlist
    history: list[CandidateRecord]  # every evaluated candidate so far (all cycles)
    seen_configs: set[str]  # digests of every effective config evaluated or rejected as duplicate
    rejection_reasons: list[str] = field(default_factory=list)
    budget_remaining: dict = field(default_factory=dict)
    feasibility: dict = field(default_factory=dict)  # estimates for the incumbent
    kb_hits: list[dict] = field(default_factory=list)
    profile_summary: dict | None = None
    lessons: list[dict] = field(default_factory=list)
    vetoes: list[str] = field(default_factory=list)  # critic vetoes to address (re-plan)
    is_feasible: object = None  # callable(EffectiveConfig) -> (bool, reasons); set by the coordinator
    policy: str = "lossless"
    screen_band: float | None = None  # A/A 95th percentile |gain| of a screen (spec 2 §5.4), if measured
    patch_requests_k: int = 0  # > 0: the planner may also request source patches (spec 2 §9.2)
    patch_state: list[str] = field(default_factory=list)  # patch candidates so far: queue state, user notes


@dataclass
class Proposal:
    """What a proposer returns before the coordinator assigns ids and metadata."""

    delta: ConfigDelta
    title: str
    hypothesis: str
    predicted_gain_pct: float | None = None
    risk: str = "medium"
    proposer: str | None = None  # overrides the proposer's name (e.g. "kb:recipe" warm-start candidates)
    note: str = ""  # extra text for the critic (a patch candidate's request and the specialist's rationale)


class Proposer(Protocol):
    name: str

    def propose(self, ctx: ProposalContext, k: int) -> list[Proposal]: ...
    def observe(self, record: TrialRecord) -> None: ...
