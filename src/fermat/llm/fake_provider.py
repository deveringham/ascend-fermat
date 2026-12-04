"""FakeProvider (spec §12.2): deterministic; scripted responses or valid random candidates.

Scripted mode: a JSON file {"planner": [resp, ...], "critic": [...], "analyst": [...]} consumed in
order per role (the last response repeats). Generated mode: planner samples 1-2 keys per candidate
from the allowlist with an RNG seeded from (seed, call number); the critic approves everything;
the analyst writes template lessons. The call number comes from persisted session state, so a
resumed session gets the same answers.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from pydantic import BaseModel

from .provider import StructuredResult, Usage
from .roles import delta_to_items


class FakeProvider:
    name = "fake"

    def __init__(self, cfg=None, *, allowlist=None, seed: int = 0, script: str | Path | None = None):
        self.model = "fake"
        self.allowlist = allowlist
        self.seed = seed
        self.script = json.loads(Path(script).read_text()) if script else None
        self.counts: dict[str, int] = {}
        self.call_number = 0  # set by the caller before each call (persisted counter)
        self.last_user: dict[str, str] = {}

    def generate_structured(self, *, role: str, system: str, user: str, schema: type[BaseModel],
                            max_output_tokens: int, effort: str | None = None) -> StructuredResult:
        self.last_user[role] = user
        i = self.counts.get(role, 0)
        self.counts[role] = i + 1
        if self.script and role in self.script:
            seq = self.script[role]
            doc = seq[min(i, len(seq) - 1)]
        else:
            doc = getattr(self, f"_gen_{role}")(user)
        parsed = schema.model_validate(doc)
        text = json.dumps(doc)
        return StructuredResult(parsed=parsed, raw_text=text,
                                usage=Usage(input_tokens=len(system + user) // 4, output_tokens=len(text) // 4),
                                cost_usd=0.0, latency_s=0.0, model="fake", request={"role": role})

    # ---------------------------------------------------------------- generated mode

    def _gen_planner(self, user: str) -> dict:
        from ..proposers.random import sample_delta

        rng = random.Random(f"fake-planner|{self.seed}|{self.call_number}")
        k = 3
        try:
            k = int(user.split("PROPOSE_K=", 1)[1].split()[0])
        except (IndexError, ValueError):
            pass
        cands = []
        for j in range(k):
            delta = sample_delta(self.allowlist, rng, "lossless", n_keys=rng.randint(1, 2))
            cands.append({"title": f"fake idea {self.call_number}.{j}", "hypothesis": "Synthetic proposal.",
                          "changes": delta_to_items(delta), "predicted_gain_pct": round(rng.uniform(0, 8), 1),
                          "risk": rng.choice(["low", "medium"])})
        return {"analysis": "Fake planner analysis.", "candidates": cands, "stop_suggestion": None}

    def _gen_critic(self, user: str) -> dict:
        n = user.count("\n### candidate ")
        return {"verdicts": [{"index": i, "verdict": "approve", "reason": "fake critic approves",
                              "predicted_gain_pct": None, "risk": "medium"} for i in range(n)]}

    def _gen_analyst(self, user: str) -> dict:
        ids = [line.split()[2] for line in user.splitlines() if line.startswith("### candidate ")]
        return {"items": [{"candidate_id": cid, "outcome_summary": f"{cid}: see measurements.",
                           "lesson": f"Synthetic lesson for {cid}.", "confidence": "low"} for cid in ids]}



    # ---------------------------------------------------------------- tool loop (spec 2 §10.1)

    def tool_session(self, *, role: str, system: str, user: str, tools, final_schema: type[BaseModel],
                     max_output_tokens: int, effort: str | None = None) -> "_FakeToolSession":
        """Scripted steps for `role`: a list of {"tool_calls": [{"name", "args"}]} or {"final": {...}} entries,
        consumed in order (one loop per list in `script[role]`, a list of such lists). Without a script the
        fake specialist lists files once and then declines."""
        self.last_user[role] = user
        i = self.counts.get(role, 0)
        self.counts[role] = i + 1
        if self.script and role in self.script:
            loops = self.script[role]
            steps = loops[min(i, len(loops) - 1)]
        else:
            steps = [{"tool_calls": [{"name": "list_files", "args": {"dir": "vllm_ascend", "glob": "*.py"}}]},
                     {"final": {"status": "decline", "diff": "", "rationale": "fake specialist declines",
                                "touches": [], "expected_effect": "", "risks": ""}}]
        return _FakeToolSession(steps, system, user)


class _FakeToolSession:
    def __init__(self, steps: list[dict], system: str, user: str):
        self.steps, self.i = steps, 0
        self.results: list = []
        self.size = len(system + user) // 4

    def step(self, *, allow_tools: bool):
        from .tools import ToolCall, ToolStep

        s = self.steps[min(self.i, len(self.steps) - 1)]
        self.i += 1
        usage = Usage(input_tokens=self.size, output_tokens=50)
        if "final" in s or not allow_tools:
            doc = s.get("final") or next((x["final"] for x in self.steps if "final" in x), {})
            text = doc if isinstance(doc, str) else json.dumps(doc)
            return ToolStep(calls=[], final_text=text, usage=usage, cost_usd=0.0, stop_reason="end_turn", model="fake")
        calls = [ToolCall(id=f"t{self.i}.{j}", name=c["name"], args=c.get("args", {}))
                 for j, c in enumerate(s["tool_calls"])]
        return ToolStep(calls=calls, final_text=None, usage=usage, cost_usd=0.0, stop_reason="tool_use", model="fake")

    def add_results(self, results, note=None) -> None:
        self.results.append(([(c.name, out, err) for c, out, err in results], note))
