"""Live LLM tests (spec §17.4). Opt-in: `pytest -m live` with the provider's key set.

FERMAT_LIVE_CONFIG may point at a fermat.toml whose [llm] section is used (default: the example).
"""

import os

import pytest

from conftest import ROOT
from fermat.config import load
from fermat.llm.roles import CriticOutput, PlannerOutput, prompt, to_proposal
from fermat.models import EffectiveConfig, Measurement
from fermat.llm import digest
from fermat.session import make_provider
from fermat.space.allowlist import Allowlist

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def setup():
    path = os.environ.get("FERMAT_LIVE_CONFIG", str(ROOT / "fermat.toml.example"))
    cfg = load(path, ROOT, check_env=False)
    if cfg.llm.provider == "anthropic" and not os.environ.get(cfg.llm.api_key_env):
        pytest.skip(f"{cfg.llm.api_key_env} not set")
    allow = Allowlist.load(ROOT / "space" / "allowlist.toml")
    m = Measurement(metric="output_throughput_per_npu", mean=1760.0, instance_means=[1755.0, 1762.0, 1763.0],
                    p99_tpot_ms=18.4, p99_ttft_ms=1016.0, output_throughput=1760.0)
    text = digest.build(cfg=cfg, versions={"vllm": "0.23.0", "vllm_ascend": "0.23.0", "cann": "9.1.0"}, stock=m,
                        stock_accuracy={"proxy": 30.0}, incumbent_id=None, incumbent=EffectiveConfig(),
                        incumbent_measurement=m, cumulative_gain=0.0, budget_remaining={"npu_hours": 5.0},
                        feasibility=None, profile_summary=None, history=[], rejection_reasons=[], lessons=[],
                        kb_hits=[], max_chars=cfg.llm.digest_max_chars)
    return cfg, allow, make_provider(cfg, allow), text


def test_live_planner_and_critic(setup):
    cfg, allow, prov, text = setup
    ref = "# Allowlist\n" + allow.describe()
    r = prov.generate_structured(role="planner", system=prompt("planner") + "\n\n" + ref,
                                 user=text + "\nPropose up to 2 candidates.", schema=PlannerOutput,
                                 max_output_tokens=32000, effort=cfg.llm.effort.planner)
    assert isinstance(r.parsed, PlannerOutput) and 1 <= len(r.parsed.candidates)
    assert r.usage.input_tokens > 0 and r.cost_usd >= 0
    props = [to_proposal(c) for c in r.parsed.candidates]
    assert any(p is not None for p, _ in props), props
    user = text + "\n## Candidates to review\n" + "".join(
        f"\n### candidate {i}\n{c.model_dump_json()}\n" for i, c in enumerate(r.parsed.candidates))
    c = prov.generate_structured(role="critic", system=prompt("critic") + "\n\n" + ref, user=user,
                                 schema=CriticOutput, max_output_tokens=16000, effort=cfg.llm.effort.critic)
    assert {v.index for v in c.parsed.verdicts} <= set(range(len(r.parsed.candidates)))


def test_live_specialist_tool_loop(setup):
    """spec 2 §17.4: one specialist loop over the real mirror (runs/source/0.23.0-0.23.0), small budget.
    The diff, if any, must pass the gate; a decline with a reason is also acceptable."""
    from fermat.llm import specialist as S
    from fermat.llm.tools import run_tool_loop
    from fermat.source import find_mirror
    from fermat.space.patches import PatchPolicy, gate_patch

    cfg, allow, prov, text = setup
    mirror = find_mirror(ROOT / "runs" / "source", {"vllm": "0.23.0", "vllm_ascend": "0.23.0"})
    if mirror is None:
        pytest.skip("no source mirror (fermat source sync)")
    policy = PatchPolicy.load(ROOT / "space" / "patch_policy.toml")
    req = S.PatchRequest(title="avoid a redundant copy in the MoE path",
                         hypothesis="Look for a tensor copy or contiguous() on the Ascend fused-MoE forward path "
                                    "that is not needed for correctness, and remove it losslessly.",
                         target=S.PatchTarget(repo="vllm_ascend", paths_hint=["vllm_ascend/ops/fused_moe/"],
                                              symbols_hint=["forward"]), risk="low", predicted_gain_pct=1.0)
    user = S.user_message(request=req, chain=[], versions=mirror.versions, policy_text=policy.describe(),
                          digest_excerpt=text[:8000], declined_notes=[])
    res = run_tool_loop(prov, role="specialist", system=prompt("specialist"), user=user,
                        tools=S.mirror_tools(mirror, None), final_schema=S.SpecialistOutput, max_tool_calls=15,
                        max_output_tokens=32000, effort="medium")
    assert res.calls, "the specialist should read the code before answering"
    out = res.parsed
    if out.status == "decline":
        assert out.rationale.strip()
        return
    patch, why = S.to_patch(out, "vllm_ascend", mirror.versions)
    assert patch is not None, why
    g = gate_patch(patch, [], mirror, policy)
    assert g.ok, g.reasons
