"""Specialist tool loop (spec 2 §10.1-10.2): budgets, truncation, provider wire formats, mirror tools, recording."""

import json
from types import SimpleNamespace as NS

import pytest

from fermat.llm.anthropic_provider import AnthropicProvider
from fermat.llm.fake_provider import FakeProvider
from fermat.llm.openai_provider import OpenAICompatProvider
from fermat.llm.provider import LLMError
from fermat.llm.specialist import SpecialistOutput, mirror_tools, to_patch
from fermat.llm.tools import ToolDef, closed_schema, run_tool_loop
from fermat.source import Mirror

FINAL = {"status": "decline", "diff": "", "rationale": "nothing to do", "touches": [], "expected_effect": "",
         "risks": ""}


def echo_tool(calls):
    def h(a):
        calls.append(a)
        return "x" * int(a.get("n", 10))
    return ToolDef("echo", "echo n chars", closed_schema({"n": {"type": "integer"}}), h)


def _fake(steps):
    p = FakeProvider()
    p.script = {"specialist": [steps]}
    return p


def test_loop_runs_tools_truncates_and_returns_final():
    seen = []
    p = _fake([{"tool_calls": [{"name": "echo", "args": {"n": 50}}, {"name": "nope", "args": {}}]},
               {"final": FINAL}])
    log = []
    res = run_tool_loop(p, role="specialist", system="s", user="u", tools=[echo_tool(seen)],
                        final_schema=SpecialistOutput, max_tool_result_chars=20, log=log.append)
    assert res.parsed.status == "decline" and res.steps == 2 and seen == [{"n": 50}]
    assert [c["name"] for c in res.calls] == ["echo", "nope"] and res.calls[1]["error"] == "yes"
    tool_events = [e for e in log if e["event"] == "tool"]
    assert "truncated by fermat: 30 more characters" in tool_events[0]["result"]
    assert "Unknown tool" in tool_events[1]["result"]
    assert log[0]["event"] == "loop_start" and log[-1]["event"] == "loop_end"


def test_tool_budget_disables_tools_then_final():
    seen = []
    many = [{"tool_calls": [{"name": "echo", "args": {"n": 1}}]}] * 10 + [{"final": FINAL}]
    p = _fake(many)
    res = run_tool_loop(p, role="specialist", system="s", user="u", tools=[echo_tool(seen)],
                        final_schema=SpecialistOutput, max_tool_calls=3)
    assert len(seen) == 3 and res.steps == 4  # 3 tool steps, then the fake answers once tools are off
    assert any("tool budget spent after 3 calls" in n for n in res.notes)


def test_invalid_final_gets_one_repair_then_fails():
    p = _fake([{"final": "{\"status\": \"maybe\"}"}])
    with pytest.raises(LLMError, match="after a repair request"):
        run_tool_loop(p, role="specialist", system="s", user="u", tools=[], final_schema=SpecialistOutput)


def test_money_budget_stops_the_loop():
    p = _fake([{"tool_calls": [{"name": "echo", "args": {}}]}] * 5)
    left = iter([True, True, False])
    with pytest.raises(LLMError, match="budget exhausted"):
        run_tool_loop(p, role="specialist", system="s", user="u", tools=[echo_tool([])],
                      final_schema=SpecialistOutput, budget_ok=lambda: next(left))


# ---------------------------------------------------------------- provider wire formats


class _Stream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


def _amsg(content, stop):
    return NS(content=content, stop_reason=stop, model="claude-opus-5-5",
              usage=NS(input_tokens=100, output_tokens=20, cache_read_input_tokens=0, cache_creation_input_tokens=0))


def test_anthropic_tool_session_request_shape():
    thinking = NS(type="thinking", thinking="", signature="sig")
    msgs = [_amsg([thinking, NS(type="tool_use", id="tu1", name="echo", input={"n": 5})], "tool_use"),
            _amsg([NS(type="text", text=json.dumps(FINAL))], "end_turn")]
    reqs = []

    def stream(**req):
        reqs.append(json.loads(json.dumps(req, default=lambda o: "<block>")))
        return _Stream(msgs[len(reqs) - 1])

    client = NS(beta=NS(messages=NS(stream=stream)))
    cfg = NS(model="claude-opus-5-5", api_key_env="X", price_usd_per_mtok=NS(input=4, output=20, cache_read=0.2,
                                                                          cache_write=5))
    prov = AnthropicProvider(cfg, client=client)
    res = run_tool_loop(prov, role="specialist", system="sys", user="u", tools=[echo_tool([])],
                        final_schema=SpecialistOutput, effort="high")
    assert res.parsed.status == "decline"
    r0, r1 = reqs
    assert r0["tool_choice"] == {"type": "auto"} and r0["tools"][0]["strict"] is True
    assert r0["output_config"]["format"]["type"] == "json_schema" and r0["output_config"]["effort"] == "high"
    assert r0["fallbacks"] == "default" and "thinking" not in r0 and r0["cache_control"] == {"type": "ephemeral"}
    # the second request carries the whole assistant turn back (thinking included) and one tool_result message
    assert r1["messages"][1]["role"] == "assistant" and r1["messages"][1]["content"] == ["<block>", "<block>"]
    tr = r1["messages"][2]["content"][0]
    assert tr["type"] == "tool_result" and tr["tool_use_id"] == "tu1" and tr["content"] == "x" * 5
    assert res.cost_usd > 0


def test_anthropic_tool_choice_none_after_budget():
    tool = NS(type="tool_use", id="tu", name="echo", input={})
    msgs = [_amsg([tool], "tool_use"), _amsg([NS(type="text", text=json.dumps(FINAL))], "end_turn")]
    reqs = []

    def stream(**req):
        reqs.append(req)
        return _Stream(msgs[len(reqs) - 1])

    cfg = NS(model="m", api_key_env="X", price_usd_per_mtok=NS(input=4, output=20, cache_read=0.2, cache_write=5))
    prov = AnthropicProvider(cfg, client=NS(beta=NS(messages=NS(stream=stream))))
    run_tool_loop(prov, role="specialist", system="s", user="u", tools=[echo_tool([])],
                  final_schema=SpecialistOutput, max_tool_calls=1)
    assert reqs[1]["tool_choice"] == {"type": "none"}
    assert reqs[1]["messages"][2]["content"][-1]["type"] == "text"  # the "budget spent" note


def test_openai_tool_session():
    def resp(msg, finish):
        return NS(choices=[NS(message=msg, finish_reason=finish)], usage=NS(prompt_tokens=10, completion_tokens=5))

    tc = NS(id="c1", function=NS(name="echo", arguments='{"n": 3}'))
    outs = [resp(NS(content=None, tool_calls=[tc]), "tool_calls"),
            resp(NS(content="```json\n" + json.dumps(FINAL) + "\n```", tool_calls=None), "stop")]
    reqs = []

    def create(**kw):
        reqs.append(json.loads(json.dumps(kw)))
        return outs[len(reqs) - 1]

    cfg = NS(model="m", base_url="http://x", api_key_env="X",
             price_usd_per_mtok=NS(input=0, output=0, cache_read=0, cache_write=0))
    prov = OpenAICompatProvider(cfg, client=NS(chat=NS(completions=NS(create=create))))
    res = run_tool_loop(prov, role="specialist", system="s", user="u", tools=[echo_tool([])],
                        final_schema=SpecialistOutput)
    assert res.parsed.status == "decline" and reqs[0]["tool_choice"] == "auto"
    assert reqs[1]["messages"][2]["tool_calls"][0]["id"] == "c1"
    assert reqs[1]["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "xxx"}


# ---------------------------------------------------------------- specialist tools over the mirror


@pytest.fixture
def mirror(tmp_path):
    files = {"vllm_ascend/ops/fused_moe.py": "\n".join(f"line {i}" for i in range(1, 1001)) + "\n",
             "vllm_ascend/patch/worker/patch_x.py": "import vllm\nX = 1\n",
             "vllm/model_executor/layers/linear.py": "def f():\n    return 1\n"}
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    (tmp_path / "mirror.json").write_text(json.dumps({"versions": {"vllm": "0.23.0", "vllm_ascend": "0.23.0"}}))
    return Mirror.open(tmp_path)


def test_mirror_tools(mirror):
    t = {x.name: x.handler for x in mirror_tools(mirror, "| op | ...")}
    assert t["list_files"]({"dir": "vllm_ascend/patch", "glob": "*.py"}) == "vllm_ascend/patch/worker/patch_x.py"
    assert "vllm/model_executor/layers/linear.py" in t["list_files"]({"dir": "", "glob": "*.py"})
    out = t["read_file"]({"path": "vllm_ascend/ops/fused_moe.py", "start_line": 10, "end_line": 2000})
    assert out.startswith("vllm_ascend/ops/fused_moe.py lines 10-409 of 1001") and "line 409" in out
    assert "line 410" not in out
    assert t["search"]({"regex": r"^import vllm", "path_glob": "vllm_ascend/**"}) == \
        "vllm_ascend/patch/worker/patch_x.py:1: import vllm"
    assert "more than 200 matches" in t["search"]({"regex": "line", "path_glob": "vllm_ascend/**/*.py"})
    assert t["read_profile"]({}) == "| op | ..."
    with pytest.raises(Exception, match="leaves the mirror|bad path"):
        t["read_file"]({"path": "vllm_ascend/../../etc/passwd"})
    with pytest.raises(ValueError, match="must start with"):
        t["read_file"]({"path": "/etc/passwd"})


def test_to_patch_strips_package_prefix_and_refuses_mixed():
    d = "--- a/vllm_ascend/ops/x.py\n+++ b/vllm_ascend/ops/x.py\n@@ -1 +1 @@\n-A = 1\n+A = 2\n"
    o = SpecialistOutput(status="diff", diff=d, rationale="r", touches=[], expected_effect="", risks="")
    p, why = to_patch(o, "vllm", {"vllm_ascend": "0.23.0"})
    assert p.repo == "vllm_ascend" and p.diff.startswith("--- a/ops/x.py") and p.sha256 and not why
    mixed = d + "--- a/vllm/x.py\n+++ b/vllm/x.py\n@@ -1 +1 @@\n-B\n+C\n"
    assert to_patch(o.model_copy(update={"diff": mixed}), "vllm", {})[0] is None
    assert to_patch(o.model_copy(update={"status": "decline"}), "vllm", {})[1].startswith("specialist declined")
