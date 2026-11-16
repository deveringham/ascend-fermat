"""LLM providers with mocked transports (spec §17.1)."""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import openai
import pytest

from conftest import make_cfg
from fermat.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider
from fermat.llm.openai_provider import OpenAICompatProvider
from fermat.llm.provider import LLMError, LLMRefusal, strict_schema
from fermat.llm.roles import CriticOutput, PlannerOutput, to_proposal

PLAN = {"analysis": "x", "stop_suggestion": None, "candidates": [
    {"title": "t", "hypothesis": "h", "predicted_gain_pct": 2.0, "risk": "low",
     "changes": [{"key": "server_args.max-num-seqs", "value_json": "128"},
                 {"key": "compilation_config.cudagraph_mode", "value_json": "\"FULL_DECODE_ONLY\""},
                 {"key": "env.TASK_QUEUE_ENABLE", "value_json": "2"}]}]}


def _msg(text, stop="end_turn", model="claude-opus-5-5"):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_read_input_tokens=800,
                            cache_creation_input_tokens=0)
    return SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
                           stop_reason=stop, usage=usage, model=model,
                           stop_details=SimpleNamespace(category="cyber") if stop == "refusal" else None)


class FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        if isinstance(self.msg, Exception):
            raise self.msg
        return self.msg


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **req):
        self.requests.append(req)
        return FakeStream(self.replies.pop(0))


def _provider(replies):
    cfg = make_cfg(llm={"provider": "anthropic"})
    client = FakeClient(replies)
    return AnthropicProvider(cfg.llm, client=client, sleeper=lambda s: None), client


def test_anthropic_parsed_output_and_request_shape():
    p, client = _provider([_msg(json.dumps(PLAN))])
    r = p.generate_structured(role="planner", system="SYS", user="DIGEST", schema=PlannerOutput,
                              max_output_tokens=32000, effort="high")
    assert isinstance(r.parsed, PlannerOutput) and r.model == "claude-opus-5-5"
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"]["effort"] == "high"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["betas"] == [FALLBACK_BETA] and req["fallbacks"] == "default"
    for banned in ("thinking", "temperature", "top_p", "tool_choice", "tools"):
        assert banned not in req
    assert r.usage.cache_read_tokens == 800
    assert r.cost_usd == pytest.approx((1000 * 4 + 200 * 20 + 800 * 0.2) / 1e6)
    prop, errs = to_proposal(r.parsed.candidates[0])
    assert not errs and prop.delta.env == {"TASK_QUEUE_ENABLE": "2"}
    assert prop.delta.compilation_config == {"cudagraph_mode": "FULL_DECODE_ONLY"}


def test_anthropic_refusal():
    p, _ = _provider([_msg("", stop="refusal")])
    with pytest.raises(LLMRefusal):
        p.generate_structured(role="planner", system="s", user="u", schema=PlannerOutput, max_output_tokens=100)


def test_anthropic_max_tokens_retries_once_with_larger_limit():
    p, client = _provider([_msg("{", stop="max_tokens"), _msg(json.dumps(PLAN))])
    r = p.generate_structured(role="planner", system="s", user="u", schema=PlannerOutput, max_output_tokens=1000)
    assert [q["max_tokens"] for q in client.requests] == [1000, 2000]
    assert r.usage.input_tokens == 2000 and r.notes


def _status_error(cls, code):
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("err", response=httpx2.Response(code, request=req), body=None)


def test_anthropic_rate_limit_retry_then_success():
    p, client = _provider([_status_error(anthropic.RateLimitError, 429),
                           _status_error(anthropic.InternalServerError, 500), _msg(json.dumps(PLAN))])
    r = p.generate_structured(role="planner", system="s", user="u", schema=PlannerOutput, max_output_tokens=100)
    assert len(client.requests) == 3 and r.parsed.analysis == "x"


def test_anthropic_4xx_fails_fast():
    p, client = _provider([_status_error(anthropic.BadRequestError, 400)])
    with pytest.raises(LLMError):
        p.generate_structured(role="planner", system="s", user="u", schema=PlannerOutput, max_output_tokens=100)
    assert len(client.requests) == 1


def test_strict_schema_closed_and_required():
    s = strict_schema(CriticOutput)
    item = s["properties"]["verdicts"]["items"]
    assert item["additionalProperties"] is False and set(item["required"]) == set(item["properties"])
    assert "$defs" not in json.dumps(s)


# ------------------------------------------------------------------ OpenAI-compatible


class OAIClient:
    def __init__(self, behaviours):
        self.behaviours = list(behaviours)
        self.kwargs = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.kwargs.append(kw)
        b = self.behaviours.pop(0)
        if b == "reject":
            raise openai.BadRequestError("unsupported response_format",
                                         response=_oai_response(400), body=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=b))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


def _oai_response(code):
    return httpx2.Response(code, request=httpx2.Request("POST", "http://x/v1/chat/completions"))


def test_openai_fallback_chain_json_schema_object_text():
    cfg = make_cfg(llm={"provider": "openai_compat", "base_url": "http://x/v1", "model": "m"})
    client = OAIClient(["reject", "reject", "Here you go:\n```json\n" + json.dumps(PLAN) + "\n```"])
    p = OpenAICompatProvider(cfg.llm, client=client)
    r = p.generate_structured(role="planner", system="s", user="u", schema=PlannerOutput, max_output_tokens=100)
    assert r.parsed.analysis == "x"
    assert client.kwargs[0]["response_format"]["type"] == "json_schema"
    assert client.kwargs[1]["response_format"] == {"type": "json_object"}
    assert "response_format" not in client.kwargs[2] and p.mode == "text"


def test_openai_repair_call():
    cfg = make_cfg(llm={"provider": "openai_compat", "base_url": "http://x/v1", "model": "m"})
    client = OAIClient(['{"analysis": 3}', json.dumps(PLAN)])
    p = OpenAICompatProvider(cfg.llm, client=client)
    r = p.generate_structured(role="planner", system="s", user="u", schema=PlannerOutput, max_output_tokens=100)
    assert r.parsed.analysis == "x" and "repair call" in r.notes
    assert "did not validate" in client.kwargs[1]["messages"][-1]["content"]
