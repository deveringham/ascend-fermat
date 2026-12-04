"""AnthropicProvider (spec §12.2), official `anthropic` SDK.

API facts used (checked against the claude-api reference and SDK 2.8.0 signatures, 2026-11-16):
  * claude-opus-5-5: thinking is always on (no `thinking` param sent; never budget_tokens/disabled);
    depth via output_config.effort; no temperature/top_p.
  * structured output via output_config.format (json_schema); forced tool_choice is rejected, never used.
  * streaming + get_final_message() so large max_tokens do not hit HTTP timeouts.
  * cache_control on the system prompt (stable reference material).
  * server-side refusal fallback: betas=["server-side-fallback-2026-07-01"], fallbacks="default";
    the answering model is recorded from response.model.
  * stop_reason "refusal" -> LLMRefusal; "max_tokens" -> retry once with a larger limit.
"""

from __future__ import annotations

import json
import os
import random
import time

from pydantic import BaseModel, ValidationError

from .provider import LLMError, LLMRefusal, StructuredResult, Usage, cost_usd, strict_schema

FALLBACK_BETA = "server-side-fallback-2026-07-01"
RETRY_DELAYS = (5.0, 20.0, 60.0, 120.0)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, cfg, *, client=None, sleeper=time.sleep):
        import anthropic

        self.cfg = cfg  # LLMCfg
        self.model = cfg.model
        self._anthropic = anthropic
        if client is None:
            key = os.environ.get(cfg.api_key_env)
            client = anthropic.Anthropic(api_key=key, max_retries=0) if key else anthropic.Anthropic(max_retries=0)
        self.client = client
        self._sleep = sleeper

    def _request(self, *, system: str, user: str, schema: type[BaseModel], max_tokens: int,
                 effort: str | None) -> dict:
        output_config: dict = {"format": {"type": "json_schema", "schema": strict_schema(schema)}}
        if effort:
            output_config["effort"] = effort
        return {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
            "output_config": output_config,
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }

    def _call(self, req: dict):
        a = self._anthropic
        last: Exception | None = None
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                with self.client.beta.messages.stream(**req) as stream:
                    return stream.get_final_message()
            except a.RateLimitError as e:  # most specific first
                last = e
            except a.APIStatusError as e:
                if e.status_code < 500:
                    raise LLMError(f"anthropic API error {e.status_code}: {e.message}") from e
                last = e
            except a.APIConnectionError as e:  # includes timeouts
                last = e
            if attempt < len(RETRY_DELAYS):
                self._sleep(RETRY_DELAYS[attempt] * (1 + random.random() * 0.2))
        raise LLMError(f"anthropic call failed after retries: {last}")

    def generate_structured(self, *, role: str, system: str, user: str, schema: type[BaseModel],
                            max_output_tokens: int, effort: str | None = None) -> StructuredResult:
        t0 = time.monotonic()
        notes: list[str] = []
        usage = Usage()
        max_tokens = max_output_tokens
        for attempt in range(2):
            req = self._request(system=system, user=user, schema=schema, max_tokens=max_tokens, effort=effort)
            msg = self._call(req)
            u = msg.usage
            usage.input_tokens += u.input_tokens or 0
            usage.output_tokens += u.output_tokens or 0
            usage.cache_read_tokens += getattr(u, "cache_read_input_tokens", 0) or 0
            usage.cache_write_tokens += getattr(u, "cache_creation_input_tokens", 0) or 0
            if msg.stop_reason == "refusal":
                details = getattr(msg, "stop_details", None)
                cat = getattr(details, "category", None) if details else None
                raise LLMRefusal(f"{role}: model refused (category {cat})")
            if msg.stop_reason == "max_tokens" and attempt == 0:
                notes.append(f"max_tokens hit at {max_tokens}; retried with {max_tokens * 2}")
                max_tokens *= 2
                continue
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            try:
                parsed = schema.model_validate(json.loads(text))
            except (ValueError, ValidationError) as e:
                raise LLMError(f"{role}: structured output did not validate: {e}") from e
            req_log = dict(req)
            return StructuredResult(parsed=parsed, raw_text=text, usage=usage,
                                    cost_usd=cost_usd(usage, self.cfg.price_usd_per_mtok),
                                    latency_s=time.monotonic() - t0, model=getattr(msg, "model", self.model),
                                    request=req_log, notes=notes)
        raise LLMError(f"{role}: hit max_tokens twice")

    # ---------------------------------------------------------------- tool loop (spec 2 §10.1)

    def tool_session(self, *, role: str, system: str, user: str, tools, final_schema: type[BaseModel],
                     max_output_tokens: int, effort: str | None = None) -> "_AnthropicToolSession":
        return _AnthropicToolSession(self, role, system, user, tools, final_schema, max_output_tokens, effort)


class _AnthropicToolSession:
    """Manual tool-use loop state. The final answer is constrained by output_config.format (allowed together
    with tools); tool_choice is auto, or none once the tool budget is spent (never forced). The whole assistant
    content, thinking and fallback blocks included, is appended back unchanged."""

    def __init__(self, prov: AnthropicProvider, role, system, user, tools, final_schema, max_tokens, effort):
        self.p, self.role, self.max_tokens, self.effort = prov, role, max_tokens, effort
        self.system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        self.tools = [{"name": t.name, "description": t.description, "input_schema": t.schema, "strict": True}
                      for t in tools]
        self.schema = strict_schema(final_schema)
        self.messages: list[dict] = [{"role": "user", "content": [{"type": "text", "text": user}]}]

    def step(self, *, allow_tools: bool):
        from .tools import ToolCall, ToolStep

        output_config: dict = {"format": {"type": "json_schema", "schema": self.schema}}
        if self.effort:
            output_config["effort"] = self.effort
        req = {"model": self.p.model, "max_tokens": self.max_tokens, "system": self.system, "messages": self.messages,
               "tools": self.tools, "tool_choice": {"type": "auto" if allow_tools else "none"},
               "output_config": output_config, "betas": [FALLBACK_BETA], "fallbacks": "default",
               "cache_control": {"type": "ephemeral"}}  # automatic: caches up to the newest block, no history edits
        msg = self.p._call(req)
        u = msg.usage
        usage = Usage(input_tokens=u.input_tokens or 0, output_tokens=u.output_tokens or 0,
                      cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                      cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0)
        if msg.stop_reason == "refusal":
            details = getattr(msg, "stop_details", None)
            raise LLMRefusal(f"{self.role}: model refused (category {getattr(details, 'category', None)})")
        if msg.stop_reason == "max_tokens":
            raise LLMError(f"{self.role}: hit max_tokens ({self.max_tokens}) inside the tool loop")
        self.messages.append({"role": "assistant", "content": msg.content})
        calls = [ToolCall(id=b.id, name=b.name, args=dict(b.input or {})) for b in msg.content
                 if getattr(b, "type", "") == "tool_use"]
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        final = text if not calls and msg.stop_reason == "end_turn" else None
        return ToolStep(calls=calls, final_text=final, usage=usage,
                        cost_usd=cost_usd(usage, self.p.cfg.price_usd_per_mtok), stop_reason=msg.stop_reason or "",
                        model=getattr(msg, "model", self.p.model))

    def add_results(self, results, note: str | None = None) -> None:
        content: list[dict] = []
        for call, out, err in results:
            block = {"type": "tool_result", "tool_use_id": call.id, "content": out}
            if err:
                block["is_error"] = True
            content.append(block)
        if note:
            content.append({"type": "text", "text": note})
        if not content:
            return
        self.messages.append({"role": "user", "content": content})
