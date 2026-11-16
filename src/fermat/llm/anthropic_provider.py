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
