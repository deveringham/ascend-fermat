"""OpenAICompatProvider (spec §12.2): Chat Completions against a self-hosted server (vLLM, SGLang).

response_format json_schema -> json_object -> plain text with the schema in the prompt.
Always validated with pydantic; one repair call on validation failure.
"""

from __future__ import annotations

import json
import os
import re
import time

from pydantic import BaseModel, ValidationError

from .provider import LLMError, StructuredResult, Usage, cost_usd, strict_schema


class OpenAICompatProvider:
    name = "openai_compat"

    def __init__(self, cfg, *, client=None):
        self.cfg = cfg
        self.model = cfg.model
        if client is None:
            import openai

            client = openai.OpenAI(base_url=cfg.base_url, api_key=os.environ.get(cfg.api_key_env) or "EMPTY",
                                   max_retries=3)
        self.client = client
        self.mode = "json_schema"  # degrades on rejection, sticky for the session

    def _complete(self, messages: list[dict], schema: type[BaseModel], max_tokens: int):
        import openai

        while True:
            kwargs: dict = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
            if self.mode == "json_schema":
                kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": schema.__name__, "schema": strict_schema(schema), "strict": True}}
            elif self.mode == "json_object":
                kwargs["response_format"] = {"type": "json_object"}
            try:
                return self.client.chat.completions.create(**kwargs), kwargs
            except openai.BadRequestError:
                if self.mode == "json_schema":
                    self.mode = "json_object"
                elif self.mode == "json_object":
                    self.mode = "text"
                else:
                    raise

    def tool_session(self, *, role: str, system: str, user: str, tools, final_schema: type[BaseModel],
                     max_output_tokens: int, effort: str | None = None) -> "_OpenAIToolSession":
        return _OpenAIToolSession(self, role, system, user, tools, final_schema, max_output_tokens, effort)

    def generate_structured(self, *, role: str, system: str, user: str, schema: type[BaseModel],
                            max_output_tokens: int, effort: str | None = None) -> StructuredResult:
        t0 = time.monotonic()
        schema_text = json.dumps(strict_schema(schema))
        sys_msg = system + ("\n\nRespond with a single JSON object matching this JSON schema, and nothing else:\n"
                            + schema_text)
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]
        usage = Usage()
        notes: list[str] = []
        req = {}
        for attempt in range(2):
            resp, req = self._complete(messages, schema, max_output_tokens)
            if resp.usage:
                usage.input_tokens += resp.usage.prompt_tokens or 0
                usage.output_tokens += resp.usage.completion_tokens or 0
            text = resp.choices[0].message.content or ""
            try:
                parsed = schema.model_validate(json.loads(_extract_json(text)))
                return StructuredResult(parsed=parsed, raw_text=text, usage=usage,
                                        cost_usd=cost_usd(usage, self.cfg.price_usd_per_mtok),
                                        latency_s=time.monotonic() - t0, model=self.model,
                                        request={k: v for k, v in req.items()}, notes=notes + [f"mode {self.mode}"])
            except (ValueError, ValidationError) as e:
                if attempt == 1:
                    raise LLMError(f"{role}: output failed validation after a repair call: {e}") from e
                notes.append("repair call")
                messages = messages + [{"role": "assistant", "content": text},
                                       {"role": "user", "content": f"That response did not validate: {e}\n"
                                                                   "Reply again with only the corrected JSON object."}]
        raise LLMError("unreachable")


def _extract_json(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        return m.group(1)
    a, b = text.find("{"), text.rfind("}")
    return text[a:b + 1] if a >= 0 and b > a else text


class _OpenAIToolSession:
    """Chat Completions tool calling (spec 2 §10.1). tool_choice auto, or none once the budget is spent. The
    final answer is requested in the prompt (response_format is not combined with tools: self-hosted servers
    differ in whether they accept both); run_tool_loop validates it and asks once for a repair."""

    def __init__(self, prov: "OpenAICompatProvider", role, system, user, tools, final_schema, max_tokens, effort):
        self.p, self.role, self.max_tokens = prov, role, max_tokens
        schema_text = json.dumps(strict_schema(final_schema))
        self.messages: list[dict] = [
            {"role": "system", "content": system + "\n\nWhen you are done with tools, reply with a single JSON object "
                                                   "matching this JSON schema, and nothing else:\n" + schema_text},
            {"role": "user", "content": user}]
        self.tools = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                        "parameters": t.schema}} for t in tools]

    def step(self, *, allow_tools: bool):
        from .tools import ToolCall, ToolStep

        resp = self.p.client.chat.completions.create(
            model=self.p.model, messages=self.messages, max_tokens=self.max_tokens, temperature=0,
            tools=self.tools, tool_choice="auto" if allow_tools else "none")
        usage = Usage(input_tokens=(resp.usage.prompt_tokens or 0) if resp.usage else 0,
                      output_tokens=(resp.usage.completion_tokens or 0) if resp.usage else 0)
        choice = resp.choices[0]
        m = choice.message
        if choice.finish_reason == "length":
            raise LLMError(f"{self.role}: hit max_tokens ({self.max_tokens}) inside the tool loop")
        calls = []
        for tc in (m.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except ValueError:
                args = {"__invalid_json__": tc.function.arguments}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args if isinstance(args, dict) else {}))
        entry: dict = {"role": "assistant", "content": m.content or ""}
        if m.tool_calls:
            entry["tool_calls"] = [{"id": tc.id, "type": "function", "function": {
                "name": tc.function.name, "arguments": tc.function.arguments}} for tc in m.tool_calls]
        self.messages.append(entry)
        final = _extract_json(m.content or "") if not calls and m.content else None
        return ToolStep(calls=calls, final_text=final, usage=usage,
                        cost_usd=cost_usd(usage, self.p.cfg.price_usd_per_mtok), stop_reason=choice.finish_reason or "",
                        model=self.p.model)

    def add_results(self, results, note: str | None = None) -> None:
        for call, out, err in results:
            self.messages.append({"role": "tool", "tool_call_id": call.id, "content": ("ERROR: " if err else "") + out})
        if note:
            self.messages.append({"role": "user", "content": note})

