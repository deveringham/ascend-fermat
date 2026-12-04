"""Tool loop for specialists (spec 2 §10.1). Provider-neutral.

A provider exposes `tool_session(...)`, returning an object with `step(allow_tools)` (one model call: tool calls
or a final structured answer) and `add_results(results, note)` (the tool results of the last step, in one
message). `run_tool_loop` drives it with budgets:

- tool calls: at most `max_tool_calls`; once spent, the model is asked for its final answer with tools disabled
  (`tool_choice` none; never a forced tool, spec 1 §15);
- tokens: at most `max_tokens_total` input + output over the loop;
- money: `budget_ok()` is checked before every call (the session's `llm_usd`).

Tool results are truncated to `max_tool_result_chars` with a marker. Every step (request summary, tool calls,
results, usage) goes to `log(event)` so a loop can be audited; a resumed session restarts an unfinished loop
from the start rather than replaying it.

Tool handlers are read-only functions over coordinator data (the source mirror, the profile). Nothing here runs
a shell, and the model's output never reaches one.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from .provider import LLMError, Usage

TRUNCATED = "\n[... truncated by fermat: {n} more characters; narrow the request ...]"


@dataclass
class ToolDef:
    name: str
    description: str
    schema: dict  # JSON schema of the arguments (closed object)
    handler: Callable[[dict], str]


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class ToolStep:
    calls: list[ToolCall]
    final_text: str | None  # set when the model answered instead of calling tools
    usage: Usage
    cost_usd: float
    stop_reason: str = ""
    model: str = ""


@dataclass
class ToolLoopResult:
    parsed: BaseModel
    raw_text: str
    calls: list[dict] = field(default_factory=list)  # {"name", "args", "chars", "error"}
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    steps: int = 0
    latency_s: float = 0.0
    model: str = ""
    notes: list[str] = field(default_factory=list)


class BudgetExhausted(LLMError):
    pass


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + TRUNCATED.format(n=len(text) - limit)


def run_tool_loop(provider, *, role: str, system: str, user: str, tools: list[ToolDef], final_schema: type[BaseModel],
                  max_tool_calls: int = 40, max_tokens_total: int = 1_500_000, max_tool_result_chars: int = 20_000,
                  max_output_tokens: int = 32_000, effort: str | None = None,
                  budget_ok: Callable[[], bool] = lambda: True,
                  log: Callable[[dict], None] = lambda e: None) -> ToolLoopResult:
    t0 = time.monotonic()
    by_name = {t.name: t for t in tools}
    sess = provider.tool_session(role=role, system=system, user=user, tools=tools, final_schema=final_schema,
                                 max_output_tokens=max_output_tokens, effort=effort)
    res = ToolLoopResult(parsed=None, raw_text="")  # type: ignore[arg-type]
    calls_left = max_tool_calls
    allow = True
    repaired = False
    log({"event": "loop_start", "role": role, "tools": [t.name for t in tools], "max_tool_calls": max_tool_calls})
    while True:
        if not budget_ok():
            raise BudgetExhausted(f"{role}: LLM budget exhausted during the tool loop")
        step: ToolStep = sess.step(allow_tools=allow)
        res.steps += 1
        res.model = step.model or res.model
        for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"):
            setattr(res.usage, k, getattr(res.usage, k) + getattr(step.usage, k))
        res.cost_usd += step.cost_usd
        log({"event": "step", "n": res.steps, "allow_tools": allow, "stop_reason": step.stop_reason,
             "calls": [{"name": c.name, "args": c.args} for c in step.calls], "usage": step.usage.__dict__,
             "cost_usd": step.cost_usd, "final_text": step.final_text})
        if step.final_text is not None and not step.calls:
            try:
                res.parsed = final_schema.model_validate(json.loads(step.final_text))
                res.raw_text = step.final_text
                break
            except (ValueError, ValidationError) as e:
                if repaired:
                    raise LLMError(f"{role}: final answer did not validate after a repair request: {e}") from e
                repaired = True
                res.notes.append("final answer repaired once")
                sess.add_results([], note=f"Your final answer did not validate: {e}. Reply again with only the "
                                          f"corrected JSON object.")
                allow = False
                continue
        used = res.usage.input_tokens + res.usage.output_tokens + res.usage.cache_read_tokens
        results = []
        for c in step.calls:
            if calls_left <= 0 or used > max_tokens_total:
                results.append((c, "Tool budget exhausted: no more tool calls. Give your final answer now.", True))
                res.calls.append({"name": c.name, "args": c.args, "chars": 0, "error": "budget"})
                continue
            calls_left -= 1
            t = by_name.get(c.name)
            if t is None:
                out, err = f"Unknown tool {c.name!r}. Available: {sorted(by_name)}.", True
            else:
                try:
                    out, err = t.handler(c.args), False
                except Exception as e:  # noqa: BLE001 - any handler failure goes back to the model, and to the log
                    out, err = f"Error ({type(e).__name__}): {e}", True
            out = _truncate(out, max_tool_result_chars)
            results.append((c, out, err))
            res.calls.append({"name": c.name, "args": c.args, "chars": len(out), "error": "yes" if err else None})
            log({"event": "tool", "name": c.name, "args": c.args, "error": err, "result": out})
        note = None
        if calls_left <= 0 or used > max_tokens_total:
            allow = False
            note = ("The tool budget is spent. Give your final answer now as the JSON object described in the "
                    "instructions.")
            res.notes.append(f"tool budget spent after {max_tool_calls - calls_left} calls")
        if not step.calls and step.final_text is None:
            note = note or "Continue: call a tool or give your final answer as the JSON object."
        sess.add_results(results, note=note)
    res.latency_s = time.monotonic() - t0
    log({"event": "loop_end", "steps": res.steps, "calls": len(res.calls), "cost_usd": res.cost_usd})
    return res


def closed_schema(properties: dict[str, Any], required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or list(properties),
            "additionalProperties": False}
