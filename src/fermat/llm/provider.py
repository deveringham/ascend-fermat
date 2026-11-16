"""LLM provider abstraction (spec §12.2). Each role is one fresh call: system + user, structured output."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel


class LLMError(Exception):
    pass


class LLMRefusal(LLMError):
    pass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass
class StructuredResult:
    parsed: BaseModel
    raw_text: str
    usage: Usage
    cost_usd: float
    latency_s: float
    model: str = ""  # the model that actually answered (fallbacks may change it)
    request: dict = field(default_factory=dict)  # what was sent (never the key)
    notes: list[str] = field(default_factory=list)


class LLMProvider(Protocol):
    name: str
    model: str

    def generate_structured(self, *, role: str, system: str, user: str, schema: type[BaseModel],
                            max_output_tokens: int, effort: str | None = None) -> StructuredResult: ...


def cost_usd(u: Usage, prices) -> float:
    """prices: config PriceCfg (USD per million tokens)."""
    return (u.input_tokens * prices.input + u.output_tokens * prices.output
            + u.cache_read_tokens * prices.cache_read + u.cache_write_tokens * prices.cache_write) / 1e6


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema made strict: every object closed, every property required, refs inlined."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            out = {k: resolve(v) for k, v in node.items() if k not in ("title", "default", "properties")}
            if isinstance(node.get("properties"), dict):  # property names are data, never stripped
                out["properties"] = {name: resolve(sub) for name, sub in node["properties"].items()}
            if out.get("type") == "object" and "properties" in out:
                out["additionalProperties"] = False
                out["required"] = list(out["properties"])
            # length limits are enforced by pydantic afterwards; drop them from the wire schema
            for k in ("maxLength", "minLength", "maxItems", "minItems"):
                out.pop(k, None)
            return out
        if isinstance(node, list):
            return [resolve(x) for x in node]
        return node

    return resolve(schema)
