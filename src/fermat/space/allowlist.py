"""Allowlist, policy gate and materialisation (spec §6.1, §10.2).

The gate is a pure function over a materialised EffectiveConfig. It returns a
list of human-readable reasons (empty = ok) that are fed back to the planner.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..models import ConfigDelta, EffectiveConfig

SAFE_STR = re.compile(r"^[A-Za-z0-9_.:=,+-]{0,128}$")
SECTIONS = ("server_args", "env", "compilation_config", "additional_config")

# Workload-defining or unsafe keys, forbidden regardless of the allowlist (§10.2).
FORBIDDEN_SERVER_ARGS = {
    "model", "served-model-name", "host", "port", "seed", "tokenizer", "chat-template",
    "generation-config", "speculative-config", "quantization", "dtype", "max-model-len",
    "download-dir", "load-format", "trust-remote-code", "api-key", "ssl-keyfile", "ssl-certfile",
}
LOSSY_SERVER_ARGS = {"quantization", "dtype"}  # only ever possible via explicit lossy allowlist entries


@dataclass
class Entry:
    section: str
    key: str  # leaf path inside the section ("max-num-seqs", "ascend_compilation_config.enable_npugraph_ex")
    type: str
    min: float | None = None
    max: float | None = None
    max_len: int | None = None
    values: list[str] = field(default_factory=list)
    lossy_values: list[str] = field(default_factory=list)
    lossy: bool = False
    affects_devices: bool = False
    check: str = "none"
    status: str = "unverified"
    source: str = ""
    desc: str = ""
    disabled: str | None = None  # reason, when harvest shows the key does not exist

    @property
    def name(self) -> str:
        return f"{self.section}.{self.key}"


class Allowlist:
    def __init__(self, entries: list[Entry], raw_text: str):
        self.entries = {e.name: e for e in entries}
        self.hash = hashlib.sha256(raw_text.encode()).hexdigest()[:16]

    @classmethod
    def load(cls, path: str | Path) -> "Allowlist":
        text = Path(path).read_text()
        doc = tomllib.loads(text)
        entries: list[Entry] = []
        for section in SECTIONS:
            for key, spec in _leaf_specs(doc.get(section, {})):
                known = {k: v for k, v in spec.items() if k in Entry.__dataclass_fields__}
                unknown = set(spec) - set(known)
                if unknown:
                    raise ValueError(f"allowlist {section}.{key}: unknown fields {sorted(unknown)}")
                entries.append(Entry(section=section, key=key, **known))
        return cls(entries, text)

    def active(self) -> list[Entry]:
        return [e for e in self.entries.values() if not e.disabled]

    def get(self, section: str, key: str) -> Entry | None:
        e = self.entries.get(f"{section}.{key}")
        return e if e and not e.disabled else None

    def apply_harvest(self, harvest: dict) -> list[str]:
        """Disable entries whose key is missing in the installed version; return warnings."""
        warns = []
        opts = {s for o in harvest.get("serve_options", {}).get("options", []) for s in o["option_strings"]}
        venv = harvest.get("env", {})
        cc_fields = set(harvest.get("compilation_config", {}).get("fields", {}))
        ac_src = (harvest.get("additional_config_source") or {}).get("source", "")
        for e in self.entries.values():
            ok = True
            if e.check == "serve_option" and opts:
                ok = f"--{e.key}" in opts
            elif e.check == "vllm_env":
                ok = e.key in venv.get("vllm", {})
            elif e.check == "vllm_ascend_env":
                ok = e.key in venv.get("vllm_ascend", {})
            elif e.check == "compilation_config" and cc_fields:
                ok = e.key.split(".")[0] in cc_fields
            elif e.check == "additional_config" and ac_src:
                ok = all(f'"{part}"' in ac_src or f"{part}:" in ac_src or f"{part} " in ac_src
                         for part in e.key.split("."))
            if not ok:
                e.disabled = "not present in the installed version (harvest)"
                warns.append(f"allowlist key {e.name} disabled: {e.disabled}")
        return warns

    def describe(self) -> str:
        """Allowlist as reference text for prompts."""
        lines = []
        for e in self.active():
            rng = ""
            if e.type in ("int", "float", "int_list"):
                rng = f" [{e.min}, {e.max}]" + (f" max_len {e.max_len}" if e.max_len else "")
            elif e.type == "enum":
                rng = f" one of {e.values}" + (f" (lossy only: {e.lossy_values})" if e.lossy_values else "")
            lossy = " LOSSY" if e.lossy else ""
            lines.append(f"- {e.name} ({e.type}{rng}){lossy}: {e.desc} [status: {e.status}]")
        return "\n".join(lines)


def _leaf_specs(d: dict, prefix: str = "") -> list[tuple[str, dict]]:
    out = []
    for k, v in d.items():
        p = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and "type" in v:
            out.append((p, v))
        elif isinstance(v, dict):
            out += _leaf_specs(v, p)
    return out


def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        p = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and v:
            out.update(_flatten(v, p))
        else:
            out[p] = v
    return out


def deep_merge(base: dict, delta: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in delta.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def materialize(*deltas: ConfigDelta) -> EffectiveConfig:
    """stock ⊕ incumbent chain ⊕ delta. Stock is the empty config (vLLM defaults)."""
    acc: dict[str, dict] = {s: {} for s in SECTIONS}
    patches: list = []
    for d in deltas:
        for s in SECTIONS:
            acc[s] = deep_merge(acc[s], getattr(d, s))
        patches += [p for p in d.patches if p.sha256 not in {q.sha256 for q in patches}]
    return EffectiveConfig(**acc, patches=patches)


def gate(cfg: EffectiveConfig, allow: Allowlist, *, policy: str = "lossless",
         min_model_len: int = 0) -> tuple[list[str], bool]:
    """Return (reasons, lossy). Reasons empty = allowed."""
    reasons: list[str] = []
    lossy = False
    for section in SECTIONS:
        for key, value in _flatten(getattr(cfg, section)).items():
            name = f"{section}.{key}"
            if section == "server_args":
                if key in FORBIDDEN_SERVER_ARGS:
                    reasons.append(f"{name}: forbidden (workload-defining or unsafe)")
                    continue
            if isinstance(value, str) and ("/" in value or "\\" in value or "~" in value):
                reasons.append(f"{name}: values containing a path are forbidden")
                continue
            e = allow.get(section, key)
            if e is None:
                reasons.append(f"{name}: not in the allowlist")
                continue
            r, is_lossy = _check_value(e, value, policy)
            reasons += [f"{name}: {x}" for x in r]
            lossy |= is_lossy
    return reasons, lossy


def _check_value(e: Entry, v: Any, policy: str) -> tuple[list[str], bool]:
    r: list[str] = []
    lossy = e.lossy
    if e.lossy and policy != "lossy":
        r.append("lossy key; not allowed under the lossless policy")
    t = e.type
    if t == "bool":
        if not isinstance(v, bool):
            r.append(f"expected bool, got {v!r}")
    elif t == "int":
        if isinstance(v, bool) or not isinstance(v, int):
            r.append(f"expected int, got {v!r}")
        else:
            r += _bounds(e, v)
    elif t == "float":
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            r.append(f"expected float, got {v!r}")
        else:
            r += _bounds(e, float(v))
    elif t == "enum":
        sv = v if isinstance(v, str) else (json.dumps(v) if isinstance(v, bool) else str(v))
        if sv in e.values:
            pass
        elif sv in e.lossy_values:
            lossy = True
            if policy != "lossy":
                r.append(f"value {sv!r} is lossy; not allowed under the lossless policy")
        else:
            r.append(f"{sv!r} not one of {e.values}")
        if isinstance(v, str) and not SAFE_STR.match(v):
            r.append("string value has characters outside [A-Za-z0-9_.:=,+-] or is too long")
    elif t == "int_list":
        if not isinstance(v, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in v):
            r.append(f"expected a list of ints, got {v!r}")
        else:
            if e.max_len is not None and len(v) > e.max_len:
                r.append(f"list longer than {e.max_len}")
            if not v:
                r.append("empty list")
            for x in v:
                r += _bounds(e, x)
            if len(set(v)) != len(v):
                r.append("duplicate entries")
    elif t == "str":
        if not isinstance(v, str) or not SAFE_STR.match(v):
            r.append("string value has characters outside [A-Za-z0-9_.:=,+-] or is too long")
    else:
        r.append(f"allowlist type {t!r} unknown")
    return r, lossy


def _bounds(e: Entry, v: float) -> list[str]:
    out = []
    if e.min is not None and v < e.min:
        out.append(f"{v} below minimum {e.min}")
    if e.max is not None and v > e.max:
        out.append(f"{v} above maximum {e.max}")
    return out


def coerce_enum_types(cfg: ConfigDelta, allow: Allowlist) -> ConfigDelta:
    """Enum server args are strings in the allowlist ("128"); proposers may send ints. Normalise."""
    sa = dict(cfg.server_args)
    for k, v in sa.items():
        e = allow.get("server_args", k)
        if e and e.type == "enum" and isinstance(v, (int, float)) and not isinstance(v, bool):
            sa[k] = str(v)
    return cfg.model_copy(update={"server_args": sa})
