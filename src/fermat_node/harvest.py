"""Harvest the installed software's tunable surface (spec §10.1).

Usage (inside an anode job, under the trial venv's python):

    python -m fermat_node.harvest OUT.json [--model PATH ...]

Every section is best-effort: a failure is recorded under "errors" and the
rest of the harvest continues. Standard library only.
"""

from __future__ import annotations

import argparse
import glob
import importlib
import importlib.metadata as md
import inspect
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from typing import Any

DISTS = {
    "vllm": ["vllm"],
    "vllm_ascend": ["vllm-ascend", "vllm_ascend"],
    "torch": ["torch"],
    "torch_npu": ["torch-npu", "torch_npu"],
}

CANN_INFO_GLOBS = [
    "/usr/local/Ascend/ascend-toolkit/latest/*/ascend_toolkit_install.info",
    "/usr/local/Ascend/ascend-toolkit/latest/version.cfg",
    "/usr/local/Ascend/cann/*/ascend_toolkit_install.info",
]


def _err(errors: dict, key: str) -> None:
    errors[key] = traceback.format_exc(limit=6)


def versions(errors: dict) -> dict[str, str]:
    out: dict[str, str] = {"python": platform.python_version()}
    for key, names in DISTS.items():
        for n in names:
            try:
                out[key] = md.version(n)
                out[key + "_dist"] = n
                break
            except md.PackageNotFoundError:
                continue
    try:
        for pattern in CANN_INFO_GLOBS:
            for path in sorted(glob.glob(pattern)):
                with open(path, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        m = re.match(r"\s*version\s*=\s*(\S+)", line)
                        if m and "cann" not in out:
                            out["cann"] = m.group(1)
                            out["cann_info"] = path
    except Exception:
        _err(errors, "cann_version")
    return out


def npu_smi_header(errors: dict) -> str | None:
    try:
        p = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=60)
        return "\n".join(p.stdout.splitlines()[:8])
    except Exception:
        _err(errors, "npu_smi")
        return None


def _dump_action(a: argparse.Action) -> dict[str, Any]:
    t = a.type
    tname = getattr(t, "__name__", None) if t is not None else None
    if tname is None and t is not None:
        tname = type(t).__name__
    if isinstance(a, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        tname = "bool_flag"
    elif type(a).__name__ == "BooleanOptionalAction":
        tname = "bool_optional"
    default = a.default
    try:
        json.dumps(default)
    except TypeError:
        default = repr(default)
    choices = None
    if a.choices is not None:
        try:
            choices = [c if isinstance(c, (str, int, float, bool)) else str(c) for c in a.choices]
        except TypeError:
            choices = str(a.choices)
    return {
        "option_strings": list(a.option_strings),
        "dest": a.dest,
        "type": tname,
        "nargs": a.nargs if isinstance(a.nargs, (int, str, type(None))) else str(a.nargs),
        "choices": choices,
        "default": default,
        "help": (a.help or "") if a.help is not argparse.SUPPRESS else "(suppressed)",
        "action": type(a).__name__,
    }


def _flexible_parser():
    for mod, name in [
        ("vllm.utils.argparse_utils", "FlexibleArgumentParser"),
        ("vllm.utils", "FlexibleArgumentParser"),
    ]:
        try:
            return getattr(importlib.import_module(mod), name)()
        except Exception:
            continue
    return argparse.ArgumentParser()


def serve_options(errors: dict) -> dict[str, Any]:
    """The `vllm serve` options, from the in-process parser, else --help text."""
    attempts: list[str] = []
    for mod, fn in [
        ("vllm.entrypoints.openai.cli_args", "make_arg_parser"),
        ("vllm.entrypoints.openai.api_server", "make_arg_parser"),
    ]:
        try:
            make = getattr(importlib.import_module(mod), fn)
            parser = make(_flexible_parser())
            acts = [_dump_action(a) for a in parser._actions if a.option_strings]
            return {"source": f"{mod}.{fn}", "options": acts}
        except Exception as e:
            attempts.append(f"{mod}.{fn}: {type(e).__name__}: {e}")
    try:
        from vllm.engine.arg_utils import AsyncEngineArgs  # type: ignore

        parser = AsyncEngineArgs.add_cli_args(_flexible_parser())
        acts = [_dump_action(a) for a in parser._actions if a.option_strings]
        return {"source": "AsyncEngineArgs.add_cli_args", "options": acts, "attempts": attempts}
    except Exception as e:
        attempts.append(f"AsyncEngineArgs.add_cli_args: {type(e).__name__}: {e}")
    errors["serve_options"] = "\n".join(attempts)
    return {"source": "help_text", "options": [], "help_text": _run_help(["vllm", "serve", "--help=all"])}


def _run_help(argv: list[str]) -> str:
    exe = os.path.join(os.path.dirname(sys.executable), argv[0])
    if os.path.exists(exe):
        argv = [exe] + argv[1:]
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=300)
        return p.stdout + ("\n[stderr]\n" + p.stderr[-4000:] if p.returncode else "")
    except Exception as e:
        return f"failed: {type(e).__name__}: {e}"


def bench_options(errors: dict) -> dict[str, Any]:
    """`vllm bench serve` options, to verify the fixed bench command (§11.0)."""
    out: dict[str, Any] = {}
    for mod in ["vllm.benchmarks.serve"]:
        try:
            m = importlib.import_module(mod)
            parser = _flexible_parser()
            m.add_cli_args(parser)
            out = {"source": f"{mod}.add_cli_args",
                   "options": [_dump_action(a) for a in parser._actions if a.option_strings]}
            break
        except Exception:
            _err(errors, "bench_options")
    out["help_text"] = _run_help(["vllm", "bench", "serve", "--help=all"])
    return out


def _env_comments(source: str) -> dict[str, str]:
    """Map NAME -> the comment block directly above `"NAME":` in a registry dict."""
    out: dict[str, str] = {}
    buf: list[str] = []
    for line in source.splitlines():
        s = line.strip()
        if s.startswith("#"):
            buf.append(s.lstrip("#").strip())
            continue
        m = re.match(r'"([A-Z][A-Z0-9_]+)"\s*:', s)
        if m:
            out[m.group(1)] = "\n".join(buf).strip()
        if s:
            buf = []
    return out


def env_registry(module: str, attr_names: list[str], errors: dict) -> dict[str, Any]:
    try:
        m = importlib.import_module(module)
    except Exception:
        _err(errors, f"env:{module}")
        return {}
    reg = None
    for a in attr_names:
        reg = getattr(m, a, None)
        if isinstance(reg, dict):
            break
    if not isinstance(reg, dict):
        errors[f"env:{module}"] = f"no registry dict among {attr_names}"
        return {}
    try:
        comments = _env_comments(inspect.getsource(m))
    except Exception:
        comments = {}
    out: dict[str, Any] = {}
    saved = dict(os.environ)
    for name, getter in reg.items():
        entry: dict[str, Any] = {"comment": comments.get(name, "")}
        try:
            os.environ.pop(name, None)  # default value, not this job's environment
            v = getter() if callable(getter) else getter
            json.dumps(v)
            entry["default"] = v
        except Exception as e:
            entry["default"] = None
            entry["default_error"] = f"{type(e).__name__}: {e}"[:200]
        finally:
            os.environ.clear()
            os.environ.update(saved)
        out[name] = entry
    return out


def module_source(module: str, errors: dict) -> dict[str, str] | None:
    try:
        m = importlib.import_module(module)
        return {"module": module, "file": inspect.getsourcefile(m) or "", "source": inspect.getsource(m)}
    except Exception:
        _err(errors, f"source:{module}")
        return None


def compilation_config(errors: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        from vllm import config as vc  # type: ignore

        cc = getattr(vc, "CompilationConfig")
        import dataclasses

        if dataclasses.is_dataclass(cc):
            out["fields"] = {f.name: str(f.type) for f in dataclasses.fields(cc)}
        else:
            out["fields"] = {k: str(v) for k, v in getattr(cc, "model_fields", {}).items()}
        mode = getattr(vc, "CUDAGraphMode", None)
        if mode is not None:
            out["cudagraph_modes"] = [m.name for m in mode]
    except Exception:
        _err(errors, "compilation_config")
    return out


def model_facts(path: str, errors: dict) -> dict[str, Any]:
    p = os.path.expanduser(path)
    out: dict[str, Any] = {"path": path, "resolved": os.path.realpath(p)}
    try:
        with open(os.path.join(p, "config.json"), encoding="utf-8") as f:
            out["config"] = json.load(f)
    except Exception:
        _err(errors, f"model_config:{path}")
    files = sorted(glob.glob(os.path.join(p, "*.safetensors")))
    out["safetensors_files"] = len(files)
    out["safetensors_bytes"] = sum(os.path.getsize(f) for f in files)  # follows HF cache symlinks
    return out


def harvest(model_paths: list[str]) -> dict[str, Any]:
    errors: dict[str, str] = {}
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    doc: dict[str, Any] = {
        "schema": 1,
        "created": started,
        "python_executable": sys.executable,
        "versions": versions(errors),
        "npu_smi_header": npu_smi_header(errors),
        "serve_options": serve_options(errors),
        "bench_serve": bench_options(errors),
        "env": {
            "vllm": env_registry("vllm.envs", ["environment_variables"], errors),
            "vllm_ascend": env_registry("vllm_ascend.envs", ["env_variables", "environment_variables"], errors),
        },
        "additional_config_source": module_source("vllm_ascend.ascend_config", errors),
        "compilation_config": compilation_config(errors),
        "models": {p: model_facts(p, errors) for p in model_paths},
    }
    doc["errors"] = errors
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fermat_node.harvest")
    ap.add_argument("out")
    ap.add_argument("--model", action="append", default=[])
    a = ap.parse_args(argv)
    if not os.path.isabs(a.out):  # relative to the project dir on the node (outputs live there)
        a.out = os.path.join(os.environ.get("ANODE_PROJECT_DIR", os.getcwd()), a.out)
    doc = harvest(a.model)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=False)
    os.replace(tmp, a.out)
    print(f"harvest: wrote {a.out}; errors: {sorted(doc['errors']) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
