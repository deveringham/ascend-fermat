"""Stage B specialist (spec 2 §10.2): turns a planner's patch request into a unified diff, or declines.

Its tools are read-only views of the verified source mirror (spec 2 §8) and the profile summary. It has no
network, no shell and no write access; what it returns is data: the coordinator gates the diff (§15) and the user
approves its exact hash (§16) before any of it runs.
"""

from __future__ import annotations

import fnmatch
import json
import re
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator

from ..models import Patch
from ..source import Mirror
from .tools import ToolDef, closed_schema

REPOS = ("vllm", "vllm_ascend")
MAX_READ_LINES = 400
MAX_MATCHES = 200
MAX_LIST = 500


def _trunc(n: int):
    return Annotated[str, BeforeValidator(lambda v: v[:n] if isinstance(v, str) else v)]


class PatchTarget(BaseModel):
    repo: Literal["vllm", "vllm_ascend"]
    paths_hint: list[str]
    symbols_hint: list[str]


class PatchRequest(BaseModel):
    """A planner's request for a source patch (spec 2 §9.2)."""
    title: _trunc(80)
    hypothesis: _trunc(800)
    target: PatchTarget
    risk: Literal["low", "medium", "high"]
    predicted_gain_pct: float | None


class SpecialistOutput(BaseModel):
    status: Literal["diff", "decline"]
    diff: str
    rationale: _trunc(1500)
    touches: list[str]
    expected_effect: _trunc(600)
    risks: _trunc(600)


def _split(path: str) -> tuple[str, str]:
    """'vllm_ascend/ops/x.py' -> ('vllm_ascend', 'ops/x.py')."""
    path = path.strip().lstrip("/")
    repo, _, rel = path.partition("/")
    if repo not in REPOS:
        raise ValueError(f"path must start with one of {REPOS}/ (got {path!r})")
    return repo, rel


def mirror_tools(mirror: Mirror, profile_text: str | None, *, chain: list[Patch] | None = None,
                 policy=None, versions: dict | None = None, repo_hint: str = "vllm_ascend") -> list[ToolDef]:
    files = {r: mirror.files(r) for r in REPOS}

    def list_files(a: dict) -> str:
        d = (a.get("dir") or "").strip().strip("/")
        glob = a.get("glob") or "*"
        repo, rel = _split(d) if d else (None, "")
        out = []
        for r in ([repo] if repo else list(REPOS)):
            for f in files[r]:
                if rel and not f.startswith(rel.rstrip("/") + "/"):
                    continue
                if fnmatch.fnmatch(f.rsplit("/", 1)[-1], glob) or fnmatch.fnmatch(f, glob):
                    out.append(f"{r}/{f}")
        if not out:
            return f"No files under {d or '/'} match {glob!r}."
        more = f"\n[... {len(out) - MAX_LIST} more; narrow dir or glob ...]" if len(out) > MAX_LIST else ""
        return "\n".join(out[:MAX_LIST]) + more

    def read_file(a: dict) -> str:
        repo, rel = _split(a["path"])
        text = mirror.read(repo, rel)
        if text is None:
            raise ValueError(f"{a['path']} is not in the mirror")
        lines = text.split("\n")
        start = max(1, int(a.get("start_line") or 1))
        end = int(a.get("end_line") or start + MAX_READ_LINES - 1)
        end = min(end, start + MAX_READ_LINES - 1, len(lines))
        body = "\n".join(f"{i:6d}\t{lines[i - 1]}" for i in range(start, end + 1))
        return f"{a['path']} lines {start}-{end} of {len(lines)}\n{body}"

    def search(a: dict) -> str:
        try:
            rx = re.compile(a["regex"])
        except re.error as e:
            raise ValueError(f"bad regex: {e}") from e
        pg = (a.get("path_glob") or "**").strip().lstrip("/")
        hits = []
        for r in REPOS:
            for f in files[r]:
                full = f"{r}/{f}"
                if not (fnmatch.fnmatch(full, pg) or fnmatch.fnmatch(full, pg.replace("**/", ""))):
                    continue
                text = mirror.read(r, f) or ""
                for i, line in enumerate(text.split("\n"), 1):
                    if rx.search(line):
                        hits.append(f"{full}:{i}: {line.strip()[:200]}")
                        if len(hits) > MAX_MATCHES:
                            return "\n".join(hits[:MAX_MATCHES]) + f"\n[... more than {MAX_MATCHES} matches; narrow it ...]"
        return "\n".join(hits) if hits else "No matches."

    def read_profile(a: dict) -> str:
        return profile_text or "No profile was taken in this session."

    def check_diff(a: dict) -> str:
        """The coordinator's own gate (spec 2 §9.4) on a draft diff, so a diff that would be thrown away for a
        miscounted header or stale context is fixed here instead of costing the cycle."""
        from ..space.patches import gate_patch

        patch, why = patch_from_diff(a.get("diff") or "", repo_hint, versions or {})
        if patch is None:
            return f"REFUSED: {why}"
        g = gate_patch(patch, list(chain or []), mirror, policy)
        if g.reasons:
            return "REFUSED:\n" + "\n".join(f"- {r}" for r in g.reasons)
        st = g.stats
        return (f"OK: applies to {patch.repo} {patch.base_version}"
                + (" plus the incumbent's patches" if chain else "")
                + f" and passes the policy gate. Files {st['files']}, +{st['added']}/-{st['removed']} lines. "
                  "Return this exact diff as your final answer.")

    return [
        ToolDef("list_files", "List source files of the installed vllm / vllm_ascend packages (verified mirror). "
                "`dir` is like 'vllm_ascend/ops' or '' for both packages; `glob` matches file names, e.g. '*.py'.",
                closed_schema({"dir": {"type": "string"}, "glob": {"type": "string"}}), list_files),
        ToolDef("read_file", f"Read lines of a mirror file, numbered; at most {MAX_READ_LINES} lines per call. "
                "`path` like 'vllm_ascend/worker/model_runner_v1.py'.",
                closed_schema({"path": {"type": "string"}, "start_line": {"type": "integer"},
                               "end_line": {"type": "integer"}}), read_file),
        ToolDef("search", f"Search mirror files line by line with a Python regex; at most {MAX_MATCHES} matches. "
                "`path_glob` like 'vllm_ascend/**/*.py' or 'vllm/model_executor/**'.",
                closed_schema({"regex": {"type": "string"}, "path_glob": {"type": "string"}}), search),
        ToolDef("read_profile", "The profile summary of the current incumbent (top device ops and shapes).",
                closed_schema({}), read_profile),
        ToolDef("check_diff", "Run the coordinator's gate on a draft diff: it parses, applies to the mirror plus "
                "the incumbent's patches, compiles the result and checks the patch policy. Answers OK or the "
                "exact reasons. Call it on your diff before you give your final answer, and after every fix.",
                closed_schema({"diff": {"type": "string"}}), check_diff),
    ]


def user_message(*, request: PatchRequest, chain: list[Patch], versions: dict, policy_text: str,
                 digest_excerpt: str, declined_notes: list[str]) -> str:
    parts = ["## Patch request from the planner", json.dumps(request.model_dump(), indent=1),
             f"## Installed versions\n{json.dumps(versions)}",
             "## Patch policy (paths outside it are rejected by the gate)", policy_text]
    if chain:
        parts.append("## Incumbent patches, applied in this order before yours (your diff must apply on top)")
        for p in chain:
            parts.append(f"### {p.repo} {p.sha256[:12]}\n```diff\n{p.diff}```")
    else:
        parts.append("## Incumbent patches\nNone: your diff applies to the mirror as installed.")
    if declined_notes:
        parts.append("## Notes from the user on declined patches\n" + "\n".join(f"- {n}" for n in declined_notes))
    parts.append("## Session context\n" + digest_excerpt)
    parts.append("## Task\nInvestigate with the tools, then give your final answer as the JSON object.")
    return "\n\n".join(parts)


def to_patch(out: SpecialistOutput, repo_hint: str, base_versions: dict) -> tuple[Patch | None, str]:
    """The specialist's answer as a Patch. Returns (patch, '') or (None, reason)."""
    if out.status != "diff" or not out.diff.strip():
        return None, "specialist declined: " + (out.rationale or "no reason")
    return patch_from_diff(out.diff, repo_hint, base_versions)


def patch_from_diff(text: str, repo_hint: str, base_versions: dict) -> tuple[Patch | None, str]:
    """A specialist diff names paths as '<repo>/<rel>' or '<rel>' relative to the target package. Returns
    (patch, '') or (None, reason). One patch per repo; diffs spanning both packages are refused for now."""
    from .. import patching as P

    if not text.strip():
        return None, "the diff is empty"
    diff = text if text.endswith("\n") else text + "\n"
    try:
        fds = P.parse(diff)
    except P.PatchError as e:
        return None, f"diff does not parse: {e}"
    repos = {fd.path.split("/", 1)[0] for fd in fds if fd.path.split("/", 1)[0] in REPOS}
    if repos and len(repos) == 1 and all(fd.path.split("/", 1)[0] in REPOS for fd in fds):
        repo = repos.pop()
        diff = _strip_prefix(diff, repo)
    elif repos:
        return None, "diff spans both packages; one package per patch"
    else:
        repo = repo_hint
    return Patch(repo=repo, base_version=base_versions.get(repo, ""), diff=diff, origin="specialist").sealed(), ""


def _strip_prefix(diff: str, repo: str) -> str:
    out = []
    for line in diff.split("\n"):
        for tag in ("--- a/", "+++ b/", "--- ", "+++ "):
            if line.startswith(tag + repo + "/"):
                line = tag + line[len(tag) + len(repo) + 1:]
                break
            if line.startswith(tag) and line[len(tag):].startswith(("a/" + repo + "/", "b/" + repo + "/")):
                ab = line[len(tag):len(tag) + 2]
                line = tag + ab + line[len(tag) + 2 + len(repo) + 1:]
                break
        out.append(line)
    return "\n".join(out)
