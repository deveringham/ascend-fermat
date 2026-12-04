"""Patch policy and diff gate (spec 2 §9.4, §15), coordinator-side, before approval.

`gate_patch` applies the incumbent's patch chain and then the new patch to the verified source mirror with the
same applier the node uses (`fermat.patching`), and refuses the patch with readable reasons if any rule fails.
This blocks accidents and attempts to game the measurement; it is not a sandbox (spec 2 §16).
"""

from __future__ import annotations

import ast
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .. import patching as P
from ..models import Patch
from ..source import Mirror


def glob_re(glob: str) -> re.Pattern:
    """`**` matches across path components (including none), `*` and `?` within one."""
    out, i = [], 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append(r"(?:[^/]+/)*")
            i += 3
        elif glob.startswith("**", i):
            out.append(r".*")
            i += 2
        elif glob[i] == "*":
            out.append(r"[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append(r"[^/]")
            i += 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return re.compile("^" + "".join(out) + "$")


def _match(path: str, globs: list[str]) -> bool:
    return any(glob_re(g).match(path) for g in globs)


@dataclass
class RepoPolicy:
    allow: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)
    new_file_dirs: list[str] = field(default_factory=list)


@dataclass
class PatchPolicy:
    repos: dict[str, RepoPolicy]
    max_lines: int = 400
    max_files: int = 8
    max_new_files: int = 2
    deny_identifiers: list[str] = field(default_factory=list)
    red_flag_modules: list[str] = field(default_factory=list)
    red_flag_calls: list[str] = field(default_factory=list)
    ast_allow: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "PatchPolicy":
        d = tomllib.loads(path.read_text())
        lim, chk = d.get("limits", {}), d.get("checks", {})
        repos = {r: RepoPolicy(**{k: list(v) for k, v in d.get(r, {}).items()}) for r in ("vllm", "vllm_ascend")}
        return cls(repos=repos, max_lines=int(lim.get("max_lines", 400)), max_files=int(lim.get("max_files", 8)),
                   max_new_files=int(lim.get("max_new_files", 2)),
                   deny_identifiers=list(chk.get("deny_identifiers", [])),
                   red_flag_modules=list(chk.get("red_flag_modules", [])),
                   red_flag_calls=list(chk.get("red_flag_calls", [])), ast_allow=list(d.get("ast_allow", [])))

    def describe(self) -> str:
        """The policy as the specialist sees it (spec 2 §10.2)."""
        lines = [f"Limits: at most {self.max_lines} changed lines, {self.max_files} files, {self.max_new_files} new "
                 "files per patch; .py files only; no deletions or renames."]
        for r, rp in self.repos.items():
            lines.append(f"{r}: allowed {rp.allow}; denied {rp.deny}; new files only under {rp.new_file_dirs or 'none'}")
        lines.append(f"Identifiers that must not appear in added code: {self.deny_identifiers}")
        lines.append(f"Modules that must not be imported: {self.red_flag_modules}; calls refused: {self.red_flag_calls}")
        return "\n".join(lines)

    def exempt(self, repo: str, path: str) -> set[str]:
        return {n for e in self.ast_allow if e.get("repo") == repo and glob_re(e.get("glob", "")).match(path)
                for n in e.get("names", [])}


@dataclass
class GateResult:
    reasons: list[str]
    stats: dict
    files: dict[str, str]  # path -> patched content (this patch's files, after the chain)
    preimages: dict[str, str]  # path -> sha256 of the content the new patch applies to

    @property
    def ok(self) -> bool:
        return not self.reasons


def _added_lines(fd: P.FileDiff) -> set[int]:
    """1-based line numbers of added lines in the patched file."""
    out: set[int] = set()
    for h in fd.hunks:
        n = h.new_start if h.new_len else h.new_start + 1
        for tag, _ in h.lines:
            if tag == "+":
                out.add(n)
            if tag in (" ", "+"):
                n += 1
    return out


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else ""
    return ""


def red_flags(source: str, lines: set[int], policy: PatchPolicy, exempt: set[str]) -> list[str]:
    """AST findings on the given lines of `source` (spec 2 §15.5)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []  # reported by the compile check
    mods = [m for m in policy.red_flag_modules if m not in exempt]
    calls = [c for c in policy.red_flag_calls if c not in exempt]
    found: list[str] = []
    for node in ast.walk(tree):
        ln = getattr(node, "lineno", None)
        end = getattr(node, "end_lineno", ln)
        if ln is None or not any(x in lines for x in range(ln, (end or ln) + 1)):
            continue
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in mods:
                    found.append(f"line {ln}: imports {a.name}")
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.split(".")[0] in mods:
                found.append(f"line {ln}: imports from {node.module}")
            if node.module == "os":
                for a in node.names:
                    if f"os.{a.name}" in calls:
                        found.append(f"line {ln}: imports os.{a.name}")
        elif isinstance(node, ast.Call):
            name = _dotted(node.func)
            if name in calls:
                found.append(f"line {ln}: calls {name}()")
            elif name == "open" and "open" not in exempt and _write_mode(node):
                found.append(f"line {ln}: open() in a write mode")
            elif name.split(".")[0] in mods:
                found.append(f"line {ln}: calls {name}()")
    return sorted(set(found))


def _write_mode(call: ast.Call) -> bool:
    mode = None
    if len(call.args) >= 2:
        mode = call.args[1]
    for k in call.keywords:
        if k.arg == "mode":
            mode = k.value
    if mode is None:
        return False
    if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
        return any(c in mode.value for c in "wax+")
    return True  # a computed mode cannot be checked


def gate_patch(patch: Patch, chain: list[Patch], mirror: Mirror, policy: PatchPolicy) -> GateResult:
    reasons: list[str] = []
    files: dict[str, str] = {}
    preimages: dict[str, str] = {}
    pol = policy.repos.get(patch.repo)
    if pol is None:
        return GateResult([f"unknown package {patch.repo}"], {}, {}, {})
    want = mirror.versions.get(patch.repo)
    if patch.base_version != want:
        reasons.append(f"made against {patch.repo} {patch.base_version}, the mirror has {want}")
    # 1. format
    try:
        fds = P.parse(patch.diff)
        st = P.stats(patch.diff)
    except P.PatchError as e:
        return GateResult([f"diff: {e}"], {}, {}, {})
    # 2. paths
    for fd in fds:
        if not fd.path.endswith(".py"):
            reasons.append(f"{fd.path}: only .py files may be patched")
        if not _match(fd.path, pol.allow):
            reasons.append(f"{fd.path}: not in the patch policy's allowed paths for {patch.repo}")
        if _match(fd.path, pol.deny):
            reasons.append(f"{fd.path}: denied by the patch policy (benchmark, request handling, sampling or "
                           f"accuracy path)")
        if fd.create and not any(fd.path.startswith(d) for d in pol.new_file_dirs):
            reasons.append(f"{fd.path}: new files are allowed only under {pol.new_file_dirs or 'no directory'}")
    # 3. size
    if st["changed_lines"] > policy.max_lines:
        reasons.append(f"{st['changed_lines']} changed lines (limit {policy.max_lines})")
    if len(st["files"]) > policy.max_files:
        reasons.append(f"{len(st['files'])} files (limit {policy.max_files})")
    if len(st["new_files"]) > policy.max_new_files:
        reasons.append(f"{len(st['new_files'])} new files (limit {policy.max_new_files})")
    # identifiers that steer the benchmark or the accuracy protocol
    if policy.deny_identifiers:
        pat = re.compile(r"\b(" + "|".join(map(re.escape, policy.deny_identifiers)) + r")\b")
        for fd in fds:
            hits = sorted({m.group(1) for h in fd.hunks for t, x in h.lines if t in "+-" for m in pat.finditer(x)})
            if hits:
                reasons.append(f"{fd.path}: changes lines that mention request fields {hits} (benchmark/accuracy "
                               f"protocol)")
    # 4. applies exactly on mirror + incumbent chain; compile()
    try:
        base: dict[str, str] = {}
        for q in chain:
            if q.repo == patch.repo:
                base.update(P.apply(q.diff, mirror.reader(q.repo), base=base))
        read = mirror.reader(patch.repo)
        for fd in fds:
            cur = base[fd.path] if fd.path in base else read(fd.path)
            if cur is not None:
                preimages[fd.path] = P.sha256(cur)
        files = P.apply(patch.diff, read, base=base)
    except P.PatchError as e:
        reasons.append(f"does not apply on {patch.repo} {want}" + (" plus the incumbent's patches" if chain else "")
                       + f": {e}")
        files = {}
    for path, text in files.items():
        try:
            compile(text, f"{patch.repo}/{path}", "exec", dont_inherit=True)
        except SyntaxError as e:
            reasons.append(f"{path}: does not compile: {e.msg} (line {e.lineno})")
    # 5. static red flags in added code
    for fd in fds:
        if fd.path in files:
            for f in red_flags(files[fd.path], _added_lines(fd), policy, policy.exempt(patch.repo, fd.path)):
                reasons.append(f"{fd.path}: {f}")
    return GateResult(reasons, st, files, preimages)
