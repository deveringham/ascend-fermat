"""Unified-diff parser and exact applier (spec 2 §9.5).

One implementation, imported by the coordinator (`fermat.patching`) and by trial jobs on the node
(`fermat_node.patching` is a symlink to this file). Standard library only, Python >= 3.10.

Rules:
- `--- a/<path>` / `+++ b/<path>` (the a/ and b/ prefixes are optional), paths relative to the package root;
  absolute paths, `..`, backslashes and NUL are refused.
- Hunks match their context exactly at their stated line numbers: no fuzz, no offset search. A hunk header's
  line counts are redundant with its body, so a miscounted header is accepted and the counts are taken from
  the body, as long as the hunk ends where a hunk may end: at a `@@` or `---` header, or at end of input for
  a body that is at least as long as its header says. A body shorter than its header at end of input is
  refused as a truncated hunk, whose removals would apply without their additions.
- File creation (`--- /dev/null`) is allowed; deletion, renames, mode changes and binary patches are refused.
- Line endings: a file's existing terminator (LF or CRLF) is kept, and added lines get it too. Context and
  removed lines compare without their terminator. `\\ No newline at end of file` is honoured on both sides.

Nothing here runs a shell or an external tool: the diff is LLM-written data (spec 2 §2, amended principle 3).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

NO_NEWLINE = "\\ No newline at end of file"
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
# git extended headers that carry no content change we would lose by ignoring them
_GIT_IGNORED = ("diff --git ", "index ", "new file mode ")
_GIT_REFUSED = ("deleted file mode", "old mode", "new mode", "rename from", "rename to", "copy from", "copy to",
                "similarity index", "dissimilarity index", "GIT binary patch", "Binary files ")


class PatchError(ValueError):
    """The diff is malformed, refused by the format rules, or does not apply exactly."""


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    lines: list = field(default_factory=list)  # (tag, text) with tag in " ", "-", "+"; text has no terminator
    old_no_eol: bool = False  # the last old-side line has no newline
    new_no_eol: bool = False  # the last new-side line has no newline


@dataclass
class FileDiff:
    path: str  # package-relative, normalised
    create: bool = False
    hunks: list = field(default_factory=list)

    @property
    def added(self) -> int:
        return sum(1 for h in self.hunks for t, _ in h.lines if t == "+")

    @property
    def removed(self) -> int:
        return sum(1 for h in self.hunks for t, _ in h.lines if t == "-")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clean_path(raw: str, side: str) -> str:
    p = raw.split("\t", 1)[0].strip()  # diff -u appends a tab and a timestamp
    if p.startswith('"'):
        raise PatchError(f"quoted path in {side} header: {raw!r}")
    if p.startswith(("a/", "b/")):
        p = p[2:]
    if not p or p.startswith("/") or "\\" in p or "\0" in p:
        raise PatchError(f"bad path in {side} header: {raw!r}")
    parts = p.split("/")
    if any(x in ("", ".", "..") for x in parts):
        raise PatchError(f"bad path in {side} header: {raw!r}")
    return p


def parse(diff: str) -> list:
    """Parse a unified diff into FileDiffs. Raises PatchError on anything outside the accepted format."""
    if not isinstance(diff, str) or not diff.strip():
        raise PatchError("empty diff")
    lines = diff.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    files: list = []
    seen: set = set()
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith(_GIT_REFUSED):
            raise PatchError(f"refused: {ln.strip()} (only edits and new files are allowed)")
        if ln.startswith("--- "):
            if i + 1 >= n or not lines[i + 1].startswith("+++ "):
                raise PatchError(f"line {i + 1}: '---' header without '+++'")
            old_raw, new_raw = ln[4:], lines[i + 1][4:]
            if new_raw.split("\t", 1)[0].strip() == "/dev/null":
                raise PatchError("refused: file deletion")
            create = old_raw.split("\t", 1)[0].strip() == "/dev/null"
            path = _clean_path(new_raw, "+++")
            if not create and _clean_path(old_raw, "---") != path:
                raise PatchError(f"refused: rename {old_raw.strip()} -> {new_raw.strip()}")
            if path in seen:
                raise PatchError(f"{path}: appears twice in one diff")
            seen.add(path)
            fd = FileDiff(path=path, create=create)
            i += 2
            while i < n and lines[i].startswith("@@"):
                i = _parse_hunk(lines, i, fd)
            if i < n and lines[i][:1] in ("+", "-", " ") and not lines[i].startswith("--- "):
                raise PatchError(f"{path}: hunk has more lines than its header says: {lines[i][:80]!r}")
            if not fd.hunks:
                raise PatchError(f"{path}: no hunks")
            if create and (len(fd.hunks) != 1 or fd.hunks[0].old_len != 0 or fd.hunks[0].old_start != 0):
                raise PatchError(f"{path}: a new file needs exactly one hunk starting at -0,0")
            files.append(fd)
            continue
        if ln.startswith("@@"):
            raise PatchError(f"line {i + 1}: hunk outside a file header")
        if ln.startswith(("+++ ",)):
            raise PatchError(f"line {i + 1}: '+++' header without '---'")
        # Anything else between files (git headers, commit message text) is ignored.
        i += 1
    if not files:
        raise PatchError("no file headers found")
    return files


def _parse_hunk(lines: list, i: int, fd: FileDiff) -> int:
    m = _HUNK.match(lines[i])
    if not m:
        raise PatchError(f"{fd.path}: bad hunk header {lines[i]!r}")
    os_, ns = int(m.group(1)), int(m.group(3))
    ol = int(m.group(2)) if m.group(2) is not None else 1  # "@@ -5 +5 @@" means one line
    nl = int(m.group(4)) if m.group(4) is not None else 1
    h = Hunk(os_, ol, ns, nl)
    if fd.hunks:
        prev = fd.hunks[-1]
        if os_ < prev.old_start + max(prev.old_len, 1):
            raise PatchError(f"{fd.path}: hunks overlap or are out of order at {lines[i]!r}")
    i += 1
    old_seen = new_seen = 0
    last_tag = None
    while i < len(lines):  # read the whole body, then reconcile it with the header's counts
        ln = lines[i]
        if ln == NO_NEWLINE:
            if last_tag is None:
                raise PatchError(f"{fd.path}: '{NO_NEWLINE}' before any line")
            if last_tag in (" ", "-"):
                h.old_no_eol = True
            if last_tag in (" ", "+"):
                h.new_no_eol = True
            i += 1
            continue
        tag, text = (ln[:1], ln[1:]) if ln else (" ", "")  # some tools drop the space of an empty context line
        if tag not in (" ", "-", "+"):
            break  # cannot be a body line (a hunk header starts with '@'); the caller decides what it is
        if ln.startswith(("--- ", "+++ ")):
            # Ambiguous: a removal of '-- x' or an addition of '++ x' looks the same. Read it as the next
            # file's header when the header's counts are already satisfied, or when it is a '--- ' / '+++ '
            # pair, which no pair of source lines plausibly is.
            if old_seen >= ol and new_seen >= nl:
                break
            if ln.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
                break
        if tag in (" ", "-"):
            old_seen += 1
        if tag in (" ", "+"):
            new_seen += 1
        h.lines.append((tag, text))
        last_tag = tag
        i += 1
    if (old_seen, new_seen) != (ol, nl):
        # The header's counts are redundant with the body, and LLM-written diffs often get them wrong (GNU
        # patch and `git apply` recover too). Trust the body, but only when the hunk ends where a hunk may
        # end, so a diff followed by prose that looks like diff lines is still refused. A body short of its
        # header needs more well-formed diff after it: output is cut off at its end, so a short last hunk is
        # a truncated hunk, whose removals would apply without their additions. The positions and the
        # context still have to match exactly: nothing here adds fuzz.
        more_diff = i < len(lines) and lines[i].startswith(("@@", "--- ") + _GIT_IGNORED)
        if old_seen < ol or new_seen < nl:
            if not more_diff:
                raise PatchError(f"{fd.path}: hunk {os_},{ol} +{ns},{nl} is truncated")
        elif i < len(lines) and not more_diff:
            raise PatchError(f"{fd.path}: hunk {os_},{ol} +{ns},{nl} has more lines than its header says")
        h.old_len, h.new_len = old_seen, new_seen
    fd.hunks.append(h)
    return i


def _split(text: str) -> tuple:
    """(lines without terminators, newline style, ends with newline)."""
    if text == "":
        return [], "\n", True
    nl = "\r\n" if "\r\n" in text else "\n"
    eol = text.endswith("\n")
    body = text[:-len(nl)] if text.endswith(nl) else (text[:-1] if eol else text)
    return body.split(nl) if nl == "\r\n" else body.split("\n"), nl, eol


def apply_file(original: Optional[str], fd: FileDiff) -> str:
    """Apply one FileDiff to `original` (None: the file does not exist). Exact context, exact positions."""
    if fd.create:
        if original is not None:
            raise PatchError(f"{fd.path}: diff creates a file that already exists")
        src, nl, eol = [], "\n", True
    else:
        if original is None:
            raise PatchError(f"{fd.path}: file does not exist")
        src, nl, eol = _split(original)
    out: list = []
    pos = 0  # 0-based index into src of the next line not yet copied
    new_eol = eol
    for h in fd.hunks:
        # Unified diff: a hunk with old_len 0 inserts after line old_start; otherwise it starts at old_start.
        start = h.old_start if h.old_len == 0 else h.old_start - 1
        if start < pos or start > len(src):
            raise PatchError(f"{fd.path}: hunk -{h.old_start},{h.old_len} is outside the file "
                             f"({len(src)} lines)")
        out.extend(src[pos:start])
        k = start
        for tag, text in h.lines:
            if tag in (" ", "-"):
                if k >= len(src) or src[k] != text:
                    got = src[k] if k < len(src) else "<end of file>"
                    raise PatchError(f"{fd.path}: hunk -{h.old_start},{h.old_len} does not match at line {k + 1}: "
                                     f"expected {text[:80]!r}, found {got[:80]!r}")
                k += 1
            if tag in (" ", "+"):
                out.append(text)
        if h.old_no_eol:
            if k != len(src) or eol:
                raise PatchError(f"{fd.path}: diff says the file has no final newline, but it does")
        elif h.old_len and k == len(src) and not eol and not fd.create:
            raise PatchError(f"{fd.path}: the file has no final newline, but the diff does not say so")
        if k == len(src):
            new_eol = not h.new_no_eol
        pos = k
    out.extend(src[pos:])
    if not out:
        return ""
    return nl.join(out) + (nl if new_eol else "")


def apply(diff: str, read: Callable[[str], Optional[str]], *, base: Optional[dict] = None) -> dict:
    """Apply `diff` on top of `base` (path -> content, from earlier diffs of a chain) and the files `read`
    returns (None = missing). Returns path -> new content for every file the diff touches."""
    base = dict(base or {})
    out: dict = {}
    for fd in parse(diff):
        cur = base[fd.path] if fd.path in base else read(fd.path)
        out[fd.path] = apply_file(cur, fd)
    return out


def apply_chain(diffs: list, read: Callable[[str], Optional[str]]) -> dict:
    """Apply diffs in order, each on top of the previous ones. Returns path -> final content."""
    acc: dict = {}
    for d in diffs:
        acc.update(apply(d, read, base=acc))
    return acc


def stats(diff: str) -> dict:
    fds = parse(diff)
    return {"files": [f.path for f in fds], "added": sum(f.added for f in fds), "removed": sum(f.removed for f in fds),
            "changed_lines": sum(f.added + f.removed for f in fds), "new_files": [f.path for f in fds if f.create]}


def preimage_paths(diff: str) -> list:
    """Paths of existing files the diff edits (their pre-image hashes are checked on the node, §9.3)."""
    return [f.path for f in parse(diff) if not f.create]
