"""Files owned by more than one installed distribution (standard library only, Python >= 3.10).

`triton` 3.5.0 and `triton-ascend` 3.2.2 both install `triton/`; whichever is installed last wins. The reference
venv has triton-ascend's files (Ascend backend); a fresh `uv pip install -r freeze` happened to leave upstream
triton's, and vllm_ascend's Triton kernels then failed at the first request (2026-12-03 overlay probe:
"TypeError: 'function' object is not subscriptable" in block_table.compute_slot_mapping).

    python venv_overlap.py winners REF_SITE NEW_SITE   # prints "name==version" of owners to reinstall last
    python venv_overlap.py check   REF_SITE NEW_SITE   # exit 1 if any shared file differs from the reference

For every file listed in two or more RECORDs of NEW_SITE, the winner is the distribution whose recorded hash
matches the reference venv's copy of that file.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import os
import sys


def _hash(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(f.read()).digest()).rstrip(b"=").decode()
    except OSError:
        return None


def records(site: str) -> dict:
    """dist "name==version" -> {relative path: recorded hash}."""
    out = {}
    for d in sorted(os.listdir(site)):
        if not d.endswith(".dist-info"):
            continue
        meta = {}
        try:
            with open(os.path.join(site, d, "METADATA"), encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.strip():
                        break
                    k, _, v = line.partition(":")
                    meta.setdefault(k.strip(), v.strip())
            with open(os.path.join(site, d, "RECORD"), encoding="utf-8", newline="") as f:
                rows = {r[0]: r[1] for r in csv.reader(f) if len(r) >= 2 and r[1]}
        except OSError:
            continue
        out[f"{meta.get('Name', d)}=={meta.get('Version', '')}"] = rows
    return out


def shared(site: str) -> dict:
    """relative path -> {dist: recorded hash}, for paths in two or more RECORDs."""
    owners: dict = {}
    for dist, rows in records(site).items():
        for path, h in rows.items():
            owners.setdefault(path, {})[dist] = h
    return {p: o for p, o in owners.items() if len(o) > 1}


def winners(ref_site: str, new_site: str) -> tuple[list, list]:
    """(dists to reinstall last, problems). Only dists that do not already win in NEW are listed."""
    want, problems = set(), []
    for path, owners in sorted(shared(new_site).items()):
        ref = _hash(os.path.join(ref_site, path))
        cur = _hash(os.path.join(new_site, path))
        match = [d for d, h in owners.items() if h == ref]
        if not match:
            problems.append(f"{path}: the reference copy matches none of {sorted(owners)}")
        elif cur != ref:
            want.update(match[:1])
    return sorted(want), problems


def check(ref_site: str, new_site: str) -> list:
    """Shared paths whose NEW copy differs from the reference's, where the reference copy is some owner's."""
    bad = []
    for path, owners in sorted(shared(new_site).items()):
        ref = _hash(os.path.join(ref_site, path))
        if ref in owners.values() and _hash(os.path.join(new_site, path)) != ref:
            bad.append(path)
    return bad


def main(argv: list) -> int:
    if len(argv) != 4 or argv[1] not in ("winners", "check"):
        print(__doc__, file=sys.stderr)
        return 2
    ref, new = argv[2], argv[3]
    if argv[1] == "winners":
        w, problems = winners(ref, new)
        for p in problems:
            print(f"venv_overlap: {p}", file=sys.stderr)
        print(" ".join(w))
        return 0
    bad = check(ref, new)
    for p in bad[:20]:
        print(f"venv_overlap: {p} differs from the reference venv", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
