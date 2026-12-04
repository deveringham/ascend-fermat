"""Source mirror of the trial venv's vllm and vllm_ascend (spec 2 §8).

`fermat source sync` runs `fermat_node.source` on the node, pulls the tar, unpacks it below
`<data_root>/source/<vllm version>-<vllm_ascend version>/` and verifies every .py file against its
distribution's RECORD. A file whose hash differs, or a .py file RECORD does not list, fails the sync: an edited
venv is not the installed version. `mirror.json` is written only after verification, so its presence means
"verified".

The mirror is read-only to all of fermat: `Mirror` has no write method, and every path it serves is checked
to stay below its root.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import shutil
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

PACKAGES = ("vllm", "vllm_ascend")


class MirrorError(Exception):
    pass


def record_hashes(record_text: str, pkg: str) -> dict[str, str]:
    """RECORD rows under `pkg/` ending in .py -> 'sha256=<urlsafe b64, unpadded>' (package-relative path)."""
    out: dict[str, str] = {}
    for row in csv.reader(io.StringIO(record_text)):
        if len(row) < 2 or not row[0].startswith(pkg + "/") or not row[0].endswith(".py"):
            continue
        out[row[0][len(pkg) + 1:]] = row[1]
    return out


def file_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _safe_members(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = []
    for m in tar.getmembers():
        p = PurePosixPath(m.name)
        if not m.isfile() or p.is_absolute() or ".." in p.parts or not p.parts:
            raise MirrorError(f"unexpected tar member {m.name!r}")
        if p.parts[0] not in (*PACKAGES, "RECORD"):
            raise MirrorError(f"unexpected tar member {m.name!r}")
        members.append(m)
    return members


def unpack_and_verify(tar_path: Path, meta: dict, source_root: Path) -> Path:
    """Unpack the node's export into source_root/<versions>/ and verify it. Returns the mirror directory."""
    vers = {p: meta["packages"][p]["version"] for p in PACKAGES}
    name = f"{vers['vllm']}-{vers['vllm_ascend']}"
    dest = source_root / name
    tmp = source_root / f".{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    report: dict[str, dict] = {}
    try:
        with tarfile.open(tar_path, "r:gz") as tar:
            members = _safe_members(tar)
            records = {}
            for m in members:
                data = tar.extractfile(m).read()  # type: ignore[union-attr]
                if m.name.startswith("RECORD/"):
                    records[m.name.split("/", 1)[1]] = data.decode("utf-8")
                    continue
                out = tmp / m.name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
        for pkg in PACKAGES:
            if pkg not in records:
                raise MirrorError(f"{pkg}: RECORD missing from the export")
            expected = record_hashes(records[pkg], pkg)
            (tmp / "RECORD").mkdir(exist_ok=True)
            (tmp / "RECORD" / pkg).write_text(records[pkg])
            have = {str(p.relative_to(tmp / pkg)): p for p in (tmp / pkg).rglob("*.py")}
            mismatched = sorted(r for r, p in have.items() if r in expected and file_hash(p.read_bytes()) != expected[r])
            unlisted = sorted(r for r in have if r not in expected)
            missing = sorted(r for r in expected if r not in have)
            report[pkg] = {"version": vers[pkg], "files": len(have), "mismatched": mismatched, "unlisted": unlisted,
                           "missing": missing}
            if mismatched or unlisted or missing:
                raise MirrorError(
                    f"{pkg} {vers[pkg]}: {len(mismatched)} file(s) differ from RECORD, {len(unlisted)} not in RECORD, "
                    f"{len(missing)} missing (e.g. {(mismatched + unlisted + missing)[:5]}); the trial venv is not the "
                    f"installed version")
        manifest = {"schema": 1, "verified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "versions": vers,
                    "packages": {p: {**report[p], **{k: meta["packages"][p].get(k) for k in
                                                     ("dir", "dist", "editable", "same_fs_as_job_dir")}}
                                 for p in PACKAGES},
                    "node": {k: meta.get(k) for k in ("python", "executable", "time")}}
        (tmp / "mirror.json").write_text(json.dumps(manifest, indent=1))
        if dest.exists():
            shutil.rmtree(dest)
        tmp.rename(dest)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return dest


@dataclass
class Mirror:
    """Read-only view of a verified mirror."""

    root: Path

    @classmethod
    def open(cls, root: Path) -> "Mirror":
        if not (root / "mirror.json").exists():
            raise MirrorError(f"no verified mirror at {root} (run `fermat source sync`)")
        return cls(root.resolve())

    @property
    def manifest(self) -> dict:
        return json.loads((self.root / "mirror.json").read_text())

    @property
    def versions(self) -> dict[str, str]:
        return self.manifest["versions"]

    def _path(self, repo: str, rel: str) -> Path:
        if repo not in PACKAGES:
            raise MirrorError(f"unknown package {repo!r}")
        p = PurePosixPath(rel)
        if p.is_absolute() or ".." in p.parts or "\\" in rel or "\0" in rel:
            raise MirrorError(f"bad path {rel!r}")
        full = (self.root / repo / rel).resolve()
        base = (self.root / repo).resolve()
        if base != full and base not in full.parents:
            raise MirrorError(f"path {rel!r} leaves the mirror")
        return full

    def read(self, repo: str, rel: str) -> str | None:
        """Package-relative file text, or None if it does not exist."""
        p = self._path(repo, rel)
        return p.read_text(encoding="utf-8") if p.is_file() else None

    def reader(self, repo: str):
        return lambda rel: self.read(repo, rel)

    def sha256(self, repo: str, rel: str) -> str | None:
        p = self._path(repo, rel)
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

    def files(self, repo: str) -> list[str]:
        base = self.root / repo
        return sorted(str(p.relative_to(base)) for p in base.rglob("*.py"))


def mirror_dir(source_root: Path, versions: dict[str, str]) -> Path:
    return source_root / f"{versions['vllm']}-{versions['vllm_ascend']}"


def find_mirror(source_root: Path, versions: dict[str, str] | None) -> Mirror | None:
    """The verified mirror for these versions (from the harvest), or None."""
    if not versions or not versions.get("vllm") or not versions.get("vllm_ascend"):
        return None
    d = mirror_dir(source_root, versions)
    return Mirror.open(d) if (d / "mirror.json").exists() else None
