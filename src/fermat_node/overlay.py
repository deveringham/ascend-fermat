"""Overlay of patched packages for one trial arm (spec 2 §9.3). Standard library only, Python >= 3.10.

For an arm whose effective config carries patches, `build` mirrors each patched package directory of the trial
venv into `<dest>/<package>/`: directories are created, files are hard-linked (copied across filesystems). Each
diff is applied with the shared exact applier (`fermat_node.patching`, a symlink to `fermat/patching.py`).
Patched files are written as new files (temporary + os.replace), never through a hard link, so the venv is never
modified. The pre-image of every edited file must match the hash the coordinator computed on its verified
mirror, and every patched file must compile (syntax only; nothing is executed).

The server then runs with `<dest>` first on PYTHONPATH. Each patched package's overlay `__init__.py` gets a
fixed marker that writes `fermat-overlay: <module> <file> pid <pid>` to stderr, so the server log proves which
copy every process imported; `check_loaded` also inspects /proc/<pid>/maps of the server's processes for the
package's compiled extensions (spec 2 §19.3).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import tempfile

from . import patching

MARKER_TAG = "fermat-overlay:"
MARKER = (
    "\n\n# --- fermat overlay marker (spec 2 §9.3): proves which copy of this package each process imported ---\n"
    "import os as _fermat_os, sys as _fermat_sys\n"
    "_fermat_sys.stderr.write('" + MARKER_TAG + " %s %s pid %d\\n' % (__name__, __file__, _fermat_os.getpid()))\n"
    "_fermat_sys.stderr.flush()\n"
    "del _fermat_os, _fermat_sys\n"
)


class OverlayError(Exception):
    """The overlay could not be built: a pre-image mismatch, a diff that does not apply, a syntax error."""


def package_dir(pkg: str) -> str:
    """The trial venv's package directory, found without importing the package."""
    spec = importlib.util.find_spec(pkg)
    if spec is None or not spec.submodule_search_locations:
        raise OverlayError(f"package {pkg} not found")
    return os.path.realpath(list(spec.submodule_search_locations)[0])


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _mirror_tree(src: str, dst: str) -> dict:
    """Hard-link (or copy) every file of src below dst. Returns counts."""
    linked = copied = 0
    for root, dirs, files in os.walk(src):
        dirs.sort()
        rel = os.path.relpath(root, src)
        out = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(out, exist_ok=True)
        for f in files:
            s, d = os.path.join(root, f), os.path.join(out, f)
            if os.path.islink(s):
                os.symlink(os.readlink(s), d)
                continue
            try:
                os.link(s, d)
                linked += 1
            except OSError:
                shutil.copy2(s, d)
                copied += 1
    return {"linked": linked, "copied": copied}


def _write_new(path: str, text: str) -> None:
    """Replace `path` by a new file (breaking any hard link), keeping its mode."""
    mode = os.stat(path).st_mode & 0o777 if os.path.exists(path) else 0o644
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".fermat-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def build(dest: str, patches: list, *, package_dirs: dict | None = None) -> dict:
    """Build the overlay for `patches` (dicts with repo, sha256, diff, preimages) under `dest`.

    Returns a manifest: {"dir": dest, "packages": {pkg: {"source", "linked", "copied", "files": {path: sha256}}}}.
    `package_dirs` overrides where each package is found (tests).
    """
    os.makedirs(dest, exist_ok=True)
    manifest: dict = {"dir": dest, "packages": {}}
    for p in patches:
        if hashlib.sha256(p["diff"].encode("utf-8")).hexdigest() != p["sha256"]:
            raise OverlayError(f"patch {p['sha256'][:12]}: the diff does not match its approved sha256")
    for pkg in sorted({p["repo"] for p in patches}):
        src = (package_dirs or {}).get(pkg) or package_dir(pkg)
        root = os.path.join(dest, pkg)
        if os.path.exists(root):
            shutil.rmtree(root)
        counts = _mirror_tree(src, root)
        manifest["packages"][pkg] = dict(counts, source=src, files={})
    for p in patches:
        pkg = p["repo"]
        root = os.path.join(dest, pkg)

        def read(rel: str, root: str = root) -> str | None:
            path = os.path.join(root, rel)
            if not os.path.isfile(path):
                return None
            with open(path, encoding="utf-8", newline="") as f:
                return f.read()

        try:
            fds = patching.parse(p["diff"])
        except patching.PatchError as e:
            raise OverlayError(f"patch {p['sha256'][:12]}: {e}") from e
        for fd in fds:
            want = (p.get("preimages") or {}).get(fd.path)
            cur = read(fd.path)
            if not fd.create:
                if cur is None:
                    raise OverlayError(f"patch {p['sha256'][:12]}: {pkg}/{fd.path} does not exist in the venv")
                if want and _sha(cur) != want:
                    raise OverlayError(f"patch {p['sha256'][:12]}: {pkg}/{fd.path} differs from the coordinator's "
                                       f"mirror (sha256 {_sha(cur)[:12]}, expected {want[:12]}); the venv is not "
                                       f"the mirrored version")
        try:
            new = patching.apply(p["diff"], read)
        except patching.PatchError as e:
            raise OverlayError(f"patch {p['sha256'][:12]}: {e}") from e
        for rel, text in new.items():
            try:
                compile(text, f"{pkg}/{rel}", "exec", dont_inherit=True)
            except SyntaxError as e:
                raise OverlayError(f"patch {p['sha256'][:12]}: {pkg}/{rel} does not compile: {e.msg} "
                                   f"(line {e.lineno})") from e
            path = os.path.join(root, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            _write_new(path, text)
            manifest["packages"][pkg]["files"][rel] = _sha(text)
    for pkg in manifest["packages"]:
        init = os.path.join(dest, pkg, "__init__.py")
        with open(init, encoding="utf-8", newline="") as f:
            text = f.read()
        _write_new(init, text + MARKER)
        manifest["packages"][pkg]["marker"] = True
    return manifest


def python_path(dest: str, current: str | None) -> str:
    """PYTHONPATH with the overlay first, keeping every existing entry (src/, CANN's pyACL)."""
    return dest + (os.pathsep + current if current else "")


LIBRARY_VARS = ("ASCEND_CUSTOM_OPP_PATH", "LD_LIBRARY_PATH")


def library_env(manifest: dict, environ: dict) -> tuple[dict, list]:
    """Point library search paths at the overlay copies of the patched packages.

    anode's preamble puts the venv's vendor custom operators (vllm_ascend/_cann_ops_custom/...) on
    ASCEND_CUSTOM_OPP_PATH; CANN then dlopens them from the real package directory, which `check_loaded`
    rightly reports as "mapped from outside the overlay". Entries under a patched package's source directory are
    rewritten to the same path below the overlay. Entries that name the package inside some *other* install are a
    venv mismatch (anode `venv` != the trial venv): returned as problems, the caller makes the trial infra_failed.
    Returns ({var: new value} for changed vars, problems).
    """
    out, problems = {}, []
    pkgs = manifest.get("packages", {})
    for var in LIBRARY_VARS:
        val = environ.get(var)
        if not val:
            continue
        entries, changed = [], False
        for e in val.split(os.pathsep):
            new = e
            for pkg, info in pkgs.items():
                src = os.path.realpath(info["source"])
                real = os.path.realpath(e) if e else e
                if real == src or real.startswith(src + os.sep):
                    rel = os.path.relpath(real, src)
                    new = os.path.join(manifest["dir"], pkg, *([] if rel == "." else [rel]))
                    changed = True
                    break
                if f"{os.sep}site-packages{os.sep}{pkg}{os.sep}" in e + os.sep:
                    problems.append(f"{var} has {pkg} from another install ({e}); the trial venv's {pkg} is {src}. "
                                    f"Set `venv` in .anode/config to the trial venv")
            entries.append(new)
        if changed:
            out[var] = os.pathsep.join(entries)
    return out, problems


_MARK_RE = re.compile(re.escape(MARKER_TAG) + r" (\S+) (\S+) pid (\d+)")


def check_loaded(log_text: str, dest: str, packages: list, pids: list | None = None) -> tuple[bool, dict]:
    """Did the server's processes import the patched packages from the overlay?

    Evidence: the marker lines in the server log (every importing process writes one), and, where /proc is
    readable, the compiled extensions each process mapped. Fails if no marker for a package is under `dest`, if
    any marker points elsewhere, or if any process mapped one of the package's .so files from outside `dest`.
    """
    dest = os.path.realpath(dest)
    seen: dict = {pkg: [] for pkg in packages}
    for m in _MARK_RE.finditer(log_text):
        mod, path, pid = m.group(1), m.group(2), int(m.group(3))
        if mod in seen:
            seen[mod].append({"file": path, "pid": pid, "overlay": os.path.realpath(path).startswith(dest + os.sep)})
    maps = _maps(pids or [], packages)
    problems = []
    for pkg in packages:
        rows = seen[pkg]
        if not rows:
            problems.append(f"{pkg}: no process logged importing the overlay copy")
        elif not all(r["overlay"] for r in rows):
            problems.append(f"{pkg}: imported from {sorted({r['file'] for r in rows if not r['overlay']})}")
        outside = sorted({path for path in maps.get(pkg, []) if not os.path.realpath(path).startswith(dest + os.sep)})
        if outside:
            problems.append(f"{pkg}: compiled extensions mapped from outside the overlay: {outside[:3]}")
    return not problems, {"markers": seen, "maps": maps, "problems": problems}


def _maps(pids: list, packages: list) -> dict:
    """Package -> paths of its .so files mapped by any of `pids` (best effort)."""
    out: dict = {pkg: set() for pkg in packages}
    for pid in pids:
        try:
            with open(f"/proc/{pid}/maps", encoding="utf-8", errors="replace") as f:
                for line in f:
                    path = line.rstrip("\n").split(None, 5)[-1] if line.count(" ") >= 5 else ""
                    if ".so" not in path:
                        continue
                    for pkg in packages:
                        if f"/{pkg}/" in path:
                            out[pkg].add(path)
        except OSError:
            continue
    return {k: sorted(v) for k, v in out.items()}


def write_manifest(path: str, manifest: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
