"""Export the installed vllm / vllm_ascend Python source for the coordinator's mirror (spec 2 §8).

Usage (inside an anode job, under the trial venv's python):

    python -m fermat_node.source OUT_DIR

Writes OUT_DIR/source.tar.gz (every .py file below each package directory, as `<pkg>/<path>`, plus each
distribution's RECORD as `RECORD/<pkg>`) and OUT_DIR/source.json (versions, package directories, file counts,
and facts the overlay needs, spec 2 §19.3). Nothing is imported from the packages: their directories are
found with importlib.util.find_spec, which does not run a top-level package's code.

Standard library only, Python >= 3.10.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import importlib.util
import io
import json
import os
import sys
import tarfile
import time

PACKAGES = {"vllm": ["vllm"], "vllm_ascend": ["vllm-ascend", "vllm_ascend"]}


def _dist(names: list) -> md.Distribution | None:
    for n in names:
        try:
            return md.distribution(n)
        except md.PackageNotFoundError:
            continue
    return None


def _package_dir(pkg: str) -> str:
    spec = importlib.util.find_spec(pkg)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"package {pkg} not found on sys.path")
    return os.path.realpath(list(spec.submodule_search_locations)[0])


def export(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    job_dir = os.environ.get("ANODE_JOB_DIR") or out_dir
    doc: dict = {"schema": 1, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version.split()[0],
                 "executable": sys.executable, "packages": {}}
    tar_path = os.path.join(out_dir, "source.tar.gz")
    with tarfile.open(tar_path + ".tmp", "w:gz", compresslevel=6) as tar:
        for pkg, names in PACKAGES.items():
            d = _dist(names)
            if d is None:
                raise RuntimeError(f"distribution for {pkg} not installed")
            pdir = _package_dir(pkg)
            record = d.read_text("RECORD")
            if not record:
                raise RuntimeError(f"{pkg}: the distribution has no RECORD")
            n_py, n_bytes, compiled = 0, 0, []
            for root, dirs, files in os.walk(pdir):
                dirs[:] = sorted(x for x in dirs if x != "__pycache__")
                for f in sorted(files):
                    full = os.path.join(root, f)
                    rel = os.path.relpath(full, pdir).replace(os.sep, "/")
                    if f.endswith(".py") and not os.path.islink(full):
                        tar.add(full, arcname=f"{pkg}/{rel}", recursive=False)
                        n_py += 1
                        n_bytes += os.path.getsize(full)
                    elif f.endswith(".so") or ".so." in f:
                        compiled.append(rel)
            data = record.encode("utf-8")
            ti = tarfile.TarInfo(f"RECORD/{pkg}")
            ti.size, ti.mtime, ti.mode = len(data), int(time.time()), 0o644
            tar.addfile(ti, io.BytesIO(data))
            st_pkg, st_job = os.stat(pdir), os.stat(job_dir)
            doc["packages"][pkg] = {
                "dist": d.metadata["Name"], "version": d.version, "dir": pdir, "py_files": n_py, "py_bytes": n_bytes,
                "compiled": sorted(compiled),
                "editable": d.read_text("direct_url.json") is not None,
                # Overlay facts (spec 2 §19.3): hard links need one filesystem.
                "same_fs_as_job_dir": st_pkg.st_dev == st_job.st_dev,
            }
    os.replace(tar_path + ".tmp", tar_path)
    doc["tar"] = "source.tar.gz"
    with open(os.path.join(out_dir, "source.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return doc


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fermat_node.source")
    ap.add_argument("out_dir")
    a = ap.parse_args(argv)
    base = os.environ.get("ANODE_PROJECT_DIR") or os.getcwd()
    out = a.out_dir if os.path.isabs(a.out_dir) else os.path.join(base, a.out_dir)
    doc = export(out)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "compiled"} for k, v in doc["packages"].items()},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
