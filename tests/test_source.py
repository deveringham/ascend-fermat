"""Source mirror (spec 2 §8): node export, RECORD verification, read-only Mirror."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fermat.source import Mirror, MirrorError, file_hash, find_mirror, unpack_and_verify

SRC = Path(__file__).resolve().parents[1] / "src"


def _dist(site: Path, pkg: str, dist: str, version: str, files: dict[str, str]) -> None:
    rows = []
    for rel, text in files.items():
        p = site / pkg / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        rows.append(f"{pkg}/{rel},{file_hash(text.encode())},{len(text)}")
    di = site / f"{dist}-{version}.dist-info"
    di.mkdir()
    (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
    rows += [f"{di.name}/METADATA,,", f"{di.name}/RECORD,,"]
    (di / "RECORD").write_text("\n".join(rows) + "\n")


@pytest.fixture
def site(tmp_path):
    s = tmp_path / "site"
    _dist(s, "vllm", "vllm", "0.23.0", {"__init__.py": "x = 1\n", "engine/arg_utils.py": "def f():\n    return 2\n"})
    _dist(s, "vllm_ascend", "vllm_ascend", "0.23.0", {"__init__.py": "", "ops/moe.py": "A = 3\n"})
    (s / "vllm_ascend" / "vllm_ascend_C.cpython-312-aarch64-linux-gnu.so").write_bytes(b"\x7fELF")
    return s


def _export(site: Path, out: Path) -> dict:
    env = dict(os.environ, PYTHONPATH=f"{site}{os.pathsep}{SRC}", ANODE_JOB_DIR=str(out.parent))
    subprocess.run([sys.executable, "-m", "fermat_node.source", str(out)], env=env, check=True, capture_output=True)
    return json.loads((out / "source.json").read_text())


def test_export_and_verify(site, tmp_path):
    meta = _export(site, tmp_path / "export")
    va = meta["packages"]["vllm_ascend"]
    assert va["version"] == "0.23.0" and va["py_files"] == 2 and va["compiled"] == [
        "vllm_ascend_C.cpython-312-aarch64-linux-gnu.so"] and va["same_fs_as_job_dir"] is True
    dest = unpack_and_verify(tmp_path / "export" / "source.tar.gz", meta, tmp_path / "source")
    assert dest.name == "0.23.0-0.23.0"
    m = find_mirror(tmp_path / "source", {"vllm": "0.23.0", "vllm_ascend": "0.23.0"})
    assert m is not None and m.read("vllm", "engine/arg_utils.py") == "def f():\n    return 2\n"
    assert m.read("vllm_ascend", "nope.py") is None
    assert m.files("vllm_ascend") == ["__init__.py", "ops/moe.py"]
    assert m.manifest["packages"]["vllm"]["files"] == 2
    for bad in ("../vllm/__init__.py", "/etc/passwd", "ops/../../vllm/__init__.py"):
        with pytest.raises(MirrorError):
            m.read("vllm_ascend", bad)
    with pytest.raises(MirrorError):
        m.read("torch", "__init__.py")


@pytest.mark.parametrize("tamper,match", [
    (lambda s: (s / "vllm" / "__init__.py").write_text("x = 2\n"), "differ from RECORD"),
    (lambda s: (s / "vllm_ascend" / "extra.py").write_text(""), "not in RECORD"),
])
def test_edited_venv_fails(site, tmp_path, tamper, match):
    tamper(site)
    meta = _export(site, tmp_path / "export")
    with pytest.raises(MirrorError, match=match):
        unpack_and_verify(tmp_path / "export" / "source.tar.gz", meta, tmp_path / "source")
    assert not (tmp_path / "source" / "0.23.0-0.23.0").exists()
    assert find_mirror(tmp_path / "source", {"vllm": "0.23.0", "vllm_ascend": "0.23.0"}) is None


def test_unverified_mirror_refused(tmp_path):
    (tmp_path / "vllm").mkdir()
    with pytest.raises(MirrorError, match="no verified mirror"):
        Mirror.open(tmp_path)
