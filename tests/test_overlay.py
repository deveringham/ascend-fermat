"""Overlay (spec 2 §9.3): built from a fake installed package; the 'venv' must never change."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fermat_node import overlay as O

INIT = "VALUE = 1\n"
MOD = "def f():\n    return 'stock'\n"
PATCH = "--- a/mod.py\n+++ b/mod.py\n@@ -1,2 +1,2 @@\n def f():\n-    return 'stock'\n+    return 'patched'\n"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def p(diff=PATCH, repo="vllm_ascend", pre=None):
    return {"repo": repo, "diff": diff, "sha256": sha(diff), "preimages": {"mod.py": sha(MOD)} if pre is None else pre}


@pytest.fixture
def venv(tmp_path):
    site = tmp_path / "site"
    pkg = site / "vllm_ascend"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text(INIT)
    (pkg / "mod.py").write_text(MOD)
    (pkg / "sub" / "x.py").write_text("X = 2\n")
    (pkg / "vllm_ascend_C.so").write_bytes(b"\x7fELF")
    return site


def snapshot(d: Path) -> dict:
    return {str(f.relative_to(d)): f.read_bytes() for f in d.rglob("*") if f.is_file()}


def test_build_applies_and_never_touches_the_venv(venv, tmp_path):
    before = snapshot(venv)
    dest = tmp_path / "job" / "overlay"
    man = O.build(str(dest), [p()], package_dirs={"vllm_ascend": str(venv / "vllm_ascend")})
    assert snapshot(venv) == before
    assert (dest / "vllm_ascend" / "mod.py").read_text() == "def f():\n    return 'patched'\n"
    info = man["packages"]["vllm_ascend"]
    assert info["files"] == {"mod.py": sha("def f():\n    return 'patched'\n")} and info["marker"]
    # unchanged files are hard links of the venv's; patched ones are new files
    assert os.stat(dest / "vllm_ascend" / "sub" / "x.py").st_ino == os.stat(venv / "vllm_ascend" / "sub" / "x.py").st_ino
    assert os.stat(dest / "vllm_ascend" / "mod.py").st_ino != os.stat(venv / "vllm_ascend" / "mod.py").st_ino
    assert os.stat(dest / "vllm_ascend" / "vllm_ascend_C.so").st_ino == os.stat(venv / "vllm_ascend" / "vllm_ascend_C.so").st_ino
    assert info["linked"] == 4 and info["copied"] == 0


def test_chain_of_two_patches(venv, tmp_path):
    second = "--- a/mod.py\n+++ b/mod.py\n@@ -2 +2 @@\n-    return 'patched'\n+    return 'twice'\n"
    pre2 = {"mod.py": sha("def f():\n    return 'patched'\n")}
    O.build(str(tmp_path / "ov"), [p(), p(second, pre=pre2)], package_dirs={"vllm_ascend": str(venv / "vllm_ascend")})
    assert "'twice'" in (tmp_path / "ov" / "vllm_ascend" / "mod.py").read_text()


@pytest.mark.parametrize("patch,match", [
    (p(pre={"mod.py": "0" * 64}), "differs from the coordinator's mirror"),
    (dict(p(), sha256="f" * 64), "does not match its approved sha256"),
    (p("--- a/mod.py\n+++ b/mod.py\n@@ -2 +2 @@\n-    return 'nope'\n+    return 1\n", pre={}), "does not match"),
    (p("--- a/mod.py\n+++ b/mod.py\n@@ -2 +2 @@\n-    return 'stock'\n+    return (\n", pre={}), "does not compile"),
    (p("--- a/gone.py\n+++ b/gone.py\n@@ -1 +1 @@\n-a\n+b\n", pre={}), "does not exist"),
])
def test_build_failures(venv, tmp_path, patch, match):
    with pytest.raises(O.OverlayError, match=match):
        O.build(str(tmp_path / "ov"), [patch], package_dirs={"vllm_ascend": str(venv / "vllm_ascend")})
    assert (venv / "vllm_ascend" / "mod.py").read_text() == MOD


def test_import_from_overlay_logs_the_marker(venv, tmp_path):
    dest = tmp_path / "ov"
    O.build(str(dest), [p()], package_dirs={"vllm_ascend": str(venv / "vllm_ascend")})
    env = dict(os.environ, PYTHONPATH=O.python_path(str(dest), str(venv)))
    r = subprocess.run([sys.executable, "-c", "import vllm_ascend.mod as m; print(m.f())"], env=env,
                       capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "patched"
    ok, ev = O.check_loaded(r.stderr, str(dest), ["vllm_ascend"])
    assert ok, ev
    # Without the overlay on the path: stock code, no marker -> not loaded.
    r = subprocess.run([sys.executable, "-c", "import vllm_ascend.mod as m; print(m.f())"],
                       env=dict(os.environ, PYTHONPATH=str(venv)), capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "stock"
    ok, ev = O.check_loaded(r.stderr, str(dest), ["vllm_ascend"])
    assert not ok and "no process logged" in ev["problems"][0]


def test_check_loaded_rejects_a_marker_outside_the_overlay(tmp_path):
    log = f"{O.MARKER_TAG} vllm_ascend {tmp_path}/ov/vllm_ascend/__init__.py pid 11\n" \
          f"{O.MARKER_TAG} vllm_ascend /venv/site-packages/vllm_ascend/__init__.py pid 12\n"
    (tmp_path / "ov").mkdir()
    ok, ev = O.check_loaded(log, str(tmp_path / "ov"), ["vllm_ascend"])
    assert not ok and "imported from ['/venv/site-packages/vllm_ascend/__init__.py']" in ev["problems"][0]


def test_python_path_keeps_existing_entries():
    assert O.python_path("/j/ov", "/code/src:/cann/pyACL") == "/j/ov:/code/src:/cann/pyACL"
    assert O.python_path("/j/ov", None) == "/j/ov"


def test_library_env_points_custom_ops_into_the_overlay(venv, tmp_path):
    """Found on the node (2026-12-03 overlay probe): anode puts the venv's vendor custom ops on
    ASCEND_CUSTOM_OPP_PATH, so CANN mapped vllm_ascend's .so files from the venv, not the overlay."""
    src = venv / "vllm_ascend"
    (src / "_cann_ops_custom" / "vendors" / "custom_transformer").mkdir(parents=True)
    dest = tmp_path / "ov"
    man = O.build(str(dest), [p()], package_dirs={"vllm_ascend": str(src)})
    env = {"ASCEND_CUSTOM_OPP_PATH": f"{src}/_cann_ops_custom/vendors/custom_transformer:/opt/other:",
           "LD_LIBRARY_PATH": f"/usr/lib:{src}"}
    out, problems = O.library_env(man, env)
    assert not problems
    assert out["ASCEND_CUSTOM_OPP_PATH"] == f"{dest}/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:/opt/other:"
    assert out["LD_LIBRARY_PATH"] == f"/usr/lib:{dest}/vllm_ascend"
    assert O.library_env(man, {"LD_LIBRARY_PATH": "/usr/lib"}) == ({}, [])
    other = "/home/u/ref/.venv/lib/python3.12/site-packages/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
    out, problems = O.library_env(man, {"ASCEND_CUSTOM_OPP_PATH": other})
    assert out == {} and len(problems) == 1 and "another install" in problems[0] and ".anode/config" in problems[0]
