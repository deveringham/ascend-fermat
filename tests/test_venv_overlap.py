"""Two distributions installing the same files (triton / triton-ascend): which copy survives must match the
reference venv (2026-12-03: the clean venv had upstream triton's files, and vllm_ascend's kernels broke)."""

import base64
import hashlib

from fermat_node import venv_overlap as V


def h(b: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b"=").decode()


UP, ASC = b"# upstream triton\n", b"# triton-ascend\n"


def site(root, winner: bytes):
    root.mkdir()
    (root / "triton").mkdir()
    (root / "triton" / "__init__.py").write_bytes(winner)
    (root / "triton" / "only_up.py").write_bytes(b"x\n")
    for name, ver, body, extra in (("triton", "3.5.0", UP, "triton/only_up.py,%s,2\n" % h(b"x\n")),
                                   ("triton-ascend", "3.2.2", ASC, "")):
        d = root / f"{name.replace('-', '_')}-{ver}.dist-info"
        d.mkdir()
        (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {ver}\n\nbody\n")
        (d / "RECORD").write_text(f"triton/__init__.py,{h(body)},{len(body)}\n{extra}{d.name}/RECORD,,\n")
    return str(root)


def test_winner_is_the_reference_owner_and_check_flags_the_difference(tmp_path):
    ref, new = site(tmp_path / "ref", ASC), site(tmp_path / "new", UP)
    assert V.shared(new).keys() == {"triton/__init__.py"}
    assert V.winners(ref, new) == (["triton-ascend==3.2.2"], [])
    assert V.check(ref, new) == ["triton/__init__.py"] and V.main(["x", "check", ref, new]) == 1
    (tmp_path / "new" / "triton" / "__init__.py").write_bytes(ASC)  # after the reinstall
    assert V.winners(ref, new) == ([], []) and V.check(ref, new) == [] and V.main(["x", "check", ref, new]) == 0


def test_reference_copy_owned_by_nobody_is_reported_not_checked(tmp_path):
    ref, new = site(tmp_path / "ref", b"# edited locally\n"), site(tmp_path / "new", UP)
    w, problems = V.winners(ref, new)
    assert w == [] and "matches none" in problems[0] and V.check(ref, new) == []
