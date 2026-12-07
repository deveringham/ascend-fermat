"""Diff applier (spec 2 §9.5, §17.1). Expected outputs were cross-checked against GNU patch where noted."""

import os
from pathlib import Path

import pytest

from fermat import patching as P

SRC = "a = 1\nb = 2\nc = 3\nd = 4\ne = 5\n"


def edit(path="m.py", body="@@ -2,3 +2,3 @@\n b = 2\n-c = 3\n+c = 30\n d = 4\n"):
    return f"--- a/{path}\n+++ b/{path}\n{body}"


def test_simple_edit():
    assert P.apply(edit(), {"m.py": SRC}.get) == {"m.py": SRC.replace("c = 3", "c = 30")}


def test_context_must_match_exactly():
    with pytest.raises(P.PatchError, match="does not match at line 2"):
        P.apply(edit(body="@@ -2,3 +2,3 @@\n b = 22\n-c = 3\n+c = 30\n d = 4\n"), {"m.py": SRC}.get)


def test_no_offset_search():
    # The same hunk one line off (GNU patch would apply it with "offset 1"): refused.
    body = "@@ -3,3 +3,3 @@\n b = 2\n-c = 3\n+c = 30\n d = 4\n"
    with pytest.raises(P.PatchError, match="does not match"):
        P.apply(edit(body=body), {"m.py": SRC}.get)


def test_no_fuzz_whitespace():
    with pytest.raises(P.PatchError):
        P.apply(edit(body="@@ -2,3 +2,3 @@\n b = 2 \n-c = 3\n+c = 30\n d = 4\n"), {"m.py": SRC}.get)


def test_pure_insertion_and_hunk_at_start_and_end():
    d = ("--- a/m.py\n+++ b/m.py\n@@ -0,0 +1 @@\n+import os\n@@ -2,0 +4 @@\n+x = 0\n"
         "@@ -5 +7 @@\n-e = 5\n+e = 50\n")
    out = P.apply(d, {"m.py": SRC}.get)["m.py"]
    assert out == "import os\na = 1\nb = 2\nx = 0\nc = 3\nd = 4\ne = 50\n"


def test_multiple_files_and_stats():
    d = edit("x/a.py") + edit("x/b.py", "@@ -1 +1,2 @@\n-a = 1\n+a = 10\n+z = 9\n")
    out = P.apply(d, {"x/a.py": SRC, "x/b.py": SRC}.get)
    assert out["x/b.py"].startswith("a = 10\nz = 9\nb = 2")
    assert P.stats(d) == {"files": ["x/a.py", "x/b.py"], "added": 3, "removed": 2, "changed_lines": 5,
                          "new_files": []}


def test_file_creation():
    d = "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1,2 @@\n+def f():\n+    return 1\n"
    assert P.apply(d, {}.get) == {"new.py": "def f():\n    return 1\n"}
    assert P.stats(d)["new_files"] == ["new.py"] and P.preimage_paths(d) == []
    with pytest.raises(P.PatchError, match="already exists"):
        P.apply(d, {"new.py": ""}.get)


@pytest.mark.parametrize("diff,match", [
    ("--- a/m.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-a = 1\n", "deletion"),
    ("diff --git a/m.py b/m.py\ndeleted file mode 100644\n--- a/m.py\n+++ /dev/null\n", "deleted file mode"),
    ("diff --git a/x.py b/y.py\nrename from x.py\nrename to y.py\n", "rename"),
    ("--- a/x.py\n+++ b/y.py\n@@ -1 +1 @@\n-a\n+b\n", "rename"),
    ("diff --git a/m.py b/m.py\nold mode 100644\nnew mode 100755\n", "old mode"),
    ("Binary files a/x.so and b/x.so differ\n", "Binary"),
    ("--- a/../etc/passwd\n+++ b/../etc/passwd\n@@ -1 +1 @@\n-a\n+b\n", "bad path"),
    ("--- /abs.py\n+++ /abs.py\n@@ -1 +1 @@\n-a\n+b\n", "bad path"),
    ("--- a/m.py\n+++ b/m.py\n@@ -1,2 +1,2 @@\n-a = 1\n+a = 2\n", "truncated"),
    # A body longer than the header says is trusted, but only when the hunk ends where a hunk may end.
    ("--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n+a = 3\nnote: +1% expected\n", "more lines"),
    ("--- a/m.py\n+++ b/m.py\n", "no hunks"),
    ("just text\n", "no file headers"),
    ("", "empty"),
    (edit() + edit(), "twice"),
    ("--- a/m.py\n+++ b/m.py\n@@ -3 +3 @@\n-c = 3\n+c = 0\n@@ -1 +1 @@\n-a = 1\n+a = 0\n", "out of order"),
])
def test_refused(diff, match):
    with pytest.raises(P.PatchError, match=match):
        P.apply(diff, {"m.py": SRC, "x.py": "a\n"}.get)


def test_missing_file():
    with pytest.raises(P.PatchError, match="does not exist"):
        P.apply(edit(), {}.get)


def test_crlf_file_keeps_crlf():
    src = SRC.replace("\n", "\r\n")
    out = P.apply(edit(), {"m.py": src}.get)["m.py"]
    assert out == src.replace("c = 3", "c = 30") and "\n" not in out.replace("\r\n", "")
    # A diff written with CRLF line ends parses the same.
    assert P.apply(edit().replace("\n", "\r\n"), {"m.py": src}.get)["m.py"] == out


def test_no_newline_at_eof():
    src = "a = 1\nb = 2"
    d = "--- a/m.py\n+++ b/m.py\n@@ -2 +2 @@\n-b = 2\n\\ No newline at end of file\n+b = 3\n"
    assert P.apply(d, {"m.py": src}.get)["m.py"] == "a = 1\nb = 3\n"
    d2 = d + "\\ No newline at end of file\n"
    assert P.apply(d2, {"m.py": src}.get)["m.py"] == "a = 1\nb = 3"
    # The diff must say so when the file lacks the newline, and must not claim it when it has one.
    with pytest.raises(P.PatchError, match="no final newline"):
        P.apply("--- a/m.py\n+++ b/m.py\n@@ -2 +2 @@\n-b = 2\n+b = 3\n", {"m.py": src}.get)
    with pytest.raises(P.PatchError, match="no final newline"):
        P.apply(d, {"m.py": src + "\n"}.get)


def test_chain_applies_in_order():
    d1 = edit()
    d2 = edit(body="@@ -3 +3 @@\n-c = 30\n+c = 300\n")
    assert P.apply_chain([d1, d2], {"m.py": SRC}.get)["m.py"] == SRC.replace("c = 3", "c = 300")
    with pytest.raises(P.PatchError):  # d2 alone does not apply to the original
        P.apply(d2, {"m.py": SRC}.get)


def test_git_headers_and_timestamps_tolerated():
    d = ("diff --git a/m.py b/m.py\nindex 83db48f..bf269f4 100644\n"
         "--- a/m.py\t2026-12-03 10:00:00\n+++ b/m.py\t2026-12-03 10:01:00\n"
         "@@ -2,3 +2,3 @@ def f():\n b = 2\n-c = 3\n+c = 30\n d = 4\n")
    assert P.apply(d, {"m.py": SRC}.get)["m.py"] == SRC.replace("c = 3", "c = 30")


def test_output_matches_difflib_round_trip():
    import difflib
    a = [f"line {i}\n" for i in range(60)]
    b = list(a)
    b[3] = "changed 3\n"
    del b[20:23]
    b.insert(40, "inserted\n")
    b.append("tail\n")
    d = "".join(difflib.unified_diff(a, b, "a/f.py", "b/f.py"))
    assert P.apply(d, {"f.py": "".join(a)}.get)["f.py"] == "".join(b)


def test_node_copy_is_the_same_file():
    """fermat_node/patching.py is a symlink to fermat/patching.py (spec 2 §9.5): one implementation."""
    root = Path(__file__).resolve().parents[1] / "src"
    link = root / "fermat_node" / "patching.py"
    assert link.is_symlink() and os.readlink(link) == "../fermat/patching.py"
    assert link.resolve() == (root / "fermat" / "patching.py").resolve()


def test_stdlib_only():
    import ast
    tree = ast.parse((Path(P.__file__)).read_text())
    mods = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= {"__future__", "hashlib", "re", "dataclasses", "typing"}


def test_miscounted_hunk_header_is_taken_from_the_body():
    # The commonest flaw in an LLM-written diff: the header's line counts are off, the body is right.
    # GNU patch and `git apply` recover from this; so do we, since the counts add nothing the body lacks.
    d = edit(body="@@ -2,3 +2,2 @@\n b = 2\n-c = 3\n+c = 30\n+c2 = 31\n d = 4\n")
    assert P.apply(d, {"m.py": SRC}.get)["m.py"] == "a = 1\nb = 2\nc = 30\nc2 = 31\nd = 4\ne = 5\n"
    fd = P.parse(d)[0]
    assert (fd.hunks[0].old_len, fd.hunks[0].new_len) == (3, 4)
    # Positions and context are still exact: a miscounted header does not buy the diff any fuzz.
    with pytest.raises(P.PatchError, match="does not match"):
        P.apply(edit(body="@@ -2,3 +2,2 @@\n b = 22\n-c = 3\n+c = 30\n+c2 = 31\n d = 4\n"), {"m.py": SRC}.get)


def test_miscounted_header_in_a_hunk_followed_by_another_hunk():
    body = ("@@ -1,2 +1,1 @@\n a = 1\n-b = 2\n+b = 20\n"
            "@@ -4,1 +4,2 @@\n-d = 4\n+d = 40\n+d2 = 41\n")
    assert P.apply(edit(body=body), {"m.py": SRC}.get)["m.py"] == "a = 1\nb = 20\nc = 3\nd = 40\nd2 = 41\ne = 5\n"


def test_a_hunk_shorter_than_its_header_is_refused_at_the_end_of_the_diff():
    # Possibly a truncated hunk: applying it would delete lines without their replacements. Output is cut off
    # at its end, so only the last hunk of a diff can be the truncated one.
    with pytest.raises(P.PatchError, match="truncated"):
        P.apply(edit(body="@@ -2,3 +2,3 @@\n b = 2\n-c = 3\n"), {"m.py": SRC}.get)
    with pytest.raises(P.PatchError, match="truncated"):
        P.apply(edit(body="@@ -2,3 +2,3 @@\n b = 2\n-c = 3\n+c = 30\nand then I ran out of room\n"),
                {"m.py": SRC}.get)


def test_a_hunk_shorter_than_its_header_is_trusted_when_more_diff_follows():
    """dsv2lite-p2e-20261207T210601 lost its only patch here: the specialist's first hunk overcounted the new
    side by one and undercounted the old side by two, and the next hunk's `@@` was read as a line inside it."""
    body = ("@@ -1,2 +1,4 @@\n a = 1\n-b = 2\n+b = 20\n"
            "@@ -4,1 +4,2 @@\n-d = 4\n+d = 40\n+d2 = 41\n")
    assert P.apply(edit(body=body), {"m.py": SRC}.get)["m.py"] == "a = 1\nb = 20\nc = 3\nd = 40\nd2 = 41\ne = 5\n"
    fd = P.parse(edit(body=body))[0]
    assert [(h.old_start, h.old_len, h.new_start, h.new_len) for h in fd.hunks] == [(1, 2, 1, 2), (4, 1, 4, 2)]
    # Same, with the next file's header after the short hunk instead of another hunk.
    d = edit(body="@@ -1,2 +1,4 @@\n a = 1\n-b = 2\n+b = 20\n") + "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"
    assert P.apply(d, {"m.py": SRC, "x.py": "a\n"}.get)["x.py"] == "b\n"


def test_miscounted_header_in_the_first_file_of_a_two_file_diff():
    d = (edit(body="@@ -1,2 +1,1 @@\n a = 1\n-b = 2\n+b = 20\n")
         + "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n")
    out = P.apply(d, {"m.py": SRC, "x.py": "a\n"}.get)
    assert out == {"m.py": "a = 1\nb = 20\nc = 3\nd = 4\ne = 5\n", "x.py": "b\n"}
