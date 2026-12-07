"""Diff gate and patch policy (spec 2 §9.4, §15, §17.1): each rule has a passing and a failing case."""

import difflib
import json
from pathlib import Path

import pytest

from fermat.models import ChangeSet, Patch
from fermat.source import Mirror
from fermat.space.allowlist import materialize
from fermat.space.patches import PatchPolicy, gate_patch, glob_re

ROOT = Path(__file__).resolve().parents[1]
POLICY = PatchPolicy.load(ROOT / "space" / "patch_policy.toml")

MOE = '''import torch


def fused_moe(x, w, topk):
    y = torch.matmul(x, w)
    return y.topk(topk)
'''
SAMPLER = "def sample(logits, seed):\n    return logits.argmax(-1)\n"
SERVING = "def handle(req):\n    return req\n"


@pytest.fixture
def mirror(tmp_path):
    files = {"vllm_ascend/ops/fused_moe.py": MOE, "vllm_ascend/sample/sampler.py": SAMPLER,
             "vllm/entrypoints/openai/serving_completion.py": SERVING, "vllm/model_executor/layers/linear.py": MOE,
             "vllm_ascend/ops/readme.txt": "notes\n"}
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    (tmp_path / "mirror.json").write_text(json.dumps({"versions": {"vllm": "0.23.0", "vllm_ascend": "0.23.0"}}))
    return Mirror.open(tmp_path)


def mkdiff(path: str, old: str, new: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{path}", f"b/{path}"))


def patch(diff: str, repo="vllm_ascend", version="0.23.0") -> Patch:
    return Patch(repo=repo, base_version=version, diff=diff).sealed()


GOOD = mkdiff("ops/fused_moe.py", MOE, MOE.replace("torch.matmul(x, w)", "torch.mm(x, w)"))


def test_good_patch_passes(mirror):
    r = gate_patch(patch(GOOD), [], mirror, POLICY)
    assert r.ok, r.reasons
    assert r.stats["changed_lines"] == 2 and "torch.mm" in r.files["ops/fused_moe.py"]
    assert set(r.preimages) == {"ops/fused_moe.py"}


def test_seal_sets_hash_and_key():
    p = patch(GOOD)
    assert len(p.sha256) == 64 and p.key == f"patch.vllm_ascend:{p.sha256[:12]}"
    assert Patch(repo="vllm", base_version="x", diff=GOOD, sha256="forged").sealed().sha256 == p.sha256


@pytest.mark.parametrize("make,match", [
    (lambda: patch("not a diff"), "diff: no file headers"),
    (lambda: patch(GOOD, version="0.22.0"), "made against vllm_ascend 0.22.0"),
    (lambda: patch(mkdiff("ops/readme.txt", "notes\n", "more\n")), "only .py"),
    (lambda: patch(mkdiff("sample/sampler.py", SAMPLER, SAMPLER.replace("argmax(-1)", "argmax(dim=-1)"))),
     "denied by the patch policy"),
    (lambda: patch(mkdiff("entrypoints/openai/serving_completion.py", SERVING, SERVING.replace("req", "req2")),
                   repo="vllm"), "not in the patch policy's allowed paths"),
    (lambda: patch(mkdiff("ops/fused_moe.py", MOE, MOE + "\nSEED = req.seed\n")), "request fields \\['seed'\\]"),
    (lambda: patch(mkdiff("ops/fused_moe.py", MOE, MOE.replace("y.topk(topk)", "y.topk(topk"))), "does not compile"),
    (lambda: patch(mkdiff("ops/fused_moe.py", MOE.replace("x, w", "x, ww"), MOE)), "does not apply"),
    (lambda: patch("--- /dev/null\n+++ b/models/new_model.py\n@@ -0,0 +1 @@\n+X = 1\n"),
     "new files are allowed only under"),
])
def test_rejections(mirror, make, match):
    r = gate_patch(make(), [], mirror, POLICY)
    assert not r.ok and any(__import__("re").search(match, x) for x in r.reasons), r.reasons


def test_new_file_in_allowed_dir_passes(mirror):
    r = gate_patch(patch("--- /dev/null\n+++ b/ops/fast_moe.py\n@@ -0,0 +1 @@\n+X = 1\n"), [], mirror, POLICY)
    assert r.ok, r.reasons


def test_vllm_model_executor_allowed(mirror):
    d = mkdiff("model_executor/layers/linear.py", MOE, MOE.replace("matmul", "mm"))
    assert gate_patch(patch(d, repo="vllm"), [], mirror, POLICY).ok


def test_size_limits(mirror):
    big = MOE + "".join(f"V{i} = {i}\n" for i in range(POLICY.max_lines + 1))
    r = gate_patch(patch(mkdiff("ops/fused_moe.py", MOE, big)), [], mirror, POLICY)
    assert any("changed lines (limit" in x for x in r.reasons)
    many = "".join(f"--- /dev/null\n+++ b/ops/n{i}.py\n@@ -0,0 +1 @@\n+X = 1\n" for i in range(3))
    r = gate_patch(patch(many), [], mirror, POLICY)
    assert any("3 new files (limit 2)" in x for x in r.reasons)


@pytest.mark.parametrize("added,finding", [
    ("import subprocess\n", "imports subprocess"),
    ("from urllib import request\n", "imports from urllib"),
    ("import importlib.util\n", "imports importlib.util"),
    ("from os import system\n", "imports os.system"),
    ("os = __import__('os')\n", "calls __import__()"),
    ("eval('1')\n", "calls eval()"),
    ("def f(p):\n    import os\n    os.remove(p)\n", "calls os.remove()"),
    ("def f(p):\n    with open(p, 'w') as fh:\n        fh.write('x')\n", "open() in a write mode"),
    ("def f(p, m):\n    return open(p, mode=m)\n", "open() in a write mode"),
])
def test_red_flags(mirror, added, finding):
    r = gate_patch(patch(mkdiff("ops/fused_moe.py", MOE, MOE + "\n\n" + added)), [], mirror, POLICY)
    assert any(finding in x for x in r.reasons), r.reasons


def test_red_flags_only_in_added_code_and_reads_are_fine(mirror):
    src = MOE.replace("import torch\n", "import torch\nimport subprocess\n")
    (mirror.root / "vllm_ascend" / "ops" / "fused_moe.py").write_text(src)
    d = mkdiff("ops/fused_moe.py", src, src.replace("torch.matmul", "torch.mm") + "\n\ndef r(p):\n    return open(p).read()\n")
    assert gate_patch(patch(d), [], mirror, POLICY).ok


def test_ast_allow_exempts_one_path(mirror):
    pol = PatchPolicy.load(ROOT / "space" / "patch_policy.toml")
    pol.ast_allow = [{"repo": "vllm_ascend", "glob": "ops/fused_moe.py", "names": ["importlib"]}]
    d = mkdiff("ops/fused_moe.py", MOE, MOE + "\nimport importlib\n")
    assert gate_patch(patch(d), [], mirror, pol).ok
    assert not gate_patch(patch(d), [], mirror, POLICY).ok


def test_chain_new_patch_must_apply_on_top_of_incumbent(mirror):
    first = patch(GOOD)
    after = MOE.replace("torch.matmul(x, w)", "torch.mm(x, w)")
    second = patch(mkdiff("ops/fused_moe.py", after, after.replace("y.topk(topk)", "y.topk(topk, sorted=False)")))
    assert gate_patch(second, [first], mirror, POLICY).ok
    r = gate_patch(second, [], mirror, POLICY)
    assert any("does not apply" in x for x in r.reasons)
    r = gate_patch(patch(GOOD.replace("a/ops", "a/ops")), [first], mirror, POLICY)
    assert any("plus the incumbent's patches" in x for x in r.reasons)


def test_materialize_chains_patches_and_keys():
    a, b = patch(GOOD), patch(mkdiff("ops/x.py", "", "X = 1\n"))
    c1 = ChangeSet(id="c0001", kind="patch", title="t", hypothesis="h", proposer="llm:specialist", patches=[a])
    c2 = ChangeSet(id="c0002", kind="patch", title="t", hypothesis="h", proposer="llm:specialist", patches=[b],
                   server_args={"max-num-seqs": 64})
    eff = materialize(c1.delta(), c2.delta(), c2.delta())
    assert [p.sha256 for p in eff.patches] == [a.sha256, b.sha256]
    assert a.key in eff.keys() and not eff.is_empty()
    assert materialize(c1.delta()).digest() != materialize().digest()


@pytest.mark.parametrize("glob,path,ok", [
    ("**/*.py", "a.py", True), ("**/*.py", "a/b/c.py", True), ("ops/*.py", "ops/a.py", True),
    ("ops/*.py", "ops/x/a.py", False), ("sample/**", "sample/a/b.py", True), ("**/logprobs*.py", "v1/logprobs.py", True),
    ("model_executor/**/*.py", "model_executor/a.py", True), ("v1/engine/core.py", "v1/engine/core_client.py", False),
])
def test_glob(glob, path, ok):
    assert bool(glob_re(glob).match(path)) is ok


def test_policy_globs_exist_in_the_real_mirror():
    """Every allow/deny glob of the policy matches something in the real 0.23.0 mirror, when one is present
    locally (`fermat source sync`). Catches typos and layout drift between versions."""
    m = ROOT / "runs" / "source" / "0.23.0-0.23.0"
    if not (m / "mirror.json").exists():
        pytest.skip("no local mirror")
    mirror = Mirror.open(m)
    for repo, rp in POLICY.repos.items():
        files = mirror.files(repo)
        for g in rp.allow + rp.deny:
            assert any(glob_re(g).match(f) for f in files), f"{repo}: {g} matches nothing"
        for d in rp.new_file_dirs:
            assert any(f.startswith(d) for f in files), f"{repo}: new_file_dirs {d} does not exist"


def check_tool(mirror, chain=()):
    """The specialist's `check_diff` tool (spec 2 §10.2): the gate, as the specialist sees it."""
    from fermat.llm.specialist import mirror_tools

    tools = mirror_tools(mirror, None, chain=list(chain), policy=POLICY,
                         versions={"vllm": "0.23.0", "vllm_ascend": "0.23.0"})
    return {t.name: t.handler for t in tools}["check_diff"]


def test_check_diff_tool_reports_the_gate_to_the_specialist(mirror):
    """A diff the gate would throw away costs the cycle (dsv2lite-p2e-20261207T210601 lost its only patch to a
    miscounted hunk header), so the specialist can run the same gate before it answers."""
    check = check_tool(mirror)
    out = check({"diff": GOOD})
    assert out.startswith("OK: applies to vllm_ascend 0.23.0 and passes") and "+1/-1" in out
    assert check({"diff": ""}) == "REFUSED: the diff is empty"
    assert "does not parse" in check({"diff": "not a diff\n"})
    assert "denied by the patch policy" in check(
        {"diff": mkdiff("sample/sampler.py", SAMPLER, SAMPLER.replace("argmax(-1)", "argmax(dim=-1)"))})
    stale = mkdiff("ops/fused_moe.py", MOE.replace("x, w", "x, ww"), MOE)
    assert "does not apply" in check({"diff": stale})
    # Package-prefixed paths are accepted here exactly as in the final answer.
    assert check({"diff": GOOD.replace("a/ops/", "a/vllm_ascend/ops/").replace("b/ops/", "b/vllm_ascend/ops/")}
                 ).startswith("OK:")


def test_check_diff_tool_knows_the_incumbent_chain(mirror):
    after = MOE.replace("torch.matmul(x, w)", "torch.mm(x, w)")
    second = mkdiff("ops/fused_moe.py", after, after.replace("y.topk(topk)", "y.topk(topk, sorted=False)"))
    assert "does not apply" in check_tool(mirror)({"diff": second})
    out = check_tool(mirror, chain=[patch(GOOD)])({"diff": second})
    assert out.startswith("OK: applies to vllm_ascend 0.23.0 plus the incumbent's patches"), out
