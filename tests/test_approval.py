"""Approval queue (spec 2 §16, §17.1): content hashes, state transitions, CLI."""

import json
from argparse import Namespace

import pytest

from fermat import cli
from fermat.approval import ApprovalQueue
from fermat.models import Patch

D1 = "--- a/ops/x.py\n+++ b/ops/x.py\n@@ -1 +1 @@\n-A = 1\n+A = 2\n"
D2 = "--- a/ops/x.py\n+++ b/ops/x.py\n@@ -1 +1 @@\n-A = 1\n+A = 3\n"


def P(d=D1):
    return Patch(repo="vllm_ascend", base_version="0.23.0", diff=d).sealed()


def test_add_approve_and_status(tmp_path):
    q = ApprovalQueue(tmp_path)
    item = q.add(session="s", candidate="c0003", patches=[P()], title="t", hypothesis="h")
    assert item.id == "a0001" and q.status("c0003", [P()]) == "pending"
    assert q.add(session="s", candidate="c0003", patches=[P()]).id == "a0001"  # same content: same item
    q.decide("a0001", True, note="looks fine", user="tester")
    assert q.status("c0003", [P()]) == "approved"
    it = q.get("a0001")
    assert it.decision.by == "tester" and it.decision.hashes == [P().sha256]
    # different content for the same candidate is not approved by the old decision
    assert q.status("c0003", [P(D2)]) == "pending"
    assert q.status("c9999", [P()]) == "missing"
    with pytest.raises(ValueError, match="already approved"):
        q.decide("a0001", False)


def test_decline(tmp_path):
    q = ApprovalQueue(tmp_path)
    q.add(session="s", candidate="c0004", patches=[P()])
    q.decide("a0001", False, note="touches the scheduler", user="tester")
    assert q.status("c0004", [P()]) == "declined" and q.get("a0001").decision.note == "touches the scheduler"


def test_tampered_item_is_not_decided(tmp_path):
    q = ApprovalQueue(tmp_path)
    q.add(session="s", candidate="c0005", patches=[P()])
    p = tmp_path / "approvals" / "a0001.json"
    doc = json.loads(p.read_text())
    doc["patches"][0]["diff"] = D2  # edited after the gate; recorded sha256 is the old one
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="no longer matches"):
        q.decide("a0001", True)
    assert q.status("c0005", [P(D2)]) == "pending"


def test_bad_ids(tmp_path):
    q = ApprovalQueue(tmp_path)
    for bad in ("../x", "a1/../../y", "b0001"):
        with pytest.raises(ValueError):
            q.get(bad)


def test_cli_list_approve_decline(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "project_root", lambda: tmp_path)
    q = ApprovalQueue(tmp_path / "runs" / "sess")
    q.add(session="sess", candidate="c0001", patches=[P()], title="faster moe", rationale="fewer copies")
    q.add(session="sess", candidate="c0002", patches=[P(D2)], title="other")
    assert cli.cmd_approvals(Namespace(session=None, data_root="runs", all=False, brief=False)) == 0
    out = capsys.readouterr().out
    assert "[a0001] PENDING" in out and "+A = 2" in out and "not contained" in out
    assert cli.cmd_decide(Namespace(session="sess", id="a0001", note="ok", data_root="runs", yes=True,
                                    cmd="approve")) == 0
    assert cli.cmd_decide(Namespace(session="sess", id="a0002", note="no", data_root="runs", yes=True,
                                    cmd="decline")) == 0
    assert q.get("a0001").state == "approved" and q.get("a0002").state == "declined"
    capsys.readouterr()
    cli.cmd_approvals(Namespace(session="sess", data_root="runs", all=False, brief=True))
    assert "no pending approvals" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no approval item"):
        cli.cmd_decide(Namespace(session="sess", id="a0009", note="", data_root="runs", yes=True, cmd="approve"))


def test_approve_prompts_without_yes(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "project_root", lambda: tmp_path)
    q = ApprovalQueue(tmp_path / "runs" / "sess")
    q.add(session="sess", candidate="c0001", patches=[P()])
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit, match="not a terminal"):
        cli.cmd_decide(Namespace(session="sess", id="a0001", note="", data_root="runs", yes=False, cmd="approve"))
    assert q.get("a0001").state == "pending"
