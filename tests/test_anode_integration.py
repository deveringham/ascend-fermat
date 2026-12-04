"""Integration with anode's fake node (spec §17.3).

Real AnodeExecutor + real anode (snapshots, ports, device leasing, pulls) + the real trial driver,
against anode's fake ssh / fake npu-smi / a private tmux server, with tests/fake_vllm as `vllm`.
Runs `fermat start --proposer random` end to end in remote mode and in local mode.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import FIX, ROOT

pytestmark = [pytest.mark.anode,
              pytest.mark.skipif(not shutil.which("tmux") or not shutil.which("rsync"), reason="needs tmux, rsync")]

ANODE_DIR = ROOT / "tools" / "ascend-node"

FERMAT_TOML = """
[session]
name = "itest"
[node]
mode = "{mode}"
anode = "{anode}"
npus = "0-3"
max_parallel = 3
trial_venv = "~/trial-venv"
startup_timeout_min = 1
poll_seconds = 1
[model]
path = "/models/olmoe"
family = "olmoe"
moe = true
[workload]
num_prompts = 8
screen_num_prompts = 6
warmup_prompts = 2
[accuracy]
proxy_size = 10
heldout_size = 10
concurrency = 4
[measure]
min_gain = 0.02
[budget]
npu_hours = 50
wall_hours = 2
max_cycles = 1
candidates_per_cycle = 2
[proposer]
kind = "random"
seed = 3
[llm]
provider = "fake"
"""


@pytest.fixture
def fake_node(tmp_path):
    node_home = tmp_path / "node"
    (node_home / "Ascend").mkdir(parents=True)
    (node_home / "Ascend" / "cann_set_env.sh").write_text("export FAKE_CANN=loaded\n")
    (node_home / "Ascend" / "nnal_set_env.sh").write_text("export FAKE_NNAL=loaded\n")
    venv_bin = node_home / "trial-venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(sys.executable)
    tmux = tmp_path / "tmux"
    tmux.mkdir()
    env = dict(os.environ, ANODE_SSH=str(ANODE_DIR / "tests" / "fake" / "ssh"),
               FAKE_NODE_BIN=str(ANODE_DIR / "tests" / "fake" / "node-bin"), FAKE_NODE_HOME=str(node_home),
               TMUX_TMPDIR=str(tmux), PYTHONPATH=str(ROOT / "src"))
    for k in ("ANODE_HOST", "ANODE_ROOT", "TMUX", "ANODE_PROJECT_DIR", "ANODE_NPUS"):
        env.pop(k, None)
    yield node_home, env
    subprocess.run(["tmux", "kill-server"], env=env, capture_output=True)
    for pid_file in node_home.rglob("payload.pid"):
        try:
            os.killpg(int(pid_file.read_text()), 9)
        except (ValueError, ProcessLookupError, PermissionError):
            pass


def make_project(dest: Path, mode: str) -> Path:
    dest.mkdir(parents=True)
    for d in ("src", "data", "space", "knowledge", "tests/fake_vllm"):
        shutil.copytree(ROOT / d, dest / d, ignore=shutil.ignore_patterns("__pycache__"))
    (dest / ".anode").mkdir()
    shutil.copy(ROOT / ".anode" / "exclude", dest / ".anode" / "exclude")
    (dest / ".anode" / "config").write_text(
        "project = proj\nhost = ascend\nnpus = 0-3\npull = runs\npull_exclude = raw/\n"
        "cann_env = ~/Ascend/cann_set_env.sh\nnnal_env = ~/Ascend/nnal_set_env.sh\nstdcxx_dir =\n"
        "venv = ~/trial-venv\npoll_seconds = 1\nclaim_grace = 1\n" + ("host = local\n" if mode == "local" else ""))
    # test-only: put the fake vllm on PATH inside jobs
    (dest / ".anode" / "env.sh").write_text('export PATH="$PWD/tests/fake_vllm:$PATH"\n')
    anode = str(ANODE_DIR / "bin" / "anode")
    (dest / "fermat.toml").write_text(FERMAT_TOML.format(mode=mode, anode=anode))
    h = dest / "runs" / "harvest"
    h.mkdir(parents=True)
    shutil.copy(FIX / "harvest_min.json", h / "harvest.json")
    return dest


def run_fermat(project: Path, env: dict, *args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "fermat.cli", *args], cwd=project, env=env,
                          capture_output=True, text=True, timeout=timeout)


def _check_session(data: Path) -> dict:
    sessions = [p for p in (data / "runs").iterdir() if p.name.startswith("itest-")]
    assert len(sessions) == 1
    s = sessions[0]
    st = json.loads((s / "state.json").read_text())
    assert st["done"] and st["stock"] is not None, st.get("stop_reason")
    assert (s / "report.md").exists()
    recs = [json.loads(p.read_text()) for p in (s / "trials").glob("t*/record.json")]
    assert recs and all(r["phase"] == "collected" for r in recs)
    assert all(r["classification"] in ("ok", "server_failed") for r in recs), [r["classification"] for r in recs]
    base = json.loads((s / "trials" / "t0001" / "result.json").read_text())
    assert base["devices"] and base["arms"][0]["accuracy"]["sets"]["proxy"]["n"] == 10
    screens = [r for r in recs if r["spec"]["kind"] == "screen"]
    assert len(screens) >= 2, "control + at least one candidate screened in one batch"
    return st


def test_remote_mode_session(tmp_path, fake_node):
    node_home, env = fake_node
    proj = make_project(tmp_path / "proj", "remote")
    p = run_fermat(proj, env, "start", "--yes")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    st = _check_session(proj)
    assert not list((proj / ".fermat-outbox").glob("*.json")), "outbox files are deleted after collection"
    # results were produced on the node and pulled back
    assert (node_home / "proj" / "runs" / st["session_id"] / "trials" / "t0001" / "result.json").exists()


def test_local_mode_session(tmp_path, fake_node):
    node_home, env = fake_node
    # local mode: the coordinator runs on the node, in remote_dir itself
    proj = make_project(node_home / "proj", "local")
    env = dict(env, HOME=str(node_home), ANODE_HOST="local", ANODE_SSH="/bin/false",
               PATH=f"{env['FAKE_NODE_BIN']}:{env['PATH']}")
    p = run_fermat(proj, env, "start", "--yes")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    _check_session(proj)


def test_remote_resume_after_kill(tmp_path, fake_node):
    """Kill the coordinator while trials run; `fermat resume` completes without re-running finished trials."""
    import signal
    import time

    node_home, env = fake_node
    proj = make_project(tmp_path / "proj", "remote")
    proc = subprocess.Popen([sys.executable, "-m", "fermat.cli", "start", "--yes"], cwd=proj, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 300
    sdir = None
    while time.time() < deadline:
        runs = [p for p in (proj / "runs").glob("itest-*")] if (proj / "runs").exists() else []
        if runs and list(runs[0].glob("trials/t0002/record.json")):
            sdir = runs[0]
            break
        time.sleep(0.5)
    assert sdir is not None, "session did not get to its first cycle"
    proc.send_signal(signal.SIGKILL)
    proc.wait()
    done_before = {p.parent.name for p in sdir.glob("trials/*/record.json")
                   if json.loads(p.read_text())["phase"] == "collected"}
    p = run_fermat(proj, env, "resume", sdir.name)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    _check_session(proj)
    events = [json.loads(line) for line in (sdir / "events.jsonl").read_text().splitlines()]
    resubmitted = {e["trial"] for e in events if e["event"] == "trial_submitted"}
    first = {}
    for e in events:
        if e["event"] == "trial_submitted":
            first.setdefault(e["trial"], 0)
            first[e["trial"]] += 1
    for tid in done_before:
        assert first.get(tid, 0) == 1, f"{tid} was submitted again after resume"
    _ = resubmitted


SPEED_DIFF = "--- a/ops/speed.py\n+++ b/ops/speed.py\n@@ -1 +1 @@\n-FAKE_SPEEDUP = 1.0\n+FAKE_SPEEDUP = 1.25\n"


def test_remote_patch_candidate_end_to_end(tmp_path, fake_node):
    """spec 2 §17.3: one patch candidate through AUTHOR, the gate, the overlay on the node and CONFIRM.
    Approval is switched off here (the queue has its own tests); the node's venv must stay untouched."""
    node_home, env = fake_node
    site = node_home / "fake-site" / "vllm_ascend"
    (site / "ops").mkdir(parents=True)
    (site / "__init__.py").write_text("from .ops.speed import FAKE_SPEEDUP\n")
    (site / "ops" / "__init__.py").write_text("")
    (site / "ops" / "speed.py").write_text("FAKE_SPEEDUP = 1.0\n")
    proj = make_project(tmp_path / "proj", "remote")
    with (proj / ".anode" / "env.sh").open("a") as f:
        f.write('export PYTHONPATH="$HOME/fake-site${PYTHONPATH:+:$PYTHONPATH}"\n')
    mirror = proj / "runs" / "source" / "0.23.0-0.23.0"
    (mirror / "vllm_ascend" / "ops").mkdir(parents=True)
    (mirror / "vllm").mkdir()
    for rel in ("__init__.py", "ops/__init__.py", "ops/speed.py"):
        shutil.copy(site / rel, mirror / "vllm_ascend" / rel)
    (mirror / "mirror.json").write_text(json.dumps({"versions": {"vllm": "0.23.0", "vllm_ascend": "0.23.0"}}))
    req = {"title": "faster speed constant", "hypothesis": "h",
           "target": {"repo": "vllm_ascend", "paths_hint": ["vllm_ascend/ops/"], "symbols_hint": []},
           "risk": "low", "predicted_gain_pct": 20}
    script = {"planner": [{"analysis": "a", "stop_suggestion": None, "candidates": [], "patch_requests": [req]}],
              "specialist": [[{"tool_calls": [{"name": "read_file", "args": {"path": "vllm_ascend/ops/speed.py"}}]},
                              {"final": {"status": "diff", "diff": SPEED_DIFF, "rationale": "r", "touches": [],
                                         "expected_effect": "e", "risks": "none"}}]]}
    (proj / "script.json").write_text(json.dumps(script))
    toml = (proj / "fermat.toml").read_text().replace('kind = "random"', 'kind = "llm"\nkb_warm_start = false')
    toml = toml.replace('provider = "fake"', f'provider = "fake"\nfake_script = "{proj / "script.json"}"')
    toml += "[patch]\nenabled = true\nrequire_approval = false\n"
    (proj / "fermat.toml").write_text(toml)
    p = run_fermat(proj, env, "start", "--yes")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    s = next(x for x in (proj / "runs").iterdir() if x.name.startswith("itest-"))
    cand = json.loads((s / "candidates" / "c0001.json").read_text())
    assert cand["change"]["kind"] == "patch" and cand["confirm_trial"], (cand["stage"], cand.get("gate_reasons"))
    res = json.loads((s / "trials" / cand["confirm_trial"] / "result.json").read_text())
    arm = next(a for a in res["arms"] if a["arm"] == "c0001")
    assert arm["overlay"]["evidence"]["problems"] == [] and arm["overlay"]["evidence"]["markers"]["vllm_ascend"]
    assert cand["gain"] > 0.15, cand["gain"]
    assert (site / "ops" / "speed.py").read_text() == "FAKE_SPEEDUP = 1.0\n"  # the venv was never modified
