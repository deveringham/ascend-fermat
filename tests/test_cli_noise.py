"""`fermat noise` (spec §11.1): disturbed jobs are resubmitted and never contribute to the CVs."""

import json
from argparse import Namespace
from types import SimpleNamespace

import pytest

from conftest import make_cfg
from fermat import cli


def _bench(instance: int, tput: float) -> dict:
    return {"arm": "stock", "position": instance, "server_instance": instance, "output_throughput": tput,
            "total_token_throughput": tput * 5, "request_throughput": 1.0, "mean_ttft_ms": 1.0, "p50_ttft_ms": 1.0,
            "p99_ttft_ms": 1.0, "mean_tpot_ms": 1.0, "p50_tpot_ms": 1.0, "p99_tpot_ms": 1.0, "completed": 1,
            "failed": 0, "duration_s": 1.0}


class ScriptedExecutor:
    """Writes the scripted result.json for each submitted job into the trial's output dir."""

    def __init__(self, root, script):
        self.root, self.script, self.names = root, list(script), []

    def submit(self, req):
        self.names.append(req.name)
        last = req.name.rsplit("-", 1)[-1]
        attempt = int(last[1:]) if last.startswith("r") and last[1:].isdigit() else 0
        self.pending = (attempt, self.script.pop(0))

    def fetch(self, h, rel):
        d = self.root / rel
        d.mkdir(parents=True, exist_ok=True)
        attempt, kind = self.pending
        arm = {"arm": "stock", "status": "ok", "startup_s": [90.0], "failure_hint": None, "log_excerpt": None,
               "accuracy": None}
        if kind == "infra":
            doc = {"trial_id": "t0001", "status": "infra_failed", "arms": [arm], "attempt": attempt,
                   "benches": [_bench(0, 900.0)], "infra_reason": "devices taken: {2: [4242]}",
                   "foreign_processes_seen": True}
        else:  # ok: 4 instances x 3 benches, ~1% spread between instances
            doc = {"trial_id": "t0001", "status": "ok", "arms": [arm], "attempt": attempt,
                   "benches": [_bench(i, 1700.0 * (1 + 0.01 * (i % 2)) + b) for i in range(4) for b in range(3)]}
        (d / "result.json").write_text(json.dumps(doc))
        return d


@pytest.fixture
def noise_env(tmp_path, monkeypatch):
    cfg = make_cfg()
    monkeypatch.setattr(cli, "load_cfg", lambda path, check_env=True: (cfg, ""))
    monkeypatch.setattr(cli, "roots", lambda c: (tmp_path, tmp_path))
    monkeypatch.setattr(cli, "wait_job", lambda ex, name, poll: SimpleNamespace(state="done", exit=0))
    (tmp_path / cfg.session.data_root).mkdir()

    def run(script):
        ex = ScriptedExecutor(tmp_path, script)
        monkeypatch.setattr(cli, "executor_for", lambda c: ex)
        rc = cli.cmd_noise(Namespace(config="f.toml", jobs=1, gap_hours=0, yes=True))
        return rc, ex, tmp_path / cfg.session.data_root / f"{cfg.session.name}-noise.json"
    return run


def test_noise_resubmits_after_infra_and_ignores_the_disturbed_job(noise_env):
    rc, ex, out = noise_env(["infra", "ok"])
    assert rc == 0 and len(ex.names) == 2 and ex.names[1].endswith("-t0001-r1")
    doc = json.loads(out.read_text())
    assert doc["foreign_processes_seen"] == [False]   # only the clean job's data was used
    assert 0.002 < doc["cv_between_instance"] < 0.01  # the 900 tok/s bench of the disturbed job is not in it
    assert 0.002 < doc["instance_cv"] < 0.01 and doc["instance_cv_df"] >= 1  # the confirm CI's prior (§11.4)


def test_noise_gives_up_after_two_disturbed_attempts(noise_env):
    with pytest.raises(SystemExit, match="failed 2 times"):
        noise_env(["infra", "infra"])
