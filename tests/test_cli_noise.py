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


# ------------------------------------------------------------------ `fermat aa` (spec 2 §5.3)


class AAExecutor:
    """Stock screens: device d runs at `speed[d]`; the job named in `disturb` ends infra_failed once."""

    def __init__(self, root, speed, disturb=()):
        self.root, self.speed, self.disturb, self.names, self.dev = root, speed, set(disturb), [], {}

    def submit(self, req):
        self.names.append(req.name)
        self.dev[req.name] = (len(self.names) - 1) % len(self.speed)

    def fetch(self, h, rel):
        d = self.root / rel
        d.mkdir(parents=True, exist_ok=True)
        dev = self.dev[h.name]
        arm = {"arm": "x", "status": "ok", "startup_s": [90.0], "failure_hint": None, "log_excerpt": None,
               "accuracy": None}
        bad = h.name in self.disturb
        self.disturb.discard(h.name)
        doc = {"trial_id": rel.rsplit("/", 1)[-1], "status": "infra_failed" if bad else "ok", "arms": [arm],
               "attempt": 0, "devices": [dev], "benches": [] if bad else [_bench(0, self.speed[dev])],
               "infra_reason": "devices taken" if bad else None}
        (d / "result.json").write_text(json.dumps(doc))
        return d


def test_aa_band_and_device_bias(tmp_path, monkeypatch, capsys):
    cfg = make_cfg(node={"max_parallel": 2})
    monkeypatch.setattr(cli, "load_cfg", lambda path, check_env=True: (cfg, ""))
    monkeypatch.setattr(cli, "roots", lambda c: (tmp_path, tmp_path))
    monkeypatch.setattr(cli, "wait_job", lambda ex, name, poll: SimpleNamespace(state="done", exit=0))
    (tmp_path / cfg.session.data_root).mkdir()
    ex = AAExecutor(tmp_path, speed=[1000.0, 1030.0])
    monkeypatch.setattr(cli, "executor_for", lambda c: ex)
    assert cli.cmd_aa(Namespace(config="f.toml", batches=2, yes=True)) == 0
    doc = json.loads((tmp_path / cfg.session.data_root / f"{cfg.session.name}-aa.json").read_text())
    assert doc["n"] == 2 and abs(doc["mean_by_device"]["1"] - 0.03) < 1e-9
    assert abs(doc["recommended_screen_advance_threshold"] - 0.03) < 1e-9
    assert "device 1 +3.00%" in capsys.readouterr().out


def test_aa_reruns_a_disturbed_batch(tmp_path, monkeypatch):
    cfg = make_cfg(node={"max_parallel": 2})
    monkeypatch.setattr(cli, "load_cfg", lambda path, check_env=True: (cfg, ""))
    monkeypatch.setattr(cli, "roots", lambda c: (tmp_path, tmp_path))
    monkeypatch.setattr(cli, "wait_job", lambda ex, name, poll: SimpleNamespace(state="done", exit=0))
    (tmp_path / cfg.session.data_root).mkdir()
    ex = AAExecutor(tmp_path, speed=[1000.0, 1000.0])
    monkeypatch.setattr(cli, "executor_for", lambda c: ex)
    orig = ex.submit

    def submit(req):  # the first batch's second trial is disturbed
        orig(req)
        if len(ex.names) == 2:
            ex.disturb.add(req.name)
    ex.submit = submit
    assert cli.cmd_aa(Namespace(config="f.toml", batches=1, yes=True)) == 0
    assert len(ex.names) == 4  # the batch ran twice


class ProfileExecutor:
    """One profile job whose result carries a summary computed from the vendored OLMoE capture."""

    def __init__(self, root, summary):
        self.root, self.summary, self.names = root, summary, []

    def submit(self, req):
        self.names.append(req.name)

    def fetch(self, h, rel):
        d = self.root / rel
        d.mkdir(parents=True, exist_ok=True)
        arm = {"arm": "stock", "status": "ok", "startup_s": [90.0], "failure_hint": None, "log_excerpt": None,
               "accuracy": None}
        doc = {"trial_id": "t0001", "status": "ok", "arms": [arm], "attempt": 0, "benches": [_bench(0, 900.0)],
               "profile_summary": self.summary}
        (d / "result.json").write_text(json.dumps(doc))
        return d


def test_profile_command_writes_the_summary(tmp_path, monkeypatch, capsys):
    from test_units import _profile_tree

    from fermat.models import ConfigDelta, EffectiveConfig
    from fermat_node.profile import summarize

    summary = summarize(str(_profile_tree(tmp_path / "raw")))
    cfg = make_cfg()
    monkeypatch.setattr(cli, "load_cfg", lambda path, check_env=True: (cfg, ""))
    monkeypatch.setattr(cli, "roots", lambda c: (tmp_path, tmp_path))
    monkeypatch.setattr(cli, "wait_job", lambda ex, name, poll: SimpleNamespace(state="done", exit=0))
    monkeypatch.setattr(cli, "_manual_change", lambda c, ch: (ConfigDelta(), EffectiveConfig()))
    (tmp_path / cfg.session.data_root).mkdir()
    ex = ProfileExecutor(tmp_path, summary)
    monkeypatch.setattr(cli, "executor_for", lambda c: ex)
    assert cli.cmd_profile(Namespace(config="f.toml", change="{}", yes=True)) == 0
    doc = json.loads((tmp_path / cfg.session.data_root / f"{cfg.session.name}-profile.json").read_text())
    assert doc["config"] == "stock" and doc["summary"]["top_ops"][0]["op_type"] == "GroupedMatmul"
    assert doc["raw"].startswith("raw/") and len(ex.names) == 1
    assert "GroupedMatmul" in capsys.readouterr().out


def test_setup_venv_never_targets_the_reference(monkeypatch):
    cfg = make_cfg(node={"trial_venv": "~/moe-reliability-ascend/.venv"})
    monkeypatch.setattr(cli, "load_cfg", lambda path, check_env=True: (cfg, ""))
    monkeypatch.setattr(cli, "executor_for", lambda c: pytest.fail("must not submit"))
    with pytest.raises(SystemExit, match="is the reference venv"):
        cli.cmd_setup_venv(Namespace(config="f.toml", reference="~/moe-reliability-ascend/.venv/", target=None,
                                     find_links=None, yes=True))
