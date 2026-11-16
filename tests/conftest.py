import json
import shutil
import tomllib
from pathlib import Path

import pytest

from fermat.config import Config
from fermat.space.allowlist import Allowlist

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures"

BASE_CFG = """
[session]
name = "syn"
[model]
path = "/models/olmoe"
family = "olmoe"
moe = true
[budget]
npu_hours = 6.0
max_cycles = 3
[proposer]
kind = "random"
[llm]
provider = "fake"
"""


def make_cfg(extra: str = "", **sections) -> Config:
    doc = tomllib.loads(BASE_CFG + extra)
    for sect, vals in sections.items():
        doc.setdefault(sect, {}).update(vals)
    return Config.model_validate(doc)


@pytest.fixture
def allowlist() -> Allowlist:
    return Allowlist.load(ROOT / "space" / "allowlist.toml")


@pytest.fixture(scope="session")
def harvest() -> dict:
    return json.loads((FIX / "harvest_min.json").read_text())


@pytest.fixture
def workdir(tmp_path) -> Path:
    """A code/data root with the vendored GSM8K data (the fake node reads question ids from it)."""
    shutil.copytree(ROOT / "data", tmp_path / "data")
    return tmp_path


def model_fixture(name: str) -> dict:
    return json.loads((FIX / "models" / f"{name}.json").read_text())


def open_synthetic(cfg: Config, workdir: Path, harvest: dict, *, seed: int = 1, cv: float = 0.01,
                   infra_rate: float = 0.0, executor=None, crash_hook=None, provider=None, session_id=None):
    from fermat.executor.fake import FakeExecutor
    from fermat.session import open_session

    ex = executor or FakeExecutor(code_root=workdir, data_root=workdir, seed=seed, cv=cv, infra_rate=infra_rate)
    c = open_session(cfg, config_text=BASE_CFG, code_root=ROOT, data_root=workdir, executor=ex, harvest=harvest,
                     new=session_id is None, session_id=session_id, crash_hook=crash_hook, provider=provider,
                     log=lambda s: None)
    c.outbox = workdir
    c.kb.path = workdir / "kb.jsonl"
    return c, ex
