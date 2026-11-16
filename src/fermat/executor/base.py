"""Executor interface (spec §9.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field


class JobRequest(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,96}$")  # anode session name
    argv: list[str]  # command on the node; joined with shlex.join for anode
    npus_any: int = 0  # 0 = no devices (e.g. harvest)
    max_time_s: int = 900
    port: bool = True
    snapshot: bool = True
    wait_timeout_min: int = 480
    # Prepend the code tree's src/ to PYTHONPATH. It must be prepended, not set: CANN's set_env.sh
    # puts pyACL (`acl`) on PYTHONPATH, and `env PYTHONPATH=src` (spec §9.2) loses it -> vllm-ascend
    # fails with "No module named 'acl'" (found on the node, 2026-11-16).
    src_on_path: bool = True


# Fixed shell prefix (no user or LLM text): runs in the job's code dir.
SRC_PATH_PREFIX = 'export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"; '


def _shell_word(tok: str) -> str:
    """shlex.quote, except that a leading ~/ still expands to the node user's home."""
    import shlex

    if tok.startswith("~/"):
        return '"$HOME"/' + shlex.quote(tok[2:])
    return shlex.quote(tok)


def job_command(req: "JobRequest") -> str:
    return (SRC_PATH_PREFIX if req.src_on_path else "") + " ".join(_shell_word(t) for t in req.argv)


class JobHandle(BaseModel):
    name: str
    dir: str | None = None


class JobStatus(BaseModel):
    state: str  # queued | waiting | running | done | failed | timeout | overtime | stopped | lost | unknown
    exit: int | None = None
    submitted: str | None = None
    started: str | None = None
    ended: str | None = None
    npus: list[int] = []
    port: int | None = None
    npus_start_path: str | None = None
    npus_end_path: str | None = None
    raw: dict = {}

    @property
    def finished(self) -> bool:
        return self.state in ("done", "failed", "timeout", "overtime", "stopped", "lost")


class ExecutorError(Exception):
    """anode itself failed (not the job)."""


class InfraError(ExecutorError):
    """Network / ssh failure after retries: an infrastructure failure, never the candidate's."""


class Executor(Protocol):
    def submit(self, req: JobRequest) -> JobHandle: ...
    def status(self, h: JobHandle) -> JobStatus | None: ...  # None = unknown session
    def stop(self, h: JobHandle) -> None: ...
    def fetch(self, h: JobHandle, rel_path: str) -> Path: ...
    def fetch_file(self, h: JobHandle, remote_path: str) -> str | None: ...  # small text file by absolute path
    def log_tail(self, h: JobHandle, n: int = 200) -> str: ...
    def npus(self) -> dict: ...
    def now(self) -> float: ...  # epoch seconds (simulated in FakeExecutor)
    def sleep(self, seconds: float) -> None: ...
