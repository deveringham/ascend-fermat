"""Start, health-check and stop `vllm serve` (spec §9.3 steps 2, 3, 7). Stdlib only."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

from . import failure


def tool_path(name: str) -> str:
    """Prefer the executable next to this interpreter (the trial venv), else PATH."""
    sib = os.path.join(os.path.dirname(sys.executable), name)
    return sib if os.path.exists(sib) else name


def device_processes(devices: list[int]) -> dict[int, list[int]]:
    """PIDs per device from `npu-smi info -t proc-mem -i N` (same parse as anode)."""
    out: dict[int, list[int]] = {}
    for d in devices:
        try:
            p = subprocess.run(["npu-smi", "info", "-t", "proc-mem", "-i", str(d)],
                               capture_output=True, text=True, timeout=60)
            out[d] = [int(m) for m in re.findall(r"Process id\s*:\s*(\d+)", p.stdout)]
        except (OSError, subprocess.SubprocessError):
            out[d] = []
    return out


def descendants(root: int) -> list[int]:
    """All live descendant PIDs of `root`, from /proc."""
    children: dict[int, list[int]] = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8", errors="replace") as f:
                stat = f.read()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(name))
    out, todo = [], [root]
    while todo:
        for c in children.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


class Server:
    def __init__(self, argv: list[str], env: dict[str, str], log_path: str, port: int):
        self.argv, self.env, self.log_path, self.port = argv, env, log_path, port
        self.proc: subprocess.Popen | None = None
        self.started_at = 0.0
        self._tree: set[int] = set()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        env = dict(os.environ)
        env.update(self.env)
        self._log = open(self.log_path, "ab")
        self.started_at = time.monotonic()
        self.proc = subprocess.Popen(self.argv, env=env, stdout=self._log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)

    def _get(self, path: str) -> int:
        try:
            with urllib.request.urlopen(self.base_url + path, timeout=10) as r:
                return r.status
        except (urllib.error.URLError, OSError, ValueError):
            return 0

    def wait_ready(self, timeout_s: float, poll_s: float = 5.0) -> tuple[str, float]:
        """Return ("ok" | "server_failed" | "startup_timeout", seconds since start)."""
        assert self.proc is not None
        deadline = self.started_at + timeout_s
        while True:
            if self.proc.poll() is not None:
                return "server_failed", time.monotonic() - self.started_at
            if self._get("/health") == 200 and self._get("/v1/models") == 200:
                return "ok", time.monotonic() - self.started_at
            if time.monotonic() > deadline:
                return "startup_timeout", time.monotonic() - self.started_at
            self._tree.update(descendants(self.proc.pid))
            elapsed = time.monotonic() - self.started_at
            time.sleep(min(poll_s, 1.0) if elapsed < 30 else poll_s)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _signal_all(self, sig: int) -> None:
        assert self.proc is not None
        self._tree.update(descendants(self.proc.pid))
        try:
            os.killpg(self.proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        for pid in list(self._tree):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                self._tree.discard(pid)

    def _tree_alive(self) -> bool:
        if self.alive():
            return True
        for pid in list(self._tree):
            try:
                os.kill(pid, 0)
                return True
            except (ProcessLookupError, PermissionError):
                self._tree.discard(pid)
        return False

    def stop(self, int_grace: float = 30, term_grace: float = 10) -> None:
        """SIGINT the group, wait, SIGTERM, wait, SIGKILL (§9.3 step 7)."""
        if self.proc is None:
            return
        for sig, grace in ((signal.SIGINT, int_grace), (signal.SIGTERM, term_grace), (signal.SIGKILL, 5)):
            if not self._tree_alive():
                break
            self._signal_all(sig)
            end = time.monotonic() + grace
            while time.monotonic() < end and self._tree_alive():
                time.sleep(0.5)
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        self._log.close()

    def log_tail(self, n: int = 80) -> str:
        return "\n".join(self.log_text(256 * 1024).splitlines()[-n:])

    def log_text(self, max_bytes: int = 8 * 1024 * 1024) -> str:
        """The last `max_bytes` of this instance's log (failure logs are ~30-100 KB)."""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - max_bytes))
                return f.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def diagnose(self, tail_lines: int = 80) -> tuple[str, str]:
        """(failure hint from the whole log, excerpt = log tail, led by the deciding line if not in it)."""
        hint, line = failure.diagnose(self.log_text())
        tail = self.log_tail(tail_lines)
        if line and line not in tail:
            tail = f"[fermat: {hint} decided by] {line}\n[...]\n{tail}"
        return hint, tail


def wait_devices_clear(devices: list[int], timeout_s: float = 60, poll_s: float = 3) -> bool:
    end = time.monotonic() + timeout_s
    while True:
        if not any(device_processes(devices).values()):
            return True
        if time.monotonic() > end:
            return False
        time.sleep(poll_s)
