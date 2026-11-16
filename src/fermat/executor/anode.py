"""AnodeExecutor: drives the node through the anode CLI (spec §9.1). Never uses shell=True."""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .base import ExecutorError, InfraError, JobHandle, JobRequest, JobStatus, job_command

RETRY_DELAYS = (5, 20, 60)


def _iso(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class AnodeExecutor:
    def __init__(self, anode: str, *, code_root: Path, data_root: Path, pool: str, mode: str = "remote",
                 runner=subprocess.run, sleeper=time.sleep):
        self.anode = anode
        self.code_root = Path(code_root)  # where anode is invoked (outbox lives here; snapshotted)
        self.data_root = Path(data_root)  # project root for session data (local mode: ANODE_PROJECT_DIR)
        self.pool = pool
        self.mode = mode
        self._run = runner
        self._sleep = sleeper

    # ------------------------------------------------------------------ plumbing

    def _call(self, args: list[str], *, ok_codes=(0,), retry: bool = True,
              timeout: float = 300) -> subprocess.CompletedProcess:
        delays = RETRY_DELAYS if retry else ()
        last = None
        for attempt in range(len(delays) + 1):
            try:
                p = self._run([self.anode, *args], cwd=self.code_root, capture_output=True, text=True,
                              timeout=timeout)
            except (subprocess.TimeoutExpired, OSError) as e:
                last = f"{type(e).__name__}: {e}"
            else:
                if p.returncode in ok_codes:
                    return p
                # ssh failures show up as exit 255 or "ssh:" on stderr; anything else is a real answer
                if p.returncode == 255 or "ssh:" in (p.stderr or "") or "Connection" in (p.stderr or ""):
                    last = f"exit {p.returncode}: {p.stderr.strip()[-500:]}"
                else:
                    return p
            if attempt < len(delays):
                self._sleep(delays[attempt])
        raise InfraError(f"anode {' '.join(args[:2])} failed after retries: {last}")

    # ------------------------------------------------------------------ interface

    def submit(self, req: JobRequest) -> JobHandle:
        args = ["run", "-t", req.name, "--json"]
        if req.snapshot:
            args.append("--snapshot")
        if req.npus_any:
            args += ["--npus-any", str(req.npus_any), "--npus", self.pool]
        if req.port:
            args.append("--port")
        args += ["--max-time", f"{int(req.max_time_s)}s", "--timeout", str(int(req.wait_timeout_min)),
                 "--", job_command(req)]
        p = self._call(args, ok_codes=(0, 4), retry=True)
        if p.returncode == 4:
            raise ExecutorError(f"anode session {req.name} already running (coordinator bug)")
        if p.returncode != 0:
            raise ExecutorError(f"anode run failed (exit {p.returncode}): {p.stderr.strip()[-800:]}")
        try:
            doc = json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as e:
            raise ExecutorError(f"anode run --json printed no JSON: {p.stdout!r}") from e
        return JobHandle(name=req.name, dir=doc.get("dir"))

    def status(self, h: JobHandle) -> JobStatus | None:
        p = self._call(["status", "--json", h.name], ok_codes=(0, 1))
        if p.returncode == 1 or not p.stdout.strip():
            return None
        d = json.loads(p.stdout.strip().splitlines()[-1])
        npus = [int(x) for x in str(d.get("npus") or "").split(",") if x.strip()]
        return JobStatus(state=d.get("state", "unknown"), exit=d.get("exit"), submitted=d.get("submitted"),
                         started=d.get("started"), ended=d.get("ended"), npus=npus, port=d.get("port"),
                         npus_start_path=d.get("npus_start"), npus_end_path=d.get("npus_end"), raw=d)

    def stop(self, h: JobHandle) -> None:
        self._call(["stop", h.name], ok_codes=(0, 1))

    def fetch(self, h: JobHandle, rel_path: str) -> Path:
        if self.mode == "remote":
            self._call(["pull", rel_path], ok_codes=(0,), timeout=900)
        return self.data_root / rel_path

    def fetch_file(self, h: JobHandle, remote_path: str) -> str | None:
        """Read a small file from the node (npus-start/end.json)."""
        if self.mode == "local":
            try:
                return Path(remote_path).read_text()
            except OSError:
                return None
        try:
            p = self._run(["ssh", self._host(), "cat", shlex.quote(remote_path)], capture_output=True,
                          text=True, timeout=60)
        except (subprocess.TimeoutExpired, OSError):
            return None
        return p.stdout if p.returncode == 0 else None

    def config(self) -> dict[str, str]:
        """Effective anode config (`anode config`: 'key = value   # source' lines)."""
        p = self._call(["config"], ok_codes=(0,))
        return parse_anode_config(p.stdout)

    def _host(self) -> str:
        return self.config().get("host", "ascend")

    def log_tail(self, h: JobHandle, n: int = 200) -> str:
        p = self._call(["logs", h.name, "-n", str(n)], ok_codes=(0, 1))
        return p.stdout

    def npus(self) -> dict:
        p = self._call(["npus", "--json"], ok_codes=(0, 1, 3))
        try:
            return json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {}

    def run_foreground(self, argv: list[str], timeout: float = 600) -> subprocess.CompletedProcess:
        """Short foreground command on the node (doctor checks)."""
        return self._call(["run", "--", shlex.join(argv)], ok_codes=tuple(range(256)), timeout=timeout)

    def now(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        self._sleep(seconds)

    @staticmethod
    def running_seconds(st: JobStatus) -> float:
        a, b = _iso(st.started), _iso(st.ended)
        if a is None:
            return 0.0
        return max(0.0, (b or time.time()) - a)


def parse_anode_config(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, _, rest = line.partition("=")
        val = rest.split("  #", 1)[0].split(" # ", 1)[0].strip()
        out[key.strip()] = val
    return out
