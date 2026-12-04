"""FakeExecutor: a seeded synthetic node (spec §17.2). Whole sessions run in seconds.

Simulated time: `now()` and `sleep()` use a virtual clock; jobs queue for free
devices, run for a modelled duration and then write result.json into the data
root, exactly where `anode pull` would put it.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from fermat_node import failure

from . import surface
from .base import JobHandle, JobRequest, JobStatus


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeExecutor:
    def __init__(self, *, code_root: Path, data_root: Path, seed: int = 0, cv: float = 0.01,
                 batch_cv: float = 0.02, infra_rate: float = 0.0, devices: list[int] | None = None,
                 start_time: float = 1.79e9, acc_s_per_question: float = 0.5):
        self.code_root, self.data_root = Path(code_root), Path(data_root)
        self.seed, self.cv, self.batch_cv, self.infra_rate = seed, cv, batch_cv, infra_rate
        self.devices = devices if devices is not None else [0, 1, 2, 3]
        self.t = start_time
        self.acc_s = acc_s_per_question
        self.jobs: dict[str, dict] = {}
        self.queue: list[str] = []
        self.busy_external: set[int] = set()  # devices "taken by a colleague"
        self.submissions: list[str] = []  # every submitted name, in order (tests inspect this)
        self._mark = start_time
        # spec 2 §17.2: effect of a patched arm, keyed by diff sha256: a throughput factor (1.06 = +6 %), or
        # "overlay_not_loaded" (the server ran stock code). Unknown patches have no effect.
        self.patch_effects: dict[str, float | str] = {}

    # ------------------------------------------------------------------ clock

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, seconds)
        self._advance()

    # ------------------------------------------------------------------ scheduling

    def _free_devices(self) -> list[int]:
        used = {d for j in self.jobs.values() if j["state"] == "running" for d in j["npus"]}
        return [d for d in self.devices if d not in used and d not in self.busy_external]

    def _start_queued(self, at: float) -> None:
        for name in list(self.queue):  # FIFO; a job that does not fit does not block smaller ones
            j = self.jobs[name]
            free = self._free_devices()
            need = j["req"].npus_any
            if len(free) >= need:
                j.update(state="running", npus=free[:need], start_t=max(at, j["submit_t"]))
                j["end_t"] = j["start_t"] + j["duration"]
                self.queue.remove(name)

    def _advance(self) -> None:
        """Process events (job ends) in time order up to now, starting queued jobs as devices free."""
        cur = self._mark
        while True:
            self._start_queued(cur)
            due = [j for j in self.jobs.values() if j["state"] == "running" and j["end_t"] <= self.t]
            if not due:
                break
            j = min(due, key=lambda x: x["end_t"])
            cur = j["end_t"]
            self._finish(j)
        self._mark = self.t

    # ------------------------------------------------------------------ interface

    def submit(self, req: JobRequest) -> JobHandle:
        if req.name in self.jobs and self.jobs[req.name]["state"] in ("queued", "running"):
            from .base import ExecutorError

            raise ExecutorError(f"session {req.name} already running")
        spec = json.loads((self.code_root / req.argv[-1]).read_text())
        self.jobs[req.name] = {"req": req, "spec": spec, "state": "queued", "submit_t": self.t,
                               "ready_t": self.t, "npus": [], "duration": self._duration(spec),
                               "start_t": None, "end_t": None, "exit": None, "outcome": None}
        self.queue.append(req.name)
        self.submissions.append(req.name)
        self._advance()
        return JobHandle(name=req.name, dir=f"/fake/{req.name}")

    def status(self, h: JobHandle) -> JobStatus | None:
        self._advance()
        j = self.jobs.get(h.name)
        if j is None:
            return None
        st = {"queued": "waiting", "running": "running"}.get(j["state"], j.get("final_state", "done"))
        return JobStatus(state=st, exit=j["exit"], submitted=_iso(j["submit_t"]),
                         started=_iso(j["start_t"]) if j["start_t"] is not None else None,
                         ended=_iso(j["end_t"]) if j["state"] in ("finished", "stopped") else None,
                         npus=j["npus"], port=20000)

    def stop(self, h: JobHandle) -> None:
        j = self.jobs.get(h.name)
        if j and j["state"] in ("queued", "running"):
            if h.name in self.queue:
                self.queue.remove(h.name)
            j.update(state="stopped", final_state="stopped", exit=None, end_t=self.t)
            if j["start_t"] is None:
                j["start_t"] = self.t

    def fetch(self, h: JobHandle, rel_path: str) -> Path:
        return self.data_root / rel_path

    def log_tail(self, h: JobHandle, n: int = 200) -> str:
        return ""

    def npus(self) -> dict:
        free = set(self._free_devices())
        return {"schema": 1, "devices": [{"id": d, "state": "free" if d in free else "busy", "processes": [],
                                          "claim": None} for d in self.devices]}

    def running_seconds(self, st: JobStatus) -> float:
        def ts(s):
            return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() if s else None

        a, b = ts(st.started), ts(st.ended)
        return 0.0 if a is None else max(0.0, (b or self.t) - a)

    # ------------------------------------------------------------------ simulation

    def _arm_cfg(self, arm: dict) -> dict:
        return surface.cfg_from_argv(arm["server"]["args"], arm["server"].get("env", {}))

    def _duration(self, spec: dict) -> float:
        wl, bp = spec["workload"], spec["bench_plan"]
        total = 0.0
        for arm in spec["arms"]:
            cfg = self._arm_cfg(arm)
            if surface.failure(cfg):
                total += 90.0 * len(arm["order"])
                continue
            for _ in arm["order"]:
                total += surface.startup_seconds(cfg)
                for c in bp["concurrency"]:
                    m = surface.bench_metrics(cfg, concurrency=c, num_prompts=bp["num_prompts"],
                                              isl=wl["isl"], osl=wl["osl"], noise=1.0)
                    total += m["duration"] * bp["benches_per_server"]
                total += bp["warmup_prompts"] * wl["osl"] / 1000.0 + 30
            acc = spec.get("accuracy")
            if acc and arm["label"] in acc["arms"]:
                total += sum(q["n"] for q in acc["sets"]) * self.acc_s + 20
        return total

    def _finish(self, j: dict) -> None:
        name, spec = j["req"].name, j["spec"]
        j["state"] = "finished"
        u = surface._u(self.seed, "infra", name)
        if u < self.infra_rate / 2:
            j.update(final_state="lost", exit=None)
            return
        result = self._simulate(spec, name, j)
        if u < self.infra_rate:
            result.update(status="infra_failed", infra_reason="devices taken (simulated)", benches=[],
                          foreign_processes_seen=True)
            for a in result["arms"]:
                a.update(status="infra_failed", accuracy=None)
        out = self.data_root / spec["output_dir"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(result))
        j.update(final_state="done", exit=0)

    def _simulate(self, spec: dict, name: str, j: dict) -> dict:
        rng = surface.rng(self.seed, "noise", name)
        batch = math.floor(j["submit_t"] / 60.0)
        batch_factor = surface.rng(self.seed, "batch", batch).lognormvariate(0, self.batch_cv)
        wl, bp = spec["workload"], spec["bench_plan"]
        arms_out, benches = [], []
        seq = sorted(((p, arm) for arm in spec["arms"] for p in arm["order"]), key=lambda t: t[0])
        cfgs = {a["label"]: self._arm_cfg(a) for a in spec["arms"]}
        out = {a["label"]: {"arm": a["label"], "status": "ok", "startup_s": [], "failure_hint": None,
                            "log_excerpt": None, "accuracy": None} for a in spec["arms"]}
        seen: set[str] = set()
        for gi, (pos, arm) in enumerate(seq):
            label, cfg, ao = arm["label"], cfgs[arm["label"]], out[arm["label"]]
            if ao["status"] != "ok":
                continue
            bad = surface.failure(cfg)
            if bad:
                ao.update(status=bad[0], failure_hint=failure.classify(bad[1]), log_excerpt=bad[1])
                ao["startup_s"].append(60.0)
                continue
            effects = [self.patch_effects.get(p["sha256"], 1.0) for p in arm["server"].get("patches") or []]
            if "overlay_not_loaded" in effects:
                ao.update(status="overlay_not_loaded", failure_hint="overlay_not_loaded",
                          log_excerpt="vllm_ascend: no process logged importing the overlay copy (fake)")
                ao["startup_s"].append(surface.startup_seconds(cfg))
                continue
            patch_factor = math.prod(float(e) for e in effects)
            ao["startup_s"].append(surface.startup_seconds(cfg))
            inst = rng.lognormvariate(0, self.cv) * patch_factor
            for c in bp["concurrency"]:
                for b in range(bp["benches_per_server"]):
                    noise = batch_factor * inst * rng.lognormvariate(0, self.cv / 2)
                    m = surface.bench_metrics(cfg, concurrency=c, num_prompts=bp["num_prompts"],
                                              isl=wl["isl"], osl=wl["osl"], noise=noise)
                    benches.append({"arm": label, "position": pos, "server_instance": gi, "concurrency": c,
                                    "output_throughput": m["output_throughput"],
                                    "total_token_throughput": m["total_token_throughput"],
                                    "request_throughput": m["request_throughput"],
                                    "mean_ttft_ms": m["mean_ttft_ms"], "p50_ttft_ms": m["median_ttft_ms"],
                                    "p99_ttft_ms": m["p99_ttft_ms"], "mean_tpot_ms": m["mean_tpot_ms"],
                                    "p50_tpot_ms": m["median_tpot_ms"], "p99_tpot_ms": m["p99_tpot_ms"],
                                    "completed": m["completed"], "failed": 0, "duration_s": m["duration"]})
            acc = spec.get("accuracy")
            if acc and label in acc["arms"] and label not in seen:
                seen.add(label)
                ao["accuracy"] = self._accuracy(acc, cfg, wl["seed"])
            elif acc and label in acc["arms"] and acc.get("logprob_all_instances") and ao.get("accuracy"):
                ao["accuracy"]["logprob_repeats"].append(
                    self._logprobs(acc, cfg, wl["seed"], instance=len(ao["accuracy"]["logprob_repeats"]) + 1))
        arms_out = list(out.values())
        status = "ok" if all(a["status"] == "ok" for a in arms_out) else "partial"
        prof = None
        if spec.get("kind") == "profile" and status == "ok":  # spec 2 §6.2 shape, synthetic numbers
            graph = cfgs[spec["arms"][0]["label"]].get("server_args", {}).get("enforce-eager") is not True
            prof = {"schema": 1, "ranks": 1, "warnings": [], "coverage": 0.96, "device_total_us": 1.3e6,
                    "graph_share": 0.8 if graph else 0.0, "by_core": {"MIX_AIC": 0.7, "AI_CORE": 0.15},
                    "step": {"compute_us": 1.3e6, "communication_us": 0.0, "free_us": 0.7e6 if graph else 6.8e6,
                             "stage_us": 2.0e6 if graph else 8.1e6, "steps": 1},
                    "top_ops": [{"op_type": "GroupedMatmul", "core": "MIX_AIC", "count": 4320, "total_us": 6.5e5,
                                 "share": 0.49, "shapes": [{"input_shapes": "32,2048;64,2048,1024", "dtypes": "BF16",
                                                            "count": 100, "total_us": 1e4}]},
                                {"op_type": "FusedInferAttentionScore", "core": "MIX_AIC", "count": 2160,
                                 "total_us": 2.4e5, "share": 0.18, "shapes": []}]}
        return {"trial_id": spec["trial_id"], "status": status, "arms": arms_out, "benches": benches,
                "profile_summary": prof,
                "devices": j["npus"], "npus_start": None, "npus_end": None, "foreign_processes_seen": False,
                "versions": {"vllm": "0.23.0", "vllm_ascend": "0.23.0", "torch_npu": "2.10.0", "cann": "9.1.0"},
                "started": _iso(j["start_t"]), "ended": _iso(j["end_t"]), "attempt": spec.get("attempt", 0),
                "complete": True, "infra_reason": None}

    def _accuracy(self, plan: dict, cfg: dict, seed: int) -> dict:
        sets = {}
        for q in plan["sets"]:
            rows = []
            with open(self.code_root / q["file"], encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line)["id"])
                    if len(rows) >= q["n"]:
                        break
            correct = [1 if surface.answer_correct(cfg, i, seed) else 0 for i in rows]
            sets[q["name"]] = {"name": q["name"], "n": len(rows), "ids": rows, "correct": correct,
                               "accuracy": 100.0 * sum(correct) / max(1, len(rows)), "request_errors": 0,
                               "duration_s": len(rows) * self.acc_s}
        return {"sets": sets, "ref_outputs": [f"ref {i}" for i in range(16)], "degenerate": False,
                "degenerate_reason": None, "api": "chat",
                "logprob": self._logprobs(plan, cfg, seed) if plan.get("logprob_file") else None,
                "logprob_repeats": []}

    def _logprobs(self, plan: dict, cfg: dict, seed: int, instance: int = 0) -> dict:
        pre, dec = [], []
        with open(self.code_root / plan["logprob_file"], encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()][: plan.get("logprob_n", 64)]
        n_dec = plan.get("logprob_decode_tokens", 64)
        for r in rows:
            n = len(r["text"].split())
            pre.append({"id": r["id"], "tokens": n + 1,
                        "logprobs": surface.token_logprobs(cfg, r["id"], n, instance=instance, seed=seed)})
            dec.append({"id": r["id"], "tokens": surface.decode_tokens(cfg, r["id"], n_dec, seed),
                        "logprobs": surface.token_logprobs(cfg, r["id"], n_dec, instance=instance, seed=seed,
                                                           kind="decode")})
        return {"prefill": pre, "decode": dec, "request_errors": 0, "duration_s": 20.0}


class RealClockMixin:  # pragma: no cover - convenience for manual experiments
    def now(self) -> float:
        return time.time()
