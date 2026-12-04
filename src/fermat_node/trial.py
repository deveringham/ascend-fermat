"""Trial driver (spec §9.3). Runs inside an anode job under the trial venv. Stdlib only.

    python -m fermat_node.trial .fermat-outbox/<session_id>-<trial_id>-a<k>.json

Exits 0 whenever it wrote a result.json (including failure statuses);
a non-zero exit means the driver itself crashed.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import signal
import sys
import time
import traceback
import urllib.request

from . import accuracy, bench, failure, overlay, profile
from .server import Server, descendants, device_processes, tool_path, wait_devices_clear


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for key, dist in (("vllm", "vllm"), ("vllm_ascend", "vllm-ascend"), ("torch", "torch"),
                      ("torch_npu", "torch-npu")):
        try:
            out[key] = md.version(dist)
        except md.PackageNotFoundError:
            pass
    return out


def _read_json(path: str | None) -> dict | None:
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_atomic(path: str, doc: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, path)


class _Stop(Exception):
    pass


def _on_signal(signum, frame):  # noqa: ARG001
    raise _Stop(f"signal {signum}")


class Driver:
    def __init__(self, spec: dict, project_dir: str, code_dir: str):
        self.spec = spec
        self.code_dir = code_dir
        self.out = os.path.join(project_dir, spec["output_dir"])
        # raw traces stay on the node (pull_exclude raw/); only the summary comes back (spec 2 §6.1)
        self.raw = os.path.join(project_dir, "raw", spec.get("session_id", "manual"), spec.get("trial_id", "t"))
        os.makedirs(self.out, exist_ok=True)
        self.result_path = os.path.join(self.out, "result.json")
        if os.path.exists(self.result_path):
            os.remove(self.result_path)  # never leave a previous attempt's result in place
        npus = os.environ.get("ANODE_NPUS", "")
        self.devices = [int(x) for x in npus.split(",") if x.strip()]
        self.port = int(os.environ.get("ANODE_PORT", "8000"))
        job_dir = os.environ.get("ANODE_JOB_DIR")
        self.job_dir = job_dir
        self.result: dict = {
            "trial_id": spec["trial_id"], "status": "ok", "attempt": spec.get("attempt", 0),
            "arms": [{"arm": a["label"], "status": "ok", "startup_s": [], "failure_hint": None,
                      "log_excerpt": None, "accuracy": None} for a in spec["arms"]],
            "benches": [], "devices": self.devices,
            "npus_start": _read_json(os.path.join(job_dir, "npus-start.json")) if job_dir else None,
            "npus_end": None, "foreign_processes_seen": False, "versions": _versions(),
            "started": _now(), "ended": "", "complete": False, "infra_reason": None,
        }
        self.server: Server | None = None
        self.overlays: dict[str, str] = {}  # arm label -> overlay dir
        self.overlay_env: dict[str, dict] = {}  # arm label -> library path vars pointing into the overlay

    # -------------------------------------------------------------- helpers

    def arm_overlay(self, arm: dict, ao: dict) -> tuple[str | None, str]:
        """Build (once per arm) the overlay of the arm's approved patches (spec 2 §9.3).
        Returns (overlay dir or None, error). A pre-image mismatch is the environment's fault (the venv is not
        the mirrored version): the trial becomes infra_failed. Anything else fails the arm."""
        patches = arm["server"].get("patches") or []
        if not patches:
            return None, ""
        label = arm["label"]
        if label in self.overlays:
            return self.overlays[label], ""
        dest = os.path.join(self.job_dir or self.out, "overlay", label)
        try:
            man = overlay.build(dest, patches)
        except overlay.OverlayError as e:
            msg = str(e)
            if "differs from the coordinator's mirror" in msg or "does not exist in the venv" in msg:
                self.infra(f"overlay: {msg}")
            ao.update(status="overlay_not_loaded", failure_hint=f"overlay_build_failed: {msg}"[:500])
            return None, msg
        lib_env, problems = overlay.library_env(man, os.environ)
        if problems:
            msg = "; ".join(problems)
            self.infra(f"overlay: {msg}")
            ao.update(status="overlay_not_loaded", failure_hint=f"overlay_env_mismatch: {msg}"[:500])
            return None, msg
        man["env"] = lib_env
        overlay.write_manifest(os.path.join(self.out, f"overlay-{label}.json"), man)
        ao["overlay"] = {"dir": dest, "env": lib_env,
                         "packages": {k: {kk: vv for kk, vv in v.items() if kk != "source"}
                                      for k, v in man["packages"].items()}}
        self.overlays[label] = dest
        self.overlay_env[label] = lib_env
        return dest, ""

    def arm_out(self, label: str) -> dict:
        return next(a for a in self.result["arms"] if a["arm"] == label)

    def sequence(self) -> list[tuple[int, dict, int]]:
        """[(position, arm, instance index within the arm)] in run order."""
        seq = []
        for arm in self.spec["arms"]:
            for i, pos in enumerate(sorted(arm["order"])):
                seq.append((pos, arm, i))
        return sorted(seq, key=lambda t: t[0])

    def save(self, complete: bool = False) -> None:
        self.result["complete"] = complete
        self.result["ended"] = _now()
        arms = self.result["arms"]
        if self.result["status"] != "infra_failed":
            self.result["status"] = "ok" if all(a["status"] == "ok" for a in arms) else "partial"
        _write_atomic(self.result_path, self.result)

    def infra(self, reason: str) -> None:
        self.result["status"] = "infra_failed"
        self.result["infra_reason"] = reason

    # -------------------------------------------------------------- one server instance

    def run_instance(self, pos: int, arm: dict, idx: int, global_idx: int) -> None:
        spec, wl, bp = self.spec, self.spec["workload"], self.spec["bench_plan"]
        label = arm["label"]
        ao = self.arm_out(label)

        if spec.get("check_foreign", True) and self.devices:
            busy = {d: p for d, p in device_processes(self.devices).items() if p}
            if busy:
                self.result["foreign_processes_seen"] = True
                self.infra(f"devices taken: {busy}")
                return

        log_path = os.path.join(self.out, f"server-{global_idx}.log")
        argv = [tool_path("vllm"), "serve", spec["model_path"], "--served-model-name", spec["served_name"],
                "--host", "127.0.0.1", "--port", str(self.port), "--seed", str(wl["seed"])] + arm["server"]["args"]
        prof = spec.get("profile") if spec.get("kind") == "profile" else None
        if prof is not None:  # added by the driver, never part of the effective config (spec 2 §6.1)
            os.makedirs(self.raw, exist_ok=True)
            argv += ["--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": self.raw,
                                                      "torch_profiler_with_stack": False,
                                                      "torch_profiler_record_shapes": True})]
        env = dict(arm["server"].get("env", {}))
        ov, err = self.arm_overlay(arm, ao)
        if err:
            return
        if ov:  # overlay first; keep src/ and CANN's pyACL entries (CLAUDE.md job-command rule)
            env["PYTHONPATH"] = overlay.python_path(ov, os.environ.get("PYTHONPATH"))
            env.update(self.overlay_env.get(arm["label"], {}))
        self.server = srv = Server(argv, env, log_path, self.port)
        srv.start()
        status, secs = srv.wait_ready(spec["startup_timeout_s"])
        ao["startup_s"].append(round(secs, 1))
        if status != "ok":
            srv.stop()
            self.server = None
            hint, tail = srv.diagnose()
            if failure.is_infra(hint):
                self.infra(f"{hint} during start-up")
            ao.update(status=status, failure_hint=hint, log_excerpt=tail)
            return
        if ov:
            pids = [srv.proc.pid] + descendants(srv.proc.pid) if srv.proc else []
            pkgs = sorted({p["repo"] for p in arm["server"]["patches"]})
            loaded, evidence = overlay.check_loaded(srv.log_text(), ov, pkgs, pids)
            ao.setdefault("overlay", {})["evidence"] = evidence
            if not loaded:
                ao.update(status="overlay_not_loaded", failure_hint="overlay_not_loaded: " +
                          "; ".join(evidence["problems"])[:400], log_excerpt=srv.log_tail(40))
                self.stop_server()
                return

        base_url = srv.base_url
        bench_timeout = max(900.0, 4.0 * bp["num_prompts"] * wl["osl"] * 0.2 / max(1, min(bp["concurrency"])))
        # Prompt seeds from the spec (§11.0); specs written before they existed carry a literal --seed.
        seeds = bp.get("bench_seeds") or []
        warm_seed = bp.get("warmup_seed")
        if warm_seed is None:
            warm_seed = wl["seed"]
        # warm-up, discarded
        bench.run_bench(bp["command"], base_url=base_url, result_dir=self.out,
                        result_filename=f"warmup-{global_idx}.json", num_prompts=bp["warmup_prompts"],
                        concurrency=bp["concurrency"][0], seed=warm_seed,
                        log_path=os.path.join(self.out, f"bench-{global_idx}.log"), timeout_s=bench_timeout)
        if prof is not None:
            err = self.profile_ctl(base_url, "/start_profile", 120)
            if err:
                ao.update(status="bench_failed", failure_hint=f"profile_failed: {err}", log_excerpt=srv.log_tail(40))
                self.stop_server()
                return
        k = 0
        for conc in bp["concurrency"]:
            for b in range(bp["benches_per_server"]):
                fname = f"bench-{global_idx}-c{conc}-{b}.json"
                seed = seeds[k] if k < len(seeds) else wl["seed"]
                k += 1
                n_prompts = max(bp["num_prompts"], bp.get("prompt_rounds", 0) * conc)  # sweep rungs (spec 2 §6.4)
                parsed, err = bench.run_bench(
                    bp["command"], base_url=base_url, result_dir=self.out, result_filename=fname,
                    num_prompts=n_prompts, concurrency=conc, seed=seed,
                    log_path=os.path.join(self.out, f"bench-{global_idx}.log"), timeout_s=bench_timeout)
                if parsed is None or parsed["failed"] > 0 or parsed["completed"] < n_prompts:
                    if not srv.alive():
                        hint, tail = srv.diagnose()
                        ao.update(status="server_failed", failure_hint=hint, log_excerpt=tail)
                        if failure.is_infra(hint):
                            self.infra(f"{hint} during bench")
                    else:
                        ao.update(status="bench_failed",
                                  failure_hint=err or f"completed {parsed and parsed['completed']}, "
                                                      f"failed {parsed and parsed['failed']}",
                                  log_excerpt=srv.log_tail(80))
                    self.stop_server()
                    return
                parsed.update(arm=label, position=pos, server_instance=global_idx, concurrency=conc)
                self.result["benches"].append(parsed)

        if prof is not None:
            err = self.profile_ctl(base_url, "/stop_profile", prof.get("export_timeout_s", 900))
            if err:
                ao.update(status="bench_failed", failure_hint=f"profile_failed: {err}", log_excerpt=srv.log_tail(40))
                self.stop_server()
                return
            self.result["profile_summary"] = profile.write(
                self.raw, os.path.join(self.out, "profile_summary.json"), top_ops=prof.get("top_ops", 25))

        plan = spec.get("accuracy")
        if plan and label in plan["arms"]:
            if idx == 0:
                self.run_accuracy(plan, label, base_url, ao)
            elif plan.get("logprob_all_instances") and plan.get("logprob_file") and ao.get("accuracy"):
                # baseline: the stock logprobs of every instance, for the stock-vs-stock noise (§11.3)
                ao["accuracy"].setdefault("logprob_repeats", []).append(self.run_logprobs(plan, base_url))
        self.stop_server()

    @staticmethod
    def profile_ctl(base_url: str, path: str, timeout_s: float) -> str:
        """POST /start_profile or /stop_profile; '' or the error. /stop_profile returns after the export."""
        try:
            req = urllib.request.Request(base_url + path, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                return "" if r.status == 200 else f"{path} HTTP {r.status}"
        except (OSError, ValueError) as e:
            return f"{path}: {e}"

    def run_accuracy(self, plan: dict, label: str, base_url: str, ao: dict) -> None:
        client = accuracy.Client(base_url, self.spec["served_name"])
        acc: dict = {"sets": {}, "ref_outputs": None, "degenerate": False, "degenerate_reason": None}
        if plan.get("refprompts_file"):
            prompts = accuracy.load_jsonl(os.path.join(self.code_dir, plan["refprompts_file"]))
            outs, degen, why = accuracy.degeneracy(client, prompts, plan.get("ref_max_tokens", 64))
            acc.update(ref_outputs=outs, degenerate=degen, degenerate_reason=why)
            if degen:
                ao.update(status="degenerate_output", failure_hint=why)
                ao["accuracy"] = dict(acc, api=client.api)
                return
        if plan.get("logprob_file"):
            acc["logprob"] = self.run_logprobs(plan, base_url)
        task = plan.get("task", "gsm8k")
        for qs in plan.get("sets", []):
            rows = accuracy.load_jsonl(os.path.join(self.code_dir, qs["file"]), qs["n"])
            path = os.path.join(self.out, f"accuracy-{label}-{qs['name']}.jsonl")
            if task == "hellaswag":
                acc["sets"][qs["name"]] = accuracy.run_choices(
                    client, rows, name=qs["name"], concurrency=plan["concurrency"], completions_path=path)
            else:
                acc["sets"][qs["name"]] = accuracy.run_questions(
                    client, rows, name=qs["name"], concurrency=plan["concurrency"], max_tokens=plan["max_tokens"],
                    completions_path=path)
        acc["api"] = client.api if task == "gsm8k" else "completions"
        ao["accuracy"] = acc

    def run_logprobs(self, plan: dict, base_url: str) -> dict:
        client = accuracy.Client(base_url, self.spec["served_name"])
        passages = accuracy.load_jsonl(os.path.join(self.code_dir, plan["logprob_file"]), plan.get("logprob_n"))
        return accuracy.run_logprobs(client, passages, concurrency=plan["concurrency"],
                                     decode_tokens=plan.get("logprob_decode_tokens", 64))

    def stop_server(self) -> None:
        if self.server is not None:
            self.server.stop()
            self.server = None
            if self.devices and self.spec.get("check_foreign", True):
                wait_devices_clear(self.devices)

    # -------------------------------------------------------------- main loop

    def run(self) -> None:
        try:
            for gi, (pos, arm, idx) in enumerate(self.sequence()):
                if self.arm_out(arm["label"])["status"] != "ok":
                    continue  # the arm already failed; skip its remaining instances
                self.run_instance(pos, arm, idx, gi)
                if self.result["status"] == "infra_failed":
                    break
                self.save(complete=False)
        except _Stop as e:
            self.infra(f"driver stopped: {e}")
        finally:
            try:
                self.stop_server()
            finally:
                # npus_end stays None: anode writes npus-end.json after we exit; the coordinator reads it.
                self.save(complete=True)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m fermat_node.trial SPEC.json", file=sys.stderr)
        return 2
    code_dir = os.environ.get("ANODE_CODE_DIR", os.getcwd())
    project_dir = os.environ.get("ANODE_PROJECT_DIR", code_dir)
    with open(os.path.join(code_dir, argv[0]) if not os.path.isabs(argv[0]) else argv[0], encoding="utf-8") as f:
        spec = json.load(f)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    driver = Driver(spec, project_dir, code_dir)
    try:
        driver.run()
    except Exception:
        traceback.print_exc()
        return 1
    print(f"fermat_node.trial: {spec['trial_id']} -> {driver.result['status']} ({driver.result_path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
