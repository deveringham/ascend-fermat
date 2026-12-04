"""Build TrialSpecs: server argv from a materialised config, and the fixed bench command (§9.3, §11.0)."""

from __future__ import annotations

import json

from .config import Config
from .models import (AccuracyPlan, Arm, BenchPlan, EffectiveConfig, QuestionSet, ServerConfig,
                     TrialSpec, Workload)

TASK_FILES = {"gsm8k": ("data/gsm8k/proxy.jsonl", "data/gsm8k/heldout.jsonl"),
              "hellaswag": ("data/hellaswag/proxy.jsonl", "data/hellaswag/heldout.jsonl")}
REFPROMPTS_FILE = "data/gsm8k/refprompts.jsonl"
PASSAGES_FILE = "data/passages/passages.jsonl"


def tp_of(eff: EffectiveConfig, cfg: Config) -> int:
    return int(eff.server_args.get("tensor-parallel-size", cfg.workload.tp))


def devices_of(eff: EffectiveConfig, cfg: Config) -> int:
    dp = int(eff.server_args.get("data-parallel-size", 1))
    return tp_of(eff, cfg) * dp


def server_config(eff: EffectiveConfig, cfg: Config) -> ServerConfig:
    """argv after `vllm serve <path>` (the driver adds served name, host, port, seed)."""
    args = ["--max-model-len", str(cfg.workload.max_model_len)]
    if "tensor-parallel-size" not in eff.server_args:
        args += ["--tensor-parallel-size", str(cfg.workload.tp)]
    if cfg.model.trust_remote_code:
        args.append("--trust-remote-code")
    for k in sorted(eff.server_args):
        v = eff.server_args[k]
        if isinstance(v, bool):
            args.append(f"--{k}" if v else f"--no-{k}")
        elif isinstance(v, list):
            args += [f"--{k}"] + [str(x) for x in v]
        else:
            args += [f"--{k}", str(v)]
    if eff.compilation_config:
        args += ["--compilation-config", json.dumps(eff.compilation_config, sort_keys=True, separators=(",", ":"))]
    if eff.additional_config:
        args += ["--additional-config", json.dumps(eff.additional_config, sort_keys=True, separators=(",", ":"))]
    return ServerConfig(args=args, env=dict(sorted(eff.env.items())), devices=devices_of(eff, cfg),
                        patches=list(eff.patches))


def bench_command(cfg: Config) -> list[str]:
    """The fixed benchmark command (§11.0). Proposers can never change it."""
    w = cfg.workload
    cmd = ["vllm", "bench", "serve", "--backend", "vllm", "--base-url", "{base_url}",
           "--model", cfg.model.served_name, "--tokenizer", cfg.model.path, "--dataset-name", "random",
           "--random-input-len", str(w.isl), "--random-output-len", str(w.osl), "--ignore-eos",
           "--num-prompts", "{num_prompts}", "--max-concurrency", "{concurrency}", "--seed", "{seed}",
           "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99",
           "--save-result", "--result-dir", "{result_dir}", "--result-filename", "{result_filename}"]
    if cfg.model.trust_remote_code:
        cmd.append("--trust-remote-code")
    return cmd


WARMUP_SEED_OFFSET = 10_000


def bench_seeds(seed: int, concurrency: list[int], benches: int) -> tuple[int, list[int]]:
    """(warm-up seed, one seed per bench in run order). Prefix caching is on by default, so a bench that
    re-sent earlier prompts would be served partly from cache (measured 2026-11-25: +18% on DeepSeek-V2-Lite).
    Distinct seeds give distinct random prompts; the same list on every server keeps instances paired."""
    return seed + WARMUP_SEED_OFFSET, [seed + k for k in range(len(concurrency) * benches)]


def workload(cfg: Config) -> Workload:
    return Workload(**cfg.workload.model_dump())


def order_from_pattern(pattern: str) -> tuple[list[int], list[int]]:
    a = [i for i, c in enumerate(pattern) if c == "A"]
    b = [i for i, c in enumerate(pattern) if c == "B"]
    return a, b


def _spec(cfg: Config, session_id: str, trial_id: str, kind: str, arms: list[Arm], *,
          num_prompts: int, benches: int, accuracy: AccuracyPlan | None,
          concurrency: list[int] | None = None, check_foreign: bool = True) -> TrialSpec:
    conc = concurrency or [cfg.workload.concurrency]
    warm_seed, seeds = bench_seeds(cfg.workload.seed, conc, benches)
    return TrialSpec(
        trial_id=trial_id, session_id=session_id, kind=kind, arms=arms, workload=workload(cfg),
        accuracy=accuracy,
        bench_plan=BenchPlan(num_prompts=num_prompts, warmup_prompts=cfg.workload.warmup_prompts,
                             benches_per_server=benches, concurrency=conc, command=bench_command(cfg),
                             warmup_seed=warm_seed, bench_seeds=seeds),
        output_dir=f"{cfg.session.data_root}/{session_id}/trials/{trial_id}",
        startup_timeout_s=int(cfg.node.startup_timeout_min * 60),
        model_path=cfg.model.path, served_name=cfg.model.served_name, check_foreign=check_foreign)


def _acc(cfg: Config, arms: list[str], sets: list[str], *, logprob: bool = True,
         all_instances: bool = False) -> AccuracyPlan:
    a = cfg.accuracy
    proxy, heldout = TASK_FILES[a.task]
    qs = []
    if "proxy" in sets:
        qs.append(QuestionSet(name="proxy", file=proxy, n=a.proxy_size))
    if "heldout" in sets:
        qs.append(QuestionSet(name="heldout", file=heldout, n=a.heldout_size))
    probes = a.logprob and logprob
    return AccuracyPlan(arms=arms, task=a.task, sets=qs, refprompts_file=REFPROMPTS_FILE,
                        concurrency=a.concurrency, max_tokens=a.max_tokens,
                        logprob_file=PASSAGES_FILE if probes else None, logprob_n=a.logprob_passages,
                        logprob_decode_tokens=a.logprob_decode_tokens,
                        logprob_all_instances=probes and all_instances)


def baseline_spec(cfg: Config, sid: str, tid: str, stock: EffectiveConfig) -> TrialSpec:
    arm = Arm(label="stock", server=server_config(stock, cfg), order=[0, 1, 2])
    return _spec(cfg, sid, tid, "baseline", [arm], num_prompts=cfg.workload.num_prompts,
                 benches=cfg.measure.benches_per_server, accuracy=_acc(cfg, ["stock"], ["proxy", "heldout"], all_instances=True))


def screen_spec(cfg: Config, sid: str, tid: str, label: str, eff: EffectiveConfig) -> TrialSpec:
    arm = Arm(label=label, server=server_config(eff, cfg), order=[0])
    return _spec(cfg, sid, tid, "screen", [arm], num_prompts=cfg.workload.screen_num_prompts,
                 benches=1, accuracy=None)


def confirm_spec(cfg: Config, sid: str, tid: str, inc_label: str, inc: EffectiveConfig,
                 cand_label: str, cand: EffectiveConfig, *, kind: str = "confirm",
                 acc_sets: tuple[str, ...] = ("proxy",)) -> TrialSpec:
    a, b = order_from_pattern(cfg.measure.confirm_pattern)
    arms = [Arm(label=inc_label, server=server_config(inc, cfg), order=a),
            Arm(label=cand_label, server=server_config(cand, cfg), order=b)]
    return _spec(cfg, sid, tid, kind, arms, num_prompts=cfg.workload.num_prompts,
                 benches=cfg.measure.benches_per_server, accuracy=_acc(cfg, [cand_label], list(acc_sets)))


def sweep_ladder(cfg: Config, eff: EffectiveConfig) -> list[int]:
    """The concurrency ladder capped by the arm's max-num-seqs (vLLM's default 256)."""
    cap = int(eff.server_args.get("max-num-seqs", 256))
    return [c for c in cfg.sweep.ladder if c <= cap] or [min(cfg.sweep.ladder)]


def sweep_spec(cfg: Config, sid: str, tid: str, label: str, eff: EffectiveConfig) -> TrialSpec:
    """One instance, one bench per rung, each rung on its own prompt seed (spec 2 §6.4)."""
    arm = Arm(label=label, server=server_config(eff, cfg), order=[0])
    spec = _spec(cfg, sid, tid, "sweep", [arm], num_prompts=cfg.sweep.num_prompts, benches=1, accuracy=None,
                 concurrency=sweep_ladder(cfg, eff))
    spec.bench_plan.prompt_rounds = cfg.sweep.prompt_rounds
    return spec


def profile_spec(cfg: Config, sid: str, tid: str, label: str, eff: EffectiveConfig) -> TrialSpec:
    """One instance with the profiler on (spec 2 §6.1). Its bench numbers are never measurements."""
    arm = Arm(label=label, server=server_config(eff, cfg), order=[0])
    spec = _spec(cfg, sid, tid, "profile", [arm], num_prompts=cfg.profile.num_prompts, benches=1, accuracy=None)
    spec.profile = {"top_ops": cfg.profile.top_ops, "export_timeout_s": cfg.profile.export_timeout_s}
    return spec


def rung_prompts(num_prompts: int, prompt_rounds: int, concurrency: int) -> int:
    return max(num_prompts, prompt_rounds * concurrency)


def retry_spec(spec: TrialSpec) -> TrialSpec:
    """The next attempt after an infrastructure failure. Each attempt writes to its own directory (attempt 0:
    trials/<id>, attempt n: trials/<id>/a<n>), so a failed attempt's result.json and logs survive the retry."""
    base = spec.output_dir.removesuffix(f"/a{spec.attempt}") if spec.attempt else spec.output_dir
    n = spec.attempt + 1
    return spec.model_copy(update={"attempt": n, "output_dir": f"{base}/a{n}"})


def outbox_rel(spec: TrialSpec) -> str:
    """Where a trial's spec is written for the node (synced by anode). Carries the session id: concurrent
    coordinators in one checkout (two sessions, a session and `fermat noise`) reuse trial ids."""
    return f".fermat-outbox/{spec.session_id}-{spec.trial_id}-a{spec.attempt}.json"


def final_reserve_spec(cfg: Config) -> TrialSpec:
    """The trial whose estimated NPU time is held back for FINALIZE (stock vs an incumbent, held-out set)."""
    stock = EffectiveConfig()
    return confirm_spec(cfg, "x", "t0", "stock", stock, "incumbent", stock, kind="final", acc_sets=("heldout",))


def startup_npu_seconds(cfg: Config) -> tuple[float, float]:
    """(baseline, FINALIZE reserve) in NPU-seconds from the prior estimates (nothing measured yet).

    A session stops before its first trial unless budget.npu_hours exceeds their sum (§8)."""
    base = baseline_spec(cfg, "x", "t0", EffectiveConfig())
    final = final_reserve_spec(cfg)
    return estimate_seconds(base) * base.devices(), estimate_seconds(final) * final.devices()


def noise_spec(cfg: Config, sid: str, tid: str, stock: EffectiveConfig) -> TrialSpec:
    arm = Arm(label="stock", server=server_config(stock, cfg), order=[0, 1, 2, 3])
    return _spec(cfg, sid, tid, "noise", [arm], num_prompts=cfg.workload.num_prompts, benches=3, accuracy=None)


def manual_spec(cfg: Config, sid: str, tid: str, kind: str, label: str, eff: EffectiveConfig,
                with_accuracy: bool) -> TrialSpec:
    """`fermat trial`: one arm, screening-sized unless kind is baseline/confirm."""
    n = cfg.workload.screen_num_prompts if kind == "screen" else cfg.workload.num_prompts
    benches = 1 if kind == "screen" else cfg.measure.benches_per_server
    arm = Arm(label=label, server=server_config(eff, cfg), order=[0])
    return _spec(cfg, sid, tid, kind, [arm], num_prompts=n, benches=benches,
                 accuracy=_acc(cfg, [label], ["proxy"]) if with_accuracy else None)


def estimate_seconds(spec: TrialSpec, *, startup_s: float = 300.0, out_tok_s: float | None = None,
                     acc_s_per_q: float = 1.0) -> float:
    """Rough running time of a trial, for budgets and --max-time."""
    w, bp = spec.workload, spec.bench_plan
    rate = out_tok_s or max(200.0, 25.0 * min(bp.concurrency))  # tok/s if nothing measured yet
    per_bench = sum(rung_prompts(bp.num_prompts, bp.prompt_rounds, c) * w.osl / (rate * min(1.0, c / w.concurrency) ** 0.7)
                    for c in bp.concurrency)
    warm = bp.warmup_prompts * w.osl / rate
    per_instance = startup_s + warm + bp.benches_per_server * per_bench + 40  # +stop
    acc = 0.0
    if spec.accuracy:
        nq = sum(q.n for q in spec.accuracy.sets)
        acc = nq * acc_s_per_q * 16 / max(1, spec.accuracy.concurrency) + 60
        if spec.accuracy.logprob_file:  # probes: prompt-only passages + short batched decodes
            probe = 30 + 0.5 * spec.accuracy.logprob_n
            reps = max(len(a.order) for a in spec.arms) if spec.accuracy.logprob_all_instances else 1
            acc += probe * reps
    export = 120.0 if spec.kind == "profile" else 0.0  # trace parsing inside /stop_profile (23-35 s measured)
    return spec.n_instances() * per_instance + acc * len(spec.accuracy.arms if spec.accuracy else []) + export
