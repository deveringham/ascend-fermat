"""fermat CLI (spec §13)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import shlex
import shutil
import sys
import time
from pathlib import Path

from . import config as config_mod
from . import trials as T
from .config import Config, ConfigError
from .executor.anode import AnodeExecutor
from .executor.base import JobHandle, JobRequest
from .models import ConfigDelta, EffectiveConfig, TrialResult
from .state import SessionStore, find_unfinished, new_session_id

DEFAULT_REFERENCE_VENV = "~/moe-reliability-ascend/.venv"
DEFAULT_TRIAL_VENV = "~/fermat-trial-venv"
# triton-ascend is not on PyPI; the reference project's uv.lock installs it from this page, a flat list of wheels
# (find-links format, not a PEP 503 index; checked 2026-12-03).
DEFAULT_FIND_LINKS = "https://mirrors.huaweicloud.com/ascend/repos/pypi/triton-ascend/"
NOISE_ATTEMPTS = 2  # per noise job: one resubmission after infra trouble


# ====================================================================== helpers


def project_root() -> Path:
    p = Path.cwd().resolve()
    for d in [p, *p.parents]:
        if (d / ".anode" / "config").exists():
            return d
    return p


def roots(cfg: Config) -> tuple[Path, Path]:
    """(code root, data root). Local mode inside an anode job: data lives in ANODE_PROJECT_DIR."""
    code = project_root()
    if cfg.node.mode == "local" and os.environ.get("ANODE_PROJECT_DIR"):
        return code, Path(os.environ["ANODE_PROJECT_DIR"])
    return code, code


def load_cfg(path: str, *, check_env: bool = True) -> tuple[Config, str]:
    text = Path(path).read_text()
    try:
        return config_mod.load(path, project_root(), check_env=check_env), text
    except ConfigError as e:
        sys.exit(f"fermat: {e}")


def executor_for(cfg: Config) -> AnodeExecutor:
    code, data = roots(cfg)
    anode = cfg.node.anode if os.path.isabs(cfg.node.anode) else str(code / cfg.node.anode)
    return AnodeExecutor(anode, code_root=code, data_root=data, pool=cfg.node.npus, mode=cfg.node.mode)


def trial_python(cfg: Config) -> str:
    return cfg.node.trial_venv.rstrip("/") + "/bin/python"


def confirm_cost(text: str, yes: bool) -> None:
    print(text)
    if yes:
        return
    if not sys.stdin.isatty():
        sys.exit("fermat: not a terminal; pass --yes to confirm")
    if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
        sys.exit("fermat: aborted")


def session_cost_statement(cfg: Config) -> str:
    b = cfg.budget
    llm = f" and up to ${b.llm_usd:g} of LLM calls" if cfg.proposer.kind == "llm" and cfg.llm.provider != "fake" else ""
    text = (f"This session may use up to {b.npu_hours:g} NPU-hours on devices {cfg.node.npus} "
            f"(at most {cfg.node.max_parallel} at once), up to {b.wall_hours:g} h wall time{llm}.")
    if cfg.patch.enabled:
        from .approval import SANDBOX_NOTE

        text += (f"\nSource patches are enabled: up to {cfg.patch.requests_per_cycle} LLM-written diff(s) per cycle. "
                 + ("Each waits for your approval (`fermat approvals`, `fermat approve`); with nothing else left "
                    f"to do the session waits up to {cfg.patch.approval_wait_hours:g} h for you. "
                    if cfg.patch.require_approval else
                    "WARNING: patch.require_approval = false: LLM-written code will run WITHOUT your review. ")
                 + SANDBOX_NOTE)
    return text


def check_startup_budget(cfg: Config) -> None:
    """Refuse a session that would stop before its first trial: before anything is measured, the baseline
    and the FINALIZE reserve are estimated from conservative priors and must fit in budget.npu_hours."""
    base, final = (s / 3600 for s in T.startup_npu_seconds(cfg))
    if base + final >= cfg.budget.npu_hours:
        sys.exit(f"fermat: budget.npu_hours = {cfg.budget.npu_hours:g} does not cover the prior estimates of the "
                 f"baseline ({base:.2f}) plus the FINALIZE reserve ({final:.2f}); the session would stop before "
                 f"its first trial. Raise it above {base + final:.2f} (estimates shrink once the baseline is "
                 f"measured).")


def wait_job(ex: AnodeExecutor, name: str, poll: float) -> object:
    while True:
        st = ex.status(JobHandle(name=name))
        if st is not None and st.finished:
            return st
        time.sleep(poll)


def harvest_path(cfg: Config) -> Path:
    return roots(cfg)[1] / cfg.session.data_root / "harvest" / "harvest.json"


def run_harvest(cfg: Config, *, extra_models: list[str] | None = None) -> dict:
    ex = executor_for(cfg)
    rel = f"{cfg.session.data_root}/harvest/harvest.json"
    models = [cfg.model.path] + [m for m in (extra_models or []) if m != cfg.model.path]
    argv = [trial_python(cfg), "-m", "fermat_node.harvest", rel]
    for m in models:
        argv += ["--model", m]
    name = f"{cfg.session.name}-harvest-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}"
    print(f"harvest: submitting {name} (no NPUs)")
    ex.submit(JobRequest(name=name, argv=argv, npus_any=0, max_time_s=1800, port=False, snapshot=True))
    st = wait_job(ex, name, 10)
    if st.state != "done":
        print(ex.log_tail(JobHandle(name=name), 60))
        sys.exit(f"fermat: harvest job ended in state {st.state} (exit {st.exit})")
    ex.fetch(JobHandle(name=name), f"{cfg.session.data_root}/harvest")
    return json.loads(harvest_path(cfg).read_text())


def get_harvest(cfg: Config, *, refresh: bool = False) -> dict:
    p = harvest_path(cfg)
    if p.exists() and not refresh:
        h = json.loads(p.read_text())
        if cfg.model.path in (h.get("models") or {}):
            return h
        print("harvest.json lacks this model's facts; re-running the harvest")
        return run_harvest(cfg, extra_models=list((h.get("models") or {}).keys()))
    return run_harvest(cfg)


# ====================================================================== commands


def cmd_init(a) -> int:
    root = project_root()
    if not (root / ".anode" / "config").exists():
        print("fermat: no .anode/config here; run `tools/ascend-node/bin/anode init` first", file=sys.stderr)
        return 1
    dst = root / (a.output or "fermat.toml")
    if dst.exists() and not a.force:
        print(f"fermat: {dst} exists (use --force)", file=sys.stderr)
        return 1
    shutil.copy(root / "fermat.toml.example", dst)
    print(f"wrote {dst}; edit [session], [model] and [budget], then run `fermat doctor -c {dst.name}`")
    return 0


def _check(ok: bool | None, label: str, detail: str = "") -> bool:
    tag = {True: "ok   ", False: "FAIL ", None: "warn "}[ok]
    print(f"  {tag} {label}" + (f": {detail}" if detail else ""))
    return ok is not False


def cmd_doctor(a) -> int:
    cfg, _ = load_cfg(a.config, check_env=not a.no_llm)
    code, data = roots(cfg)
    ex = executor_for(cfg)
    good = True
    print("local:")
    anode = Path(ex.anode)
    good &= _check(anode.exists(), "anode", str(anode))
    if anode.exists():
        v = ex._call(["version"], ok_codes=(0,), retry=False).stdout.strip()
        ver = tuple(int(x) for x in v.split()[-1].split(".")[:3]) if v else (0,)
        good &= _check(ver >= (0, 2, 0), "anode >= 0.2.0", v)
        p = ex._call(["doctor"], ok_codes=tuple(range(256)), timeout=300)
        good &= _check(p.returncode == 0, "anode doctor", "passes" if p.returncode == 0 else p.stdout[-600:])
        acfg = ex.config()
        venv = acfg.get("venv", "")
        good &= _check(_same_path(venv, cfg.node.trial_venv), "anode venv key matches node.trial_venv",
                       f"anode venv = {venv!r}, trial_venv = {cfg.node.trial_venv!r}")
    for sub in DATA_DIRS:
        good &= _check(*_manifest_ok(code / "data" / sub))
    good &= _check(*_exclude_ok(code, cfg))
    if cfg.patch.enabled:
        good &= _check(*_mirror_ok(cfg))
    print("node:")
    probe = ("import importlib.metadata as m, os, sys\n"
             "v = {}\n"
             "for d in ('vllm', 'vllm-ascend', 'torch-npu'):\n"
             "    try: v[d] = m.version(d)\n"
             "    except Exception as e: v[d] = None\n"
             "p = os.path.expanduser(sys.argv[1])\n"
             "print('FERMAT_PROBE ' + repr((v, os.path.exists(os.path.join(p, 'config.json')), sys.version.split()[0])))\n")
    p = ex.run_foreground([trial_python(cfg), "-c", probe, cfg.model.path], timeout=300)
    line = next((x for x in p.stdout.splitlines() if x.startswith("FERMAT_PROBE ")), None)
    if line is None:
        good &= _check(False, "trial venv python", (p.stdout + p.stderr)[-600:])
    else:
        import ast

        vers, has_cfg, pyver = ast.literal_eval(line.split(" ", 1)[1])
        good &= _check(bool(vers.get("vllm") and vers.get("vllm-ascend")), "trial venv has vllm and vllm-ascend",
                       f"{trial_python(cfg)}: {vers}, python {pyver}")
        good &= _check(has_cfg, "model path has config.json", cfg.model.path)
    if not a.no_llm and cfg.proposer.kind == "llm":
        print("llm:")
        good &= _check(*_llm_ok(cfg))
    print("all checks passed" if good else "some checks FAILED")
    return 0 if good else 1


def _mirror_ok(cfg: Config) -> tuple[bool, str, str]:
    """Stage B needs a verified source mirror of the installed versions (spec 2 §8)."""
    from .source import find_mirror

    label = "source mirror for patches"
    hp = harvest_path(cfg)
    if not hp.exists():
        return False, label, f"no harvest at {hp} (run `fermat harvest`, then `fermat source sync`)"
    versions = json.loads(hp.read_text()).get("versions") or {}
    m = find_mirror(roots(cfg)[1] / cfg.session.data_root / "source", versions)
    if m is None:
        return False, label, f"none for vllm {versions.get('vllm')} / vllm_ascend {versions.get('vllm_ascend')} " \
                             "(run `fermat source sync`)"
    return True, label, f"{m.root} ({len(m.files('vllm'))} + {len(m.files('vllm_ascend'))} files)"


def _same_path(a: str, b: str) -> bool:
    def norm(x: str) -> str:
        x = x.strip().rstrip("/")
        return x.replace("$HOME", "~").replace(os.path.expanduser("~"), "~")
    return norm(a) == norm(b)


DATA_DIRS = ("gsm8k", "hellaswag", "passages")  # vendored accuracy data (§11.3)


def _manifest_ok(d: Path) -> tuple[bool, str, str]:
    m = d / "MANIFEST"
    label = f"data/{d.name} checksums"
    if not m.exists():
        return False, label, "MANIFEST missing"
    bad = []
    for line in m.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        sha, name = line.split()
        f = d / name
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            bad.append(name)
    return (not bad), label, ("mismatch: " + ", ".join(bad)) if bad else "match"


def _exclude_ok(code: Path, cfg: Config) -> tuple[bool, str, str]:
    p = code / ".anode" / "exclude"
    if not p.exists():
        return False, ".anode/exclude", "missing"
    pats = [x.strip() for x in p.read_text().splitlines() if x.strip() and not x.startswith("#")]
    dr = cfg.session.data_root.strip("/")
    has_runs = any(x.strip("/") == dr for x in pats)
    has_raw = any(x.strip("/") == "raw" for x in pats)  # profiler traces live only on the node (spec 2 §6.1)
    outbox_excluded = any(".fermat-outbox" in x for x in pats)
    ok = has_runs and has_raw and not outbox_excluded
    return ok, ".anode/exclude", (f"/{dr}/ excluded: {has_runs}; /raw/ excluded: {has_raw}; .fermat-outbox "
                                  f"excluded: {outbox_excluded} (must be: yes / yes / no)")


def _llm_ok(cfg: Config) -> tuple[bool, str, str]:
    from pydantic import BaseModel

    from .session import make_provider
    from .space.allowlist import Allowlist

    class Ping(BaseModel):
        ok: bool

    try:
        prov = make_provider(cfg, Allowlist.load(project_root() / "space" / "allowlist.toml"))
        r = prov.generate_structured(role="doctor", system="Reply with the requested JSON.",
                                     user='Return {"ok": true}.', schema=Ping, max_output_tokens=2000,
                                     effort="low" if cfg.llm.provider == "anthropic" else None)
        return bool(r.parsed.ok), f"{cfg.llm.provider} structured call", f"model {r.model}, ${r.cost_usd:.4f}"
    except Exception as e:  # report, do not crash doctor
        return False, f"{cfg.llm.provider} structured call", f"{type(e).__name__}: {e}"


def cmd_setup_venv(a) -> int:
    cfg, _ = load_cfg(a.config, check_env=False)
    ref, new = a.reference, (a.target or cfg.node.trial_venv)
    a.find_links = a.find_links or [DEFAULT_FIND_LINKS]
    if _same_path(ref, new):
        # 2026-12-03: with node.trial_venv still on the read-only fallback, this used to run `uv venv` on the
        # reference venv itself (uv refused, as it already existed). Never write to the reference.
        sys.exit(f"fermat: the target venv {new} is the reference venv; pass --target (e.g. "
                 f"{DEFAULT_TRIAL_VENV}) or set node.trial_venv to a new path")
    ex = executor_for(cfg)
    out = f"{cfg.session.data_root}/setup-venv"
    idx = " ".join(f"--find-links {shlex.quote(u)}" for u in a.find_links)
    # Fixed script; only config paths (validated by the user, not by a proposer) are interpolated, quoted.
    script = (f"set -e; REF={shlex.quote(ref)}; NEW={shlex.quote(new)}; "
              'REF="${REF/#\\~/$HOME}"; NEW="${NEW/#\\~/$HOME}"; '
              f'mkdir -p "$ANODE_PROJECT_DIR/{out}"; F="$ANODE_PROJECT_DIR/{out}/freeze.txt"; '
              # A freeze lists every package: install exactly those pins (--no-deps; the reference venv may
              # hold pins its own metadata calls inconsistent, e.g. contourpy 1.4.0 with numpy 1.26.4), and
              # leave out the reference project's own editable/local packages.
              'uv pip freeze --python "$REF/bin/python" | grep -v -e "^-e " -e " @ file:" > "$F"; '
              'PY=$("$REF/bin/python" -c "import sys; print(sys.version.split()[0])"); '
              # Re-runs may replace only a venv this command made (marker written right after creation).
              'if [ -e "$NEW" ] && [ ! -f "$NEW/.fermat-setup-venv" ]; then '
              'echo "fermat: $NEW exists and was not made by fermat setup-venv; not touching it" >&2; exit 3; fi; '
              'uv venv --clear --python "$PY" "$NEW"; touch "$NEW/.fermat-setup-venv"; '
              f'uv pip install --python "$NEW/bin/python" --no-deps {idx} -r "$F"; '
              # Distributions that install the same files (triton and triton-ascend both write triton/): the
              # install order decides which copy survives. Reinstall the reference's winners last, then check.
              'SITE() { "$1/bin/python" -c "import sysconfig; print(sysconfig.get_paths()[\'purelib\'])"; }; '
              'OV="$ANODE_CODE_DIR/src/fermat_node/venv_overlap.py"; '
              'W=$("$NEW/bin/python" "$OV" winners "$(SITE "$REF")" "$(SITE "$NEW")"); '
              f'if [ -n "$W" ]; then echo "reinstalling last: $W"; '
              f'uv pip install --python "$NEW/bin/python" --no-deps --reinstall {idx} $W; fi; '
              '"$NEW/bin/python" "$OV" check "$(SITE "$REF")" "$(SITE "$NEW")"; '
              '"$NEW/bin/python" -c "import vllm, vllm_ascend; print(\'ok\', vllm.__version__)"')
    confirm_cost(f"setup-venv runs one CPU-only anode job (no NPUs) that creates {new} from a freeze of {ref}.",
                 a.yes)
    name = f"{cfg.session.name}-setup-venv-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}"
    ex.submit(JobRequest(name=name, argv=["bash", "-c", script], npus_any=0, max_time_s=7200, port=False,
                         snapshot=True, src_on_path=False))
    st = wait_job(ex, name, 20)
    print(ex.log_tail(JobHandle(name=name), 40))
    if st.state != "done":
        print(f"fermat: setup-venv failed (state {st.state}, exit {st.exit}).\n"
              f"Fallback (spec §9.5): set node.trial_venv = \"{DEFAULT_REFERENCE_VENV}\" (used read-only) and "
              f"venv = {DEFAULT_REFERENCE_VENV} in .anode/config.")
        return 1
    print(f"created {new}. Set node.trial_venv = \"{new}\" in the configs and `venv = {new}` in .anode/config "
          f"so vendor custom operators are found.")
    return 0


def cmd_harvest(a) -> int:
    cfg, _ = load_cfg(a.config, check_env=False)
    h = run_harvest(cfg, extra_models=a.model)
    from .space.allowlist import Allowlist

    allow = Allowlist.load(project_root() / "space" / "allowlist.toml")
    warns = allow.apply_harvest(h)
    print(f"harvest: versions {h.get('versions')}")
    print(f"harvest: errors {sorted(h.get('errors') or {}) or 'none'}")
    for e in allow.entries.values():
        print(f"  {'MISSING' if e.disabled else 'ok     '} {e.name} [{e.status}]")
    return 1 if warns else 0


def _manual_patches(cfg: Config, harvest: dict, specs: list[str]) -> tuple[list, list[str]]:
    """`--patch REPO:FILE` (the user's own diffs): sealed Patch objects with pre-images, or gate reasons.
    The same diff gate as a session (spec 2 §15) applies; approval does not, as the user runs the trial."""
    from .models import Patch
    from .source import find_mirror
    from .space.patches import PatchPolicy, gate_patch

    if not specs:
        return [], []
    mirror = find_mirror(roots(cfg)[1] / cfg.session.data_root / "source", harvest.get("versions"))
    if mirror is None:
        return [], ["no verified source mirror for the harvested versions (run `fermat source sync`)"]
    policy = PatchPolicy.load(project_root() / "space" / "patch_policy.toml")
    out, reasons = [], []
    for spec in specs:
        repo, _, path = spec.partition(":")
        if repo not in ("vllm", "vllm_ascend") or not path:
            return [], [f"--patch {spec}: expected vllm:FILE or vllm_ascend:FILE"]
        p = Patch(repo=repo, base_version=mirror.versions[repo], diff=Path(path).read_text(), origin="specialist")
        p = p.sealed()
        g = gate_patch(p, out, mirror, policy)
        reasons += [f"patch {Path(path).name}: {r}" for r in g.reasons]
        out.append(p.model_copy(update={"preimages": g.preimages}))
    return out, reasons


def _manual_change(cfg: Config, change: str, patches: list[str] | None = None):
    """Gate and feasibility-check a `--change` delta (same rules as a session); exit on rejection."""
    from .space.allowlist import Allowlist, coerce_enum_types, gate, materialize
    from .space.feasibility import check

    allow = Allowlist.load(project_root() / "space" / "allowlist.toml")
    harvest = get_harvest(cfg)
    allow.apply_harvest(harvest)
    delta = coerce_enum_types(ConfigDelta.model_validate(json.loads(change or "{}")), allow)
    pl, preasons = _manual_patches(cfg, harvest, patches or [])
    if preasons:
        sys.exit("fermat: patch rejected:\n  " + "\n  ".join(preasons))
    delta = delta.model_copy(update={"patches": pl})
    eff = materialize(delta)
    reasons, _lossy = gate(eff, allow, policy=cfg.accuracy.policy)
    mf = harvest["models"][cfg.model.path]
    f = check(eff, model_cfg=mf["config"], weights_bytes=mf["safetensors_bytes"], isl=cfg.workload.isl,
              osl=cfg.workload.osl, concurrency=cfg.workload.concurrency, default_tp=cfg.workload.tp,
              n_npus=len(cfg.node.npu_list))
    if reasons or not f.feasible:
        sys.exit("fermat: change rejected:\n  " + "\n  ".join(reasons + f.reasons))
    return delta, eff


def _run_manual(cfg: Config, sid: str, spec, yes: bool, what: str) -> TrialResult | None:
    """Submit one manual trial job, wait for it, and return its result (None: no result.json)."""
    est = T.estimate_seconds(spec)
    confirm_cost(f"This {what} uses {spec.devices()} NPU(s) from {cfg.node.npus} for about {est / 60:.0f} min "
                 f"(--max-time {max(900, 2 * est) / 60:.0f} min).", yes)
    code, data = roots(cfg)
    store = SessionStore(data / cfg.session.data_root / sid)
    store.root.mkdir(parents=True, exist_ok=True)
    ex = executor_for(cfg)
    rel = T.outbox_rel(spec)
    (code / rel).parent.mkdir(exist_ok=True)
    (code / rel).write_text(spec.model_dump_json(indent=1))
    name = f"{sid}-{spec.trial_id}"
    ex.submit(JobRequest(name=name, argv=[trial_python(cfg), "-m", "fermat_node.trial", rel],
                         npus_any=spec.devices(), max_time_s=int(max(900, 2 * est))))
    print(f"submitted {name}; waiting (Ctrl-C leaves it running; `anode stop {name}` stops it)")
    st = wait_job(ex, name, cfg.node.poll_seconds)
    p = ex.fetch(JobHandle(name=name), spec.output_dir) / "result.json"
    (code / rel).unlink(missing_ok=True)
    if not p.exists():
        print(f"fermat: no result (anode state {st.state}, exit {st.exit})", file=sys.stderr)
        print(ex.log_tail(JobHandle(name=name), 60))
        return None
    return TrialResult.model_validate_json(p.read_text())


def cmd_trial(a) -> int:
    cfg, _ = load_cfg(a.config, check_env=False)
    delta, eff = _manual_change(cfg, a.change, a.patch)
    sid = new_session_id(f"{cfg.session.name}-manual")
    spec = T.manual_spec(cfg, sid, "t0001", a.kind, "stock" if delta.is_empty() else "manual", eff,
                         with_accuracy=a.accuracy)
    r = _run_manual(cfg, sid, spec, a.yes, "trial")
    if r is None:
        return 1
    _print_result(r)
    return 0 if r.status == "ok" else 1


def cmd_profile(a) -> int:
    """One manual profile trial (spec 2 §14.1): prints the summary and writes it to
    runs/<name>-profile.json. Its bench numbers are never measurements."""
    from fermat_node.profile import render

    cfg, _ = load_cfg(a.config, check_env=False)
    delta, eff = _manual_change(cfg, a.change)
    sid = new_session_id(f"{cfg.session.name}-profile")
    label = "stock" if delta.is_empty() else "manual"
    spec = T.profile_spec(cfg, sid, "t0001", label, eff)
    r = _run_manual(cfg, sid, spec, a.yes, "profile trial")
    if r is None:
        return 1
    _print_result(r)
    s = r.profile_summary or {}
    if not s.get("top_ops"):
        print("fermat: the profile trial gave no summary: " + "; ".join(s.get("warnings") or ["none returned"]),
              file=sys.stderr)
        return 1
    out = roots(cfg)[1] / cfg.session.data_root / f"{cfg.session.name}-profile.json"
    out.write_text(json.dumps({"session": sid, "config": label, "change": json.loads(a.change or "{}"),
                               "raw": f"raw/{sid}/{spec.trial_id}/", "summary": s}, indent=1))
    print(render(s, n=25))
    print(f"coverage {s.get('coverage', 0):.1%}, graph share {s.get('graph_share') or 0:.1%}; wrote {out}")
    for w in s.get("warnings", []):
        print(f"warning: {w}")
    return 0 if r.status == "ok" else 1


def _print_result(r: TrialResult) -> None:
    print(f"trial {r.trial_id}: {r.status} on devices {r.devices} (foreign processes: {r.foreign_processes_seen})")
    for a in r.arms:
        line = f"  arm {a.arm}: {a.status} startup {a.startup_s}"
        if a.failure_hint:
            line += f" hint {a.failure_hint}"
        if a.accuracy:
            line += " accuracy " + ", ".join(f"{k} {v.accuracy:.1f}%" for k, v in a.accuracy.sets.items())
            line += f" (api {a.accuracy.api}, degenerate {a.accuracy.degenerate})"
        print(line)
        if a.overlay:  # spec 2 §9.3: which processes imported the patched copy
            ev = a.overlay.get("evidence") or {}
            for pkg, rows in (ev.get("markers") or {}).items():
                print(f"    overlay {pkg}: {len(rows)} import(s) by pid(s) {sorted({r['pid'] for r in rows})}, "
                      f"all from the overlay: {all(r['overlay'] for r in rows)}")
            for pkg, paths in (ev.get("maps") or {}).items():
                print(f"    overlay {pkg}: compiled extensions mapped: {paths[:4]}")
            for prob in ev.get("problems") or []:
                print(f"    overlay problem: {prob}")
    for b in r.benches:
        print(f"  bench {b.arm}#{b.server_instance}: out {b.output_throughput:.1f} tok/s, "
              f"p99 TPOT {b.p99_tpot_ms:.1f} ms, p99 TTFT {b.p99_ttft_ms:.1f} ms, {b.completed} ok / {b.failed} failed")


def cmd_noise(a) -> int:
    import math
    from statistics import mean

    from .measure.stats import cv, log_ss, metric_value

    cfg, _ = load_cfg(a.config, check_env=False)
    code, data = roots(cfg)
    sid = new_session_id(f"{cfg.session.name}-noise")
    ex = executor_for(cfg)
    specs = [T.noise_spec(cfg, sid, f"t{i + 1:04d}", EffectiveConfig()) for i in range(a.jobs)]
    est = T.estimate_seconds(specs[0])
    confirm_cost(f"The noise study runs {a.jobs} job(s) of ~{est / 60:.0f} min on 1 NPU each "
                 f"(~{a.jobs * est / 3600:.1f} NPU-hours), {a.gap_hours:g} h apart.", a.yes)
    results = []
    for i, spec in enumerate(specs):
        if i:
            print(f"waiting {a.gap_hours:g} h before job {i + 1}")
            time.sleep(a.gap_hours * 3600)
        for attempt in range(NOISE_ATTEMPTS):
            if attempt:
                spec = T.retry_spec(spec)
            rel = T.outbox_rel(spec)
            (code / rel).parent.mkdir(exist_ok=True)
            (code / rel).write_text(spec.model_dump_json(indent=1))
            name = f"{sid}-{spec.trial_id}" + (f"-r{attempt}" if attempt else "")
            ex.submit(JobRequest(name=name, argv=[trial_python(cfg), "-m", "fermat_node.trial", rel],
                                 npus_any=spec.devices(), max_time_s=int(max(900, 2 * est))))
            st = wait_job(ex, name, cfg.node.poll_seconds)
            p = ex.fetch(JobHandle(name=name), spec.output_dir) / "result.json"
            (code / rel).unlink(missing_ok=True)
            r = TrialResult.model_validate_json(p.read_text()) if p.exists() else None
            if r is not None and r.attempt != attempt:
                r = None  # an earlier attempt's file
            if r is not None and r.status == "ok" and r.complete:
                break
            # Infra trouble (devices taken by a colleague, lost job) or a stock server that failed:
            # partial data from a disturbed job would bias the CVs, so it is never used.
            why = (r.infra_reason or f"status {r.status}") if r is not None else f"no result (state {st.state})"
            print(f"noise job {name}: {why}" + ("; resubmitting" if attempt + 1 < NOISE_ATTEMPTS else ""))
        else:
            sys.exit(f"fermat: noise job {spec.trial_id} failed {NOISE_ATTEMPTS} times; no noise.json written")
        _print_result(r)
        results.append(r)
    metric = cfg.objective.primary
    within, inst_means, job_means = [], [], []
    for r in results:
        by: dict[int, list[float]] = {}
        for b in r.benches:
            by.setdefault(b.server_instance, []).append(metric_value(b, metric, cfg.workload.tp))
        within += [cv(v) for v in by.values()]
        ims = [mean(v) for v in by.values()]
        inst_means.append(ims)
        job_means.append(mean(ims))
    between_inst = mean(cv(x) for x in inst_means) if inst_means else 0.0
    pooled = [log_ss(x) for x in inst_means]  # §11.4: the confirm CI's prior, pooled over jobs
    pool_df = sum(d for _, d in pooled)
    inst_cv = math.sqrt(sum(s for s, _ in pooled) / pool_df) if pool_df else 0.0
    doc = {"metric": metric, "jobs": len(results), "cv_within_instance": mean(within) if within else 0.0,
           "cv_between_instance": between_inst, "cv_between_jobs": cv(job_means),
           "recommended_min_gain": max(0.02, 2 * between_inst),
           "instance_cv": inst_cv, "instance_cv_df": pool_df,
           "foreign_processes_seen": [r.foreign_processes_seen for r in results],
           "npus_start": [r.npus_start for r in results], "session": sid}
    out = data / cfg.session.data_root / f"{cfg.session.name}-noise.json"
    out.write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k not in ("npus_start",)}, indent=1))
    print(f"wrote {out}; set measure.min_gain >= {doc['recommended_min_gain']:.3f} and "
          f"measure.instance_cv_prior = {math.ceil(inst_cv * 1e4) / 1e4:.4f} (instance_cv_prior_df <= {pool_df})")
    return 0


def cmd_aa(a) -> int:
    """A/A screening batches (spec 2 §5.3): every trial of a batch is stock; measures the screen noise band and
    any bias between control and candidate devices or positions."""
    from .measure.stats import aa_summary, metric_value

    cfg, _ = load_cfg(a.config, check_env=False)
    code, data = roots(cfg)
    sid = new_session_id(f"{cfg.session.name}-aa")
    ex = executor_for(cfg)
    width = max(2, cfg.node.max_parallel)
    est = T.estimate_seconds(T.screen_spec(cfg, sid, "t0000", "stock", EffectiveConfig()))
    confirm_cost(f"The A/A study runs {a.batches} batch(es) of {width} parallel stock screens of ~{est / 60:.0f} min "
                 f"on 1 NPU each (~{a.batches * width * est / 3600:.1f} NPU-hours).", a.yes)
    batches, n = [], 0
    for bi in range(a.batches):
        for attempt in range(NOISE_ATTEMPTS):
            specs = []
            for pos in range(width):
                n += 1
                spec = T.screen_spec(cfg, sid, f"t{n:04d}", "control" if pos == 0 else f"aa{pos}", EffectiveConfig())
                specs.append(spec)
                rel = T.outbox_rel(spec)
                (code / rel).parent.mkdir(exist_ok=True)
                (code / rel).write_text(spec.model_dump_json(indent=1))
                ex.submit(JobRequest(name=f"{sid}-{spec.trial_id}", argv=[trial_python(cfg), "-m", "fermat_node.trial",
                                                                          rel],
                                     npus_any=spec.devices(), max_time_s=int(max(900, 2 * est))))
            rows, ok = [], True
            for pos, spec in enumerate(specs):
                name = f"{sid}-{spec.trial_id}"
                wait_job(ex, name, cfg.node.poll_seconds)
                p = ex.fetch(JobHandle(name=name), spec.output_dir) / "result.json"
                (code / T.outbox_rel(spec)).unlink(missing_ok=True)
                r = TrialResult.model_validate_json(p.read_text()) if p.exists() else None
                if r is None or r.status != "ok" or not r.benches:
                    ok = False
                    print(f"A/A trial {name}: " + ((r.infra_reason or f"status {r.status}") if r else "no result"))
                    continue
                vals = [metric_value(b, cfg.objective.primary, 1) for b in r.benches]
                rows.append({"position": pos, "device": (r.devices or [None])[0], "value": sum(vals) / len(vals),
                             "trial": spec.trial_id})
            if ok:
                batches.append(rows)
                print(f"batch {bi + 1}: " + ", ".join(f"pos {x['position']} dev {x['device']} {x['value']:.1f}"
                                                     for x in rows))
                break
            print(f"batch {bi + 1} disturbed; " + ("re-running" if attempt + 1 < NOISE_ATTEMPTS else "dropped"))
    if not batches:
        sys.exit("fermat: no undisturbed A/A batch; no aa.json written")
    doc = dict(aa_summary(batches), metric=cfg.objective.primary, batches=batches, session=sid,
               recommended_screen_advance_threshold=0.0)
    doc["recommended_screen_advance_threshold"] = doc["p95_abs_gain"]
    out = data / cfg.session.data_root / f"{cfg.session.name}-aa.json"
    out.write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k not in ("gains", "batches")}, indent=1))
    print(f"wrote {out}; set measure.screen_advance_threshold >= {doc['p95_abs_gain']:.3f}")
    biased = {k: v for k, v in {**{f"position {k}": v for k, v in doc["mean_by_position"].items()},
                                **{f"device {k}": v for k, v in doc["mean_by_device"].items()}}.items()
              if abs(v) > 0.01}
    if biased:
        print("warning: mean A/A bias above 1%: " + ", ".join(f"{k} {v:+.2%}" for k, v in biased.items()))
    return 0


def _coordinator(a, cfg: Config, text: str, *, session_id: str | None, new: bool):
    from .session import open_session

    code, data = roots(cfg)
    harvest = get_harvest(cfg)
    return open_session(cfg, config_text=text, code_root=code, data_root=data, executor=executor_for(cfg),
                        harvest=harvest, session_id=session_id, new=new, trial_python=trial_python(cfg))


def _noise_warning(cfg: Config) -> None:
    p = roots(cfg)[1] / cfg.session.data_root / f"{cfg.session.name}-noise.json"
    if p.exists():
        doc = json.loads(p.read_text())
        rec = doc.get("recommended_min_gain", 0)
        if cfg.measure.min_gain < rec:
            print(f"warning: measure.min_gain {cfg.measure.min_gain} is below the noise study's "
                  f"recommendation {rec:.3f} ({p.name})")
        icv = doc.get("instance_cv", 0)
        # Recommendations printed before 2026-12-04 were rounded to 4 places, not up: allow half a unit.
        if cfg.measure.instance_cv_prior < icv - 0.5e-4:
            print(f"warning: measure.instance_cv_prior {cfg.measure.instance_cv_prior} is below the noise "
                  f"study's between-instance CV {icv:.4f} ({p.name}); confirm CIs will start too narrow")
    else:
        print("warning: no noise study for this target (`fermat noise`); min_gain is unvalidated")
    aa = roots(cfg)[1] / cfg.session.data_root / f"{cfg.session.name}-aa.json"
    if aa.exists():
        band = json.loads(aa.read_text()).get("p95_abs_gain", 0)
        if cfg.measure.screen_advance_threshold < band:
            print(f"warning: measure.screen_advance_threshold {cfg.measure.screen_advance_threshold} is below the "
                  f"A/A screen noise band {band:.3f} ({aa.name}); noise alone will advance candidates")


def cmd_start(a) -> int:
    cfg, text = load_cfg(a.config, check_env=False)
    if a.proposer:
        cfg.proposer.kind = a.proposer
    try:  # the API key is needed only when the effective proposer is the LLM
        config_mod.validate_environment(cfg, project_root(), check_env=True)
    except ConfigError as e:
        sys.exit(f"fermat: {e}")
    if a.sweep:
        cfg.sweep.enabled = True
    if a.profile:
        cfg.profile.enabled = True
    code, data = roots(cfg)
    resuming = None if a.new else find_unfinished(data / cfg.session.data_root, cfg.session.name)
    if not resuming:
        check_startup_budget(cfg)
        _noise_warning(cfg)
        confirm_cost(session_cost_statement(cfg), a.yes)
    coord = _coordinator(a, cfg, text, session_id=resuming, new=a.new)
    st = coord.run()
    print(f"session {st.session_id} done: {st.stop_reason}; report {coord.store.root / 'report.md'}")
    return 0


def _find_session(cfg: Config, sid: str) -> SessionStore:
    store = SessionStore(roots(cfg)[1] / cfg.session.data_root / sid)
    if not store.exists():
        sys.exit(f"fermat: no session {sid} under {store.root.parent}")
    return store


def _session_cfg(sid: str, data_root: str = "runs") -> tuple[Config, str]:
    """Load the frozen config of a session."""
    p = project_root() / data_root / sid / "config.toml"
    if not p.exists():
        sys.exit(f"fermat: no session {sid} (looked for {p})")
    text = p.read_text()
    try:
        return config_mod.load(p, project_root(), check_env=False), text
    except ConfigError as e:
        sys.exit(f"fermat: {e}")


def cmd_resume(a) -> int:
    cfg, text = _session_cfg(a.session, a.data_root)
    config_mod.validate_environment(cfg, project_root(), check_env=True)
    coord = _coordinator(a, cfg, text, session_id=a.session, new=False)
    st = coord.run()
    print(f"session {st.session_id} done: {st.stop_reason}")
    return 0


def cmd_stop(a) -> int:
    cfg, _ = _session_cfg(a.session, a.data_root)
    store = _find_session(cfg, a.session)
    store.request_stop()
    st = store.load_state()
    print(f"stop requested for {a.session}; the coordinator stops running trials and writes the report.")
    if not a.no_kill and st.pending_trials:
        print("pending trials: " + ", ".join(st.pending_trials) + " (stopped by the coordinator on its next poll)")
    return 0


def cmd_status(a) -> int:
    root = project_root()
    data_root = root / a.data_root
    sids = [a.session] if a.session else sorted(p.name for p in data_root.iterdir()
                                                 if (p / "state.json").exists()) if data_root.exists() else []
    if not sids:
        print("no sessions")
        return 0
    for sid in sids if a.session else sids[-5:]:
        store = SessionStore(data_root / sid)
        st = store.load_state()
        b = st.budgets
        print(f"{sid}: phase {st.phase}, cycle {st.cycle}, incumbent {st.incumbent or 'stock'} "
              f"({st.cumulative_gain:+.1%}), NPU-h {b.npu_seconds / 3600:.2f}, LLM ${b.llm_usd:.2f}, "
              f"stop {st.stop_reason or '-'}{' (stop requested)' if store.stop_marker() else ''}")
        if a.session and st.pending_trials:
            cfg, _ = _session_cfg(sid, a.data_root)
            ex = executor_for(cfg)
            for tid in st.pending_trials:
                rec = store.load_trial(tid)
                js = ex.status(JobHandle(name=rec.job_name)) if rec and rec.job_name else None
                print(f"  {tid} {rec.spec.kind if rec else '?'}: {js.state if js else rec.phase if rec else '?'}"
                      f"{' on ' + ','.join(map(str, js.npus)) if js and js.npus else ''}")
    return 0


def cmd_report(a) -> int:
    from .report import write_report
    from .space.allowlist import Allowlist

    cfg, _ = _session_cfg(a.session, a.data_root)
    store = _find_session(cfg, a.session)
    st = store.load_state()
    h = json.loads((store.root / "harvest.json").read_text()) if (store.root / "harvest.json").exists() else {}
    allow = Allowlist.load(project_root() / "space" / "allowlist.toml")
    print(write_report(store, cfg, st, allow, versions=h.get("versions", {})))
    return 0


def cmd_source(a) -> int:
    """`fermat source sync` (spec 2 §8): export the trial venv's vllm / vllm_ascend .py files on the node,
    pull them, and verify every file against its distribution's RECORD."""
    from .source import MirrorError, unpack_and_verify

    cfg, _ = load_cfg(a.config, check_env=False)
    code, data = roots(cfg)
    ex = executor_for(cfg)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    rel = f"{cfg.session.data_root}/source/export-{stamp}"
    name = f"{cfg.session.name}-source-{stamp}"
    print(f"source sync: submitting {name} (no NPUs) for {cfg.node.trial_venv}")
    ex.submit(JobRequest(name=name, argv=[trial_python(cfg), "-m", "fermat_node.source", rel], npus_any=0,
                         max_time_s=1800, port=False, snapshot=True))
    st = wait_job(ex, name, 10)
    if st.state != "done":
        print(ex.log_tail(JobHandle(name=name), 60))
        sys.exit(f"fermat: source export job ended in state {st.state} (exit {st.exit})")
    d = ex.fetch(JobHandle(name=name), rel)
    meta = json.loads((d / "source.json").read_text())
    try:
        dest = unpack_and_verify(d / "source.tar.gz", meta, data / cfg.session.data_root / "source")
    except MirrorError as e:
        sys.exit(f"fermat: source sync failed: {e}")
    shutil.rmtree(d, ignore_errors=True)
    man = json.loads((dest / "mirror.json").read_text())
    for pkg, info in man["packages"].items():
        print(f"  {pkg} {info['version']}: {info['files']} .py files verified against RECORD "
              f"(editable: {info['editable']}, venv and job dir on one filesystem: {info['same_fs_as_job_dir']})")
    print(f"mirror: {dest}")
    return 0


def cmd_approvals(a) -> int:
    """`fermat approvals [SESSION]` (spec 2 §16): pending (or all) approval items with their diffs."""
    from .approval import SANDBOX_NOTE, ApprovalQueue, render

    data_root = project_root() / a.data_root
    sids = [a.session] if a.session else sorted(p.name for p in data_root.iterdir() if (p / "approvals").is_dir()) \
        if data_root.exists() else []
    shown = 0
    for sid in sids:
        for item in ApprovalQueue(data_root / sid).items():
            if a.all or item.state == "pending":
                print(render(item, diffs=not a.brief))
                print()
                shown += 1
    if not shown:
        print("no pending approvals" if not a.all else "no approval items")
        return 0
    print(SANDBOX_NOTE)
    print("Approve with `fermat approve SESSION ID [--note TEXT]`, decline with `fermat decline SESSION ID --note "
          "TEXT` (the note is shown to the planner).")
    return 0


def cmd_decide(a) -> int:
    """`fermat approve` / `fermat decline` (spec 2 §16): records the user, the time and the exact hashes."""
    from .approval import SANDBOX_NOTE, ApprovalQueue, render

    root = project_root() / a.data_root / a.session
    if not root.exists():
        sys.exit(f"fermat: no session {a.session} under {a.data_root}/")
    q = ApprovalQueue(root)
    try:
        item = q.get(a.id)
    except KeyError:
        sys.exit(f"fermat: no approval item {a.id} in {a.session}")
    approve = a.cmd == "approve"
    if approve and not a.yes:
        print(render(item))
        print()
        print(SANDBOX_NOTE)
        confirm_cost(f"Approve {a.id} ({len(item.patches)} patch(es)) to run in trial jobs on the node?", False)
    try:
        item = q.decide(a.id, approve, note=a.note or "")
    except ValueError as e:
        sys.exit(f"fermat: {e}")
    print(f"{item.id} {item.state} by {item.decision.by} at {item.decision.at}; hashes "
          f"{', '.join(h[:12] for h in item.decision.hashes)}")
    return 0


def cmd_export_patch(a) -> int:
    """spec 2 §9.7: a kept patch as a diff against the package's repository layout, plus a Markdown note."""
    from .approval import ApprovalQueue

    cfg, _ = _session_cfg(a.session, a.data_root)
    store = _find_session(cfg, a.session)
    if not re.fullmatch(r"c\d{4,}", a.candidate):
        sys.exit(f"fermat: bad candidate id {a.candidate!r}")
    try:
        r = store.load_candidate(a.candidate)
    except (OSError, ValueError):
        sys.exit(f"fermat: no candidate {a.candidate} in {a.session}")
    if not r.change.patches:
        sys.exit(f"fermat: {a.candidate} carries no source patch")
    if r.decision != "keep" and not a.any:
        sys.exit(f"fermat: {a.candidate} was not kept ({r.decision or r.stage}); pass --any to export it anyway")
    st = store.load_state()
    h = json.loads((store.root / "harvest.json").read_text()) if (store.root / "harvest.json").exists() else {}
    out = project_root() / a.out
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{a.session}-{a.candidate}"
    diff = "".join(_repo_paths(p.diff, p.repo) for p in r.change.patches)
    stem.with_suffix(".diff").write_text(diff)
    item = ApprovalQueue(store.root).get(r.approval) if r.approval else None

    def pct(x):
        return "-" if x is None else f"{x:+.2%}"

    L = [f"# {r.change.title}", "", f"Session `{a.session}`, candidate `{a.candidate}` (decision: {r.decision}; "
         f"{r.decision_reason or ''}).", "", "## Hypothesis", "", r.change.hypothesis, ""]
    if r.specialist:
        L += ["## Rationale", "", str(r.specialist.get("rationale", "")), "",
              f"Expected effect: {r.specialist.get('expected_effect', '')}", "",
              f"Risks: {r.specialist.get('risks', '')}", ""]
    L += ["## Measurements", "", f"- objective: {cfg.objective.primary}; workload isl {cfg.workload.isl}, "
          f"osl {cfg.workload.osl}, concurrency {cfg.workload.concurrency}, tp {cfg.workload.tp}; model "
          f"`{cfg.model.path}`",
          f"- screen gain vs incumbent `{r.change.parent or 'stock'}`: {pct(r.screen_gain)}",
          f"- confirmed gain: {pct(r.gain)}, 95% CI "
          + (f"[{r.ci95[0]:+.2%}, {r.ci95[1]:+.2%}]" if r.ci95 else "-")
          + f" (trial {r.confirm_trial})"]
    fin = st.final or {}
    if fin.get("gain") is not None and a.candidate in st.incumbent_chain:
        ci = fin.get("ci95")
        L.append(f"- FINALIZE (whole incumbent chain {st.incumbent_chain} vs stock): {pct(fin['gain'])}"
                 + (f", 95% CI [{ci[0]:+.2%}, {ci[1]:+.2%}]" if ci else ""))
    acc = r.accuracy_detail or {}
    L += ["", "## Accuracy", "", f"- task {acc.get('task')}: passed {acc.get('task_passed')}, "
          f"delta {r.accuracy_delta_points} points",
          f"- logprob probes: {json.dumps(acc.get('logprob'))}", "", "## Versions", "",
          f"`{json.dumps({k: v for k, v in (h.get('versions') or {}).items() if not k.endswith('_dist')}, sort_keys=True)}`",
          ""]
    for p in r.change.patches:
        L.append(f"- {p.repo} {p.base_version} diff sha256 `{p.sha256}` ({p.origin})"
                 + (f", upstream {p.upstream}" if p.upstream else ""))
    if item and item.decision:
        L.append(f"- approved by {item.decision.by} at {item.decision.at}"
                 + (f": {item.decision.note}" if item.decision.note else ""))
    L += ["", "The diff's paths are relative to the package's repository root (`git apply` there). fermat never "
              "opens pull requests itself.", ""]
    stem.with_suffix(".md").write_text("\n".join(L))
    print(f"{stem.with_suffix('.diff')}\n{stem.with_suffix('.md')}")
    return 0


def _repo_paths(diff: str, repo: str) -> str:
    """Package-relative headers (`--- a/ops/x.py`) -> repository-relative (`--- a/vllm_ascend/ops/x.py`)."""
    out = []
    for line in diff.splitlines(keepends=True):
        for tag in ("--- a/", "+++ b/", "--- ", "+++ "):
            if line.startswith(tag) and not line.startswith(tag + "/dev/null"):
                line = tag + repo + "/" + line[len(tag):]
                break
        out.append(line)
    return "".join(out)


def cmd_kb(a) -> int:
    from .kb import KB

    kb = KB(project_root() / "kb" / "experiences.jsonl")
    if a.kbcmd == "mark-protocol":
        print(f"marked {kb.mark_protocol()} record(s) as protocol 1")
        return 0
    hits = kb.query(model=a.model, family=a.family, limit=a.limit) if (a.model or a.family) else kb.all()[-a.limit:]
    for h in hits:
        print(json.dumps(h, sort_keys=True))
    return 0


# ====================================================================== parser


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fermat", description="Agent harness for LLM-serving optimisation on Ascend")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def with_cfg(p):
        p.add_argument("-c", "--config", default="fermat.toml")
        return p

    p = sub.add_parser("init", help="write fermat.toml from the example")
    p.add_argument("-o", "--output")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init)
    p = with_cfg(sub.add_parser("doctor", help="check the local set-up, the node and the LLM provider"))
    p.add_argument("--no-llm", action="store_true")
    p.set_defaults(fn=cmd_doctor)
    p = with_cfg(sub.add_parser("setup-venv", help="create node.trial_venv from the reference venv (§9.5)"))
    p.add_argument("--reference", default=DEFAULT_REFERENCE_VENV)
    p.add_argument("--target", help="venv to create (default node.trial_venv)")
    p.add_argument("--find-links", action="append", default=None,
                   help=f"additional wheel page (repeatable; default {DEFAULT_FIND_LINKS})")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_setup_venv)
    p = with_cfg(sub.add_parser("harvest", help="dump versions, CLI options and env registries (§10.1)"))
    p.add_argument("--model", action="append", default=[], help="additional model paths")
    p.set_defaults(fn=cmd_harvest)
    p = with_cfg(sub.add_parser("noise", help="noise study of the stock config (§11.1)"))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--gap-hours", type=float, default=1.0)
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_noise)
    p = with_cfg(sub.add_parser("aa", help="A/A screening batches: screen noise band and device bias (spec 2 §5.3)"))
    p.add_argument("--batches", type=int, default=3)
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_aa)
    p = with_cfg(sub.add_parser("trial", help="one manual trial against stock (same gates)"))
    p.add_argument("--kind", choices=["screen", "baseline"], default="screen")
    p.add_argument("--change", default="{}", help='JSON delta, e.g. \'{"server_args": {"max-num-seqs": 128}}\'')
    p.add_argument("--accuracy", action="store_true", help="also run the proxy accuracy set")
    p.add_argument("--patch", action="append", default=[], metavar="REPO:FILE",
                   help="apply a unified diff to vllm or vllm_ascend through the overlay (spec 2 §9.3); repeatable")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_trial)
    p = with_cfg(sub.add_parser("profile", help="one manual profile trial (spec 2 §14.1)"))
    p.add_argument("--change", default="{}", help="JSON delta to profile instead of stock")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_profile)

    p = with_cfg(sub.add_parser("start", help="run a session (foreground; resumable)"))
    p.add_argument("--proposer", choices=["llm", "random", "tpe"])
    p.add_argument("--profile", action="store_true")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--new", action="store_true", help="do not resume an unfinished session of this name")
    p.set_defaults(fn=cmd_start)
    for name, fn in (("resume", cmd_resume), ("stop", cmd_stop), ("report", cmd_report)):
        p = sub.add_parser(name)
        p.add_argument("session")
        p.add_argument("--data-root", default="runs")
        if name == "stop":
            p.add_argument("--no-kill", action="store_true")
        p.set_defaults(fn=fn)
    p = sub.add_parser("status")
    p.add_argument("session", nargs="?")
    p.add_argument("--data-root", default="runs")
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("approvals", help="list pending approvals of LLM-written code (spec 2 §16)")
    p.add_argument("session", nargs="?")
    p.add_argument("--data-root", default="runs")
    p.add_argument("--all", action="store_true", help="include decided items")
    p.add_argument("--brief", action="store_true", help="without the diffs")
    p.set_defaults(fn=cmd_approvals)
    for name in ("approve", "decline"):
        p = sub.add_parser(name, help=f"{name} an approval item (spec 2 §16)")
        p.add_argument("session")
        p.add_argument("id")
        p.add_argument("--note")
        p.add_argument("--data-root", default="runs")
        if name == "approve":
            p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
        else:
            p.set_defaults(yes=True)
        p.set_defaults(fn=cmd_decide, cmd=name)

    p = sub.add_parser("export-patch", help="write a kept patch as a diff plus a note (spec 2 §9.7)")
    p.add_argument("session")
    p.add_argument("candidate")
    p.add_argument("--out", default="patches")
    p.add_argument("--any", action="store_true", help="also export a patch that was not kept")
    p.add_argument("--data-root", default="runs")
    p.set_defaults(fn=cmd_export_patch)

    p = sub.add_parser("source", help="source mirror of the trial venv (spec 2 §8)")
    srcs = p.add_subparsers(dest="srccmd", required=True)
    with_cfg(srcs.add_parser("sync", help="export, pull and verify vllm / vllm_ascend .py files")
             ).set_defaults(fn=cmd_source)

    p = sub.add_parser("kb", help="knowledge base")
    kbs = p.add_subparsers(dest="kbcmd", required=True)
    q = kbs.add_parser("query")
    q.add_argument("--model")
    q.add_argument("--family")
    q.add_argument("--limit", type=int, default=8)
    q.set_defaults(fn=cmd_kb)
    kbs.add_parser("mark-protocol", help="add protocol 1 to records made before 2026-11-25 (spec 2 §5.2)"
                   ).set_defaults(fn=cmd_kb)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

