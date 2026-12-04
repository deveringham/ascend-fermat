"""Wire a Coordinator from a config: store, allowlist, proposer, LLM provider, KB."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .config import Config
from .kb import KB
from .phases import Coordinator
from .proposers.llm import LLMProposer, LLMSession, reference_material
from .proposers.random import RandomProposer
from .proposers.tpe import TPEProposer
from .space.allowlist import Allowlist
from .state import SessionState, SessionStore, find_unfinished, new_session_id


def make_provider(cfg: Config, allowlist: Allowlist):
    p = cfg.llm.provider
    if p == "anthropic":
        from .llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(cfg.llm)
    if p == "openai_compat":
        from .llm.openai_provider import OpenAICompatProvider

        return OpenAICompatProvider(cfg.llm)
    from .llm.fake_provider import FakeProvider

    return FakeProvider(cfg.llm, allowlist=allowlist, seed=cfg.proposer.seed, script=cfg.llm.fake_script or None)


def open_session(cfg: Config, *, config_text: str, code_root: Path, data_root: Path, executor, harvest: dict,
                 session_id: str | None = None, new: bool = False, provider=None,
                 crash_hook: Callable[[str], None] | None = None, log: Callable[[str], None] = print,
                 trial_python: str | None = None) -> Coordinator:
    """Resume `session_id`, or the latest unfinished session of this name (unless new), or create one."""
    runs = data_root / cfg.session.data_root
    allow = Allowlist.load(code_root / "space" / "allowlist.toml")
    if session_id is None and not new:
        session_id = find_unfinished(runs, cfg.session.name)
    if session_id is not None:
        store = SessionStore(runs / session_id)
        state = store.load_state()
        log(f"resuming {session_id} (phase {state.phase}, cycle {state.cycle})")
    else:
        session_id = new_session_id(cfg.session.name, executor.now())
        store = SessionStore(runs / session_id)
        state = SessionState(session_id=session_id, name=cfg.session.name)
        state.budgets.wall_start = executor.now()
        store.create(state, config_text, allow.hash)
        log(f"new session {session_id}")
    allow.apply_harvest(harvest)

    kind = cfg.proposer.kind
    session = None
    reference = ""
    if kind == "llm":
        prov = provider or make_provider(cfg, allow)
        session = LLMSession(prov, store=store, state=state, cfg=cfg, save_state=lambda: store.save_state(state))
        reference = reference_material(allowlist=allow, harvest=harvest,
                                       notes_path=code_root / "knowledge" / "ascend-notes.md", cfg=cfg)
        dctx = {"cfg": cfg, "versions": harvest.get("versions", {}), "stock": None, "stock_accuracy": None,
                "incumbent_measurement": None, "cumulative_gain": 0.0}
        proposer = LLMProposer(session, reference=reference, digest_ctx=dctx, max_chars=cfg.llm.digest_max_chars)
    elif kind == "tpe":
        proposer = TPEProposer(multi_objective=bool(cfg.objective.slo_p99_tpot_ms or cfg.objective.slo_p99_ttft_ms))
    else:
        proposer = RandomProposer()
    coord = Coordinator(cfg, store=store, state=state, executor=executor, allowlist=allow, harvest=harvest,
                        proposer=proposer, llm_session=session, reference=reference,
                        kb=KB(code_root / "kb" / "experiences.jsonl"), crash_hook=crash_hook, log=log,
                        trial_python=trial_python, code_root=code_root)
    if kind == "llm":
        _bind_live_digest(coord, proposer)
    return coord


def _bind_live_digest(coord: Coordinator, proposer: LLMProposer) -> None:
    """The digest context reads live session values (stock, incumbent metrics) at call time."""
    base = dict(proposer.dctx)

    def live() -> dict:
        st = coord.state
        return dict(base, stock=st.stock, incumbent_measurement=st.incumbent_measurement,
                    cumulative_gain=st.cumulative_gain,
                    stock_accuracy={n: s.accuracy for n, s in coord.stock_sets().items()} or None)

    proposer.dctx = live
