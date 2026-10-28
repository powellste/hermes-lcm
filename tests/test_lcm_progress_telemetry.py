"""Red-first verification for LCM-path compression progress telemetry (t_d8329461).

Measured defect on this host: every ``context compression attempt telemetry`` line emitted on the LCM
path (default profile, ``context.engine: lcm``) is the bare seed — ``method: none``, ``chunk_count:
0``, ``chunking: false``, every timing field null — because nothing populated
``compressor._last_compression_telemetry`` on that path, from which the host emitter falls back
(``agent/conversation_compression_telemetry.py``). 99/99 LCM records measured are that seed,
including all nine ``commit_fence_cancelled`` aborts. Consequence: a pass whose provider streamed for
600 s and one whose provider never answered produced the same line.

These tests pin the engine side of the fix (``hermes_lcm/progress_telemetry.py``, wired at
``compaction.py``'s leaf pass loop):

1. A committed leaf pass moves ``chunk_count`` / ``chunks_completed`` / ``leaf_passes``, sets
   ``method`` and sums ``aux_call_duration_ms``; the record carries the host's attempt id, so the
   emitter can own it instead of describing the attempt from its seed.
2. The heartbeat tells the two cases apart: a provider that streams (even with nothing committed yet)
   shows ``last_progress_at_ms`` > 0; a provider that never responds leaves it at the attempt start.
3. The provider probe chains the host's commit-fence progress hook — replacing it would blind the
   ``fence_*`` liveness fields — and is uninstalled when the pass ends.
4. Attempts with no progress notion to report (bypassed session, empty message list) open no record:
   the host keeps emitting its own seed rather than zeros this engine never measured.
5. The record stays content-free.
"""

import importlib
import time

import pytest

try:  # the fix contracts against the host's own seed builder and progress hook
    import agent.context_compressor_telemetry  # noqa: F401
except Exception as exc:  # pragma: no cover - host package absent outside a Hermes checkout
    pytest.skip(
        f"needs the host agent package ({type(exc).__name__}: {exc})",
        allow_module_level=True,
    )

from hermes_lcm.config import LCMConfig  # noqa: E402
from hermes_lcm.engine import LCMEngine  # noqa: E402
from hermes_lcm.tokens import count_messages_tokens  # noqa: E402
from agent.auxiliary_client import AuxiliaryExplicitCancellation  # noqa: E402

CONTEXT_LENGTH = 131_072
SECRET = "TOPSECRET_SUMMARY_TEXT"


def _cfg(tmp_path, **overrides) -> LCMConfig:
    cfg = LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        large_output_externalization_path=str(tmp_path / "externalized"),
    )
    base = {
        "fresh_tail_count": 2,
        "fresh_tail_max_tokens": 12_000,
        "leaf_chunk_tokens": 6_000,
        "context_threshold": 0.75,
        "window_reserve_tokens": 0,
        "max_assembly_tokens": 0,
        "reserve_tokens_floor": 0,
    }
    base.update(overrides)
    for key, value in base.items():
        if hasattr(LCMConfig, key):
            object.__setattr__(cfg, key, value)
    return cfg


@pytest.fixture
def engine(tmp_path):
    eng = LCMEngine(config=_cfg(tmp_path), hermes_home=str(tmp_path / "home"))
    eng.on_session_start(
        "progress-session",
        platform="telegram",
        conversation_id="progress-conv",
        context_length=CONTEXT_LENGTH,
    )
    try:
        yield eng
    finally:
        eng.shutdown()


def _session_blocks(blocks: int = 8, block_chars: int = 8_000) -> list:
    """A session big enough to need several leaf chunks, text-only (tool pairs get guarded)."""
    msgs = [{"role": "system", "content": "worker system prompt " * 40}]
    for i in range(blocks):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append(
            {
                "role": role,
                "content": f"kanban step {i}: " + (f"row {i} value ok\n" * (block_chars // 17)),
            }
        )
    return msgs


def _seed_attempt(engine, attempt_id: str = "attempt-1") -> str:
    """Reproduce the host's pre-dispatch stamp: attempt id + cleared telemetry attributes."""
    engine._compression_telemetry_seed = {
        "attempt_id": attempt_id,
        "session_id": "progress-session",
    }
    engine._last_compression_telemetry = None
    engine._active_compression_telemetry = None
    return attempt_id


def _aux_hook():
    """The thread-local hook the host's stream consumer ticks (``_notify_aux_progress``)."""
    aux = importlib.import_module("agent.auxiliary_client")
    return aux, getattr(getattr(aux, "_aux_progress", None), "hook", None)


def _committing_summary(*_args, **_kwargs):
    """A leaf chunk that summarises successfully (small enough to commit)."""
    return ([{"role": "assistant", "content": "summarized chunk"}], 8_000, SECRET, 1, 0)


def _streaming_summary(*_args, **_kwargs):
    """A provider that streams a frame then stalls: progress observed, nothing committed."""
    _aux, hook = _aux_hook()
    time.sleep(0.05)
    if callable(hook):
        hook()
    raise AuxiliaryExplicitCancellation("provider streamed, then stalled")


def _silent_summary(*_args, **_kwargs):
    """A provider that never answered: the attempt elapses with no response at all."""
    time.sleep(0.05)
    raise AuxiliaryExplicitCancellation("provider never responded")


def _compress_expecting_abort(engine, messages, tokens_before) -> None:
    """Run the pass as the host does when it abandons it: the record must already be truthful."""
    try:
        engine.compress(messages, current_tokens=tokens_before)
    except BaseException:  # noqa: BLE001 - how the abort propagates is the host's business
        pass


def test_f1_committed_leaf_pass_moves_the_engines_counters(engine, monkeypatch):
    """The counters the abort line needs: chunks committed, method, per-chunk duration."""
    messages = _session_blocks()
    tokens_before = count_messages_tokens(messages)
    attempt_id = _seed_attempt(engine)
    monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", _committing_summary)

    engine.compress(messages, current_tokens=tokens_before)

    record = engine._last_compression_telemetry
    assert isinstance(record, dict), "the LCM path still publishes the bare seed"
    assert record["attempt_id"] == attempt_id, "record must belong to the emitting attempt"
    assert record["chunks_completed"] >= 1
    assert record["leaf_passes"] == record["chunks_completed"]
    assert record["chunk_count"] == record["chunks_completed"]
    assert record["chunking"] is True
    assert record["method"] == "llm_summary"
    assert record["aux_call_duration_ms"] is not None
    assert record["aux_call_duration_ms"] >= 0
    assert record["last_progress_at_ms"] is not None


def test_f2_streaming_provider_moves_the_heartbeat_before_any_commit(engine, monkeypatch):
    """Case A: the provider streamed but no chunk finished — 'still summarising', not 'dead'."""
    messages = _session_blocks()
    tokens_before = count_messages_tokens(messages)
    _seed_attempt(engine)
    monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", _streaming_summary)

    _compress_expecting_abort(engine, messages, tokens_before)

    record = engine._last_compression_telemetry
    assert isinstance(record, dict)
    assert record["last_progress_at_ms"] > 0, "a streamed provider response must move the heartbeat"
    assert record["chunks_completed"] == 0, "nothing committed yet: the heartbeat is the only signal"


def test_f2_dead_provider_leaves_the_heartbeat_at_the_attempt_start(engine, monkeypatch):
    """Case B: no response at all — the heartbeat stays frozen at the attempt start."""
    messages = _session_blocks()
    tokens_before = count_messages_tokens(messages)
    _seed_attempt(engine)
    monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", _silent_summary)

    _compress_expecting_abort(engine, messages, tokens_before)

    record = engine._last_compression_telemetry
    assert isinstance(record, dict)
    assert record["last_progress_at_ms"] == 0
    assert record["chunks_completed"] == 0


def test_f2_provider_probe_chains_the_fence_hook_and_is_uninstalled(engine, monkeypatch):
    """The probe must not shadow the host's fence hook, and must restore the thread state."""
    aux, _ = _aux_hook()
    fence_ticks = []
    monkeypatch.setattr(aux._aux_progress, "hook", lambda: fence_ticks.append(time.monotonic()))

    seen = {}

    def _summary(*_args, **_kwargs):
        _aux, hook = _aux_hook()
        seen["hook"] = hook
        if callable(hook):
            hook()  # as the aux stream consumer would, once per provider frame
        return ([{"role": "assistant", "content": "summarized chunk"}], 8_000, SECRET, 1, 0)

    messages = _session_blocks()
    tokens_before = count_messages_tokens(messages)
    _seed_attempt(engine)
    monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", _summary)

    engine.compress(messages, current_tokens=tokens_before)

    assert callable(seen.get("hook")), "no provider probe was installed during the pass"
    assert fence_ticks, "the probe replaced the commit-fence hook instead of chaining it"
    current = _aux_hook()[1]
    assert current is not None and current is not seen["hook"], "probe was left installed"


def test_bypassed_session_opens_no_record(engine, monkeypatch):
    """A session the LCM engine does not manage has no progress notion to publish."""
    engine._session_ignored = True
    engine._session_stateless = True
    messages = _session_blocks()
    _seed_attempt(engine)
    monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", _committing_summary)

    engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert engine._last_compression_telemetry is None


def test_empty_message_list_opens_no_record(engine):
    """Nothing to compact: the host keeps emitting its own seed."""
    _seed_attempt(engine)

    engine.compress([])

    assert engine._last_compression_telemetry is None


def test_record_is_metadata_only(engine, monkeypatch):
    """No transcript or summary text may reach the published record."""
    messages = _session_blocks()
    tokens_before = count_messages_tokens(messages)
    _seed_attempt(engine)
    monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", _committing_summary)

    engine.compress(messages, current_tokens=tokens_before)

    record = engine._last_compression_telemetry
    assert isinstance(record, dict)
    for key in ("chunk_count", "chunks_completed", "leaf_passes", "last_progress_at_ms",
                "aux_call_duration_ms"):
        assert key in record, f"{key} missing from the published record"
    for value in record.values():
        assert value is None or isinstance(value, (bool, int, float, str)), (
            f"record carries a non-metadata value: {type(value).__name__}"
        )
    strings = " ".join(v for v in record.values() if isinstance(v, str))
    for leaked in (SECRET, "row 3 value ok", "kanban step", "worker system prompt"):
        assert leaked not in strings, f"record leaked transcript text: {leaked}"
