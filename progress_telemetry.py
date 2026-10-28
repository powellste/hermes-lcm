"""Progress telemetry for the LCM context engine (t_d8329461).

Hermes emits exactly one ``context compression attempt telemetry`` line per compression attempt from
``agent.context_compressor._last_compression_telemetry``
(``agent/conversation_compression_telemetry.py``). On the built-in path the compressor populates that
record and the line answers "is it working": ``chunk_count``, ``method``, aux model, per-phase
timings. With ``context.engine: lcm`` the compressor *is* this engine, nothing wrote that attribute,
and the emitter fell back to the bare seed — ``method: none``, ``chunk_count: 0``, ``chunking:
false``, every timing field null. Measured on this box: 99/99 records from the LCM path are that
bare seed, including all nine ``commit_fence_cancelled`` aborts, so a stalled pass could not be told
from a working one.

This module closes that gap on the engine side, without new host plumbing and without inventing a
second schema:

* the record is opened from the host's own per-attempt seed
  (``CompressionTelemetryMixin._begin_compression_telemetry``), so the committed-record schema is
  whatever the host already publishes;
* it is advanced at the engine's real progress points — a provider response (streamed token) and a
  committed leaf-chunk pass;
* it is stamped with the attempt id the host put on the engine's ``_compression_telemetry_seed``, so
  the emitter only ever uses a record that belongs to the attempt it is emitting (a record left over
  from another attempt is ignored and the host seed is used, as before).

Reading the line:

======================  ==========================================================
``last_progress_at_ms``  0 — no provider response was ever observed (dead provider / never started).
                         >0 — ms past the attempt start at the last observed response.
``chunks_completed``     leaf-chunk passes this attempt committed (0 = nothing finished).
``leaf_passes``          alias of ``chunks_completed`` (the plugin's own pass counter name).
``chunk_count``          mirror of ``chunks_completed``; the host's field, now truthful on this path.
``aux_call_duration_ms`` summed wall-clock ms spent producing the committed chunks' summaries.
======================  ==========================================================

So: heartbeat frozen + ``chunk_count 0`` is a provider that never answered; heartbeat moving with
``chunk_count 0`` is a provider that streams but never finishes a chunk (the LCM stall this card is
about); heartbeat moving with ``chunk_count`` rising is healthy progress.

Every field written here is a number, an enum, a model/provider name or a duration: no transcript or
summary text (host test ``test_compression_attempt_telemetry_is_metadata_only`` pins that).
"""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)

# Bookkeeping lives on the engine, never in the record: every key of the record is copied verbatim
# into the emitted log line, so a private marker there would leak into the published payload.
_RECORD_ATTR = "_lcm_progress_record"
_STARTED_ATTR = "_lcm_progress_started_monotonic"

# Escalation level -> the host's ``method`` vocabulary (levels 1/2 are LLM summaries, 3 is the
# deterministic truncation fallback). Level 0 marks a pass that committed a placeholder instead of a
# summary and never overwrites a method an earlier pass in the same attempt established.
_LEVEL_METHODS = {1: "llm_summary", 2: "llm_summary", 3: "deterministic_fallback"}

_HEARTBEAT_FIELD = "last_progress_at_ms"


def _host_begin_telemetry() -> Optional[Callable[..., dict]]:
    """Return the host's per-attempt seed builder, or ``None`` when the host is unavailable.

    Imported lazily: this plugin must stay importable (and testable) without the host package on the
    path. A host without this mixin degrades to the previous behaviour (its own seed), never to an
    error.
    """
    try:
        from agent.context_compressor_telemetry import CompressionTelemetryMixin
    except Exception:
        logger.debug("host compression telemetry mixin unavailable", exc_info=True)
        return None
    begin = getattr(CompressionTelemetryMixin, "_begin_compression_telemetry", None)
    return begin if callable(begin) else None


def _host_auxiliary_client() -> Any:
    """Return the host's ``agent.auxiliary_client`` module, or ``None``."""
    try:
        import agent.auxiliary_client as auxiliary_client
    except Exception:
        logger.debug("host auxiliary client unavailable", exc_info=True)
        return None
    return auxiliary_client


def open_attempt_record(engine: Any, *, current_tokens: Optional[int] = None) -> Optional[dict]:
    """Open (and publish) this attempt's record; returns it, or ``None`` when telemetry is unavailable.

    Called at the top of a compaction pass, after the host has stamped this attempt's id onto the
    engine, so the record the emitter later reads belongs to the attempt it is emitting.
    """
    begin = _host_begin_telemetry()
    if begin is None:
        return None
    try:
        record = begin(engine, current_tokens=current_tokens)
    except Exception:
        logger.debug("LCM progress telemetry unavailable for this attempt", exc_info=True)
        return None
    if not isinstance(record, dict):
        return None
    # Start honest: the engine has chunked nothing yet, and no provider progress has been seen.
    record["chunking"] = False
    record["chunk_count"] = 0
    record["chunks_completed"] = 0
    record["leaf_passes"] = 0
    record[_HEARTBEAT_FIELD] = 0
    setattr(engine, _RECORD_ATTR, record)
    setattr(engine, _STARTED_ATTR, time.monotonic())
    return record


def _live_record(engine: Any) -> Optional[dict]:
    """Return this attempt's open record, or ``None`` when it is absent or another attempt owns it."""
    record = getattr(engine, _RECORD_ATTR, None)
    if not isinstance(record, dict):
        return None
    # The host resets the telemetry attributes at every dispatch: if they no longer are our record a
    # newer attempt took the engine, and this attempt's provider traffic must not advance its record.
    if getattr(engine, "_active_compression_telemetry", None) is not record:
        return None
    return record


def _stamp_heartbeat(engine: Any, record: dict) -> None:
    started = getattr(engine, _STARTED_ATTR, None)
    if started is None:
        return
    record[_HEARTBEAT_FIELD] = max(0, int((time.monotonic() - started) * 1000))


def note_provider_progress(engine: Any) -> None:
    """Record that the summarisation provider responded (a streamed token or frame arrived)."""
    record = _live_record(engine)
    if record is not None:
        _stamp_heartbeat(engine, record)


def note_leaf_pass_committed(
    engine: Any,
    *,
    level: Optional[int] = None,
    duration_ms: Optional[int] = None,
) -> None:
    """Record one committed leaf-chunk pass.

    ``level`` is the escalation level that produced the replacement (see ``_LEVEL_METHODS``);
    ``duration_ms`` is the wall-clock time the engine spent producing that chunk's summary.
    """
    record = _live_record(engine)
    if record is None:
        return
    committed = int(record.get("chunks_completed") or 0) + 1
    record["chunks_completed"] = committed
    record["leaf_passes"] = committed
    record["chunk_count"] = committed
    record["chunking"] = True
    if duration_ms is not None:
        record["aux_call_duration_ms"] = int(record.get("aux_call_duration_ms") or 0) + max(
            0, int(duration_ms)
        )
    method = _LEVEL_METHODS.get(level)
    if method:
        record["method"] = method
    # A committed pass is progress even when no stream event was observed (a non-streaming call).
    _stamp_heartbeat(engine, record)


def _manages_context(engine: Any, messages: Any) -> bool:
    """True when this pass runs the LCM pipeline, so its counters carry real information.

    A bypassed session is handed to the host compressor and an empty message list has no compaction
    to report: both would publish zeros for work this engine never had a progress notion for, so
    neither opens a record and the host keeps emitting its own seed.
    """
    if not messages:
        return False
    bypasses = getattr(engine, "_bypasses_lcm_context_management", None)
    if not callable(bypasses):
        return True
    try:
        return not bypasses()
    except Exception:
        logger.debug("LCM bypass predicate failed; not claiming the attempt record", exc_info=True)
        return False


@contextlib.contextmanager
def _provider_progress_hook(engine: Any) -> Iterator[None]:
    """Install this engine's provider-response probe for the duration of one compaction.

    The host installs the commit fence's own progress callback as the thread's auxiliary progress
    hook for a compression dispatch, so the probe calls the previous hook through: replacing it
    instead would blind the fence-liveness fields.
    """
    auxiliary_client = _host_auxiliary_client()
    install = getattr(auxiliary_client, "aux_progress_hook", None) if auxiliary_client else None
    if not callable(install):
        yield
        return
    # Same accessor ``call_llm`` uses to read the active hook; the probe has to chain it rather than
    # shadow it.
    previous = getattr(getattr(auxiliary_client, "_aux_progress", None), "hook", None)

    def _probe() -> None:
        try:
            note_provider_progress(engine)
        finally:
            if callable(previous):
                with contextlib.suppress(Exception):
                    previous()

    with install(_probe):
        yield


@contextlib.contextmanager
def attempt_scope(
    engine: Any,
    *,
    current_tokens: Optional[int] = None,
    messages: Any = None,
) -> Iterator[None]:
    """Open this attempt's record and watch provider progress across one compaction pass."""
    if not _manages_context(engine, messages):
        yield
        return
    open_attempt_record(engine, current_tokens=current_tokens)
    with _provider_progress_hook(engine):
        yield
