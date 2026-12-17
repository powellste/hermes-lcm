"""Red-first verification for the token-monotonic compaction invariant (t_12a89f21).

Reproduces the measured defect from kanban run 8233 (session local-0b772b):
compaction #3 turned 36,057 input tokens into 43,054 (+19%) while the message
count fell 67 -> 31, and the host then killed the session with "Context
compression failed after 3 attempts". Message count was treated as the success
metric; assembled-request tokens are the metric the host actually fails on.

These tests pin the fix:
1. A pass whose assembled request grows is discarded: the pre-pass context is
   returned unchanged and a structured ``compaction_rejected`` event records
   the reason (taxonomy: not_smaller / below_savings_floor / pass_timeout).
2. A pass whose assembly grows is first retried against a hard cap derived from
   the savings floor, so an oversized summary can no longer inflate the request.
3. ``LCM_PASS_TIMEOUT_SECONDS`` bounds one pass and reports ``pass_timeout``
   instead of holding the session's single inference slot for 214-476 s.
4. The floor is a *ratio* rule, so it only binds on segments large enough for a
   ratio to mean anything: below ``_MONOTONIC_MEASURABLE_MIN_TOKENS`` a pass may
   commit with growth bounded by ``_MONOTONIC_NOISE_SLACK_TOKENS``, because a
   summary envelope can cost more than the tiny content it replaces.
"""

import logging

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens

CONTEXT_LENGTH = 131_072


def _cfg(tmp_path, **overrides) -> LCMConfig:
    cfg = LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        large_output_externalization_path=str(tmp_path / "externalized"),
    )
    base = {
        # Worker-profile shape (researcher/builder config.yaml on this host).
        "fresh_tail_count": 2,
        "fresh_tail_max_tokens": 12_000,
        "leaf_chunk_tokens": 6_000,
        "context_threshold": 0.75,
        # No ambient assembly cap: the defect reproduced WITHOUT a cap too, so
        # the invariant must hold on its own.
        "window_reserve_tokens": 0,
        "max_assembly_tokens": 0,
        "reserve_tokens_floor": 0,
    }
    base.update(overrides)
    for key, value in base.items():
        if hasattr(LCMConfig, key):
            object.__setattr__(cfg, key, value)
    return cfg


def _engine(tmp_path, **overrides) -> LCMEngine:
    engine = LCMEngine(config=_cfg(tmp_path, **overrides), hermes_home=str(tmp_path / "home"))
    engine.on_session_start(
        "mono-session",
        platform="telegram",
        conversation_id="mono-conv",
        context_length=CONTEXT_LENGTH,
    )
    return engine


def _worker_session(blocks: int = 8, block_chars: int = 8_000) -> list:
    """Session shaped like a dead worker's: few messages, each enormous.

    Deliberately text-only: tool-role payloads without a preceding
    assistant tool_calls block are dropped by the tool-pair guardrail, and the
    real worker sessions were 4-7 enormous *text* messages.
    """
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


def _huge_summary(*_args, **_kwargs):
    """Summarizer that returns FAR more text than it consumed (the defect)."""
    return (
        [{"role": "assistant", "content": "summarized"}],
        36_057,
        "SUMMARY " * 12_000,
        0,
        1,
    )


def test_no_pass_may_commit_a_larger_assembled_request(tmp_path, monkeypatch):
    """Behavioral red-first assertion: drives compress() on the OLD code path.

    Before the invariant, Step 7 committed whatever _assemble_context returned,
    so an oversized summary inflated the request (measured 36,057 -> 43,054 in
    kanban run 8233) and the host failed the session after 3 attempts.
    """
    engine = _engine(tmp_path)
    try:
        messages = _worker_session()
        tokens_before = count_messages_tokens(messages)
        monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", _huge_summary)
        inflated = list(messages) + [
            {"role": "assistant", "content": "SUMMARY " * 4_000}
        ]
        monkeypatch.setattr(engine, "_assemble_context", lambda *a, **k: list(inflated))

        result = engine.compress(messages, current_tokens=tokens_before)

        tokens_after = count_messages_tokens(result)
        assert tokens_after <= tokens_before, (
            f"compaction committed a larger assembled request: "
            f"{tokens_before} -> {tokens_after}"
        )
    finally:
        engine.shutdown()


def test_growing_pass_is_rejected_and_originals_retained(tmp_path, monkeypatch, caplog):
    engine = _engine(tmp_path)
    try:
        messages = _worker_session()
        tokens_before = count_messages_tokens(messages)
        monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", _huge_summary)
        inflated = [{"role": "user", "content": "X " * (tokens_before * 2)}]
        # Assembly returns a LARGER request than the one it replaced.
        monkeypatch.setattr(
            engine, "_assemble_context_with_anchor", lambda *a, **k: list(inflated)
        )

        with caplog.at_level(logging.WARNING, logger="hermes_lcm.compaction"):
            result = engine.compress(messages, current_tokens=tokens_before)

        assert count_messages_tokens(result) <= tokens_before, (
            "a compaction pass committed a LARGER assembled request: "
            f"{tokens_before} -> {count_messages_tokens(result)}"
        )
        # The pre-pass context is what came back — not the inflated assembly.
        assert not any(
            str(m.get("content", "")).startswith("X X") for m in result
        ), "the discarded pass's inflated assembly was committed"
        assert engine._last_compression_status == "rejected"
        rejection = engine._last_compaction_rejection
        assert rejection is not None
        assert rejection["reason"] in {"not_smaller", "below_savings_floor"}
        assert rejection["tokens_after"] >= tokens_before
        assert any("LCM_EVENT compaction_rejected" in r.message for r in caplog.records)
    finally:
        engine.shutdown()


def test_growing_assembly_is_capped_down_by_the_savings_floor(tmp_path, monkeypatch, caplog):
    """An oversized summary must not survive: the capped retry shrinks it."""
    engine = _engine(tmp_path)
    try:
        messages = _worker_session()
        tokens_before = count_messages_tokens(messages)
        monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", _huge_summary)

        seen_caps = []
        original_assemble = engine._assemble_context_with_anchor

        def _tracking_assemble(working_messages, anchor_source, leading_anchor_count, cap, *, _save_assembly=None):
            seen_caps.append(cap)
            if cap is None:
                # Simulate the observed growth: no cap -> summary + tail is
                # bigger than the request it replaced.
                return list(messages) + [{"role": "assistant", "content": "SUMMARY " * 3_000}]
            return original_assemble(
                working_messages, anchor_source, leading_anchor_count, cap, _save_assembly=_save_assembly
            )

        monkeypatch.setattr(engine, "_assemble_context_with_anchor", _tracking_assemble)

        with caplog.at_level(logging.WARNING, logger="hermes_lcm.compaction"):
            result = engine.compress(messages, current_tokens=tokens_before)

        assert any(cap is not None for cap in seen_caps), (
            "the invariant never re-assembled against a hard cap"
        )
        assert count_messages_tokens(result) <= tokens_before
        assert engine._last_compaction_rejection is None
        assert engine._last_compression_status == "compacted"
    finally:
        engine.shutdown()


def test_pass_timeout_cap_is_configurable_and_reported(tmp_path, monkeypatch, caplog):
    engine = _engine(tmp_path, pass_timeout_seconds=30.0)
    try:
        assert engine._pass_timeout_seconds() == 30.0
        messages = _worker_session()

        def _timed_out(*_args, **_kwargs):
            raise TimeoutError("wall-clock cap")

        monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", _timed_out)
        with caplog.at_level(logging.WARNING, logger="hermes_lcm.compaction"):
            engine.compress(messages, current_tokens=count_messages_tokens(messages))
        assert engine._last_compression_noop_reason == "pass_timeout"
    finally:
        engine.shutdown()


def test_pass_timeout_defaults_to_no_cap(tmp_path):
    engine = _engine(tmp_path)
    try:
        assert engine._pass_timeout_seconds() == 0.0
    finally:
        engine.shutdown()


def _tiny_session() -> list:
    """Sub-measurable session: far below _MONOTONIC_MEASURABLE_MIN_TOKENS."""
    return [
        {"role": "system", "content": "tiny system prompt"},
        {"role": "user", "content": "tiny question"},
        {"role": "assistant", "content": "tiny answer"},
    ]


def test_sub_measurable_pass_may_grow_within_noise_slack(tmp_path, monkeypatch):
    """A tiny segment may commit with bounded growth instead of being discarded.

    Pins the noise floor on the unit that owns the invariant: at this size the
    ratio is meaningless, because a summary envelope costs more than the content
    it replaces (observed 56 -> 72 tokens in the telemetry fixture). Discarding
    would strand the DAG coverage and leave the host re-asking the same request.
    """
    engine = _engine(tmp_path)
    try:
        messages = _tiny_session()
        tokens_before = count_messages_tokens(messages)
        assert tokens_before < 1000, "fixture must stay sub-measurable"
        grown = list(messages) + [{"role": "assistant", "content": "tiny summary " * 10}]
        assert tokens_before < count_messages_tokens(grown) <= tokens_before + 64
        monkeypatch.setattr(
            engine, "_assemble_context_with_anchor", lambda *a, **k: list(grown)
        )

        (
            assembled,
            reason,
            reported_before,
            reported_after,
            _capped,
        ) = engine._enforce_token_monotonic_assembly(
            assembled=list(grown),
            messages=messages,
            working_messages=messages,
            anchor_source_messages=messages,
            leading_anchor_count=0,
            recovery_assembly_cap=None,
        )

        assert reason is None, (
            f"sub-measurable pass inside the noise slack was rejected: {reason}"
        )
        assert reported_before == tokens_before
        assert reported_after <= reported_before + 64
        assert assembled == grown
        assert engine._last_compaction_floor_miss is not None
        assert engine._last_compaction_floor_miss["noise_floor"] is True
    finally:
        engine.shutdown()


def test_sub_measurable_pass_growing_beyond_slack_is_still_rejected(tmp_path, monkeypatch):
    """The noise floor is bounded: unbounded growth is rejected at any size."""
    engine = _engine(tmp_path)
    try:
        messages = _tiny_session()
        tokens_before = count_messages_tokens(messages)
        inflated = [{"role": "assistant", "content": "SUMMARY " * 400}]
        assert count_messages_tokens(inflated) > tokens_before + 64
        monkeypatch.setattr(
            engine, "_assemble_context_with_anchor", lambda *a, **k: list(inflated)
        )

        (_assembled, reason, reported_before, reported_after, _capped) = (
            engine._enforce_token_monotonic_assembly(
                assembled=list(inflated),
                messages=messages,
                working_messages=messages,
                anchor_source_messages=messages,
                leading_anchor_count=0,
                recovery_assembly_cap=None,
            )
        )

        assert reason in {"not_smaller", "below_savings_floor"}
        assert reported_after >= reported_before
        assert engine._last_compaction_floor_miss is None
    finally:
        engine.shutdown()
