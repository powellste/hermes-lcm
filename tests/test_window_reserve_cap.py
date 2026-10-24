"""Synthetic verification for kanban t_f5e17a6c (commit b0f1925).

Reproduces the worker-session death signature measured on this host:
sessions of 4/6/10 messages whose STORED tokens are ~10K while the REAL
prompt observed by the host is ~130K (fixed overhead: system prompt, tool
schemas, skills catalogue, worker_context). Before the fix no assembly cap
existed (max_assembly_tokens=0, reserve_tokens_floor=0), so
_should_force_overflow_recovery() never fired and every pass was a silent
INFO no-op until the provider hard window (131,072) killed the session.

These tests assert the two landed halves:
1. window_reserve_tokens fallback makes the assembly cap real
   (context_length - window_reserve_tokens = 131072 - 8192 = 122880), and
   the observed host prompt tokens drive forced-overflow recovery with the
   fixed overhead subtracted from the recovery cap.
2. A no-op logged while the session is at/over the cap escalates to a
   WARNING carrying the numbers; below the cap the legacy INFO behavior is
   preserved, and window_reserve_tokens=0 restores the legacy no-cap view.
"""

import logging

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens

# Real death-zone numbers from gateway agent.log (session local-0b2759e7):
# died at in=130,419; provider hard window 131,072.
CONTEXT_LENGTH = 131_072
OBSERVED_PROMPT_TOKENS = 130_419
WINDOW_RESERVE = 8_192
EXPECTED_CAP = CONTEXT_LENGTH - WINDOW_RESERVE  # 122_880


def _cfg(**overrides) -> LCMConfig:
    """Deterministic config independent of ambient LCM_* env vars."""
    cfg = LCMConfig()
    base = {
        "window_reserve_tokens": WINDOW_RESERVE,
        "max_assembly_tokens": 0,
        "reserve_tokens_floor": 0,
        "fresh_tail_count": 32,       # live default: tail swallows giant sessions
        "fresh_tail_max_tokens": 0,
        "leaf_chunk_tokens": 20_000,
    }
    base.update(overrides)
    for key, value in base.items():
        if hasattr(LCMConfig, key):
            object.__setattr__(cfg, key, value)
    return cfg


def _probe(**cfg_overrides) -> LCMEngine:
    """LCMEngine instance with only the attributes the cap/no-op path touches."""
    eng = LCMEngine.__new__(LCMEngine)
    eng._config = _cfg(**cfg_overrides)
    eng.context_length = CONTEXT_LENGTH
    return eng


def _giant_session(n_messages: int) -> list:
    """Session shaped like the dead workers: user turn, then small assistant
    turns interrupted by giant tool results. Stored total ~10K tokens."""
    filler = "row %d value %.2f status ok\n"
    per_tool_chars = 30_000  # starting estimate, tuned below
    for _ in range(6):
        msgs = [{"role": "user", "content": "kanban task: run the sweep"}]
        tool_index = 0
        for i in range(1, n_messages):
            if i % 2 == 1:
                content = "running tool"
            else:
                tool_index += 1
                block = filler % (tool_index, tool_index)
                reps = max(1, per_tool_chars // len(block))
                content = block * reps
            msgs.append({"role": "tool" if i % 2 == 0 else "assistant", "content": content})
        total = count_messages_tokens(msgs)
        if 9_000 <= total <= 11_000:
            return msgs
        if total == 0:
            break
        per_tool_chars = max(1_000, int(per_tool_chars * 10_000 / total))
    raise AssertionError("could not build ~10K-token session")


# -- half 1: the cap is real and the host's observed tokens drive recovery --

def test_window_reserve_fallback_makes_the_cap_real():
    eng = _probe()
    assert eng._effective_assembly_token_cap() == EXPECTED_CAP


def test_legacy_no_cap_restored_when_window_reserve_zero():
    eng = _probe(window_reserve_tokens=0)
    assert eng._effective_assembly_token_cap() is None
    # With no cap, recovery never fires — the pre-fix blindness, pinned.
    assert eng._should_force_overflow_recovery(
        observed_tokens=OBSERVED_PROMPT_TOKENS,
        messages=_giant_session(10),
    ) is False


def test_explicit_caps_take_precedence_over_fallback():
    eng = _probe(max_assembly_tokens=50_000)
    assert eng._effective_assembly_token_cap() == 50_000
    eng2 = _probe(reserve_tokens_floor=16_384)
    assert eng2._effective_assembly_token_cap() == CONTEXT_LENGTH - 16_384


@pytest.mark.parametrize("n_messages", [4, 6, 10])
def test_forced_overflow_recovery_engages_on_real_prompt(n_messages):
    """Stored view (~10K) is blind; observed view (~130K) forces recovery."""
    eng = _probe()
    msgs = _giant_session(n_messages)
    stored = count_messages_tokens(msgs)
    assert 9_000 <= stored <= 11_000
    # Pre-fix: the truncated parallel copy the compactor used to see.
    assert eng._should_force_overflow_recovery(observed_tokens=None, messages=msgs) is False
    # Post-fix: host passes REAL prompt tokens.
    assert eng._should_force_overflow_recovery(
        observed_tokens=OBSERVED_PROMPT_TOKENS, messages=msgs
    ) is True


@pytest.mark.parametrize("n_messages", [4, 6, 10])
def test_recovery_cap_subtracts_fixed_overhead(n_messages):
    eng = _probe()
    msgs = _giant_session(n_messages)
    stored = count_messages_tokens(msgs)
    overhead = OBSERVED_PROMPT_TOKENS - stored  # system+tools+skills ~= 120K
    recovery_cap = eng._overflow_recovery_assembly_cap(
        observed_tokens=OBSERVED_PROMPT_TOKENS, messages=msgs
    )
    assert recovery_cap == max(1, EXPECTED_CAP - overhead)
    # The recoverable budget is far below one leaf chunk: partial-leaf
    # compaction + assembly truncation are the only remaining levers.
    assert recovery_cap < eng._config.leaf_chunk_tokens


# -- half 2: no-op is never silent in the death zone --

def test_noop_escalates_to_warning_with_numbers(caplog):
    eng = _probe()
    msgs = _giant_session(10)
    with caplog.at_level(logging.INFO):
        eng._log_compaction_noop(
            "no eligible raw backlog outside fresh tail",
            messages=msgs,
            observed_tokens=OBSERVED_PROMPT_TOKENS,
        )
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings, "death-zone no-op must escalate to WARNING"
    text = warnings[0].getMessage()
    assert str(OBSERVED_PROMPT_TOKENS) in text
    assert str(EXPECTED_CAP) in text
    assert "fresh_tail=" in text
    assert "leaf_chunk=20000" in text
    assert eng._last_compression_status == "noop"
    assert eng._last_compression_noop_reason == "no eligible raw backlog outside fresh tail"


def test_noop_below_cap_stays_info(caplog):
    eng = _probe()
    msgs = _giant_session(6)
    with caplog.at_level(logging.INFO):
        eng._log_compaction_noop(
            "raw backlog outside fresh tail is below leaf chunk threshold",
            messages=msgs,
            observed_tokens=30_000,
        )
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("below leaf chunk" in r.getMessage() for r in caplog.records)


def test_noop_with_no_cap_stays_info(caplog):
    """Escape hatch documented: window_reserve_tokens=0 restores legacy silence."""
    eng = _probe(window_reserve_tokens=0)
    msgs = _giant_session(10)
    with caplog.at_level(logging.INFO):
        eng._log_compaction_noop(
            "no eligible raw backlog outside fresh tail",
            messages=msgs,
            observed_tokens=OBSERVED_PROMPT_TOKENS,
        )
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
