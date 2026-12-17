"""Leaf-compaction pipeline for the LCM engine (WS5 Seam 6).

The ``CompactionMixin`` holds the compaction gate + pipeline: ``should_compress``
/ ``should_compress_preflight`` (public), the leaf-candidate and chunk-selection
helpers, and the main ``compress`` entry point. These methods were lifted
verbatim out of ``LCMEngine`` and continue to run bound to the engine instance
(``self`` is the ``LCMEngine``), so they read and write the engine's runtime
state (``_ingest_cursor``, ``_store``, ``_dag``, ``_lifecycle``, status/telemetry
fields, per-turn caches) and call back into engine helpers (ingest,
reconciliation, placeholder-ledger, the summarize-with-rescue step, assembly,
lifecycle) through normal attribute lookup. ``LCMEngine`` mixes this in ahead of
``ContextEngine`` so the mixin's ``compress`` / ``should_compress`` /
``should_compress_preflight`` override the ContextEngine protocol defaults.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional
import hashlib
import json

from . import progress_telemetry
from .dag import SummaryNode
from .message_content import text_content_for_pattern_matching
from .sanitize import _contains_sensitive_redaction
from .tokens import count_message_tokens, count_messages_tokens, count_tokens

logger = logging.getLogger(__name__)

_THRESHOLD_FULL_SWEEP_MAX_PASSES = 12
_THRESHOLD_FULL_SWEEP_MAX_SECONDS = 120.0

# ── Token-monotonic compaction invariant (t_12a89f21, 2026-10-27) ──────────
# Message count is not the success metric; only tokens are. Observed defect
# (kanban run 8233, session local-0b772b): pass #3 turned 36,057 input tokens
# into 43,054 — a 19% INCREASE — while "shrinking" 67 messages to 31, and the
# host then failed the session with "Context compression failed after 3
# attempts" because the rebuilt request was still over threshold. No pass may
# now commit an assembled request that is not smaller than the one it
# replaced. A pass that cannot reach the savings floor first retries assembly
# against a hard cap derived from the floor; a pass that still does not shrink
# is discarded and the pre-pass messages are retained.
_MONOTONIC_SAVINGS_FLOOR = 0.9

# Below this pre-pass size the savings *ratio* is noise: a summary node's own
# envelope (frontmatter, DAG refs, expand hint) can cost more than the tokens it
# replaces, so 56 → 72 tokens says nothing about whether the pass was useful. A
# sub-measurable pass may therefore commit with bounded absolute growth
# (<= _MONOTONIC_NOISE_SLACK_TOKENS) instead of being discarded; every
# measurable segment still has to clear the 0.9 floor (t_12a89f21, 2026-10-27).
_MONOTONIC_MEASURABLE_MIN_TOKENS = 1000
_MONOTONIC_NOISE_SLACK_TOKENS = 64


def compress_boundary_fingerprint(messages: List[Dict[str, Any]]) -> Optional[str]:
    """Digest of a whole message list, used to recognise compress()'s exact input."""
    try:
        payload = json.dumps(messages, sort_keys=True, default=str, ensure_ascii=False)
    except Exception:  # pragma: no cover - defensive only
        return None
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()


class CompactionMixin:
    def _maybe_reclassify_late_auxiliary_before_compaction_write(self) -> None:
        maybe_reclassify = getattr(
            self,
            "_maybe_reclassify_current_session_as_auxiliary_before_message_ingest",
            None,
        )
        if callable(maybe_reclassify):
            maybe_reclassify()

    def should_compress(self, prompt_tokens: int = None) -> bool:
        if self._bypasses_lcm_context_management():
            if self._compression_boundary_cooldown_active():
                return False
            if prompt_tokens is not None:
                tokens = prompt_tokens
            else:
                auxiliary_session_id = self._thread_context_session_id()
                if auxiliary_session_id:
                    tokens = self._current_auxiliary_prompt_tokens(auxiliary_session_id)
                else:
                    tokens = self.last_prompt_tokens
            if self._should_force_overflow_recovery(observed_tokens=tokens):
                return True
            if self.threshold_tokens <= 0:
                return False
            return tokens >= self.threshold_tokens
        if self._compression_boundary_cooldown_active():
            return False
        tokens = prompt_tokens if prompt_tokens is not None else self.last_prompt_tokens
        if self._should_force_overflow_recovery(observed_tokens=tokens):
            return True
        if self.threshold_tokens <= 0:
            return False
        return tokens >= self.threshold_tokens

    def should_compress_preflight(self, messages):
        """Pre-flight check — also ingests messages into the store."""
        self._discard_session_end_handoff()
        if not self._should_compress_preflight(messages):
            return False
        self._arm_session_end_preflight(messages)
        return True

    def _should_compress_preflight(self, messages):
        self._preflight_cleanup_only_due_to_boundary_cooldown = False
        self._maybe_reclassify_late_auxiliary_before_compaction_write()
        if self._bypasses_lcm_context_management():
            self._remember_lcm_bypass_message_prefix(self._bypass_lcm_session_id(), messages)
            rough = count_messages_tokens(messages)
            if self._compression_boundary_cooldown_active():
                return False
            if self._should_force_overflow_recovery(observed_tokens=rough, messages=messages):
                return True
            return self.threshold_tokens > 0 and rough >= self.threshold_tokens
        rough = count_messages_tokens(messages)
        pre_ingest_placeholder_ambiguous_noop = False
        pre_ingest_noop_reason = ""
        if (
            self.threshold_tokens > 0
            and rough >= self.threshold_tokens
            and not self._compiled_ignore_message_patterns
            and any(
                self._is_ignored_active_replay_placeholder(
                    msg,
                    text_content_for_pattern_matching(msg.get("content")) or "",
                )
                for msg in messages
            )
        ):
            eligible, reason = self._leaf_compaction_candidate_status(
                messages,
                allow_partial_leaf=self._config.threshold_full_sweep_enabled,
            )
            pre_ingest_placeholder_ambiguous_noop = not eligible
            pre_ingest_noop_reason = reason
        replay_messages = None
        if self._session_id and messages:
            try:
                replay_messages = self._ingest_messages(messages)
                self._record_ingest_success()
            except Exception as e:
                # Fail closed for NORMAL threshold compaction: the store did not
                # accept this turn, so do not compact against a store missing the
                # latest messages - that could rebuild active context without
                # them. But still honor emergency overflow recovery, whose whole
                # job is to keep the prompt under the provider limit; it converges
                # via deterministic L3 truncation without needing the store write.
                self._record_ingest_failure("preflight", e)
                if self._should_force_overflow_recovery(observed_tokens=rough):
                    return True
                return False
        if replay_messages is not None and replay_messages != messages:
            replay_rough = count_messages_tokens(replay_messages)
            cleanup_requested = self._replay_diff_requests_ingest_cleanup(
                messages,
                replay_messages,
            )
            force_overflow_requested = self._should_force_overflow_recovery(
                observed_tokens=rough,
                messages=messages,
            ) or self._should_force_overflow_recovery(
                observed_tokens=replay_rough,
                messages=replay_messages,
            )
            if cleanup_requested:
                if (
                    not force_overflow_requested
                    and self._compression_boundary_cooldown_active()
                ):
                    self._preflight_cleanup_only_due_to_boundary_cooldown = True
                return self._mark_preflight_compression_requested()
            if force_overflow_requested:
                return self._mark_preflight_compression_requested()
            # A boundary skip cools down summary-producing leaf/condensation
            # work. It must not prevent the host from adopting a replay cleanup
            # that ingest has already made durable (for example a live tool
            # result stub); those returns above are deterministic and add no
            # summarizer spend.
            if self._compression_boundary_cooldown_active():
                return False
            if pre_ingest_placeholder_ambiguous_noop:
                self._log_compaction_noop(
                    pre_ingest_noop_reason,
                    log_prefix="LCM preflight compression no-op",
                    messages=replay_messages,
                    observed_tokens=replay_rough,
                )
                return False
            eligible, reason = self._leaf_compaction_candidate_status(
                replay_messages,
                allow_partial_leaf=bool(
                    self._config.threshold_full_sweep_enabled
                    and self.threshold_tokens > 0
                    and replay_rough >= self.threshold_tokens
                ),
            )
            if eligible:
                return self._mark_preflight_compression_requested()
            if self._has_ignored_backlog_outside_fresh_tail(replay_messages):
                return self._mark_preflight_compression_requested()
            if self.threshold_tokens > 0 and replay_rough >= self.threshold_tokens:
                if self._should_run_deferred_maintenance(replay_messages, observed_tokens=replay_rough):
                    return self._mark_preflight_compression_requested()
                self._log_compaction_noop(
                    reason,
                    log_prefix="LCM preflight compression no-op",
                    messages=replay_messages,
                    observed_tokens=replay_rough,
                )
                return False
            self._refresh_raw_backlog_debt(replay_messages, observed_tokens=replay_rough)
            if self._should_run_deferred_maintenance(replay_messages, observed_tokens=replay_rough):
                return self._mark_preflight_compression_requested()
            return False
        if self._compression_boundary_cooldown_active():
            return False
        if self._should_force_overflow_recovery(observed_tokens=rough):
            return self._mark_preflight_compression_requested()
        if self.threshold_tokens > 0 and rough >= self.threshold_tokens:
            if pre_ingest_placeholder_ambiguous_noop:
                self._log_compaction_noop(
                    pre_ingest_noop_reason,
                    log_prefix="LCM preflight compression no-op",
                    messages=messages,
                    observed_tokens=rough,
                )
                return False
            eligible, reason = self._leaf_compaction_candidate_status(
                messages,
                allow_partial_leaf=self._config.threshold_full_sweep_enabled,
            )
            if eligible:
                return self._mark_preflight_compression_requested()
            if self._has_ignored_backlog_outside_fresh_tail(messages):
                return self._mark_preflight_compression_requested()
            if self._should_run_deferred_maintenance(messages, observed_tokens=rough):
                return self._mark_preflight_compression_requested()
            self._log_compaction_noop(
                reason,
                log_prefix="LCM preflight compression no-op",
                messages=messages,
                observed_tokens=rough,
            )
            return False
        self._refresh_raw_backlog_debt(messages, observed_tokens=rough)
        if self._should_run_deferred_maintenance(messages, observed_tokens=rough):
            return self._mark_preflight_compression_requested()
        return False

    def _replay_diff_requests_ingest_cleanup(
        self,
        original_messages: List[Dict[str, Any]],
        replay_messages: List[Dict[str, Any]],
    ) -> bool:
        if len(original_messages) != len(replay_messages):
            return True
        for original_msg, replay_msg in zip(original_messages, replay_messages):
            original_text = text_content_for_pattern_matching(original_msg.get("content")) or ""
            replay_text = text_content_for_pattern_matching(replay_msg.get("content")) or ""
            if original_text != replay_text:
                if replay_text.startswith("[Externalized LCM ingest payload:"):
                    return True
                if replay_text.startswith("[Externalized payload: kind=raw_payload;"):
                    return True
                if replay_text.startswith("[Externalized tool output:"):
                    return True
                if replay_text.startswith("[LCM active replay placeholder: assistant output quarantined;"):
                    return True
                if replay_text.startswith("[LCM active replay placeholder: message ignored;"):
                    return True
                if "[LCM sensitive redaction:" in replay_text:
                    return True
            if original_msg.get("content") != replay_msg.get("content") and _contains_sensitive_redaction(
                replay_msg.get("content")
            ):
                return True
            if original_msg.get("tool_calls") != replay_msg.get("tool_calls") and _contains_sensitive_redaction(
                replay_msg.get("tool_calls")
            ):
                return True
        return False

    def _has_ignored_backlog_outside_fresh_tail(self, messages: List[Dict[str, Any]]) -> bool:
        if not self._compiled_ignore_message_patterns or not messages:
            return False
        fresh_tail_start = self._fresh_tail_start(messages)
        leading_anchor_count = self._leading_anchor_count(messages)
        if fresh_tail_start <= leading_anchor_count:
            return False
        previous_store_id_map = self._current_compress_store_ids_by_message_id
        self._current_compress_store_ids_by_message_id = self._get_store_id_map_for_messages(
            messages[leading_anchor_count:fresh_tail_start]
        )
        try:
            return any(
                self._matches_ignore_message_patterns(msg)
                or self._mapped_stored_row_matches_ignore_message_patterns(msg)
                for msg in messages[leading_anchor_count:fresh_tail_start]
            )
        finally:
            self._current_compress_store_ids_by_message_id = previous_store_id_map

    def _leaf_compaction_candidate_status(
        self,
        messages: List[Dict[str, Any]],
        *,
        force_overflow: bool = False,
        allow_partial_leaf: bool = False,
    ) -> tuple[bool, str]:
        """Return whether a normal leaf compaction pass can actually run.

        The host asks ``should_compress_preflight`` before it emits user-visible
        compression status. A session can be over the global context threshold
        while all pressure sits in the protected fresh tail, or while the raw
        backlog outside that tail is still smaller than the configured leaf
        chunk. In that case ``compress()`` would immediately no-op, so preflight
        should not advertise a compaction attempt yet.
        """
        if not messages:
            return False, "empty message list"
        fresh_tail_start = self._fresh_tail_start(messages)
        leading_anchor_count = self._leading_anchor_count(messages)
        if fresh_tail_start <= leading_anchor_count:
            return False, "no eligible raw backlog outside fresh tail"

        candidate_raw = messages[leading_anchor_count:fresh_tail_start]
        if not candidate_raw:
            return False, "no eligible raw backlog outside fresh tail"
        generated_placeholder_hashes = self._load_generated_ignored_placeholder_hashes()
        if self._compiled_ignore_message_patterns or generated_placeholder_hashes:
            previous_store_id_map = self._current_compress_store_ids_by_message_id
            self._current_compress_store_ids_by_message_id = self._get_store_id_map_for_messages(candidate_raw)
            try:
                filtered_candidate_raw: list[Dict[str, Any]] = []
                for msg in candidate_raw:
                    content_text = text_content_for_pattern_matching(msg.get("content")) or ""
                    volatile_digest = self._active_replay_placeholder_digest(content_text)
                    generated_volatile_placeholder = (
                        self._is_volatile_ignored_quarantine_placeholder(msg, content_text)
                        and volatile_digest is not None
                        and volatile_digest in generated_placeholder_hashes
                    )
                    if (
                        self._matches_ignore_message_patterns(msg)
                        or self._mapped_stored_row_matches_ignore_message_patterns(msg)
                        or self._is_ignored_active_replay_placeholder(msg, content_text)
                        or generated_volatile_placeholder
                    ):
                        continue
                    filtered_candidate_raw.append(msg)
            finally:
                self._current_compress_store_ids_by_message_id = previous_store_id_map
            candidate_raw = filtered_candidate_raw
            if not candidate_raw:
                return False, "no eligible raw backlog outside fresh tail"

        if force_overflow:
            return True, "forced overflow recovery"

        raw_tokens_outside_tail = count_messages_tokens(candidate_raw)
        if allow_partial_leaf:
            return True, "eligible partial threshold-sweep leaf"
        if self._config.dynamic_leaf_chunk_enabled:
            working_leaf_chunk_tokens = self._working_leaf_chunk_tokens(raw_tokens_outside_tail)
        else:
            working_leaf_chunk_tokens = self._config.leaf_chunk_tokens
        if raw_tokens_outside_tail < working_leaf_chunk_tokens:
            return False, "raw backlog outside fresh tail is below leaf chunk threshold"
        return True, "eligible raw backlog outside fresh tail"

    def _compaction_noop_diagnostic(self, messages) -> Optional[str]:
        """Counts that explain which gate refused a compaction pass.

        Rate-limited to one line per session per interval; the sentinel file
        ``$HERMES_HOME/state/lcm_noop_debug`` makes every no-op verbose. Never
        raises: a diagnostic must not be able to break the compaction path.
        """
        try:
            import os
            import time as _time

            sentinel = os.path.join(
                os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes"),
                "state",
                "lcm_noop_debug",
            )
            verbose = os.path.exists(sentinel)
            now = _time.monotonic()
            last = float(getattr(self, "_last_noop_diagnostic_at", 0.0) or 0.0)
            if not verbose and now - last < 60.0:
                return None
            self._last_noop_diagnostic_at = now
            if not messages:
                return "messages=0"
            boundary = self._fresh_tail_boundary(messages)
            anchor = self._leading_anchor_count(messages)
            candidate = list(messages[anchor:boundary.start])
            scaffold = 0
            placeholders = 0
            for msg in candidate:
                try:
                    if self._is_replayed_context_scaffold_message(msg):
                        scaffold += 1
                        continue
                    text = text_content_for_pattern_matching(msg.get("content")) or ""
                    if self._is_ignored_active_replay_placeholder(msg, text):
                        placeholders += 1
                except Exception:  # health: allow BLE001 -- diagnostic only
                    continue
            return (
                "[messages=%d, fresh_tail=%d msgs/%d tokens (count_limit=%d token_limit=%d), "
                "anchors=%d, candidate=%d msgs/%d tokens, scaffold=%d, placeholder=%d, "
                "leaf_chunk=%d, dynamic_leaf=%s, threshold=%d]"
                % (
                    len(messages),
                    boundary.count,
                    boundary.tokens,
                    boundary.count_limit,
                    boundary.token_limit,
                    anchor,
                    len(candidate),
                    count_messages_tokens(candidate),
                    scaffold,
                    placeholders,
                    self._config.leaf_chunk_tokens,
                    bool(self._config.dynamic_leaf_chunk_enabled),
                    self.threshold_tokens,
                )
            )
        except Exception:  # health: allow BLE001 -- diagnostic only
            return None

    def _log_compaction_noop(
        self,
        noop_reason: str,
        *,
        log_prefix: str = "LCM compression no-op",
        messages: Optional[List[Dict[str, Any]]] = None,
        observed_tokens: Optional[int] = None,
    ) -> None:
        """Record and log a compaction no-op, loudly when the session is dying.

        Silent INFO no-ops hid the worker-session deaths behind kanban
        t_b4715984 for seven dispatch attempts: every pass answered
        "no eligible raw backlog outside fresh tail" while the prompt climbed
        into the hard window. A no-op logged while the session is at or over the
        effective assembly cap is escalated to a WARNING carrying the numbers
        that explain why compaction could not shrink the session (fresh-tail
        size vs backlog vs leaf chunk).
        """
        self._last_compression_status = "noop"
        self._last_compression_noop_reason = noop_reason
        rough = observed_tokens if observed_tokens is not None and observed_tokens > 0 else 0
        if not rough and messages:
            rough = count_messages_tokens(messages)
        assembly_cap = self._effective_assembly_token_cap()
        diagnostic = self._compaction_noop_diagnostic(messages)
        # A no-op while the prompt is already over the compaction threshold is the
        # runaway case: the host will re-ask every turn and the session climbs
        # until the provider refuses. Escalate there too, not only at the
        # assembly cap, and carry the counts that explain which gate refused.
        over_threshold = bool(self.threshold_tokens > 0 and rough >= self.threshold_tokens)
        if diagnostic is not None and over_threshold and not (
            assembly_cap is not None and rough >= assembly_cap
        ):
            logger.warning(
                "%s over the compaction threshold (%d tokens >= %d): %s — %s",
                log_prefix,
                rough,
                self.threshold_tokens,
                noop_reason,
                diagnostic,
            )
        if assembly_cap is not None and rough >= assembly_cap:
            tail_count = 0
            tail_tokens = 0
            if messages:
                boundary = self._fresh_tail_boundary(messages)
                tail_count = boundary.count
                tail_tokens = boundary.tokens
            logger.warning(
                "%s while over the assembly cap (%d tokens >= cap %d): %s "
                "[messages=%d, fresh_tail=%d messages/%d tokens, leaf_chunk=%d tokens] "
                "— compaction cannot shrink this session; the forced-overflow "
                "assembly truncation is the only remaining lever",
                log_prefix,
                rough,
                assembly_cap,
                noop_reason,
                len(messages) if messages else 0,
                tail_count,
                tail_tokens,
                self._config.leaf_chunk_tokens,
            )
        else:
            logger.info("%s: %s", log_prefix, noop_reason)

    # ── Token-monotonic compaction invariant (t_12a89f21, 2026-10-27) ──────

    def _monotonic_floor_tokens(self, tokens_before: int) -> int:
        """Smallest assembled request a pass may commit for ``tokens_before``."""
        return max(1, int(tokens_before * _MONOTONIC_SAVINGS_FLOOR))

    def _monotonic_retry_cap(
        self,
        floor_tokens: int,
        recovery_assembly_cap: Optional[int],
    ) -> int:
        """Assembly cap used to force a pass under the savings floor.

        Tighter of the savings floor, the live compaction threshold and any
        overflow-recovery cap already in force.
        """
        cap = max(1, int(floor_tokens))
        if self.threshold_tokens > 0:
            cap = min(cap, int(self.threshold_tokens))
        if recovery_assembly_cap is not None:
            cap = min(cap, int(recovery_assembly_cap))
        return max(1, cap)

    def _pass_timeout_seconds(self) -> float:
        """Configured wall-clock cap for one pass (0.0 = no cap)."""
        try:
            value = float(getattr(self._config, "pass_timeout_seconds", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, value)

    def _assemble_context_with_anchor(
        self,
        working_messages: List[Dict[str, Any]],
        anchor_source_messages: List[Dict[str, Any]],
        leading_anchor_count: int,
        assembly_cap_override: Optional[int],
        *,
        _save_assembly: _SaveAssembly | None = None,
    ) -> List[Dict[str, Any]]:
        """Assemble with the live user-context anchor pinned for the pass."""
        anchor_leading_count = self._leading_anchor_count(anchor_source_messages)
        self._pending_context_anchor_messages = anchor_source_messages[anchor_leading_count:]
        try:
            return self._assemble_context(
                working_messages[0] if leading_anchor_count else None,
                working_messages[leading_anchor_count:],
                assembly_cap_override=assembly_cap_override,
                _save_assembly=_save_assembly,
            )
        finally:
            self._pending_context_anchor_messages = None

    def _enforce_token_monotonic_assembly(
        self,
        *,
        assembled: List[Dict[str, Any]],
        messages: List[Dict[str, Any]],
        working_messages: List[Dict[str, Any]],
        anchor_source_messages: List[Dict[str, Any]],
        leading_anchor_count: int,
        recovery_assembly_cap: Optional[int],
    ) -> tuple[List[Dict[str, Any]], Optional[str], int, int, bool]:
        """Guarantee a pass never commits a LARGER assembled request.

        Returns ``(assembled, rejection_reason, tokens_before, tokens_after,
        capped_retry_used)``. ``rejection_reason`` is None when the pass may be
        committed. Reasons:

        * ``not_smaller`` — even after the capped retry the request did not
          shrink; the pass is discarded and the originals are retained.
        * ``below_savings_floor`` — the retry cap was infeasible (a single
          protected message plus the anchor already exceeds the floor), so the
          pass is discarded rather than committed with no real saving.
        * an advisory ``below_savings_floor`` event is also emitted when a pass
          does shrink but misses the 0.9 floor: discarding a real reduction
          would strand the DAG coverage already written for this pass and leave
          the host re-asking against the same oversized request. The floor
          therefore governs the retry target, and only a non-shrinking pass is
          discarded outright.
        """
        tokens_before = count_messages_tokens(messages)
        floor_tokens = self._monotonic_floor_tokens(tokens_before)
        self._last_compaction_rejection = None
        self._last_compaction_floor_miss = None
        token_sizes = [count_messages_tokens(assembled)]
        capped_retry_used = False
        retry_infeasible = False
        if token_sizes[0] > floor_tokens:
            retry_cap = self._monotonic_retry_cap(floor_tokens, recovery_assembly_cap)
            leading_anchor_tokens = (
                count_message_tokens(working_messages[0]) if leading_anchor_count else 0
            )
            if retry_cap <= leading_anchor_tokens:
                # The protected prefix alone exceeds the floor: no capped
                # assembly can reach it.
                retry_infeasible = True
            elif retry_cap < token_sizes[0]:
                capped_retry_used = True
                try:
                    retry_assembly = self._assemble_context_with_anchor(
                        working_messages,
                        anchor_source_messages,
                        leading_anchor_count,
                        retry_cap,
                    )
                except Exception as exc:  # health: allow BLE001
                    logger.warning(
                        "LCM monotonic capped re-assembly failed; keeping first "
                        "assembly (%d tokens vs floor %d): %s",
                        token_sizes[0],
                        floor_tokens,
                        exc,
                    )
                else:
                    retry_tokens = count_messages_tokens(retry_assembly)
                    if retry_tokens < token_sizes[0]:
                        assembled = retry_assembly
                        token_sizes.append(retry_tokens)
        tokens_after = min(token_sizes)
        noise_floor_exempt = (
            tokens_before < _MONOTONIC_MEASURABLE_MIN_TOKENS
            and tokens_after <= tokens_before + _MONOTONIC_NOISE_SLACK_TOKENS
        )
        if tokens_after >= tokens_before and not noise_floor_exempt:
            return (
                assembled,
                "below_savings_floor" if retry_infeasible else "not_smaller",
                tokens_before,
                tokens_after,
                capped_retry_used,
            )
        if tokens_after >= tokens_before:
            # Sub-measurable segment (below _MONOTONIC_MEASURABLE_MIN_TOKENS) whose
            # growth stays inside the noise slack. Committing is correct: the
            # summary envelope costs more than the tiny content it replaces, and
            # discarding would strand DAG coverage while the host re-asks against
            # the same request. Growth here is bounded and cannot cause the
            # window overflow this invariant exists to prevent.
            logger.info(
                "LCM compaction noise-floor pass: %d → %d tokens (+%d, slack %d, "
                "segment below %d tokens) — committed with bounded growth",
                tokens_before,
                tokens_after,
                tokens_after - tokens_before,
                _MONOTONIC_NOISE_SLACK_TOKENS,
                _MONOTONIC_MEASURABLE_MIN_TOKENS,
            )
            self._last_compaction_floor_miss = {
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "floor_tokens": floor_tokens,
                "noise_floor": True,
            }
            return assembled, None, tokens_before, tokens_after, capped_retry_used
        if tokens_after > floor_tokens:
            # Shrank, but under the savings floor. Commit — but say so loudly.
            logger.warning(
                "LCM compaction below savings floor: %d → %d tokens (floor %d, "
                "cap %s) — pass committed because it still shrinks the request",
                tokens_before,
                tokens_after,
                floor_tokens,
                self._monotonic_retry_cap(floor_tokens, recovery_assembly_cap),
            )
            self._last_compaction_floor_miss = {
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "floor_tokens": floor_tokens,
            }
        else:
            self._last_compaction_floor_miss = None
        return assembled, None, tokens_before, tokens_after, capped_retry_used

    def _log_compaction_rejected(
        self,
        reason: str,
        *,
        tokens_before: int,
        tokens_after: int,
        messages: Optional[List[Dict[str, Any]]] = None,
        detail: str = "",
    ) -> None:
        """Record and log a discarded pass with a machine-greppable event."""
        self._last_compression_status = "rejected"
        self._last_compression_noop_reason = reason
        self._last_compaction_rejection = {
            "reason": reason,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "floor_tokens": self._monotonic_floor_tokens(tokens_before),
            "messages": len(messages) if messages else 0,
            "detail": detail,
        }
        logger.warning(
            "LCM_EVENT compaction_rejected %s",
            self._last_compaction_rejection,
        )

    def _discard_monotonic_compaction_pass(
        self,
        reason: str,
        *,
        messages: List[Dict[str, Any]],
        tokens_before: int,
        tokens_after: int,
        recovery_assembly_cap: Optional[int],
        threshold_full_sweep_active: bool = False,
        detail: str = "",
    ) -> List[Dict[str, Any]]:
        """Discard one non-shrinking pass and keep the pre-pass context."""
        self._log_compaction_rejected(
            reason,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            messages=messages,
            detail=detail,
        )
        retained = self._sanitize_active_context_messages(
            messages,
            insert_missing_tool_stubs=False,
        )
        self._ingest_cursor = len(retained)
        self._ingest_cursor_needs_reconcile = False
        if recovery_assembly_cap is not None:
            # A discarded pass leaves the request over its recovery cap; the
            # host's deterministic truncation remains the last lever.
            self._last_overflow_recovery_failed = True
        if threshold_full_sweep_active and isinstance(
            getattr(self, "_last_threshold_full_sweep", None), dict
        ):
            self._last_threshold_full_sweep = {
                **self._last_threshold_full_sweep,
                "status": "rejected",
                "stop_reason": reason,
                "tokens_after": tokens_after,
            }
        self._write_generated_ignored_placeholder_hash_counts(
            self._generated_placeholder_digest_budget_for_active_replay(retained)
        )
        self._write_generated_ignored_placeholder_hash_ordinals(
            self._generated_placeholder_digest_ordinals_for_active_replay(retained)
        )
        return retained

    def _working_leaf_chunk_tokens(self, raw_tokens_outside_tail: int) -> int:
        base = max(1, self._config.leaf_chunk_tokens)
        if not self._config.dynamic_leaf_chunk_enabled:
            return base
        ceiling = max(base, self._config.dynamic_leaf_chunk_max)
        working = base
        while working < ceiling and raw_tokens_outside_tail > working * 2:
            working = min(ceiling, working * 2)
        return working

    def _select_oldest_leaf_chunk(
        self,
        candidate_raw: List[Dict[str, Any]],
        working_leaf_chunk_tokens: int,
    ) -> List[Dict[str, Any]]:
        selected: list[Dict[str, Any]] = []
        used = 0
        for msg in candidate_raw:
            msg_tokens = count_message_tokens(msg)
            if used + msg_tokens > working_leaf_chunk_tokens and selected:
                break
            selected.append(msg)
            used += msg_tokens
        return selected

    def compress(self, messages: List[Dict[str, Any]],
                 current_tokens: int = None,
                 focus_topic: Optional[str] = None,
                 force: bool = False) -> List[Dict[str, Any]]:
        """Run compaction and leave a terminal public status on every failure."""
        try:
            self._compress_boundary_marker = None
            # Publish this attempt's engine-side progress (t_d8329461): without it the host's one
            # ``context compression attempt telemetry`` line logs the bare seed on this path and a
            # stalled pass cannot be told from a working one.
            with progress_telemetry.attempt_scope(
                self,
                current_tokens=current_tokens,
                messages=messages,
            ):
                result = self._compress_impl(
                    messages,
                    current_tokens=current_tokens,
                    focus_topic=focus_topic,
                    force=force,
                )
            self._remember_compress_boundary(messages, result)
            return result
        except BaseException:
            self._last_compression_status = "error"
            self._last_compression_noop_reason = ""
            raise

    def _remember_compress_boundary(
        self,
        messages: List[Dict[str, Any]],
        result: List[Dict[str, Any]],
    ) -> None:
        """Record what compress() consumed so the host's boundary flush is a no-op.

        Hermes closes an in-place compaction by calling
        ``on_session_end(sid, <pre-compaction list>)`` and then
        ``on_session_start(sid, boundary_reason="compression")``.  compress()
        has already ingested the whole pre-compaction list and rebased the
        cursor to the returned (shorter) list, so flushing the long list
        against the short cursor re-stores its tail and leaves the cursor at
        the long length, which then skips the next appended messages
        (upstream #645).
        """
        self._compress_boundary_marker = None
        if not messages or not self._session_id or self._bypasses_lcm_context_management():
            return
        fingerprint = compress_boundary_fingerprint(messages)
        if fingerprint is None:
            return
        self._compress_boundary_marker = {
            "session_id": self._session_id,
            "conversation_id": self._conversation_id,
            "input_len": len(messages),
            "input_fingerprint": fingerprint,
            "output_len": len(result) if isinstance(result, list) else -1,
            "cursor_after": self._ingest_cursor,
        }

    def _compress_impl(self, messages: List[Dict[str, Any]],
                       current_tokens: int = None,
                       focus_topic: Optional[str] = None,
                       force: bool = False) -> List[Dict[str, Any]]:
        """Main compaction entry point.

        1. Ingest any new messages into the store
        2. Identify messages outside the fresh tail
        3. Summarize them into DAG leaf nodes
        4. Check if condensation is needed
        5. Assemble new active context: summaries + fresh tail
        """
        if not messages:
            self._last_compression_status = "noop"
            self._last_compression_noop_reason = "empty message list"
            return messages

        self._last_compression_status = "running"
        self._last_compression_noop_reason = ""
        _compress_started = time.perf_counter()

        self._maybe_reclassify_late_auxiliary_before_compaction_write()
        if self._bypasses_lcm_context_management():
            bypass_current_tokens = current_tokens
            if bypass_current_tokens is None or bypass_current_tokens <= 0:
                auxiliary_session_id = self._thread_context_session_id()
                if auxiliary_session_id:
                    auxiliary_prompt_tokens = self._current_auxiliary_prompt_tokens(
                        auxiliary_session_id
                    )
                    if auxiliary_prompt_tokens > 0:
                        bypass_current_tokens = auxiliary_prompt_tokens
            return self._compress_lcm_bypassed_session(
                messages,
                current_tokens=bypass_current_tokens,
                focus_topic=focus_topic,
                force=force,
            )

        observed_prompt_tokens = current_tokens if current_tokens is not None else None
        force_overflow = self._should_force_overflow_recovery(
            observed_tokens=observed_prompt_tokens,
            messages=messages,
        )
        # NOTE: deliberately do NOT clear the spend guard on force_overflow.
        # force_overflow is automatic (set every turn the prompt exceeds the
        # assembly cap), which is exactly the sustained-over-cap state a runaway
        # compaction loop produces - clearing it per turn would defeat the guard
        # in the case it exists for. A tripped guard still converges the
        # emergency via deterministic L3 truncation (no LLM spend).
        recovery_assembly_cap = (
            self._overflow_recovery_assembly_cap(
                observed_tokens=observed_prompt_tokens,
                messages=messages,
            )
            if force_overflow
            else None
        )

        # Step 1: Ingest new messages into the immutable store. Work from a
        # replay-safe view so quarantined assistant loops do not enter summaries
        # or provider context after the durable row has been written.
        native_save = self._take_session_end_preflight(messages)
        working_messages = self._ingest_messages(messages)
        save_evidence, save_leaf_inputs = self._session_end_leaf_inputs(messages, working_messages, native_save)
        save_published: dict[int, SummaryNode] = {}
        ingest_cleanup_changed_active_context = working_messages != messages
        cleanup_only_due_to_boundary_cooldown = bool(
            self._preflight_cleanup_only_due_to_boundary_cooldown
            and not force_overflow
        )
        self._preflight_cleanup_only_due_to_boundary_cooldown = False
        if cleanup_only_due_to_boundary_cooldown:
            sanitized_messages = self._sanitize_active_context_messages(
                working_messages,
                insert_missing_tool_stubs=False,
            )
            self._refresh_raw_backlog_debt(
                sanitized_messages,
                observed_tokens=observed_prompt_tokens,
            )
            self._ingest_cursor = len(sanitized_messages)
            self._last_compression_status = "sanitized"
            self._last_compression_noop_reason = ""
            self._write_generated_ignored_placeholder_hash_counts(
                self._generated_placeholder_digest_budget_for_active_replay(
                    sanitized_messages
                )
            )
            self._write_generated_ignored_placeholder_hash_ordinals(
                self._generated_placeholder_digest_ordinals_for_active_replay(
                    sanitized_messages
                )
            )
            return sanitized_messages
        anchor_source_messages = list(working_messages)
        pressure_messages = messages if len(messages) == len(working_messages) else working_messages
        leaf_compacted_this_turn = False
        dropped_replayed_scaffold_messages = False
        leaf_passes = 0
        estimated_active_tokens = (
            observed_prompt_tokens
            if observed_prompt_tokens is not None and observed_prompt_tokens > 0
            else count_messages_tokens(messages)
        )
        threshold_full_sweep_active = bool(
            self._config.threshold_full_sweep_enabled
            and not force_overflow
            and self.threshold_tokens > 0
            and estimated_active_tokens >= self.threshold_tokens
        )
        sweep_deadline = time.monotonic() + _THRESHOLD_FULL_SWEEP_MAX_SECONDS
        configured_sweep_target = int(self._config.summary_prefix_target_tokens)
        sweep_target_tokens = max(
            1,
            configured_sweep_target
            if configured_sweep_target > 0
            else int(self._config.leaf_chunk_tokens),
        )
        sweep_summary_prefix_before = (
            self._summary_frontier_tokens() if threshold_full_sweep_active else 0
        )
        if threshold_full_sweep_active:
            self._last_threshold_full_sweep = {
                "status": "running",
                "leaf_passes": 0,
                "condensation_passes": 0,
                "total_passes": 0,
                "duration_ms": 0.0,
                "tokens_before": estimated_active_tokens,
                "tokens_after": estimated_active_tokens,
                "summary_prefix_tokens_before": sweep_summary_prefix_before,
                "summary_prefix_tokens_after": sweep_summary_prefix_before,
                "summary_prefix_target_tokens": sweep_target_tokens,
                "stop_reason": "",
                "budget_exhausted": False,
            }
        critical_budget_pressure = self._critical_budget_pressure_reached(
            observed_tokens=observed_prompt_tokens,
            messages=working_messages,
        )
        deferred_maintenance_active = (
            not force_overflow
            and not threshold_full_sweep_active
            and self._should_run_deferred_maintenance(
                working_messages,
                observed_tokens=observed_prompt_tokens,
            )
        )
        if deferred_maintenance_active:
            self._lifecycle.record_maintenance_attempt(self._conversation_id)
        base_max_leaf_passes = 4 if self._config.dynamic_leaf_chunk_enabled else 1
        max_leaf_passes = base_max_leaf_passes
        if threshold_full_sweep_active:
            max_leaf_passes = _THRESHOLD_FULL_SWEEP_MAX_PASSES
        if deferred_maintenance_active:
            max_leaf_passes = max(1, self._config.deferred_maintenance_max_passes)

        explicit_focus_topic = focus_topic is not None

        noop_reason = "no eligible raw backlog outside fresh tail"
        sweep_stop_reason = ""
        sweep_raw_drained = False
        # Per-pass wall-clock cap (LCM_PASS_TIMEOUT_SECONDS, 0 = off). Unbounded
        # leaf passes have cost 214-476 s each on the shared local model, so a
        # worker burned 10-20 min of wall time in compaction and still failed.
        pass_timeout_seconds = self._pass_timeout_seconds()
        pass_deadline = (
            time.monotonic() + pass_timeout_seconds if pass_timeout_seconds > 0 else None
        )
        dependent_reply_message_ids: set[int] = set()
        preexisting_dependent_reply_records = self._load_generated_ignored_dependent_reply_records()

        while leaf_passes < max_leaf_passes:
            if threshold_full_sweep_active and time.monotonic() >= sweep_deadline:
                sweep_stop_reason = "time_budget_exhausted"
                break
            if pass_deadline is not None and time.monotonic() >= pass_deadline:
                noop_reason = "pass_timeout"
                sweep_stop_reason = sweep_stop_reason or "pass_timeout"
                logger.warning(
                    "LCM compaction pass abandoned at the wall-clock cap "
                    "(%.1fs, %d leaf pass(es) committed)",
                    pass_timeout_seconds,
                    leaf_passes,
                )
                break
            fresh_tail_start = self._fresh_tail_start(pressure_messages)

            # Keep only a real system prompt anchored. Gateway sessions may
            # pass only conversation messages, so index 0 can be an old user
            # turn; that must remain eligible for compaction instead of being
            # replayed forever as fresh-looking intent.
            leading_anchor_count = self._leading_anchor_count(working_messages)
            if fresh_tail_start <= leading_anchor_count:
                noop_reason = "no eligible raw backlog outside fresh tail"
                if threshold_full_sweep_active:
                    sweep_raw_drained = True
                    sweep_stop_reason = "raw_prefix_drained"
                break

            candidate_start = leading_anchor_count
            while (
                candidate_start < fresh_tail_start
                and self._is_replayed_context_scaffold_message(working_messages[candidate_start])
            ):
                candidate_start += 1
            if candidate_start > leading_anchor_count:
                dropped_replayed_scaffold_messages = True
                working_messages = working_messages[:leading_anchor_count] + working_messages[candidate_start:]
                pressure_messages = pressure_messages[:leading_anchor_count] + pressure_messages[candidate_start:]
                candidate_start = leading_anchor_count
                fresh_tail_start = self._fresh_tail_start(pressure_messages)
                if fresh_tail_start <= leading_anchor_count:
                    noop_reason = "selected leaf chunk lacks raw store lineage"
                    break

            if candidate_start < fresh_tail_start:
                self._current_compress_store_ids_by_message_id = self._get_store_id_map_for_messages(
                    working_messages[leading_anchor_count:]
                )
                compactable_pairs = list(
                    zip(
                        working_messages[candidate_start:fresh_tail_start],
                        pressure_messages[candidate_start:fresh_tail_start],
                    )
                )
                kept_working: list[Dict[str, Any]] = []
                kept_pressure: list[Dict[str, Any]] = []
                dropped_ignored_backlog = False
                drop_dependent_reply = False
                for working_msg, pressure_msg in compactable_pairs:
                    role = str(working_msg.get("role") or "")
                    content_text = text_content_for_pattern_matching(working_msg.get("content")) or ""
                    generated_dependent_reply = self._is_generated_ignored_dependent_reply(
                        working_msg,
                        content_text,
                    )
                    volatile_digest = self._active_replay_placeholder_digest(content_text)
                    generated_volatile_placeholder = (
                        self._is_volatile_ignored_quarantine_placeholder(working_msg, content_text)
                        and volatile_digest is not None
                        and volatile_digest in self._load_generated_ignored_placeholder_hashes()
                    )
                    if (
                        self._matches_ignore_message_patterns(working_msg)
                        or self._matches_ignore_message_patterns(pressure_msg)
                        or self._mapped_stored_row_matches_ignore_message_patterns(working_msg)
                        or self._is_ignored_active_replay_placeholder(working_msg, content_text)
                        or generated_volatile_placeholder
                    ):
                        dropped_ignored_backlog = True
                        if role in {"user", "system", "tool", "assistant"}:
                            drop_dependent_reply = True
                        continue
                    if generated_dependent_reply:
                        dependent_reply_message_ids.add(id(working_msg))
                        if role in {"assistant", "tool"}:
                            drop_dependent_reply = True
                    if drop_dependent_reply and role in {"assistant", "tool"}:
                        dependent_reply_message_ids.add(id(working_msg))
                        self._remember_generated_ignored_dependent_reply(working_msg, content_text)
                    if role in {"user", "system"}:
                        drop_dependent_reply = False
                    kept_working.append(working_msg)
                    kept_pressure.append(pressure_msg)
                drop_dependent_reply_into_tail = drop_dependent_reply
                if dropped_ignored_backlog:
                    dropped_replayed_scaffold_messages = True
                    working_messages = (
                        working_messages[:candidate_start]
                        + kept_working
                        + working_messages[fresh_tail_start:]
                    )
                    pressure_messages = (
                        pressure_messages[:candidate_start]
                        + kept_pressure
                        + pressure_messages[fresh_tail_start:]
                    )
                    fresh_tail_start = self._fresh_tail_start(pressure_messages)
                if drop_dependent_reply_into_tail:
                    tail_scan_start = max(fresh_tail_start, leading_anchor_count)
                    pending_tail_dependents: list[tuple[Dict[str, Any], str]] = []
                    saw_tail_boundary = False
                    for tail_msg in working_messages[tail_scan_start:]:
                        if not isinstance(tail_msg, dict):
                            continue
                        tail_role = str(tail_msg.get("role") or "")
                        if tail_role in {"user", "system"}:
                            saw_tail_boundary = True
                            break
                        if tail_role in {"assistant", "tool"}:
                            tail_text = text_content_for_pattern_matching(tail_msg.get("content")) or ""
                            self._remember_generated_ignored_dependent_reply(tail_msg, tail_text)
                            pending_tail_dependents.append((tail_msg, tail_text))
                    if saw_tail_boundary or leading_anchor_count > 0 or kept_working:
                        for tail_msg, _tail_text in pending_tail_dependents:
                            dependent_reply_message_ids.add(id(tail_msg))
                if dropped_ignored_backlog and fresh_tail_start <= leading_anchor_count:
                    noop_reason = "selected leaf chunk lacks raw store lineage"
                    break

            # Auto-derive focus topic from the post-filter compaction view when
            # not explicitly provided.  The derived focus is summarizer-visible,
            # so it must follow the same ignored-message filtering as the leaf
            # chunk itself.
            if not explicit_focus_topic:
                focus_topic = self._derive_auto_focus_topic(working_messages)

            candidate_raw = working_messages[leading_anchor_count:fresh_tail_start]
            if not candidate_raw:
                noop_reason = "no eligible raw backlog outside fresh tail"
                if threshold_full_sweep_active:
                    sweep_raw_drained = True
                    sweep_stop_reason = "raw_prefix_drained"
                break

            pressure_candidate_raw = pressure_messages[leading_anchor_count:fresh_tail_start]
            raw_tokens_outside_tail = count_messages_tokens(pressure_candidate_raw)
            if threshold_full_sweep_active:
                working_leaf_chunk_tokens = self._working_leaf_chunk_tokens(
                    raw_tokens_outside_tail
                )
                to_compact = self._select_oldest_leaf_chunk(
                    candidate_raw,
                    working_leaf_chunk_tokens,
                )
            elif self._config.dynamic_leaf_chunk_enabled:
                working_leaf_chunk_tokens = self._working_leaf_chunk_tokens(raw_tokens_outside_tail)
                if raw_tokens_outside_tail < working_leaf_chunk_tokens and not force_overflow:
                    if not (deferred_maintenance_active and critical_budget_pressure):
                        noop_reason = (
                            "raw backlog outside fresh tail is below leaf chunk threshold"
                        )
                        break
                if force_overflow:
                    to_compact = candidate_raw
                else:
                    to_compact = self._select_oldest_leaf_chunk(candidate_raw, working_leaf_chunk_tokens)
            else:
                if raw_tokens_outside_tail < self._config.leaf_chunk_tokens and not force_overflow:
                    if not (deferred_maintenance_active and critical_budget_pressure):
                        noop_reason = (
                            "raw backlog outside fresh tail is below leaf chunk threshold"
                        )
                        break
                to_compact = candidate_raw

            if not to_compact:
                noop_reason = "no eligible leaf chunk selected"
                break

            selected_raw_chunk = to_compact
            summary_input_chunk = [
                message for message in selected_raw_chunk if id(message) not in dependent_reply_message_ids
            ]
            if not summary_input_chunk:
                compacted_chunk = selected_raw_chunk
                source_tokens = count_messages_tokens(selected_raw_chunk)
                summary_text = (
                    "Filtered replies derived from ignored messages.\n"
                    "[Expand for details: ignored-dependent reply]"
                )
                _level = 0
                _rescue_attempts = 0
                _chunk_summary_ms: Optional[int] = None
            else:
                # Pre-compaction extraction: best-effort, never blocks compaction.
                # Use the same dependency-filtered view as summarization so ignored
                # turns cannot leak through derived assistant/tool replies.
                if self._config.extraction_enabled:
                    extraction_timeout = None
                    if threshold_full_sweep_active:
                        extraction_timeout = max(0.001, sweep_deadline - time.monotonic())
                    self._run_pre_compaction_extraction(
                        summary_input_chunk,
                        timeout_seconds=extraction_timeout,
                    )
                if bool(
                    getattr(
                        self._config,
                        "assertion_extraction_enabled",
                        False,
                    )
                ):
                    self._schedule_pre_compaction_assertions(summary_input_chunk)

                _chunk_started_at = time.monotonic()
                try:
                    summary_kwargs: dict[str, Any] = {"focus_topic": focus_topic}
                    if threshold_full_sweep_active:
                        summary_kwargs["deadline"] = sweep_deadline
                    elif pass_deadline is not None:
                        summary_kwargs["deadline"] = pass_deadline
                    (
                        compacted_chunk,
                        source_tokens,
                        summary_text,
                        _level,
                        _rescue_attempts,
                    ) = self._summarize_leaf_chunk_with_rescue(
                        summary_input_chunk,
                        **summary_kwargs,
                    )
                    _chunk_summary_ms = int((time.monotonic() - _chunk_started_at) * 1000)
                except TimeoutError as exc:
                    if pass_deadline is not None and not threshold_full_sweep_active:
                        noop_reason = "pass_timeout"
                        logger.warning(
                            "LCM compaction pass abandoned at the wall-clock cap "
                            "during leaf summarization (%d leaf pass(es) committed): %s",
                            leaf_passes,
                            exc,
                        )
                        break
                    if threshold_full_sweep_active and leaf_compacted_this_turn:
                        sweep_stop_reason = "leaf_summary_error"
                        logger.warning(
                            "LCM threshold full sweep stopped after %d persisted leaf pass(es): %s",
                            leaf_passes,
                            exc,
                        )
                        break
                    raise
                except Exception as exc:
                    if threshold_full_sweep_active and leaf_compacted_this_turn:
                        sweep_stop_reason = "leaf_summary_error"
                        logger.warning(
                            "LCM threshold full sweep stopped after %d persisted leaf pass(es): %s",
                            leaf_passes,
                            exc,
                        )
                        break
                    raise
            compacted_summary_ids = {id(message) for message in compacted_chunk}
            compacted_positions = [
                idx for idx, message in enumerate(selected_raw_chunk) if id(message) in compacted_summary_ids
            ]
            last_compacted_raw_pos = max(compacted_positions) if compacted_positions else len(compacted_chunk) - 1
            last_consumed_raw_pos = last_compacted_raw_pos
            while (
                last_consumed_raw_pos + 1 < len(selected_raw_chunk)
                and id(selected_raw_chunk[last_consumed_raw_pos + 1]) in dependent_reply_message_ids
            ):
                last_consumed_raw_pos += 1
            source_lookup_chunk = selected_raw_chunk[: last_consumed_raw_pos + 1]
            selected_raw_len = len(source_lookup_chunk)
            remaining_messages = working_messages[leading_anchor_count + selected_raw_len:]
            source_tokens = count_messages_tokens(source_lookup_chunk)

            source_lineage_chunk = [
                message for message in source_lookup_chunk if id(message) not in dependent_reply_message_ids
            ]
            source_store_ids = self._get_store_ids_for_messages(source_lineage_chunk)
            source_store_ids = sorted(dict.fromkeys(source_store_ids))
            consumed_store_ids = self._get_store_ids_for_messages(source_lookup_chunk)
            consumed_store_ids = sorted(dict.fromkeys(consumed_store_ids))
            earliest_at, latest_at = self._store.get_time_bounds(source_store_ids)
            summary_tokens = count_tokens(summary_text)

            node = SummaryNode(
                session_id=self._session_id,
                depth=0,
                summary=summary_text,
                token_count=summary_tokens,
                source_token_count=source_tokens,
                source_ids=source_store_ids,
                source_type="messages",
                created_at=time.time(),
                earliest_at=earliest_at,
                latest_at=latest_at,
                expand_hint=self._extract_expand_hint(summary_text),
            )
            self._dag.add_node(node)
            if save_leaf_inputs:
                expected_sources = [
                    entry[1] for msg in source_lineage_chunk
                    if (entry := save_leaf_inputs.get(id(msg))) is not None and entry[0] is msg
                ]
                if (node.node_id > 0 and expected_sources and len(expected_sources) == len(source_lineage_chunk)
                        and expected_sources == source_store_ids):
                    save_published[node.node_id] = node
            self._invalidate_rollups_for_published_node(node)
            self._maybe_gc_compacted_tool_results(compacted_chunk, source_store_ids)
            self._last_compacted_store_id = max(consumed_store_ids) if consumed_store_ids else 0
            self._persist_frontier_marker()

            pressure_remaining_messages = pressure_messages[leading_anchor_count + selected_raw_len:]
            working_messages = working_messages[:leading_anchor_count] + remaining_messages
            pressure_messages = pressure_messages[:leading_anchor_count] + pressure_remaining_messages
            leaf_compacted_this_turn = True
            leaf_passes += 1
            progress_telemetry.note_leaf_pass_committed(
                self, level=_level, duration_ms=_chunk_summary_ms
            )
            estimated_active_tokens = max(0, estimated_active_tokens - source_tokens + summary_tokens)

            if threshold_full_sweep_active:
                leading_anchor_count = self._leading_anchor_count(working_messages)
                remaining_fresh_tail_start = self._fresh_tail_start(pressure_messages)
                remaining_raw = working_messages[
                    leading_anchor_count:remaining_fresh_tail_start
                ]
                if not remaining_raw:
                    sweep_raw_drained = True
                    sweep_stop_reason = "raw_prefix_drained"
                    break
                continue

            if not self._config.dynamic_leaf_chunk_enabled:
                break

            if not force_overflow:
                if (not deferred_maintenance_active) and self.threshold_tokens > 0 and estimated_active_tokens < self.threshold_tokens:
                    break
                leading_anchor_count = self._leading_anchor_count(working_messages)
                remaining_fresh_tail_start = self._fresh_tail_start(pressure_messages)
                remaining_raw = working_messages[
                    leading_anchor_count:remaining_fresh_tail_start
                ]
                if not remaining_raw:
                    break
                pressure_remaining_raw = pressure_messages[
                    leading_anchor_count:remaining_fresh_tail_start
                ]
                remaining_raw_tokens = count_messages_tokens(pressure_remaining_raw)
                remaining_threshold = self._working_leaf_chunk_tokens(remaining_raw_tokens)
                if remaining_raw_tokens < remaining_threshold:
                    if not (deferred_maintenance_active and critical_budget_pressure):
                        break

        if (
            threshold_full_sweep_active
            and not sweep_raw_drained
            and not sweep_stop_reason
            and leaf_passes >= max_leaf_passes
        ):
            sweep_stop_reason = "pass_budget_exhausted"

        if not leaf_compacted_this_turn:
            self._refresh_raw_backlog_debt(
                working_messages,
                observed_tokens=observed_prompt_tokens,
            )
            if force_overflow and len(messages) >= 1:
                leading_anchor_count = self._leading_anchor_count(working_messages)
                compressed = self._assemble_overflow_recovery_context(
                    working_messages[0] if leading_anchor_count else None,
                    working_messages[leading_anchor_count:],
                    assembly_cap_override=recovery_assembly_cap,
                )
                return self._finalize_forced_overflow_result(
                    working_messages,
                    compressed,
                    assembly_cap_override=recovery_assembly_cap,
                    ingest_cleanup_changed_active_context=ingest_cleanup_changed_active_context,
                )
            active_context_messages = self._drop_preexisting_generated_ignored_dependent_eof_replies(
                working_messages,
                preexisting_dependent_reply_records,
            )
            if dropped_replayed_scaffold_messages:
                leading_anchor_count = self._leading_anchor_count(active_context_messages)
                anchor_leading_count = self._leading_anchor_count(anchor_source_messages)
                self._pending_context_anchor_messages = anchor_source_messages[anchor_leading_count:]
                try:
                    sanitized_messages = self._assemble_context(
                        active_context_messages[0] if leading_anchor_count else None,
                        active_context_messages[leading_anchor_count:],
                        assembly_cap_override=recovery_assembly_cap,
                    )
                finally:
                    self._pending_context_anchor_messages = None
            else:
                sanitized_messages = self._sanitize_active_context_messages(
                    active_context_messages,
                    insert_missing_tool_stubs=False,
                )
            if sanitized_messages != working_messages or ingest_cleanup_changed_active_context:
                # _ingest_messages() already advanced the cursor to the original
                # active-context length. If the host continues from a sanitized
                # or reassembled context, keeping the old cursor could make the
                # next appended messages look already ingested. This applies to
                # content-only cleanup as well as dropped-message cleanup.
                self._ingest_cursor = len(sanitized_messages)
                self._last_compression_status = "sanitized"
                self._last_compression_noop_reason = ""
            else:
                if dropped_replayed_scaffold_messages:
                    # The active context changed even though no new leaf node was
                    # written. Keep the cursor aligned with the returned context
                    # so the next appended turn is ingested instead of skipped.
                    self._ingest_cursor = len(sanitized_messages)
                self._log_compaction_noop(
                    noop_reason,
                    messages=sanitized_messages,
                    observed_tokens=observed_prompt_tokens,
                )
            if threshold_full_sweep_active:
                duration_ms = (time.perf_counter() - _compress_started) * 1000.0
                self._last_threshold_full_sweep = {
                    **self._last_threshold_full_sweep,
                    "status": "noop",
                    "duration_ms": round(duration_ms, 3),
                    "stop_reason": sweep_stop_reason or noop_reason,
                    "budget_exhausted": sweep_stop_reason
                    in {"pass_budget_exhausted", "time_budget_exhausted"},
                }
            self._write_generated_ignored_placeholder_hash_counts(
                self._generated_placeholder_digest_budget_for_active_replay(sanitized_messages)
            )
            self._write_generated_ignored_placeholder_hash_ordinals(
                self._generated_placeholder_digest_ordinals_for_active_replay(sanitized_messages)
            )
            if self._last_compression_status == "noop" and not dropped_replayed_scaffold_messages:
                return self._preserve_session_end_noop_view(messages, sanitized_messages)
            return sanitized_messages

        # Step 6: Check if condensation is needed. A threshold full sweep only
        # condenses after the eligible raw prefix has been drained, and shares
        # the same total pass/deadline budget as its leaf work.
        condensation_passes = 0
        if threshold_full_sweep_active:
            if sweep_raw_drained:
                remaining_passes = max(
                    0,
                    _THRESHOLD_FULL_SWEEP_MAX_PASSES - leaf_passes,
                )
                condensation_passes, sweep_stop_reason = (
                    self._run_threshold_sweep_condensation(
                        target_tokens=sweep_target_tokens,
                        pass_budget=remaining_passes,
                        deadline=sweep_deadline,
                        focus_topic=focus_topic,
                    )
                )
        else:
            self._maybe_condense(
                focus_topic=focus_topic,
                leaf_compacted_this_turn=True,
                force_overflow=force_overflow,
                critical_budget_pressure=critical_budget_pressure,
            )

        # Step 7: Assemble new active context
        self._refresh_raw_backlog_debt(
            working_messages,
            observed_tokens=observed_prompt_tokens,
        )
        leading_anchor_count = self._leading_anchor_count(working_messages)
        save_assembly = []
        compressed = self._assemble_context_with_anchor(
            working_messages,
            anchor_source_messages,
            leading_anchor_count,
            recovery_assembly_cap,
            **({"_save_assembly": save_assembly} if save_published else {}),
        )
        # Token-monotonic invariant (t_12a89f21): a pass may never commit a
        # larger assembled request than the one it replaced. Message count is
        # not the metric the host fails on — assembled request tokens are.
        (
            compressed,
            monotonic_rejection_reason,
            monotonic_tokens_before,
            monotonic_tokens_after,
            monotonic_capped_retry,
        ) = self._enforce_token_monotonic_assembly(
            assembled=compressed,
            messages=messages,
            working_messages=working_messages,
            anchor_source_messages=anchor_source_messages,
            leading_anchor_count=leading_anchor_count,
            recovery_assembly_cap=recovery_assembly_cap,
        )
        if monotonic_rejection_reason is not None:
            return self._discard_monotonic_compaction_pass(
                monotonic_rejection_reason,
                messages=messages,
                tokens_before=monotonic_tokens_before,
                tokens_after=monotonic_tokens_after,
                recovery_assembly_cap=recovery_assembly_cap,
                threshold_full_sweep_active=threshold_full_sweep_active,
                detail=(
                    f"{leaf_passes} leaf pass(es), "
                    f"{len(self._dag.get_session_nodes(self._session_id))} DAG nodes"
                ),
            )
        if monotonic_tokens_after > monotonic_tokens_before * _MONOTONIC_SAVINGS_FLOOR and leaf_passes:
            logger.info(
                "LCM compaction #%d kept under-floor reduction: %d → %d tokens "
                "(floor %d, capped retry %s)",
                self.compression_count + 1,
                monotonic_tokens_before,
                monotonic_tokens_after,
                self._monotonic_floor_tokens(monotonic_tokens_before),
                "used" if monotonic_capped_retry else "not used",
            )
        self.compression_count += 1
        self._last_compaction_duration_ms = (time.perf_counter() - _compress_started) * 1000.0
        logger.info(
            "LCM leaf compaction finished in %.1fms", self._last_compaction_duration_ms
        )
        self._last_compression_status = "compacted"
        self._last_compression_noop_reason = ""
        if recovery_assembly_cap is None:
            self._last_overflow_recovery_failed = False
        else:
            self._last_overflow_recovery_failed = count_messages_tokens(compressed) > recovery_assembly_cap
            if self._last_overflow_recovery_failed:
                logger.warning(
                    "LCM overflow recovery could not get under cap=%d after compaction; returning best-effort context (%d tokens)",
                    recovery_assembly_cap,
                    count_messages_tokens(compressed),
                )
        # Reset cursor to the length of the compressed context so that
        # only messages appended *after* this point get ingested next time.
        self._ingest_cursor = len(compressed)
        self._ingest_cursor_needs_reconcile = False

        logger.info(
            "LCM compaction #%d: %d messages → %d (%d leaf pass%s, %d→%d tokens, %d DAG nodes%s)",
            self.compression_count,
            len(messages),
            len(compressed),
            leaf_passes,
            "es" if leaf_passes != 1 else "",
            count_messages_tokens(messages),
            count_messages_tokens(compressed),
            len(self._dag.get_session_nodes(self._session_id)),
            ", forced overflow recovery" if force_overflow else "",
        )

        # ── Active-context cleanup / tool-pair guardrail (same as _assemble_context) ──
        # compress() output is consumed directly by the main loop in some
        # edge cases (e.g. forced overflow recovery bypassing _assemble_context).
        compressed = self._sanitize_active_context_messages(compressed)
        self._remember_session_end_compaction(
            save_evidence, compressed, save_published, save_assembly, native_save, save_leaf_inputs,
        )
        if threshold_full_sweep_active:
            total_passes = leaf_passes + condensation_passes
            duration_ms = (time.perf_counter() - _compress_started) * 1000.0
            final_stop_reason = sweep_stop_reason or "raw_prefix_drained"
            partial_stop_reasons = {
                "pass_budget_exhausted",
                "time_budget_exhausted",
                "leaf_summary_error",
                "condensation_error",
                "condensation_no_progress",
                "no_same_depth_condensation_group",
            }
            self._last_threshold_full_sweep = {
                "status": "partial" if final_stop_reason in partial_stop_reasons else "completed",
                "leaf_passes": leaf_passes,
                "condensation_passes": condensation_passes,
                "total_passes": total_passes,
                "duration_ms": round(duration_ms, 3),
                "tokens_before": self._last_threshold_full_sweep["tokens_before"],
                "tokens_after": count_messages_tokens(compressed),
                "summary_prefix_tokens_before": sweep_summary_prefix_before,
                "summary_prefix_tokens_after": self._summary_frontier_tokens(),
                "summary_prefix_target_tokens": sweep_target_tokens,
                "stop_reason": final_stop_reason,
                "budget_exhausted": final_stop_reason
                in {"pass_budget_exhausted", "time_budget_exhausted"},
            }
        self._write_generated_ignored_placeholder_hash_counts(
            self._generated_placeholder_digest_budget_for_active_replay(compressed)
        )
        self._write_generated_ignored_placeholder_hash_ordinals(
            self._generated_placeholder_digest_ordinals_for_active_replay(compressed)
        )
        record_successful_compaction = getattr(
            self,
            "_record_successful_compaction_telemetry",
            None,
        )
        if callable(record_successful_compaction):
            record_successful_compaction()

        return compressed
