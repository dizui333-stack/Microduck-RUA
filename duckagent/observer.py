"""Offline lightweight asynchronous mid-action Observer (Task D / D.1).

Inspired by RPent's `begin_act` / `end_act` / `submit_act_step` / `_handle_mid_act_verdict`,
implemented cleanly with Python 3.11 standard library and injectable SimClock (no models,
no images, no real network/hardware).

Key invariants:
1. Exact validation on episode_id, session_id (when bound), active (action_id, action_seq)
   generation, and registered eligible frames (matching observation.capture_seq == frame_seq).
2. Unsubmitted, skipped-hole, ineligible (min_steps_before_eval), expired (by receiver local
   registration time), duplicate, out-of-order, old-generation, and future-generation verdicts
   are strictly rejected with recorded discard reasons and NEVER advance evaluation watermarks.
3. Multi-frame sliding confirmation window for task anomalies.
4. Duplicate confirmed anomalies for the same action interrupt AT MOST ONCE.
5. External callbacks and conditional command_source preemption ALWAYS run outside observer._lock;
   command_source preemption validates (session_id, episode_id, action_id, action_seq) atomically
   under command_source._lock so an interleaved action switch is never wrongly halted.
6. Task anomaly windows NEVER delay or replace AgentCommandSource's local timeout protection.
7. Records capture_time_s, received_mono_s, registered_mono_s, and executed_mono_s separately.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
import threading
from typing import Any, Callable

from duckagent.command_source import AgentCommandSource, MonotonicClock
from duckagent.contracts import ContractValidationError, Observation, SimClock


def _require_non_empty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractValidationError(f"{name} must be a non-empty str")
    return value


def _require_optional_non_empty_str(name: str, value: Any) -> str | None:
    if value is None:
        return None
    return _require_non_empty_str(name, value)


def _require_int_not_bool(name: str, value: Any, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(f"{name} must be int (not bool)")
    if value < min_value:
        raise ContractValidationError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError(f"{name} must be finite number (not bool)")
    out = float(value)
    if not math.isfinite(out):
        raise ContractValidationError(f"{name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class ObserverConfig:
    """Configuration for lightweight mid-action AsyncObserver."""

    confirm_count: int = 2
    min_steps_before_eval: int = 0
    max_verdict_age_s: float = 0.50

    def __post_init__(self) -> None:
        _require_int_not_bool("confirm_count", self.confirm_count, min_value=1)
        _require_int_not_bool(
            "min_steps_before_eval", self.min_steps_before_eval, min_value=0
        )
        max_age = _require_finite_float("max_verdict_age_s", self.max_verdict_age_s)
        if max_age <= 0.0:
            raise ContractValidationError(
                f"max_verdict_age_s must be > 0, got {max_age}"
            )
        object.__setattr__(self, "max_verdict_age_s", max_age)


@dataclass(frozen=True)
class _RegisteredFrame:
    """Receiver-side registration record for a submitted step frame."""

    episode_id: str
    action_id: str
    action_seq: int
    frame_seq: int
    capture_seq: int
    step_index: int
    eligible_for_eval: bool
    capture_time_s: float
    registered_mono_s: float


@dataclass(frozen=True)
class ActStepSnapshot:
    """Buffered latest step snapshot placed into the non-blocking observer mailbox."""

    episode_id: str
    action_id: str
    action_seq: int
    frame_seq: int
    step_index: int
    tool_name: str
    observation: Observation
    capture_time_s: float
    received_mono_s: float
    session_id: str | None = None


@dataclass(frozen=True)
class ObserverVerdict:
    """Evaluation verdict produced asynchronously for a specific (episode, action, frame)."""

    episode_id: str
    action_id: str
    action_seq: int
    frame_seq: int
    anomaly: bool
    reason: str = ""
    capture_time_s: float = 0.0
    received_mono_s: float = 0.0
    session_id: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str("episode_id", self.episode_id)
        _require_non_empty_str("action_id", self.action_id)
        _require_int_not_bool("action_seq", self.action_seq, min_value=1)
        _require_int_not_bool("frame_seq", self.frame_seq, min_value=0)
        if not isinstance(self.anomaly, bool):
            raise ContractValidationError("anomaly must be bool")
        _require_finite_float("capture_time_s", self.capture_time_s)
        _require_finite_float("received_mono_s", self.received_mono_s)
        _require_optional_non_empty_str("session_id", self.session_id)


@dataclass(frozen=True)
class VerdictDisposition:
    """Audit record for each verdict processed by AsyncObserver._handle_mid_act_verdict."""

    verdict: ObserverVerdict
    status: str  # ok / unconfirmed_anomaly / interrupted / duplicate_anomaly_suppressed / stale_* / rejected_* / interrupt_skipped_*
    interrupted: bool
    capture_time_s: float
    received_mono_s: float
    executed_mono_s: float
    detail: str = ""
    discard_reason: str | None = None
    registered_mono_s: float | None = None


InterruptCallback = Callable[[ObserverVerdict], None]


class AsyncObserver:
    """Lightweight event-driven mid-action observer with exact generation/frame validation."""

    def __init__(
        self,
        *,
        clock: MonotonicClock | None = None,
        config: ObserverConfig | None = None,
        command_source: AgentCommandSource | None = None,
        interrupt_cb: InterruptCallback | None = None,
    ) -> None:
        self._clock: MonotonicClock = clock if clock is not None else SimClock(0.0)
        self.config = config if config is not None else ObserverConfig()
        self._command_source = command_source
        self._interrupt_cb = interrupt_cb
        self._lock = threading.Lock()

        self._closed = False
        self._active_session_id: str | None = None
        self._active_episode_id: str | None = None
        self._active_act_gen: tuple[str, str, int] | None = None
        self._active_action_seq: int = 0
        self._active_tool_name: str | None = None

        self._ended_acts: set[tuple[str, str, int]] = set()
        self._interrupted_acts: set[tuple[str, str, int]] = set()
        self._mid_act_windows: dict[tuple[str, str, int], deque[bool]] = {}
        self._registered_frames: dict[int, _RegisteredFrame] = {}
        self._evaluated_frames: set[int] = set()
        self._mailbox: ActStepSnapshot | None = None
        self._last_submitted_frame_seq: int = -1
        self._last_evaluated_frame_seq: int = -1

        self._history: list[VerdictDisposition] = []
        self._discard_reasons: dict[str, int] = {}
        self._stats: dict[str, int] = {
            "steps_submitted": 0,
            "steps_rejected": 0,
            "steps_rejected_capture_seq_mismatch": 0,
            "verdicts_processed": 0,
            "verdicts_discarded": 0,
            "ok": 0,
            "unconfirmed_anomalies": 0,
            "interrupts_triggered": 0,
            "interrupts_skipped_action_changed": 0,
            "suppressed_duplicate_interrupts": 0,
            "stale": 0,
            "stale_closed": 0,
            "stale_episode": 0,
            "stale_action": 0,
            "stale_frame": 0,
            "rejected_future_action": 0,
            "rejected_unregistered_frame": 0,
            "rejected_ineligible_frame": 0,
            "rejected_expired_verdict": 0,
            "rejected_duplicate_frame": 0,
            "rejected_out_of_order_frame": 0,
        }

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def active_session_id(self) -> str | None:
        with self._lock:
            return self._active_session_id

    @property
    def active_episode_id(self) -> str | None:
        with self._lock:
            return self._active_episode_id

    @property
    def active_action_id(self) -> str | None:
        with self._lock:
            return self._active_act_gen[1] if self._active_act_gen is not None else None

    @property
    def active_action_seq(self) -> int:
        with self._lock:
            return self._active_act_gen[2] if self._active_act_gen is not None else 0

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    @property
    def discard_reasons(self) -> dict[str, int]:
        with self._lock:
            return dict(self._discard_reasons)

    @property
    def history(self) -> list[VerdictDisposition]:
        with self._lock:
            return list(self._history)

    def _window_len(self) -> int:
        return (
            1
            if self.config.confirm_count == 1
            else self.config.confirm_count + 1
        )

    def _record_discard_locked(
        self,
        *,
        verdict: ObserverVerdict,
        status: str,
        discard_reason: str,
        detail: str,
        now: float,
        registered_mono_s: float | None = None,
    ) -> VerdictDisposition:
        self._stats["verdicts_discarded"] += 1
        self._discard_reasons[discard_reason] = (
            self._discard_reasons.get(discard_reason, 0) + 1
        )
        disp = VerdictDisposition(
            verdict=verdict,
            status=status,
            interrupted=False,
            capture_time_s=verdict.capture_time_s,
            received_mono_s=verdict.received_mono_s,
            executed_mono_s=now,
            detail=detail,
            discard_reason=discard_reason,
            registered_mono_s=registered_mono_s,
        )
        self._history.append(disp)
        return disp

    def start_episode(
        self, episode_id: str, *, session_id: str | None = None
    ) -> None:
        """Bind a new episode and reset all per-episode windows, watermarks, and frame registry."""
        _require_non_empty_str("episode_id", episode_id)
        _require_optional_non_empty_str("session_id", session_id)
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot start_episode on a closed AsyncObserver")
            self._active_session_id = session_id
            self._active_episode_id = episode_id
            self._active_act_gen = None
            self._active_action_seq = 0
            self._active_tool_name = None
            self._ended_acts.clear()
            self._interrupted_acts.clear()
            self._mid_act_windows.clear()
            self._registered_frames.clear()
            self._evaluated_frames.clear()
            self._mailbox = None
            self._last_submitted_frame_seq = -1
            self._last_evaluated_frame_seq = -1

    def close(self) -> None:
        """Idempotently close observer; all subsequent steps/verdicts are discarded."""
        with self._lock:
            self._closed = True
            self._active_act_gen = None
            self._active_tool_name = None
            self._registered_frames.clear()
            self._mailbox = None

    def begin_act(
        self,
        *,
        episode_id: str,
        action_id: str,
        action_seq: int,
        tool_name: str = "move",
        session_id: str | None = None,
    ) -> None:
        """Activate mid-action monitoring context (mirrors RPent AsyncObserver.begin_act)."""
        _require_non_empty_str("episode_id", episode_id)
        _require_non_empty_str("action_id", action_id)
        _require_int_not_bool("action_seq", action_seq, min_value=1)
        _require_non_empty_str("tool_name", tool_name)
        _require_optional_non_empty_str("session_id", session_id)

        with self._lock:
            if self._closed:
                return
            if self._active_episode_id is None:
                self._active_episode_id = episode_id
            elif episode_id != self._active_episode_id:
                raise ContractValidationError(
                    f"begin_act episode_id {episode_id!r} != active {self._active_episode_id!r}"
                )
            if action_seq <= self._active_action_seq:
                raise ContractValidationError(
                    f"action_seq {action_seq} must be > previous {self._active_action_seq}"
                )

            # Supersede any prior active action cleanly
            if self._active_act_gen is not None:
                self._ended_acts.add(self._active_act_gen)
                self._mid_act_windows.pop(self._active_act_gen, None)

            act_gen = (episode_id, action_id, action_seq)
            self._ended_acts.discard(act_gen)
            self._active_act_gen = act_gen
            self._active_action_seq = action_seq
            self._active_tool_name = tool_name
            if session_id is not None:
                self._active_session_id = session_id
            self._mid_act_windows[act_gen] = deque(maxlen=self._window_len())
            self._registered_frames.clear()
            self._mailbox = None

    def end_act(
        self,
        *,
        episode_id: str,
        action_id: str,
        action_seq: int | None = None,
    ) -> None:
        """Close active action context and discard un-dispatched step frames (RPent end_act)."""
        if action_seq is not None:
            _require_int_not_bool("action_seq", action_seq, min_value=1)
        with self._lock:
            if action_seq is not None:
                target_gen = (episode_id, action_id, action_seq)
                self._ended_acts.add(target_gen)
                self._mid_act_windows.pop(target_gen, None)
                if self._active_act_gen == target_gen:
                    self._active_act_gen = None
                    self._active_tool_name = None
                    self._registered_frames.clear()
                    self._mailbox = None
            elif (
                self._active_act_gen is not None
                and self._active_act_gen[0] == episode_id
                and self._active_act_gen[1] == action_id
            ):
                target_gen = self._active_act_gen
                self._ended_acts.add(target_gen)
                self._mid_act_windows.pop(target_gen, None)
                self._active_act_gen = None
                self._active_tool_name = None
                self._registered_frames.clear()
                self._mailbox = None

    def submit_act_step(
        self,
        *,
        episode_id: str,
        action_id: str,
        action_seq: int,
        frame_seq: int,
        step_index: int,
        observation: Observation,
        capture_time_s: float,
        tool_name: str = "move",
    ) -> bool:
        """Buffer the latest mid-action step without blocking and register its local receive time."""
        _require_int_not_bool("action_seq", action_seq, min_value=1)
        _require_int_not_bool("frame_seq", frame_seq, min_value=0)
        _require_int_not_bool("step_index", step_index, min_value=0)
        _require_finite_float("capture_time_s", capture_time_s)
        if not isinstance(observation, Observation):
            raise ContractValidationError("observation must be an Observation instance")

        act_gen = (episode_id, action_id, action_seq)
        with self._lock:
            now = self._clock.now()
            if observation.capture_seq != frame_seq:
                self._stats["steps_rejected"] += 1
                self._stats["steps_rejected_capture_seq_mismatch"] += 1
                return False

            if (
                self._closed
                or episode_id != self._active_episode_id
                or observation.episode_id != self._active_episode_id
                or act_gen in self._ended_acts
                or self._active_act_gen != act_gen
                or action_seq != self._active_action_seq
                or act_gen in self._interrupted_acts
                or frame_seq <= self._last_submitted_frame_seq
            ):
                self._stats["steps_rejected"] += 1
                return False

            self._last_submitted_frame_seq = frame_seq
            self._stats["steps_submitted"] += 1
            eligible = step_index >= self.config.min_steps_before_eval
            self._registered_frames[frame_seq] = _RegisteredFrame(
                episode_id=episode_id,
                action_id=action_id,
                action_seq=action_seq,
                frame_seq=frame_seq,
                capture_seq=observation.capture_seq,
                step_index=step_index,
                eligible_for_eval=eligible,
                capture_time_s=capture_time_s,
                registered_mono_s=now,
            )
            if not eligible:
                return True

            self._mailbox = ActStepSnapshot(
                episode_id=episode_id,
                action_id=action_id,
                action_seq=action_seq,
                frame_seq=frame_seq,
                step_index=step_index,
                tool_name=tool_name,
                observation=observation,
                capture_time_s=capture_time_s,
                received_mono_s=now,
                session_id=self._active_session_id,
            )
            return True

    def pop_mailbox(self) -> ActStepSnapshot | None:
        """Pop the latest buffered mid-action step for async evaluation."""
        with self._lock:
            snap = self._mailbox
            self._mailbox = None
            return snap

    def _handle_mid_act_verdict(self, verdict: ObserverVerdict) -> VerdictDisposition:
        """Apply exact generation/frame/expiry validation, sliding confirmation, and conditional stop."""
        act_gen = (verdict.episode_id, verdict.action_id, verdict.action_seq)
        should_interrupt = False
        cmd_source: AgentCommandSource | None = None
        cb: InterruptCallback | None = None
        target_session_id: str | None = None
        reg_mono_s: float | None = None
        exec_mono_s: float = 0.0

        with self._lock:
            now = self._clock.now()
            exec_mono_s = now
            self._stats["verdicts_processed"] += 1

            # Level 0: Closed observer
            if self._closed:
                self._stats["stale"] += 1
                self._stats["stale_closed"] += 1
                return self._record_discard_locked(
                    verdict=verdict,
                    status="stale_closed",
                    discard_reason="observer_closed",
                    detail="observer_closed",
                    now=now,
                )

            # Level 1: Episode validation
            if verdict.episode_id != self._active_episode_id:
                self._stats["stale"] += 1
                self._stats["stale_episode"] += 1
                return self._record_discard_locked(
                    verdict=verdict,
                    status="stale_episode",
                    discard_reason="episode_mismatch",
                    detail=(
                        f"episode {verdict.episode_id!r} != active "
                        f"{self._active_episode_id!r}"
                    ),
                    now=now,
                )

            # Level 1b: Session validation (when both verdict and active observer carry session_id)
            if (
                verdict.session_id is not None
                and self._active_session_id is not None
                and verdict.session_id != self._active_session_id
            ):
                self._stats["stale"] += 1
                self._stats["stale_action"] += 1
                return self._record_discard_locked(
                    verdict=verdict,
                    status="stale_action",
                    discard_reason="session_mismatch",
                    detail=(
                        f"session {verdict.session_id!r} != active "
                        f"{self._active_session_id!r}"
                    ),
                    now=now,
                )

            # Level 2: Exact action generation validation (reject future, old, inactive, ended)
            if (
                self._active_act_gen is not None
                and verdict.action_seq > self._active_action_seq
            ):
                self._stats["rejected_future_action"] += 1
                return self._record_discard_locked(
                    verdict=verdict,
                    status="rejected_future_action",
                    discard_reason="future_action_seq",
                    detail=(
                        f"future action_seq {verdict.action_seq} > active "
                        f"{self._active_action_seq}"
                    ),
                    now=now,
                )

            if (
                act_gen in self._ended_acts
                or self._active_act_gen != act_gen
                or verdict.action_seq != self._active_action_seq
            ):
                self._stats["stale"] += 1
                self._stats["stale_action"] += 1
                reason = (
                    "stale_action_seq"
                    if (
                        self._active_act_gen is not None
                        and verdict.action_seq < self._active_action_seq
                    )
                    else "action_inactive_or_ended"
                )
                return self._record_discard_locked(
                    verdict=verdict,
                    status="stale_action",
                    discard_reason=reason,
                    detail=(
                        f"action {verdict.action_id!r} (seq={verdict.action_seq}) "
                        f"inactive, ended, or superseded"
                    ),
                    now=now,
                )

            # Level 3: Frame must be registered for the active action, eligible, strictly newer,
            # and within receiver-local validity window. Rejections NEVER advance watermarks.
            reg = self._registered_frames.get(verdict.frame_seq)
            if reg is None:
                self._stats["rejected_unregistered_frame"] += 1
                return self._record_discard_locked(
                    verdict=verdict,
                    status="rejected_unregistered_frame",
                    discard_reason="unregistered_frame",
                    detail=(
                        f"frame_seq {verdict.frame_seq} not registered for active "
                        f"action {verdict.action_id!r} (seq={verdict.action_seq})"
                    ),
                    now=now,
                )

            reg_mono_s = reg.registered_mono_s

            if not reg.eligible_for_eval:
                self._stats["rejected_ineligible_frame"] += 1
                return self._record_discard_locked(
                    verdict=verdict,
                    status="rejected_ineligible_frame",
                    discard_reason="ineligible_min_steps",
                    detail=(
                        f"frame_seq {verdict.frame_seq} step_index={reg.step_index} "
                        f"< min_steps_before_eval={self.config.min_steps_before_eval}"
                    ),
                    now=now,
                    registered_mono_s=reg_mono_s,
                )

            if verdict.frame_seq <= self._last_evaluated_frame_seq:
                is_dup = (
                    verdict.frame_seq == self._last_evaluated_frame_seq
                    or verdict.frame_seq in self._evaluated_frames
                )
                reason = "duplicate_frame" if is_dup else "out_of_order_frame"
                self._stats["stale"] += 1
                self._stats["stale_frame"] += 1
                self._stats[
                    "rejected_duplicate_frame" if is_dup else "rejected_out_of_order_frame"
                ] += 1
                return self._record_discard_locked(
                    verdict=verdict,
                    status="stale_frame",
                    discard_reason=reason,
                    detail=(
                        f"frame_seq {verdict.frame_seq} <= last_evaluated "
                        f"{self._last_evaluated_frame_seq}"
                    ),
                    now=now,
                    registered_mono_s=reg_mono_s,
                )

            age_s = now - reg.registered_mono_s
            if age_s < -1e-12 or age_s > self.config.max_verdict_age_s + 1e-12:
                reason = (
                    "clock_before_registration" if age_s < -1e-12 else "verdict_expired"
                )
                self._stats["rejected_expired_verdict"] += 1
                return self._record_discard_locked(
                    verdict=verdict,
                    status="rejected_expired_verdict",
                    discard_reason=reason,
                    detail=(
                        f"frame_seq {verdict.frame_seq} local age {age_s:.6f}s "
                        f"exceeds max_verdict_age_s {self.config.max_verdict_age_s:.6f}s"
                    ),
                    now=now,
                    registered_mono_s=reg_mono_s,
                )

            # All validation passed -> advance evaluation watermark
            self._last_evaluated_frame_seq = verdict.frame_seq
            self._evaluated_frames.add(verdict.frame_seq)

            # Non-anomaly verdict
            if not verdict.anomaly:
                win = self._mid_act_windows.setdefault(
                    act_gen, deque(maxlen=self._window_len())
                )
                win.append(False)
                self._stats["ok"] += 1
                disp = VerdictDisposition(
                    verdict=verdict,
                    status="ok",
                    interrupted=False,
                    capture_time_s=verdict.capture_time_s,
                    received_mono_s=verdict.received_mono_s,
                    executed_mono_s=now,
                    detail="normal",
                    registered_mono_s=reg_mono_s,
                )
                self._history.append(disp)
                return disp

            # Duplicate anomaly on an already-interrupted action MUST NOT interrupt a second time
            if act_gen in self._interrupted_acts:
                self._stats["suppressed_duplicate_interrupts"] += 1
                disp = VerdictDisposition(
                    verdict=verdict,
                    status="duplicate_anomaly_suppressed",
                    interrupted=False,
                    capture_time_s=verdict.capture_time_s,
                    received_mono_s=verdict.received_mono_s,
                    executed_mono_s=now,
                    detail="action_already_interrupted_once",
                    registered_mono_s=reg_mono_s,
                )
                self._history.append(disp)
                return disp

            win = self._mid_act_windows.setdefault(
                act_gen, deque(maxlen=self._window_len())
            )
            win.append(True)
            confirmed = sum(win) >= self.config.confirm_count
            if not confirmed:
                self._stats["unconfirmed_anomalies"] += 1
                disp = VerdictDisposition(
                    verdict=verdict,
                    status="unconfirmed_anomaly",
                    interrupted=False,
                    capture_time_s=verdict.capture_time_s,
                    received_mono_s=verdict.received_mono_s,
                    executed_mono_s=now,
                    detail=f"window_votes={sum(win)}_of_{self.config.confirm_count}",
                    registered_mono_s=reg_mono_s,
                )
                self._history.append(disp)
                return disp

            # Confirmed anomaly -> reserve single-fire interrupt slot while holding observer._lock
            self._interrupted_acts.add(act_gen)
            self._mailbox = None
            should_interrupt = True
            cmd_source = self._command_source
            cb = self._interrupt_cb
            target_session_id = verdict.session_id or self._active_session_id

        # Execute conditional stop and external callback strictly OUTSIDE observer._lock
        assert should_interrupt
        applied = True
        skip_reason: str | None = None
        if cmd_source is not None:
            if target_session_id is None:
                applied = False
                skip_reason = "missing_session_id_for_conditional_stop"
            else:
                applied, _snap = cmd_source.preempt_stop_if_matches(
                    session_id=target_session_id,
                    episode_id=verdict.episode_id,
                    action_id=verdict.action_id,
                    action_seq=verdict.action_seq,
                    reason=(
                        f"observer_interrupt:{verdict.action_id}:"
                        f"{verdict.reason or 'anomaly'}"
                    ),
                )
                if not applied:
                    skip_reason = "target_action_changed_or_inactive"

        with self._lock:
            if applied:
                self._stats["interrupts_triggered"] += 1
                disp = VerdictDisposition(
                    verdict=verdict,
                    status="interrupted",
                    interrupted=True,
                    capture_time_s=verdict.capture_time_s,
                    received_mono_s=verdict.received_mono_s,
                    executed_mono_s=exec_mono_s,
                    detail=verdict.reason or "confirmed_mid_act_anomaly",
                    registered_mono_s=reg_mono_s,
                )
                self._history.append(disp)
            else:
                reason_tag = skip_reason or "target_action_changed_or_inactive"
                self._stats["interrupts_skipped_action_changed"] += 1
                self._discard_reasons[reason_tag] = (
                    self._discard_reasons.get(reason_tag, 0) + 1
                )
                disp = VerdictDisposition(
                    verdict=verdict,
                    status="interrupt_skipped_action_changed",
                    interrupted=False,
                    capture_time_s=verdict.capture_time_s,
                    received_mono_s=verdict.received_mono_s,
                    executed_mono_s=exec_mono_s,
                    detail=reason_tag,
                    discard_reason=reason_tag,
                    registered_mono_s=reg_mono_s,
                )
                self._history.append(disp)

        if applied and cb is not None:
            cb(verdict)

        return disp

    def handle_verdict(self, verdict: ObserverVerdict) -> VerdictDisposition:
        """Public entry point forwarding to `_handle_mid_act_verdict`."""
        return self._handle_mid_act_verdict(verdict)


class SimulatedVerdictChannel:
    """Deterministic SimClock queue for simulating delayed/reordered/duplicate verdicts."""

    def __init__(self, clock: SimClock) -> None:
        self._clock = clock
        self._heap: list[tuple[float, int, ObserverVerdict]] = []
        self._order = 0

    def enqueue(
        self,
        verdict: ObserverVerdict,
        *,
        delay_s: float = 0.0,
    ) -> float:
        deliver_at = self._clock.now() + max(0.0, delay_s)
        self._order += 1
        heapq.heappush(self._heap, (deliver_at, self._order, verdict))
        return deliver_at

    def deliver_due(self, observer: AsyncObserver) -> list[VerdictDisposition]:
        now = self._clock.now()
        out: list[VerdictDisposition] = []
        while self._heap and self._heap[0][0] <= now + 1e-12:
            _t, _ord, verdict = heapq.heappop(self._heap)
            out.append(observer.handle_verdict(verdict))
        return out


__all__ = [
    "ActStepSnapshot",
    "AsyncObserver",
    "InterruptCallback",
    "ObserverConfig",
    "ObserverVerdict",
    "SimulatedVerdictChannel",
    "VerdictDisposition",
]
