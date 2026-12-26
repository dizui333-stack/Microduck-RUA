"""Offline non-blocking AgentCommandSource, mailbox, and simulated link (Task D).

Design boundaries:
- Python 3.11 standard library only; zero network I/O, zero serial/hardware imports.
- Compatible with Microduck's COMMAND_SOURCE start() / poll() / close() lifecycle
  and (vx, vy=0.0, wz, head=[0.0, 0.0, 0.0, 0.0]) snapshot contract.
- Action TTL and local watchdog timeouts use ONLY the receiver's local monotonic clock
  (never subtracting a remote sender's capture timestamp from the receiver clock).
- Records capture_time_s, received_mono_s, and executed_mono_s separately.
- Synchronized with a standard threading.Lock mutex (not lock-free, not hard real-time).
- SimClock must be advanced explicitly by the integrator; AgentCommandSource never sleeps or advances the clock.
- Desktop dry-run latency metrics (uncontended and contended) do NOT represent RK3566 or real hardware timing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import heapq
import json
import math
import random
import sys
import threading
import time
from typing import Any, Protocol, Sequence

from duckagent.contracts import (
    ContractValidationError,
    MotionLimits,
    SimClock,
)


class MonotonicClock(Protocol):
    """Minimal receiver-side monotonic clock interface."""

    def now(self) -> float: ...


class WallMonotonicClock:
    """Real monotonic clock used only for offline CLI dry-run benchmarking."""

    def now(self) -> float:
        return time.monotonic()


def _require_non_empty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractValidationError(f"{name} must be a non-empty str")
    return value


def _require_int_not_bool(name: str, value: Any, *, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(f"{name} must be int (not bool)")
    if value < min_value:
        raise ContractValidationError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError(f"{name} must be a finite number (not bool)")
    out = float(value)
    if not math.isfinite(out):
        raise ContractValidationError(f"{name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class CommandSourceConfig:
    """Receiver-side safety and local timeout parameters for AgentCommandSource."""

    motion_limits: MotionLimits = field(default_factory=MotionLimits)
    max_ttl_s: float = 2.0
    local_watchdog_timeout_s: float = 0.75
    require_started: bool = True

    def __post_init__(self) -> None:
        max_ttl = _require_finite_float("max_ttl_s", self.max_ttl_s)
        wd = _require_finite_float(
            "local_watchdog_timeout_s", self.local_watchdog_timeout_s
        )
        if max_ttl <= 0.0:
            raise ContractValidationError("max_ttl_s must be > 0")
        if wd <= 0.0:
            raise ContractValidationError("local_watchdog_timeout_s must be > 0")


@dataclass(frozen=True)
class MotionCommandPacket:
    """Inbound command packet placed into the offline memory mailbox."""

    session_id: str
    episode_id: str
    action_id: str
    seq: int
    kind: str  # "move" or "stop"
    vx: float = 0.0
    wz: float = 0.0
    ttl_s: float = 0.50
    capture_time_s: float = 0.0
    frame_seq: int | None = None
    action_seq: int | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str("session_id", self.session_id)
        _require_non_empty_str("episode_id", self.episode_id)
        _require_non_empty_str("action_id", self.action_id)
        _require_int_not_bool("seq", self.seq, min_value=1)
        if self.kind not in ("move", "stop"):
            raise ContractValidationError(
                f"kind must be 'move' or 'stop', got {self.kind!r}"
            )
        vx = _require_finite_float("vx", self.vx)
        wz = _require_finite_float("wz", self.wz)
        ttl_s = _require_finite_float("ttl_s", self.ttl_s)
        cap = _require_finite_float("capture_time_s", self.capture_time_s)
        if ttl_s <= 0.0:
            raise ContractValidationError(f"ttl_s must be > 0, got {ttl_s}")
        if cap < 0.0:
            raise ContractValidationError(f"capture_time_s must be >= 0, got {cap}")
        if self.frame_seq is not None:
            _require_int_not_bool("frame_seq", self.frame_seq, min_value=0)
        if self.action_seq is not None:
            _require_int_not_bool("action_seq", self.action_seq, min_value=1)
        if self.kind == "stop" and (vx != 0.0 or wz != 0.0):
            raise ContractValidationError("stop packet must have vx=0.0 and wz=0.0")
        object.__setattr__(self, "vx", vx)
        object.__setattr__(self, "wz", wz)
        object.__setattr__(self, "ttl_s", ttl_s)
        object.__setattr__(self, "capture_time_s", cap)

    def fingerprint(self) -> tuple[Any, ...]:
        return (
            self.session_id,
            self.episode_id,
            self.action_id,
            self.seq,
            self.action_seq,
            self.kind,
            self.vx,
            self.wz,
            self.ttl_s,
            self.capture_time_s,
            self.frame_seq,
        )


@dataclass(frozen=True)
class SubmitResult:
    """Outcome of submitting a packet to the command mailbox."""

    accepted: bool
    status: str
    reason: str
    received_mono_s: float
    capture_time_s: float | None = None
    expires_mono_s: float | None = None


@dataclass
class CommandSnapshot:
    """Snapshot returned by poll(), compatible with Microduck KeyboardCommands."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    head: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    status: str = "idle"
    session_id: str | None = None
    episode_id: str | None = None
    action_id: str | None = None
    seq: int | None = None
    action_seq: int | None = None
    frame_seq: int | None = None
    capture_time_s: float | None = None
    received_mono_s: float | None = None
    executed_mono_s: float | None = None
    expires_mono_s: float | None = None
    lock_reason: str | None = None

    @property
    def is_zero(self) -> bool:
        return (
            self.vx == 0.0
            and self.vy == 0.0
            and self.wz == 0.0
            and self.head == [0.0, 0.0, 0.0, 0.0]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "vx": self.vx,
            "vy": self.vy,
            "wz": self.wz,
            "head": list(self.head),
            "status": self.status,
            "session_id": self.session_id,
            "episode_id": self.episode_id,
            "action_id": self.action_id,
            "seq": self.seq,
            "action_seq": self.action_seq,
            "frame_seq": self.frame_seq,
            "capture_time_s": self.capture_time_s,
            "received_mono_s": self.received_mono_s,
            "executed_mono_s": self.executed_mono_s,
            "expires_mono_s": self.expires_mono_s,
            "lock_reason": self.lock_reason,
        }


@dataclass(frozen=True)
class _ActiveCommandState:
    packet: MotionCommandPacket
    received_mono_s: float
    expires_mono_s: float
    first_executed_mono_s: float | None = None


class AgentCommandSource:
    """Offline non-blocking in-memory command mailbox matching Microduck COMMAND_SOURCE.

    Lifecycle:
    - ``start()``: activates mailbox (idempotent while open; cannot reopen after close).
    - ``reset_session(session_id, episode_id)``: explicitly unlocks and binds a new
      session/episode, retiring previous session IDs so old packets cannot resume motion.
    - ``submit(packet)``: validates limits, session/episode, monotonic seq, and dedup.
      Binds TTL strictly to receiver's local monotonic clock. Duplicates never extend TTL.
    - ``preempt_stop(reason=...)``: immediately zeroes velocity and locks old requests.
    - ``poll()``: non-blocking O(1) read of local state + local monotonic timeout checks.
      Always returns vx, vy=0.0, wz, head=[0.0, 0.0, 0.0, 0.0].
    - ``close()``: idempotent repeatable shutdown; subsequent poll() returns zero snapshot.
    """

    def __init__(
        self,
        *,
        clock: MonotonicClock | None = None,
        config: CommandSourceConfig | None = None,
    ) -> None:
        self._clock: MonotonicClock = clock if clock is not None else SimClock(0.0)
        self.config = config if config is not None else CommandSourceConfig()
        self._lock = threading.Lock()

        self._started = False
        self._closed = False
        self._active_session_id: str | None = None
        self._active_episode_id: str | None = None
        self._retired_sessions: set[str] = set()
        self._high_water_seq: int = 0
        self._seen_actions: dict[tuple[str, str, str], tuple[Any, ...]] = {}

        self._active_cmd: _ActiveCommandState | None = None
        self._locked = False
        self._lock_reason: str | None = None
        self._last_rx_mono_s: float | None = None
        self._session_started_mono_s: float | None = None

        self._timing_log: list[dict[str, Any]] = []
        self._stats: dict[str, int] = {
            "submitted": 0,
            "accepted": 0,
            "duplicates_ignored": 0,
            "conflicts_rejected": 0,
            "stale_seq_rejected": 0,
            "wrong_session_rejected": 0,
            "wrong_episode_rejected": 0,
            "locked_rejected": 0,
            "invalid_rejected": 0,
            "closed_rejected": 0,
            "ttl_expirations": 0,
            "watchdog_timeouts": 0,
            "preempt_stops": 0,
            "conditional_stops_applied": 0,
            "conditional_stops_skipped": 0,
            "heartbeats_accepted": 0,
            "heartbeats_rejected": 0,
            "polls": 0,
        }

    @property
    def is_started(self) -> bool:
        with self._lock:
            return self._started

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def is_locked(self) -> bool:
        with self._lock:
            return self._locked

    @property
    def lock_reason(self) -> str | None:
        with self._lock:
            return self._lock_reason

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    @property
    def timing_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._timing_log]

    def start(self) -> None:
        """Start command source (Microduck COMMAND_SOURCE.start lifecycle)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("AgentCommandSource is already closed")
            self._started = True

    def close(self) -> None:
        """Idempotently close command source and zero all commands."""
        with self._lock:
            if self._active_session_id is not None:
                self._retired_sessions.add(self._active_session_id)
            self._closed = True
            self._active_cmd = None
            self._locked = True
            self._lock_reason = "closed"

    def reset_session(self, session_id: str, episode_id: str) -> None:
        """Explicitly reset/unlock mailbox for a fresh session and episode."""
        _require_non_empty_str("session_id", session_id)
        _require_non_empty_str("episode_id", episode_id)
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot reset_session on a closed AgentCommandSource")
            if session_id in self._retired_sessions:
                raise ContractValidationError(
                    f"session_id {session_id!r} was already retired and cannot be reused"
                )
            if (
                self._active_session_id is not None
                and self._active_session_id != session_id
            ):
                self._retired_sessions.add(self._active_session_id)
            now = self._clock.now()
            self._active_session_id = session_id
            self._active_episode_id = episode_id
            self._high_water_seq = 0
            self._seen_actions.clear()
            self._active_cmd = None
            self._locked = False
            self._lock_reason = None
            self._last_rx_mono_s = now
            self._session_started_mono_s = now

    def heartbeat(self, session_id: str, episode_id: str) -> bool:
        """Refresh receiver local watchdog clock after enforcing elapsed local timeouts."""
        with self._lock:
            now = self._clock.now()
            if self._closed:
                self._stats["heartbeats_rejected"] += 1
                return False
            if self.config.require_started and not self._started:
                self._stats["heartbeats_rejected"] += 1
                return False
            if (
                session_id != self._active_session_id
                or episode_id != self._active_episode_id
            ):
                self._stats["heartbeats_rejected"] += 1
                return False
            # Enforce elapsed local watchdog and action TTL BEFORE accepting heartbeat.
            timeout_status = self._enforce_local_timeouts_locked(now)
            if self._locked or timeout_status is not None:
                self._stats["heartbeats_rejected"] += 1
                return False
            self._last_rx_mono_s = now
            self._stats["heartbeats_accepted"] += 1
            return True

    def preempt_stop_if_matches(
        self,
        *,
        session_id: str,
        episode_id: str,
        action_id: str,
        action_seq: int,
        reason: str = "observer_interrupt",
    ) -> tuple[bool, CommandSnapshot]:
        """Atomically halt and lock ONLY if active command matches (session, episode, action, action_seq).

        Requires explicit packet.action_seq (never assumes packet.seq == action_seq).
        Manual preempt_stop() and explicit stop packets remain unconditional.
        """
        _require_non_empty_str("session_id", session_id)
        _require_non_empty_str("episode_id", episode_id)
        _require_non_empty_str("action_id", action_id)
        _require_int_not_bool("action_seq", action_seq, min_value=1)
        with self._lock:
            now = self._clock.now()
            if self._closed:
                self._stats["conditional_stops_skipped"] += 1
                return False, self._zero_snapshot_locked(status="closed", now=now)
            if self.config.require_started and not self._started:
                self._stats["conditional_stops_skipped"] += 1
                return False, self._zero_snapshot_locked(status="not_started", now=now)
            timeout_status = self._enforce_local_timeouts_locked(now)
            if self._locked or timeout_status is not None:
                self._stats["conditional_stops_skipped"] += 1
                return False, self._zero_snapshot_locked(
                    status=timeout_status or "locked", now=now
                )
            if self._active_cmd is None:
                self._stats["conditional_stops_skipped"] += 1
                return False, self._zero_snapshot_locked(status="idle", now=now)

            pkt = self._active_cmd.packet
            matched = (
                self._active_session_id == session_id
                and self._active_episode_id == episode_id
                and pkt.session_id == session_id
                and pkt.episode_id == episode_id
                and pkt.action_id == action_id
                and pkt.action_seq is not None
                and pkt.action_seq == action_seq
            )
            if not matched:
                self._stats["conditional_stops_skipped"] += 1
                return False, self._active_snapshot_readonly_locked(now=now)

            self._active_cmd = None
            self._locked = True
            self._lock_reason = reason
            self._stats["preempt_stops"] += 1
            self._stats["conditional_stops_applied"] += 1
            self._timing_log.append(
                {
                    "event": "conditional_preempt_stop",
                    "reason": reason,
                    "session_id": pkt.session_id,
                    "episode_id": pkt.episode_id,
                    "action_id": pkt.action_id,
                    "action_seq": pkt.action_seq,
                    "seq": pkt.seq,
                    "frame_seq": pkt.frame_seq,
                    "capture_time_s": pkt.capture_time_s,
                    "received_mono_s": now,
                    "executed_mono_s": now,
                }
            )
            return True, self._zero_snapshot_locked(status="stopped", now=now)

    def preempt_stop(self, *, reason: str = "external_stop") -> CommandSnapshot:
        """Immediately halt active command and lock out prior/new moves until reset."""
        with self._lock:
            now = self._clock.now()
            self._active_cmd = None
            self._locked = True
            self._lock_reason = reason
            self._stats["preempt_stops"] += 1
            self._timing_log.append(
                {
                    "event": "preempt_stop",
                    "reason": reason,
                    "session_id": self._active_session_id,
                    "episode_id": self._active_episode_id,
                    "capture_time_s": None,
                    "received_mono_s": now,
                    "executed_mono_s": now,
                }
            )
            return self._zero_snapshot_locked(status="stopped", now=now)

    def submit(self, packet: MotionCommandPacket) -> SubmitResult:
        """Submit a command packet into the in-memory mailbox (non-blocking)."""
        with self._lock:
            now = self._clock.now()
            self._stats["submitted"] += 1

            if self._closed:
                self._stats["closed_rejected"] += 1
                return SubmitResult(
                    accepted=False,
                    status="rejected_closed",
                    reason="command_source_closed",
                    received_mono_s=now,
                    capture_time_s=packet.capture_time_s,
                )

            if self.config.require_started and not self._started:
                self._stats["invalid_rejected"] += 1
                return SubmitResult(
                    accepted=False,
                    status="rejected_not_started",
                    reason="command_source_not_started",
                    received_mono_s=now,
                    capture_time_s=packet.capture_time_s,
                )

            if (
                self._active_session_id is None
                or packet.session_id != self._active_session_id
            ):
                self._stats["wrong_session_rejected"] += 1
                return SubmitResult(
                    accepted=False,
                    status="rejected_wrong_session",
                    reason=(
                        f"session_id {packet.session_id!r} != active "
                        f"{self._active_session_id!r}"
                    ),
                    received_mono_s=now,
                    capture_time_s=packet.capture_time_s,
                )

            if packet.episode_id != self._active_episode_id:
                self._stats["wrong_episode_rejected"] += 1
                return SubmitResult(
                    accepted=False,
                    status="rejected_wrong_episode",
                    reason=(
                        f"episode_id {packet.episode_id!r} != active "
                        f"{self._active_episode_id!r}"
                    ),
                    received_mono_s=now,
                    capture_time_s=packet.capture_time_s,
                )

            # Action-ID deduplication MUST run before seq/lock checks so exact duplicates
            # never renew TTL or revive expired/locked commands.
            action_key = (packet.session_id, packet.episode_id, packet.action_id)
            fp = packet.fingerprint()
            if action_key in self._seen_actions:
                if self._seen_actions[action_key] == fp:
                    self._stats["duplicates_ignored"] += 1
                    return SubmitResult(
                        accepted=False,
                        status="duplicate_ignored",
                        reason="duplicate_command_no_ttl_renewal",
                        received_mono_s=now,
                        capture_time_s=packet.capture_time_s,
                    )
                self._stats["conflicts_rejected"] += 1
                return SubmitResult(
                    accepted=False,
                    status="rejected_conflict",
                    reason="same_action_id_conflicting_payload",
                    received_mono_s=now,
                    capture_time_s=packet.capture_time_s,
                )

            # Reject stale/out-of-order sequence numbers
            if packet.seq <= self._high_water_seq:
                self._stats["stale_seq_rejected"] += 1
                return SubmitResult(
                    accepted=False,
                    status="rejected_stale_seq",
                    reason=f"seq {packet.seq} <= high_water_seq {self._high_water_seq}",
                    received_mono_s=now,
                    capture_time_s=packet.capture_time_s,
                )

            # Explicit stop packet always preempts and locks (even if already locked)
            if packet.kind == "stop":
                self._high_water_seq = packet.seq
                self._seen_actions[action_key] = fp
                self._active_cmd = None
                self._locked = True
                self._lock_reason = "stop_command"
                self._last_rx_mono_s = now
                self._stats["accepted"] += 1
                self._stats["preempt_stops"] += 1
                self._timing_log.append(
                    {
                        "event": "stop_packet",
                        "session_id": packet.session_id,
                        "episode_id": packet.episode_id,
                        "action_id": packet.action_id,
                        "seq": packet.seq,
                        "frame_seq": packet.frame_seq,
                        "capture_time_s": packet.capture_time_s,
                        "received_mono_s": now,
                        "executed_mono_s": now,
                    }
                )
                return SubmitResult(
                    accepted=True,
                    status="accepted_stop",
                    reason="stop_preempted_and_locked",
                    received_mono_s=now,
                    capture_time_s=packet.capture_time_s,
                    expires_mono_s=now,
                )

            # Enforce any elapsed local TTL / watchdog timeout before accepting a new move
            self._enforce_local_timeouts_locked(now)

            # After timeout or stop lock, no move packet may resume motion until reset_session
            if self._locked:
                self._stats["locked_rejected"] += 1
                return SubmitResult(
                    accepted=False,
                    status="rejected_locked",
                    reason=f"mailbox_locked:{self._lock_reason}",
                    received_mono_s=now,
                    capture_time_s=packet.capture_time_s,
                )

            # Enforce MotionLimits bounds (strict rejection, never silent clamp)
            limits = self.config.motion_limits
            if not (limits.min_vx_mps <= packet.vx <= limits.max_vx_mps):
                self._stats["invalid_rejected"] += 1
                return SubmitResult(
                    accepted=False,
                    status="rejected_limits",
                    reason=(
                        f"vx {packet.vx} outside [{limits.min_vx_mps}, {limits.max_vx_mps}]"
                    ),
                    received_mono_s=now,
                    capture_time_s=packet.capture_time_s,
                )
            if abs(packet.wz) > limits.max_wz_radps:
                self._stats["invalid_rejected"] += 1
                return SubmitResult(
                    accepted=False,
                    status="rejected_limits",
                    reason=f"|wz| {abs(packet.wz)} > {limits.max_wz_radps}",
                    received_mono_s=now,
                    capture_time_s=packet.capture_time_s,
                )
            if packet.ttl_s > self.config.max_ttl_s + 1e-12:
                self._stats["invalid_rejected"] += 1
                return SubmitResult(
                    accepted=False,
                    status="rejected_limits",
                    reason=f"ttl_s {packet.ttl_s} > max_ttl_s {self.config.max_ttl_s}",
                    received_mono_s=now,
                    capture_time_s=packet.capture_time_s,
                )

            # Accept move packet and bind expiry strictly to receiver monotonic clock
            expires_mono_s = now + packet.ttl_s
            self._high_water_seq = packet.seq
            self._seen_actions[action_key] = fp
            self._active_cmd = _ActiveCommandState(
                packet=packet,
                received_mono_s=now,
                expires_mono_s=expires_mono_s,
                first_executed_mono_s=None,
            )
            self._last_rx_mono_s = now
            self._stats["accepted"] += 1
            return SubmitResult(
                accepted=True,
                status="accepted",
                reason="command_loaded",
                received_mono_s=now,
                capture_time_s=packet.capture_time_s,
                expires_mono_s=expires_mono_s,
            )

    def _enforce_local_timeouts_locked(self, now: float) -> str | None:
        """Check receiver-side local watchdog and TTL timers; return timeout status if fired."""
        if self._active_cmd is None or self._locked:
            return None
        if (
            self._last_rx_mono_s is not None
            and now - self._last_rx_mono_s
            >= self.config.local_watchdog_timeout_s - 1e-12
        ):
            self._active_cmd = None
            self._locked = True
            self._lock_reason = "local_watchdog_timeout"
            self._stats["watchdog_timeouts"] += 1
            self._timing_log.append(
                {
                    "event": "local_watchdog_timeout",
                    "session_id": self._active_session_id,
                    "episode_id": self._active_episode_id,
                    "capture_time_s": None,
                    "received_mono_s": self._last_rx_mono_s,
                    "executed_mono_s": now,
                }
            )
            return "timeout"

        if now >= self._active_cmd.expires_mono_s - 1e-12:
            expired_pkt = self._active_cmd.packet
            expired_rx = self._active_cmd.received_mono_s
            self._active_cmd = None
            self._locked = True
            self._lock_reason = "action_ttl_expired"
            self._stats["ttl_expirations"] += 1
            self._timing_log.append(
                {
                    "event": "action_ttl_expired",
                    "session_id": expired_pkt.session_id,
                    "episode_id": expired_pkt.episode_id,
                    "action_id": expired_pkt.action_id,
                    "seq": expired_pkt.seq,
                    "capture_time_s": expired_pkt.capture_time_s,
                    "received_mono_s": expired_rx,
                    "executed_mono_s": now,
                }
            )
            return "expired"
        return None
    def _zero_snapshot_locked(self, *, status: str, now: float) -> CommandSnapshot:
        return CommandSnapshot(
            vx=0.0,
            vy=0.0,
            wz=0.0,
            head=[0.0, 0.0, 0.0, 0.0],
            status=status,
            session_id=self._active_session_id,
            episode_id=self._active_episode_id,
            action_id=None,
            seq=None,
            action_seq=None,
            frame_seq=None,
            capture_time_s=None,
            received_mono_s=self._last_rx_mono_s,
            executed_mono_s=now,
            expires_mono_s=None,
            lock_reason=self._lock_reason,
        )

    def _active_snapshot_readonly_locked(self, *, now: float) -> CommandSnapshot:
        assert self._active_cmd is not None
        pkt = self._active_cmd.packet
        return CommandSnapshot(
            vx=pkt.vx,
            vy=0.0,
            wz=pkt.wz,
            head=[0.0, 0.0, 0.0, 0.0],
            status="active",
            session_id=pkt.session_id,
            episode_id=pkt.episode_id,
            action_id=pkt.action_id,
            seq=pkt.seq,
            action_seq=pkt.action_seq,
            frame_seq=pkt.frame_seq,
            capture_time_s=pkt.capture_time_s,
            received_mono_s=self._active_cmd.received_mono_s,
            executed_mono_s=now,
            expires_mono_s=self._active_cmd.expires_mono_s,
            lock_reason=None,
        )

    def poll(self) -> CommandSnapshot:
        """Non-blocking local snapshot read matching Microduck COMMAND_SOURCE.poll()."""
        with self._lock:
            now = self._clock.now()
            self._stats["polls"] += 1

            if self._closed:
                return self._zero_snapshot_locked(status="closed", now=now)

            if self.config.require_started and not self._started:
                return self._zero_snapshot_locked(status="not_started", now=now)

            if self._locked:
                return self._zero_snapshot_locked(status="locked", now=now)

            timeout_status = self._enforce_local_timeouts_locked(now)
            if timeout_status is not None:
                return self._zero_snapshot_locked(status=timeout_status, now=now)

            if self._active_cmd is None:
                return self._zero_snapshot_locked(status="idle", now=now)

            pkt = self._active_cmd.packet
            rx_mono = self._active_cmd.received_mono_s
            exp_mono = self._active_cmd.expires_mono_s
            if self._active_cmd.first_executed_mono_s is None:
                self._active_cmd = _ActiveCommandState(
                    packet=pkt,
                    received_mono_s=rx_mono,
                    expires_mono_s=exp_mono,
                    first_executed_mono_s=now,
                )
                self._timing_log.append(
                    {
                        "event": "command_executed",
                        "session_id": pkt.session_id,
                        "episode_id": pkt.episode_id,
                        "action_id": pkt.action_id,
                        "seq": pkt.seq,
                        "action_seq": pkt.action_seq,
                        "frame_seq": pkt.frame_seq,
                        "capture_time_s": pkt.capture_time_s,
                        "received_mono_s": rx_mono,
                        "executed_mono_s": now,
                    }
                )

            return CommandSnapshot(
                vx=pkt.vx,
                vy=0.0,
                wz=pkt.wz,
                head=[0.0, 0.0, 0.0, 0.0],
                status="active",
                session_id=pkt.session_id,
                episode_id=pkt.episode_id,
                action_id=pkt.action_id,
                seq=pkt.seq,
                action_seq=pkt.action_seq,
                frame_seq=pkt.frame_seq,
                capture_time_s=pkt.capture_time_s,
                received_mono_s=rx_mono,
                executed_mono_s=now,
                expires_mono_s=exp_mono,
                lock_reason=None,
            )


# ---------------------------------------------------------------------------
# Deterministic offline transport simulator (jitter, drop, reorder, duplicate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinkProfile:
    """Offline network impairment parameters driven by SimClock (no real sockets)."""

    base_delay_s: float = 0.02
    jitter_s: float = 0.0
    drop_prob: float = 0.0
    duplicate_prob: float = 0.0
    duplicate_delay_s: float = 0.08
    reorder_prob: float = 0.0
    reorder_extra_delay_s: float = 0.12
    blackout_windows: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class LinkDeliveryRecord:
    """Audit record separating capture, send, receive, and outcome for each packet."""

    packet: MotionCommandPacket
    sent_mono_s: float
    scheduled_deliver_s: float | None
    dropped: bool
    is_duplicate_copy: bool
    submit_result: SubmitResult | None = None


class SimulatedLink:
    """Deterministic SimClock queue injecting jitter, loss, reorder, and duplicates."""

    def __init__(
        self,
        clock: SimClock,
        *,
        profile: LinkProfile | None = None,
        seed: int = 0,
    ) -> None:
        self._clock = clock
        self.profile = profile if profile is not None else LinkProfile()
        self._rng = random.Random(seed)
        self._heap: list[tuple[float, int, MotionCommandPacket, float, bool]] = []
        self._order = 0
        self.records: list[LinkDeliveryRecord] = []

    def _in_blackout(self, t_s: float) -> bool:
        for start_s, end_s in self.profile.blackout_windows:
            if start_s <= t_s <= end_s:
                return True
        return False

    def send(
        self,
        packet: MotionCommandPacket,
        *,
        explicit_delay_s: float | None = None,
        force_drop: bool = False,
        duplicate_after_s: float | None = None,
    ) -> None:
        """Enqueue a packet on the simulated link at current SimClock time."""
        sent_at = self._clock.now()
        if force_drop or self._in_blackout(sent_at) or (
            explicit_delay_s is None and self._rng.random() < self.profile.drop_prob
        ):
            self.records.append(
                LinkDeliveryRecord(
                    packet=packet,
                    sent_mono_s=sent_at,
                    scheduled_deliver_s=None,
                    dropped=True,
                    is_duplicate_copy=False,
                )
            )
            return

        if explicit_delay_s is not None:
            delay = max(0.0, explicit_delay_s)
        else:
            delay = max(
                0.0,
                self.profile.base_delay_s
                + self._rng.uniform(0.0, self.profile.jitter_s),
            )
            if self._rng.random() < self.profile.reorder_prob:
                delay += self.profile.reorder_extra_delay_s

        deliver_at = sent_at + delay
        self._order += 1
        heapq.heappush(self._heap, (deliver_at, self._order, packet, sent_at, False))

        dup_delay: float | None = duplicate_after_s
        if dup_delay is None and self._rng.random() < self.profile.duplicate_prob:
            dup_delay = self.profile.duplicate_delay_s
        if dup_delay is not None:
            self._order += 1
            heapq.heappush(
                self._heap,
                (deliver_at + max(0.0, dup_delay), self._order, packet, sent_at, True),
            )

    @property
    def pending_count(self) -> int:
        return len(self._heap)

    def deliver_due(self, target: AgentCommandSource) -> list[LinkDeliveryRecord]:
        """Deliver all packets whose scheduled time <= current SimClock time."""
        now = self._clock.now()
        delivered: list[LinkDeliveryRecord] = []
        while self._heap and self._heap[0][0] <= now + 1e-12:
            deliver_at, _ord, pkt, sent_at, is_dup = heapq.heappop(self._heap)
            if self._in_blackout(deliver_at):
                rec = LinkDeliveryRecord(
                    packet=pkt,
                    sent_mono_s=sent_at,
                    scheduled_deliver_s=deliver_at,
                    dropped=True,
                    is_duplicate_copy=is_dup,
                )
            else:
                res = target.submit(pkt)
                rec = LinkDeliveryRecord(
                    packet=pkt,
                    sent_mono_s=sent_at,
                    scheduled_deliver_s=deliver_at,
                    dropped=False,
                    is_duplicate_copy=is_dup,
                    submit_result=res,
                )
            self.records.append(rec)
            delivered.append(rec)
        return delivered


# ---------------------------------------------------------------------------
# Offline dry-run latency benchmark CLI
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(math.ceil((pct / 100.0) * len(sorted_vals))) - 1
    idx = max(0, min(len(sorted_vals) - 1, idx))
    return sorted_vals[idx]


def run_dry_run(*, ticks: int = 10000) -> dict[str, Any]:
    """Run N offline non-blocking poll() ticks and measure desktop latency quantiles."""
    if ticks < 1:
        raise ValueError("ticks must be >= 1")

    sim_clock = SimClock(0.0)
    src = AgentCommandSource(
        clock=sim_clock,
        config=CommandSourceConfig(
            max_ttl_s=2.0,
            local_watchdog_timeout_s=0.75,
        ),
    )
    src.start()
    session_idx = 0
    episode_id = "ep-dryrun000001"
    session_id = f"sess-{session_idx:04d}"
    src.reset_session(session_id, episode_id)

    seq = 0
    latencies_ms: list[float] = []
    over_20ms = 0
    dt_tick_s = 0.02  # 50 Hz simulated control period

    for i in range(ticks):
        # Periodically inject fresh commands, duplicate packets, and expiry/reset cycles
        if i % 25 == 0:
            if src.is_locked:
                session_idx += 1
                session_id = f"sess-{session_idx:04d}"
                src.reset_session(session_id, episode_id)
                seq = 0
            seq += 1
            pkt = MotionCommandPacket(
                session_id=session_id,
                episode_id=episode_id,
                action_id=f"{session_id}-a{seq:04d}",
                seq=seq,
                kind="move",
                vx=0.15,
                wz=0.10 if (seq % 2 == 0) else -0.10,
                ttl_s=0.40,
                capture_time_s=round(sim_clock.now(), 6),
                frame_seq=i,
            )
            src.submit(pkt)
            if i % 100 == 0:
                # Duplicate packet exercises dedup path without TTL renewal
                src.submit(pkt)
        elif i % 500 == 499:
            src.preempt_stop(reason="dryrun_periodic_stop")

        t0_ns = time.perf_counter_ns()
        snap = src.poll()
        t1_ns = time.perf_counter_ns()

        elapsed_ms = (t1_ns - t0_ns) / 1_000_000.0
        latencies_ms.append(elapsed_ms)
        if elapsed_ms > 20.0:
            over_20ms += 1

        # Verify contract invariants on every tick
        if snap.vy != 0.0 or snap.head != [0.0, 0.0, 0.0, 0.0]:
            raise RuntimeError(f"snapshot invariant violated at tick {i}: {snap}")

        sim_clock.advance(dt_tick_s)

    src.close()
    # Verify closed poll returns zero
    closed_snap = src.poll()
    if not closed_snap.is_zero or closed_snap.status != "closed":
        raise RuntimeError(f"closed poll must return zero snapshot, got {closed_snap}")

    latencies_ms.sort()

    # Contended mutex benchmark: integrator advances SimClock while a background
    # writer thread contends on AgentCommandSource._lock via heartbeat().
    contended_clock = SimClock(0.0)
    contended_src = AgentCommandSource(
        clock=contended_clock,
        config=CommandSourceConfig(
            max_ttl_s=2.0,
            local_watchdog_timeout_s=0.75,
        ),
    )
    contended_src.start()
    contended_session_idx = 0
    contended_session_id = f"csess-{contended_session_idx:04d}"
    contended_src.reset_session(contended_session_id, episode_id)
    contended_seq = 1
    contended_src.submit(
        MotionCommandPacket(
            session_id=contended_session_id,
            episode_id=episode_id,
            action_id=f"{contended_session_id}-a1",
            seq=contended_seq,
            action_seq=1,
            kind="move",
            vx=0.15,
            wz=0.05,
            ttl_s=1.0,
            capture_time_s=0.0,
            frame_seq=0,
        )
    )

    stop_writer = threading.Event()
    writer_ready = threading.Event()
    contention_ops = 0

    def _contender() -> None:
        nonlocal contention_ops
        writer_ready.set()
        while not stop_writer.is_set():
            contended_src.heartbeat(contended_session_id, episode_id)
            contention_ops += 1

    writer_thread = threading.Thread(target=_contender, daemon=True)
    writer_thread.start()
    writer_ready.wait(timeout=2.0)

    contended_latencies_ms: list[float] = []
    contended_over_20ms = 0
    try:
        for i in range(ticks):
            if i % 25 == 0:
                if contended_src.is_locked:
                    contended_session_idx += 1
                    contended_session_id = f"csess-{contended_session_idx:04d}"
                    contended_src.reset_session(contended_session_id, episode_id)
                    contended_seq = 0
                contended_seq += 1
                contended_src.submit(
                    MotionCommandPacket(
                        session_id=contended_session_id,
                        episode_id=episode_id,
                        action_id=f"{contended_session_id}-a{contended_seq:04d}",
                        seq=contended_seq,
                        action_seq=contended_seq,
                        kind="move",
                        vx=0.15,
                        wz=0.05,
                        ttl_s=1.0,
                        capture_time_s=round(contended_clock.now(), 6),
                        frame_seq=i,
                    )
                )
            t0_ns = time.perf_counter_ns()
            csnap = contended_src.poll()
            t1_ns = time.perf_counter_ns()
            c_ms = (t1_ns - t0_ns) / 1_000_000.0
            contended_latencies_ms.append(c_ms)
            if c_ms > 20.0:
                contended_over_20ms += 1
            if csnap.vy != 0.0 or csnap.head != [0.0, 0.0, 0.0, 0.0]:
                raise RuntimeError(f"contended snapshot invariant violated at tick {i}: {csnap}")
            # SimClock is explicitly advanced only by the integrator loop.
            contended_clock.advance(dt_tick_s)
    finally:
        stop_writer.set()
        writer_thread.join(timeout=2.0)
        contended_src.close()

    contended_latencies_ms.sort()

    return {
        "mode": "offline_in_memory_dry_run",
        "lock_mode": "threading_mutex_not_lock_free",
        "sim_clock_owner": "integrator_must_advance_clock",
        "note": "desktop_timing_only_not_lock_free_not_hard_realtime_not_rk3566_or_hardware",
        "ticks": ticks,
        "sim_control_rate_hz": 50.0,
        "poll_latency_ms": {
            "p50": round(_percentile(latencies_ms, 50.0), 6),
            "p95": round(_percentile(latencies_ms, 95.0), 6),
            "p99": round(_percentile(latencies_ms, 99.0), 6),
            "max": round(latencies_ms[-1], 6),
            "mean": round(sum(latencies_ms) / len(latencies_ms), 6),
        },
        "over_20ms_count": over_20ms,
        "contended_poll_latency_ms": {
            "p50": round(_percentile(contended_latencies_ms, 50.0), 6),
            "p95": round(_percentile(contended_latencies_ms, 95.0), 6),
            "p99": round(_percentile(contended_latencies_ms, 99.0), 6),
            "max": round(contended_latencies_ms[-1], 6),
            "mean": round(sum(contended_latencies_ms) / len(contended_latencies_ms), 6),
            "over_20ms_count": contended_over_20ms,
            "contention_ops": contention_ops,
        },
        "stats": src.stats,
        "contended_stats": contended_src.stats,
        "timing_events_recorded": len(src.timing_log),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline dry-run benchmark for DuckAgent AgentCommandSource (no hardware)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        required=True,
        help="Run offline in-memory poll latency benchmark.",
    )
    parser.add_argument("--ticks", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.dry_run:
        report = run_dry_run(ticks=args.ticks)
        print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0


__all__ = [
    "AgentCommandSource",
    "CommandSnapshot",
    "CommandSourceConfig",
    "LinkDeliveryRecord",
    "LinkProfile",
    "MonotonicClock",
    "MotionCommandPacket",
    "SimulatedLink",
    "SubmitResult",
    "WallMonotonicClock",
    "run_dry_run",
]


if __name__ == "__main__":
    sys.exit(main())
