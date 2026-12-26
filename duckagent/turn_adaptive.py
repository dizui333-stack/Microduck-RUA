"""F10B Adaptive Turn Search Policy (pure strategy, zero world-truth inputs).

Pure-stdlib adaptive angular-rate feedback policy for in-place visual search.

Strict input boundary:
    - Monotonic simulation time ``time_s`` (seconds)
    - Commanded yaw-rate history ``cmd_wz`` (rad/s)
    - Simulated body yaw angular velocity proxy ``body_wz_radps``
      (sourced from ``Walker.data.qvel[5]`` in MuJoCo; explicitly a simulation
      proxy and NOT a claim of real hardware IMU calibration or behavior)
    - Binary RGB target detection state ``detected`` (bool)

Forbidden inputs (never accepted, stored, or imported by this module):
    - Absolute world yaw, ``qpos``, target ground-truth position, layout/shift,
      actuator ``lag``, scene/case name, or sample ID.

Control invariants:
    - In-place only (this module outputs only ``wz``; callers keep ``vx == 0.0``).
    - ``|wz| <= max_abs_wz`` (default ``0.80`` rad/s).
    - Bounded switch count and minimum cooldown between switches.
    - Immediate yield to the original confirmation flow whenever ``detected`` is True.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class AdaptiveTurnConfig:
    """Frozen configuration for ``AdaptiveTurnSearchPolicy``.

    All default thresholds are selected strictly on the F10B development set
    (``lag in {0, 4}``, original layout ``shift=0.0``) and frozen prior to
    holdout evaluation on ``lag in {3, 5, 6}`` and ``shift=0.06``.
    """

    window_s: float = 1.8
    min_window_s: float = 1.5
    cooldown_s: float = 1.8
    max_switches: int = 3
    min_progress_deg: float = 12.0
    reverse_threshold_deg: float = 3.0
    static_rms_radps: float = 0.18
    max_abs_wz: float = 0.80
    low_mag_wz: float = 0.52
    mid_mag_wz: float = 0.72
    high_mag_wz: float = 0.80
    kick_mag_wz: float = 0.45
    kick_segments: int = 1
    cmd_change_eps: float = 0.05
    max_dt_s: float = 0.25
    ladder_mode: str = "flip_first"

    def __post_init__(self) -> None:
        for name in (
            "window_s",
            "min_window_s",
            "cooldown_s",
            "min_progress_deg",
            "reverse_threshold_deg",
            "static_rms_radps",
            "max_abs_wz",
            "low_mag_wz",
            "mid_mag_wz",
            "high_mag_wz",
            "kick_mag_wz",
            "cmd_change_eps",
            "max_dt_s",
        ):
            val = getattr(self, name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise ValueError(f"{name} must be a finite number")
        if self.window_s <= 0.0 or self.min_window_s <= 0.0:
            raise ValueError("window_s and min_window_s must be > 0")
        if self.min_window_s > self.window_s + 1e-9:
            raise ValueError("min_window_s must be <= window_s")
        if self.cooldown_s < 0.0:
            raise ValueError("cooldown_s must be >= 0")
        if isinstance(self.max_switches, bool) or not isinstance(self.max_switches, int) or self.max_switches < 0:
            raise ValueError("max_switches must be an int >= 0")
        if isinstance(self.kick_segments, bool) or not isinstance(self.kick_segments, int) or self.kick_segments < 0:
            raise ValueError("kick_segments must be an int >= 0")
        if not (0.0 < self.max_abs_wz <= 0.80 + 1e-9):
            raise ValueError("max_abs_wz must be in (0, 0.80]")
        for mag_name in ("low_mag_wz", "mid_mag_wz", "high_mag_wz", "kick_mag_wz"):
            mag = getattr(self, mag_name)
            if not (0.0 < mag <= self.max_abs_wz + 1e-9):
                raise ValueError(f"{mag_name}={mag} must be in (0, max_abs_wz]")
        if self.min_progress_deg <= 0.0 or self.reverse_threshold_deg <= 0.0:
            raise ValueError("progress and reverse thresholds must be > 0")
        if self.static_rms_radps < 0.0:
            raise ValueError("static_rms_radps must be >= 0")
        if self.ladder_mode not in ("flip_first", "downshift_first"):
            raise ValueError(f"unsupported ladder_mode: {self.ladder_mode!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_s": self.window_s,
            "min_window_s": self.min_window_s,
            "cooldown_s": self.cooldown_s,
            "max_switches": self.max_switches,
            "min_progress_deg": self.min_progress_deg,
            "reverse_threshold_deg": self.reverse_threshold_deg,
            "static_rms_radps": self.static_rms_radps,
            "max_abs_wz": self.max_abs_wz,
            "low_mag_wz": self.low_mag_wz,
            "mid_mag_wz": self.mid_mag_wz,
            "high_mag_wz": self.high_mag_wz,
            "kick_mag_wz": self.kick_mag_wz,
            "kick_segments": self.kick_segments,
            "cmd_change_eps": self.cmd_change_eps,
            "max_dt_s": self.max_dt_s,
            "ladder_mode": self.ladder_mode,
        }


@dataclass(frozen=True)
class AngularRateSample:
    """One simulated body yaw-rate sample paired with its commanded yaw rate."""

    time_s: float
    dt_s: float
    cmd_wz: float
    body_wz_radps: float


@dataclass(frozen=True)
class WindowProgress:
    """Integrated directed yaw progress over the active sliding window."""

    duration_s: float
    sample_count: int
    intended_sign: int
    signed_angle_deg: float
    directed_progress_deg: float
    directed_rate_degps: float
    rms_radps: float


@dataclass(frozen=True)
class SwitchEvent:
    """Immutable audit record of one adaptive scan mode transition."""

    switch_index: int
    time_s: float
    reason: str
    from_wz: float
    to_wz: float
    directed_progress_deg: float
    directed_rate_degps: float
    rms_radps: float
    window_duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "switch_index": self.switch_index,
            "time_s": round(self.time_s, 4),
            "reason": self.reason,
            "from_wz": round(self.from_wz, 4),
            "to_wz": round(self.to_wz, 4),
            "directed_progress_deg": round(self.directed_progress_deg, 3),
            "directed_rate_degps": round(self.directed_rate_degps, 3),
            "rms_radps": round(self.rms_radps, 4),
            "window_duration_s": round(self.window_duration_s, 4),
        }


@dataclass(frozen=True)
class AdaptiveScanDecision:
    """Output returned for a single ``find_scan`` move command."""

    wz: float
    overridden: bool
    reason: str
    mode_label: str
    directed_progress_deg: float
    rms_radps: float
    window_duration_s: float
    switch_count: int
    switch_event: SwitchEvent | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "wz": round(self.wz, 4),
            "overridden": self.overridden,
            "reason": self.reason,
            "mode_label": self.mode_label,
            "directed_progress_deg": round(self.directed_progress_deg, 3),
            "rms_radps": round(self.rms_radps, 4),
            "window_duration_s": round(self.window_duration_s, 4),
            "switch_count": self.switch_count,
            "switch_event": self.switch_event.to_dict() if self.switch_event is not None else None,
        }


def _sign(value: float) -> int:
    return 1 if value >= 0.0 else -1


def _clamp_wz(value: float, max_abs_wz: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"non-finite wz: {value!r}")
    return float(max(-max_abs_wz, min(max_abs_wz, value)))


class AdaptiveTurnSearchPolicy:
    """Closed-loop adaptive scan policy using only time, command history, body wz proxy, and RGB hit."""

    def __init__(self, config: AdaptiveTurnConfig | None = None) -> None:
        self.config: AdaptiveTurnConfig = config if config is not None else AdaptiveTurnConfig()
        self._samples: deque[AngularRateSample] = deque()
        self._cmd_history: list[tuple[float, float]] = []
        self._switch_events: list[SwitchEvent] = []
        self._last_sample_time_s: float | None = None
        self._active_cmd_wz: float | None = None
        self._mode_start_time_s: float | None = None
        self._override_wz: float | None = None
        self._pending_kick_wz: float | None = None
        self._pending_kick_remaining: int = 0
        self._last_switch_time_s: float = -1e9
        self._initial_sustained_sign: int | None = None
        self._tried_modes: list[float] = []
        self._yielded_on_detection_count: int = 0
        self._detected_latched: bool = False

    def reset(self) -> None:
        self._samples.clear()
        self._cmd_history.clear()
        self._switch_events.clear()
        self._last_sample_time_s = None
        self._active_cmd_wz = None
        self._mode_start_time_s = None
        self._override_wz = None
        self._pending_kick_wz = None
        self._pending_kick_remaining = 0
        self._last_switch_time_s = -1e9
        self._initial_sustained_sign = None
        self._tried_modes.clear()
        self._yielded_on_detection_count = 0
        self._detected_latched = False

    @property
    def switch_events(self) -> tuple[SwitchEvent, ...]:
        return tuple(self._switch_events)

    @property
    def switch_count(self) -> int:
        return len(self._switch_events)

    @property
    def active_override_wz(self) -> float | None:
        return self._override_wz

    @property
    def yielded_on_detection_count(self) -> int:
        return self._yielded_on_detection_count

    @property
    def command_history(self) -> tuple[tuple[float, float], ...]:
        return tuple(self._cmd_history)

    def _clear_window(self, mode_start_time_s: float | None = None) -> None:
        self._samples.clear()
        self._mode_start_time_s = mode_start_time_s

    def observe_detection(self, time_s: float, detected: bool) -> None:
        """Observe latest RGB detection boolean; immediately yield override on hit."""
        if not math.isfinite(time_s):
            raise ValueError(f"non-finite time_s: {time_s!r}")
        if detected:
            if not self._detected_latched:
                self._yielded_on_detection_count += 1
            self._detected_latched = True
            self._override_wz = None
            self._pending_kick_wz = None
            self._pending_kick_remaining = 0
            self._active_cmd_wz = None
            self._clear_window(mode_start_time_s=None)
        else:
            self._detected_latched = False

    def record_angular_rate(
        self,
        time_s: float,
        cmd_wz: float,
        body_wz_radps: float,
    ) -> None:
        """Record one simulated body yaw-rate sample (proxy: ``Walker.data.qvel[5]``)."""
        if not (math.isfinite(time_s) and math.isfinite(cmd_wz) and math.isfinite(body_wz_radps)):
            raise ValueError("non-finite angular rate telemetry")

        if self._last_sample_time_s is None:
            dt_s = 0.02
        else:
            dt_s = time_s - self._last_sample_time_s
            if dt_s <= 1e-12:
                return
            if dt_s > self.config.max_dt_s:
                # Gap across non-scan phase (e.g., hold/brake); keep sample timestamp only.
                self._last_sample_time_s = time_s
                self._clear_window(mode_start_time_s=None)
                return
        self._last_sample_time_s = time_s

        # Zero-command segments (observe/stop/brake) are not active scan motion.
        if abs(cmd_wz) < 1e-6:
            return

        # Track whether the sustained scan command changed.
        if self._active_cmd_wz is None or abs(cmd_wz - self._active_cmd_wz) > self.config.cmd_change_eps:
            self._active_cmd_wz = float(cmd_wz)
            self._clear_window(mode_start_time_s=time_s - dt_s)

        self._samples.append(
            AngularRateSample(
                time_s=float(time_s),
                dt_s=float(dt_s),
                cmd_wz=float(cmd_wz),
                body_wz_radps=float(body_wz_radps),
            )
        )

        # Retain slightly more than window_s for exact sliding integration.
        cutoff = time_s - (self.config.window_s + 0.05)
        while self._samples and self._samples[0].time_s < cutoff:
            self._samples.popleft()

    def estimate_window_progress(self, now_s: float, intended_wz: float) -> WindowProgress:
        """Integrate directed yaw progress and angular-rate RMS over the active window."""
        intended_sign = _sign(intended_wz)
        if not self._samples or abs(intended_wz) < 1e-6:
            return WindowProgress(
                duration_s=0.0,
                sample_count=0,
                intended_sign=intended_sign,
                signed_angle_deg=0.0,
                directed_progress_deg=0.0,
                directed_rate_degps=0.0,
                rms_radps=0.0,
            )

        cutoff = now_s - self.config.window_s
        duration_s = 0.0
        angle_rad = 0.0
        sq_integral = 0.0
        count = 0

        for sample in self._samples:
            if sample.time_s < cutoff - 1e-9:
                continue
            if abs(sample.cmd_wz - intended_wz) > self.config.cmd_change_eps:
                continue
            duration_s += sample.dt_s
            angle_rad += sample.body_wz_radps * sample.dt_s
            sq_integral += (sample.body_wz_radps * sample.body_wz_radps) * sample.dt_s
            count += 1

        if duration_s <= 1e-12 or count == 0:
            return WindowProgress(
                duration_s=0.0,
                sample_count=0,
                intended_sign=intended_sign,
                signed_angle_deg=0.0,
                directed_progress_deg=0.0,
                directed_rate_degps=0.0,
                rms_radps=0.0,
            )

        signed_deg = math.degrees(angle_rad)
        directed_deg = float(intended_sign) * signed_deg
        directed_rate = directed_deg / duration_s
        rms = math.sqrt(max(0.0, sq_integral / duration_s))
        return WindowProgress(
            duration_s=duration_s,
            sample_count=count,
            intended_sign=intended_sign,
            signed_angle_deg=signed_deg,
            directed_progress_deg=directed_deg,
            directed_rate_degps=directed_rate,
            rms_radps=rms,
        )

    def _is_tried(self, candidate_wz: float) -> bool:
        return any(abs(candidate_wz - prev) <= self.config.cmd_change_eps for prev in self._tried_modes)

    def _record_tried(self, wz: float) -> None:
        if not self._is_tried(wz):
            self._tried_modes.append(float(wz))

    def _candidate_sequence(self, current_wz: float, reason: str) -> list[float]:
        cfg = self.config
        s0 = self._initial_sustained_sign if self._initial_sustained_sign is not None else _sign(current_wz)
        cur_s = _sign(current_wz)

        if reason == "static_stall":
            # Static double-support stall: prefer high amplitude first, then opposite high amplitude.
            raw = [
                cur_s * cfg.high_mag_wz,
                -cur_s * cfg.high_mag_wz,
                -cur_s * cfg.mid_mag_wz,
                cur_s * cfg.mid_mag_wz,
            ]
        elif cfg.ladder_mode == "downshift_first" and reason == "low_progress":
            # Low progress while stepping: try reduced same-direction amplitude before direction flip.
            raw = [
                s0 * cfg.low_mag_wz,
                -s0 * cfg.high_mag_wz,
                -s0 * cfg.mid_mag_wz,
                s0 * cfg.mid_mag_wz,
            ]
        else:
            # Default ("flip_first") or reversed turn while stepping:
            # flip immediately to full-speed opposite direction for 360-deg coverage within 15s,
            # with reduced same-direction and opposite-mid fallbacks if that also stalls.
            raw = [
                -s0 * cfg.high_mag_wz,
                s0 * cfg.low_mag_wz,
                -s0 * cfg.mid_mag_wz,
                s0 * cfg.mid_mag_wz,
            ]

        out: list[float] = []
        for val in raw:
            clamped = _clamp_wz(val, cfg.max_abs_wz)
            if abs(clamped - current_wz) <= cfg.cmd_change_eps:
                continue
            if not any(abs(clamped - existing) <= cfg.cmd_change_eps for existing in out):
                out.append(clamped)
        return out

    def _select_next_mode(self, current_wz: float, reason: str) -> float | None:
        candidates = self._candidate_sequence(current_wz, reason)
        for cand in candidates:
            if not self._is_tried(cand):
                return cand
        return candidates[0] if candidates else None

    def decide_scan_wz(
        self,
        time_s: float,
        base_wz: float,
        detected: bool,
    ) -> AdaptiveScanDecision:
        """Select the bounded ``wz`` for one ``find_scan`` move command."""
        if not (math.isfinite(time_s) and math.isfinite(base_wz)):
            raise ValueError("non-finite time_s or base_wz")

        cfg = self.config
        clamped_base = _clamp_wz(base_wz, cfg.max_abs_wz)

        # Immediate handoff to original confirmation flow whenever target is detected.
        if detected:
            self.observe_detection(time_s, True)
            self._cmd_history.append((float(time_s), clamped_base))
            return AdaptiveScanDecision(
                wz=clamped_base,
                overridden=False,
                reason="detected_yield",
                mode_label="yield_confirm",
                directed_progress_deg=0.0,
                rms_radps=0.0,
                window_duration_s=0.0,
                switch_count=self.switch_count,
                switch_event=None,
            )

        self._detected_latched = False

        # Execute a short static-stall breakout kick if queued.
        if self._pending_kick_remaining > 0 and self._pending_kick_wz is not None:
            kick_wz = _clamp_wz(self._pending_kick_wz, cfg.max_abs_wz)
            self._pending_kick_remaining -= 1
            if self._pending_kick_remaining == 0:
                self._pending_kick_wz = None
            self._active_cmd_wz = kick_wz
            self._clear_window(mode_start_time_s=time_s)
            self._cmd_history.append((float(time_s), kick_wz))
            return AdaptiveScanDecision(
                wz=kick_wz,
                overridden=True,
                reason="static_stall_kick",
                mode_label=f"kick({kick_wz:+.2f})",
                directed_progress_deg=0.0,
                rms_radps=0.0,
                window_duration_s=0.0,
                switch_count=self.switch_count,
                switch_event=None,
            )

        current_wz = self._override_wz if self._override_wz is not None else clamped_base

        # Track the initial sustained scan direction once past any initial small kick.
        if self._override_wz is None and abs(clamped_base) >= cfg.low_mag_wz - 1e-6:
            if self._initial_sustained_sign is None:
                self._initial_sustained_sign = _sign(clamped_base)
            self._record_tried(clamped_base)

        progress = self.estimate_window_progress(time_s, current_wz)

        # Wait until enough sustained angular-rate samples exist for the active mode.
        if progress.duration_s + 1e-9 < cfg.min_window_s:
            self._cmd_history.append((float(time_s), current_wz))
            return AdaptiveScanDecision(
                wz=current_wz,
                overridden=self._override_wz is not None,
                reason="warmup_window",
                mode_label=self._mode_label(current_wz),
                directed_progress_deg=progress.directed_progress_deg,
                rms_radps=progress.rms_radps,
                window_duration_s=progress.duration_s,
                switch_count=self.switch_count,
                switch_event=None,
            )

        # Classify angular progress strictly from windowed body angular velocity.
        if progress.directed_progress_deg <= -cfg.reverse_threshold_deg:
            status_reason = "reversed_turn"
        elif progress.directed_progress_deg < cfg.min_progress_deg:
            if progress.rms_radps < cfg.static_rms_radps:
                status_reason = "static_stall"
            else:
                status_reason = "low_progress"
        else:
            status_reason = "normal_progress"

        if status_reason == "normal_progress":
            self._cmd_history.append((float(time_s), current_wz))
            return AdaptiveScanDecision(
                wz=current_wz,
                overridden=self._override_wz is not None,
                reason="normal_progress",
                mode_label=self._mode_label(current_wz),
                directed_progress_deg=progress.directed_progress_deg,
                rms_radps=progress.rms_radps,
                window_duration_s=progress.duration_s,
                switch_count=self.switch_count,
                switch_event=None,
            )

        # Enforce switch budget cap.
        if self.switch_count >= cfg.max_switches:
            self._cmd_history.append((float(time_s), current_wz))
            return AdaptiveScanDecision(
                wz=current_wz,
                overridden=self._override_wz is not None,
                reason=f"switch_cap_reached:{status_reason}",
                mode_label=self._mode_label(current_wz),
                directed_progress_deg=progress.directed_progress_deg,
                rms_radps=progress.rms_radps,
                window_duration_s=progress.duration_s,
                switch_count=self.switch_count,
                switch_event=None,
            )

        # Enforce cooldown between consecutive switches.
        if (time_s - self._last_switch_time_s) + 1e-9 < cfg.cooldown_s:
            self._cmd_history.append((float(time_s), current_wz))
            return AdaptiveScanDecision(
                wz=current_wz,
                overridden=self._override_wz is not None,
                reason=f"cooldown_active:{status_reason}",
                mode_label=self._mode_label(current_wz),
                directed_progress_deg=progress.directed_progress_deg,
                rms_radps=progress.rms_radps,
                window_duration_s=progress.duration_s,
                switch_count=self.switch_count,
                switch_event=None,
            )

        next_wz = self._select_next_mode(current_wz, status_reason)
        if next_wz is None:
            self._cmd_history.append((float(time_s), current_wz))
            return AdaptiveScanDecision(
                wz=current_wz,
                overridden=self._override_wz is not None,
                reason=f"no_candidate:{status_reason}",
                mode_label=self._mode_label(current_wz),
                directed_progress_deg=progress.directed_progress_deg,
                rms_radps=progress.rms_radps,
                window_duration_s=progress.duration_s,
                switch_count=self.switch_count,
                switch_event=None,
            )

        # Commit bounded transition.
        self._record_tried(current_wz)
        self._record_tried(next_wz)
        self._override_wz = next_wz
        self._last_switch_time_s = float(time_s)
        self._active_cmd_wz = next_wz
        self._clear_window(mode_start_time_s=time_s)

        switch_ev = SwitchEvent(
            switch_index=self.switch_count + 1,
            time_s=float(time_s),
            reason=status_reason,
            from_wz=float(current_wz),
            to_wz=float(next_wz),
            directed_progress_deg=progress.directed_progress_deg,
            directed_rate_degps=progress.directed_rate_degps,
            rms_radps=progress.rms_radps,
            window_duration_s=progress.duration_s,
        )
        self._switch_events.append(switch_ev)

        # For static stall when already at high amplitude, optionally emit one short kick first.
        if (
            status_reason == "static_stall"
            and cfg.kick_segments > 0
            and abs(current_wz) >= cfg.high_mag_wz - cfg.cmd_change_eps
        ):
            kick_wz = _clamp_wz(-_sign(next_wz) * cfg.kick_mag_wz, cfg.max_abs_wz)
            self._pending_kick_remaining = cfg.kick_segments - 1
            self._pending_kick_wz = kick_wz if self._pending_kick_remaining > 0 else None
            self._active_cmd_wz = kick_wz
            self._cmd_history.append((float(time_s), kick_wz))
            return AdaptiveScanDecision(
                wz=kick_wz,
                overridden=True,
                reason=f"switch:{status_reason}+kick",
                mode_label=f"kick({kick_wz:+.2f})->override({next_wz:+.2f})",
                directed_progress_deg=progress.directed_progress_deg,
                rms_radps=progress.rms_radps,
                window_duration_s=progress.duration_s,
                switch_count=self.switch_count,
                switch_event=switch_ev,
            )

        self._cmd_history.append((float(time_s), next_wz))
        return AdaptiveScanDecision(
            wz=next_wz,
            overridden=True,
            reason=f"switch:{status_reason}",
            mode_label=self._mode_label(next_wz),
            directed_progress_deg=progress.directed_progress_deg,
            rms_radps=progress.rms_radps,
            window_duration_s=progress.duration_s,
            switch_count=self.switch_count,
            switch_event=switch_ev,
        )

    def _mode_label(self, wz: float) -> str:
        prefix = "override" if self._override_wz is not None else "raw"
        return f"{prefix}({wz:+.2f})"

    def summary(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "switch_count": self.switch_count,
            "switch_reasons": [ev.reason for ev in self._switch_events],
            "switch_events": [ev.to_dict() for ev in self._switch_events],
            "final_override_wz": self._override_wz,
            "yielded_on_detection_count": self._yielded_on_detection_count,
            "command_count": len(self._cmd_history),
        }


__all__ = [
    "AdaptiveScanDecision",
    "AdaptiveTurnConfig",
    "AdaptiveTurnSearchPolicy",
    "AngularRateSample",
    "SwitchEvent",
    "WindowProgress",
]
