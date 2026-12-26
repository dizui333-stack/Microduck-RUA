"""F17 Multi-Target Short-Term Spatial Memory (causal, advisory-only).

Pure Python 3.11 standard library module. Maintains per-color short-term bearing
candidates simultaneously from the SAME real head RGB frame by reusing existing
vision detections and F11 ``ShortTermTargetMemory`` (both ``last_bearing`` and
``gyro_compensated`` modes).

Hard safety & anti-leakage boundaries:
  - Strictly isolated by episode/round, color, monotonic frame time/seq, and
    session generation; cleared on episode end so no cross-round contamination
    can occur.
  - NEVER reads scene coordinates, world target positions (mocap_pos), world
    robot pose/linear velocity truth (qpos/qvel[:2]), future frames, external
    cameras, scoring labels, or scene/case names.
  - Angular velocity comes ONLY from allowed body gyro yaw rate (wz_radps).
  - Translation guard uses ONLY commanded linear velocity (cmd_vx_mps), never
    world position/velocity truth.
  - Conservative F11C gating baseline (never relaxed to manufacture coverage):
      * last_bearing and gyro_compensated directions must agree
      * memory age <= 0.5 s
      * gyro_compensated confidence >= 0.65
      * commanded translation since last sighting <= 0.10 m
      * fresh accepted frame, valid episode/generation, monotonic time, and
        target currently NOT visible (never overrides fresh vision).
  - Advisory only: outputs ONLY initial in-place search direction (+1 left/CCW,
    -1 right/CW) or abstain (0). Never emits forward velocity, arrival, budget
    extension, or recovery/cancel bypass.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping

from .target_memory import (
    DEFAULT_ALLOWED_COLORS,
    MemoryConfig,
    MemorySample,
    MemoryValidationError,
    SearchAdvice,
    ShortTermTargetMemory,
)

MEMORY_MODES_F17: frozenset[str] = frozenset({"off", "shadow", "assist"})
ACTIVE_MEMORY_MODES_F17: frozenset[str] = frozenset({"shadow", "assist"})


def _require_finite(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MemoryValidationError(
            f"{name} must be a finite number (not bool), got {type(value).__name__}"
        )
    out = float(value)
    if not math.isfinite(out):
        raise MemoryValidationError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if strict_min and out <= min_value:
            raise MemoryValidationError(f"{name} must be > {min_value}, got {out}")
        if not strict_min and out < min_value:
            raise MemoryValidationError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise MemoryValidationError(f"{name} must be <= {max_value}, got {out}")
    return out


def _require_non_empty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MemoryValidationError(f"{name} must be a non-empty str")
    return value


def _require_int(name: str, value: Any, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MemoryValidationError(f"{name} must be int (not bool)")
    if value < min_value:
        raise MemoryValidationError(f"{name} must be >= {min_value}, got {value}")
    return value


@dataclass(frozen=True)
class MultiTargetMemoryConfig:
    """Frozen conservative configuration anchored to the F11C gating baseline."""

    colors: tuple[str, ...] = DEFAULT_ALLOWED_COLORS
    hfov_deg: float = 96.0
    projection: str = "perspective"

    # F11C conservative gating baseline (do not relax to manufacture coverage)
    max_age_s: float = 0.5
    min_confidence: float = 0.65
    require_direction_agreement: bool = True

    # Additional causal safety guards
    max_frame_age_s: float = 0.5
    max_translation_m: float = 0.10
    require_gyro: bool = True
    max_gyro_step_dt_s: float = 0.60
    underlying_max_memory_age_s: float = 2.5
    motion_buffer_maxlen: int = 512

    def __post_init__(self) -> None:
        if not self.colors or len(set(self.colors)) != len(self.colors):
            raise MemoryValidationError("colors must be a non-empty tuple of unique strings")
        for c in self.colors:
            _require_non_empty_str("color", c)
        _require_finite("hfov_deg", self.hfov_deg, min_value=10.0, max_value=170.0)
        _require_finite("max_age_s", self.max_age_s, min_value=0.0, strict_min=True)
        _require_finite("min_confidence", self.min_confidence, min_value=0.0, max_value=1.0, strict_min=True)
        if not isinstance(self.require_direction_agreement, bool):
            raise MemoryValidationError("require_direction_agreement must be bool")
        _require_finite("max_frame_age_s", self.max_frame_age_s, min_value=0.0, strict_min=True)
        _require_finite("max_translation_m", self.max_translation_m, min_value=0.0)
        if not isinstance(self.require_gyro, bool):
            raise MemoryValidationError("require_gyro must be bool")
        _require_finite("max_gyro_step_dt_s", self.max_gyro_step_dt_s, min_value=0.0, strict_min=True)
        _require_finite(
            "underlying_max_memory_age_s",
            self.underlying_max_memory_age_s,
            min_value=self.max_age_s,
        )
        _require_int("motion_buffer_maxlen", self.motion_buffer_maxlen, min_value=16)

    def to_dict(self) -> dict[str, Any]:
        return {
            "colors": list(self.colors),
            "hfov_deg": self.hfov_deg,
            "projection": self.projection,
            "max_age_s": self.max_age_s,
            "min_confidence": self.min_confidence,
            "require_direction_agreement": self.require_direction_agreement,
            "max_frame_age_s": self.max_frame_age_s,
            "max_translation_m": self.max_translation_m,
            "require_gyro": self.require_gyro,
            "max_gyro_step_dt_s": self.max_gyro_step_dt_s,
            "underlying_max_memory_age_s": self.underlying_max_memory_age_s,
            "motion_buffer_maxlen": self.motion_buffer_maxlen,
        }


@dataclass(frozen=True)
class ColorDetection:
    """Normalized per-color detection extracted from one real head RGB frame."""

    visible: bool
    bearing_x: float | None = None
    area_ratio: float | None = None
    detection_confidence: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.visible, bool):
            raise MemoryValidationError("visible must be bool")
        if self.visible:
            b = _require_finite("bearing_x", self.bearing_x, min_value=-1.0, max_value=1.0)
            a = _require_finite(
                "area_ratio", self.area_ratio, min_value=0.0, max_value=1.0, strict_min=True
            )
            dc = (
                None
                if self.detection_confidence is None
                else _require_finite(
                    "detection_confidence",
                    self.detection_confidence,
                    min_value=0.0,
                    max_value=1.0,
                )
            )
            object.__setattr__(self, "bearing_x", b)
            object.__setattr__(self, "area_ratio", a)
            object.__setattr__(self, "detection_confidence", dc)
        else:
            if (
                self.bearing_x is not None
                or self.area_ratio is not None
                or self.detection_confidence is not None
            ):
                raise MemoryValidationError(
                    "visible=False requires bearing_x, area_ratio, detection_confidence to be None"
                )

    @classmethod
    def from_hit(
        cls,
        hit: ColorDetection | tuple[float, float] | None,
        *,
        detection_confidence: float | None = None,
    ) -> ColorDetection:
        if isinstance(hit, cls):
            return hit
        if hit is None:
            return cls(visible=False)
        if not isinstance(hit, (tuple, list)) or len(hit) != 2:
            raise MemoryValidationError(
                "detection hit must be ColorDetection, (bearing_x, area_ratio), or None"
            )
        return cls(
            visible=True,
            bearing_x=float(hit[0]),
            area_ratio=float(hit[1]),
            detection_confidence=detection_confidence,
        )


@dataclass(frozen=True)
class DirectionSuggestion:
    """Advisory-only search direction decision with full causal provenance."""

    decision: str  # "suggest_left" | "suggest_right" | "abstain"
    suggested_direction: int  # +1 left/CCW, -1 right/CW, 0 abstain
    abstain_reason: str | None
    mode: str  # "shadow" | "assist"
    applied: bool
    default_direction: int
    effective_direction: int
    would_change_direction: bool
    changed_direction: bool
    episode_id: str | None
    session_generation: int
    step_index: int | None
    target_color: str
    timestamp_s: float
    frame_seq: int | None
    memory_age_s: float | None
    frame_age_s: float | None
    confidence: float
    last_bearing_direction: int
    gyro_direction: int
    last_seen_bearing_x: float | None
    estimated_rel_angle_rad: float | None
    cum_cmd_translation_m: float
    ever_seen_in_episode: bool
    seen_frames_in_episode: int
    last_seen_timestamp_s: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "suggested_direction": self.suggested_direction,
            "abstain_reason": self.abstain_reason,
            "mode": self.mode,
            "applied": self.applied,
            "default_direction": self.default_direction,
            "effective_direction": self.effective_direction,
            "would_change_direction": self.would_change_direction,
            "changed_direction": self.changed_direction,
            "episode_id": self.episode_id,
            "session_generation": self.session_generation,
            "step_index": self.step_index,
            "target_color": self.target_color,
            "timestamp_s": round(self.timestamp_s, 6),
            "frame_seq": self.frame_seq,
            "memory_age_s": (
                round(self.memory_age_s, 6) if self.memory_age_s is not None else None
            ),
            "frame_age_s": (
                round(self.frame_age_s, 6) if self.frame_age_s is not None else None
            ),
            "confidence": round(self.confidence, 6),
            "last_bearing_direction": self.last_bearing_direction,
            "gyro_direction": self.gyro_direction,
            "last_seen_bearing_x": (
                round(self.last_seen_bearing_x, 6)
                if self.last_seen_bearing_x is not None
                else None
            ),
            "estimated_rel_angle_rad": (
                round(self.estimated_rel_angle_rad, 6)
                if self.estimated_rel_angle_rad is not None
                else None
            ),
            "cum_cmd_translation_m": round(self.cum_cmd_translation_m, 6),
            "ever_seen_in_episode": self.ever_seen_in_episode,
            "seen_frames_in_episode": self.seen_frames_in_episode,
            "last_seen_timestamp_s": (
                round(self.last_seen_timestamp_s, 6)
                if self.last_seen_timestamp_s is not None
                else None
            ),
        }


class MultiTargetMemoryF17:
    """Simultaneous multi-color short-term bearing memory with strict isolation.

    Wraps one F11 ``last_bearing`` tracker and one F11 ``gyro_compensated``
    tracker per target color, fed from the same real head RGB frame and causal
    50 Hz body-gyro / commanded-velocity stream.
    """

    def __init__(
        self,
        *,
        mode: str = "shadow",
        config: MultiTargetMemoryConfig | None = None,
    ) -> None:
        if mode not in ACTIVE_MEMORY_MODES_F17:
            raise MemoryValidationError(
                f"MultiTargetMemoryF17 mode must be one of {sorted(ACTIVE_MEMORY_MODES_F17)}, got {mode!r}"
            )
        self.mode = mode
        self.config = config if config is not None else MultiTargetMemoryConfig()
        self._colors = tuple(self.config.colors)
        self._color_set = frozenset(self._colors)

        self._active_episode_id: str | None = None
        self._session_generation: int = 0
        self._retired_episode_ids: dict[str, None] = {}
        self._max_retired_episodes: int = 4096

        self._last_frame_ts: float | None = None
        self._last_frame_seq: int | None = None
        self._last_motion_ts: float | None = None
        self._last_motion_cmd_vx: float | None = None
        self._motion_buffer: list[tuple[float, float, float]] = []

        self._last_trackers: dict[str, ShortTermTargetMemory] = {}
        self._gyro_trackers: dict[str, ShortTermTargetMemory] = {}
        self._build_trackers()

        self._seen_count: dict[str, int] = {c: 0 for c in self._colors}
        self._first_seen_ts: dict[str, float | None] = {c: None for c in self._colors}
        self._last_seen_ts: dict[str, float | None] = {c: None for c in self._colors}
        self._last_seen_bearing_x: dict[str, float | None] = {c: None for c in self._colors}
        self._last_visible: dict[str, bool] = {c: False for c in self._colors}
        self._cum_translation_m: dict[str, float] = {c: 0.0 for c in self._colors}
        self._max_translation_m: dict[str, float] = {c: 0.0 for c in self._colors}
        self._last_advice_pair: dict[str, tuple[SearchAdvice, SearchAdvice] | None] = {
            c: None for c in self._colors
        }

        self._stats: Counter[str] = Counter()
        self._abstain_reasons: Counter[str] = Counter()
        self._rejected_reasons: Counter[str] = Counter()
        self._queries: list[dict[str, Any]] = []
        self._last_completed_report: dict[str, Any] | None = None

    def _build_trackers(self) -> None:
        cfg = self.config
        last_cfg = MemoryConfig(
            mode="last_bearing",
            hfov_deg=cfg.hfov_deg,
            projection=cfg.projection,
            allowed_colors=self._colors,
            max_memory_age_s=cfg.underlying_max_memory_age_s,
            max_gyro_step_dt_s=cfg.max_gyro_step_dt_s,
        )
        gyro_cfg = MemoryConfig(
            mode="gyro_compensated",
            hfov_deg=cfg.hfov_deg,
            projection=cfg.projection,
            allowed_colors=self._colors,
            max_memory_age_s=cfg.underlying_max_memory_age_s,
            max_gyro_step_dt_s=cfg.max_gyro_step_dt_s,
        )
        self._last_trackers = {c: ShortTermTargetMemory(last_cfg) for c in self._colors}
        self._gyro_trackers = {c: ShortTermTargetMemory(gyro_cfg) for c in self._colors}

    @property
    def active_episode_id(self) -> str | None:
        return self._active_episode_id

    @property
    def session_generation(self) -> int:
        return self._session_generation

    @property
    def last_frame_timestamp_s(self) -> float | None:
        return self._last_frame_ts

    @property
    def last_frame_seq(self) -> int | None:
        return self._last_frame_seq

    @property
    def retired_episode_ids(self) -> frozenset[str]:
        return frozenset(self._retired_episode_ids.keys())

    def _retire_episode(self, episode_id: str | None) -> None:
        if episode_id is None or episode_id in self._retired_episode_ids:
            return
        self._retired_episode_ids[episode_id] = None
        while len(self._retired_episode_ids) > self._max_retired_episodes:
            oldest = next(iter(self._retired_episode_ids))
            del self._retired_episode_ids[oldest]

    def _clear_active_state(self) -> None:
        self._active_episode_id = None
        self._last_frame_ts = None
        self._last_frame_seq = None
        self._last_motion_ts = None
        self._last_motion_cmd_vx = None
        self._motion_buffer.clear()
        for c in self._colors:
            self._last_trackers[c].reset(count_manual=False)
            self._gyro_trackers[c].reset(count_manual=False)
            self._seen_count[c] = 0
            self._first_seen_ts[c] = None
            self._last_seen_ts[c] = None
            self._last_seen_bearing_x[c] = None
            self._last_visible[c] = False
            self._cum_translation_m[c] = 0.0
            self._max_translation_m[c] = 0.0
            self._last_advice_pair[c] = None

    def start_episode(
        self,
        episode_id: str,
        *,
        session_generation: int | None = None,
    ) -> int:
        """Bind a new round/episode with a strictly increasing session generation."""
        ep = _require_non_empty_str("episode_id", episode_id)
        if ep in self._retired_episode_ids:
            raise MemoryValidationError(
                f"cannot restart retired episode_id {ep!r} without reset()"
            )
        if session_generation is not None:
            gen = _require_int("session_generation", session_generation, min_value=1)
            if gen <= self._session_generation:
                raise MemoryValidationError(
                    f"session_generation must strictly increase ({gen} <= {self._session_generation})"
                )
        else:
            gen = self._session_generation + 1

        if self._active_episode_id is not None:
            self._retire_episode(self._active_episode_id)
            self._stats["cross_round_resets"] += 1

        self._clear_active_state()
        self._active_episode_id = ep
        self._session_generation = gen
        self._stats = Counter()
        self._abstain_reasons = Counter()
        self._rejected_reasons = Counter()
        self._queries = []
        self._last_completed_report = None

        for c in self._colors:
            self._last_trackers[c].start_episode(
                ep, target_color=c, session_generation=gen
            )
            self._gyro_trackers[c].start_episode(
                ep, target_color=c, session_generation=gen
            )
        return gen

    def end_episode(self) -> dict[str, Any]:
        """Snapshot telemetry, retire active episode, and clear all memory state."""
        snap = self.report()
        self._last_completed_report = snap
        if self._active_episode_id is not None:
            self._retire_episode(self._active_episode_id)
        self._clear_active_state()
        return snap

    def reset(self) -> None:
        """Full reset clearing active memory, retired episodes, and telemetry."""
        self._clear_active_state()
        self._retired_episode_ids.clear()
        self._session_generation = 0
        self._stats = Counter()
        self._abstain_reasons = Counter()
        self._rejected_reasons = Counter()
        self._queries = []
        self._last_completed_report = None

    def record_motion_sample(
        self,
        timestamp_s: float,
        wz_radps: float,
        *,
        cmd_vx_mps: float = 0.0,
    ) -> bool:
        """Record one causal 50 Hz body-gyro + commanded-vx sample (no world truth)."""
        if self._active_episode_id is None:
            return False
        ts = _require_finite("timestamp_s", timestamp_s, min_value=0.0)
        wz = _require_finite("wz_radps", wz_radps)
        vx = _require_finite("cmd_vx_mps", cmd_vx_mps)
        if self._last_motion_ts is not None and ts <= self._last_motion_ts + 1e-12:
            self._stats["motion_samples_rejected"] += 1
            return False
        self._last_motion_ts = ts
        self._motion_buffer.append((ts, wz, vx))
        if len(self._motion_buffer) > self.config.motion_buffer_maxlen:
            del self._motion_buffer[: len(self._motion_buffer) - self.config.motion_buffer_maxlen]
        self._stats["motion_samples_accepted"] += 1
        return True

    def _compute_causal_translation(
        self,
        *,
        t_start: float | None,
        t_end: float,
        samples: list[tuple[float, float, float]],
        fallback_cmd_vx: float | None,
        prev_cmd_vx: float | None,
    ) -> float:
        if t_start is None or t_end <= t_start + 1e-12:
            return 0.0
        if samples:
            dist = 0.0
            cur_t = t_start
            cur_vx = prev_cmd_vx
            for t_i, _w_i, vx_i in samples:
                seg_dt = t_i - cur_t
                if seg_dt > 1e-12:
                    v_eff = (
                        0.5 * (abs(cur_vx) + abs(vx_i))
                        if cur_vx is not None
                        else abs(vx_i)
                    )
                    dist += v_eff * seg_dt
                cur_t = t_i
                cur_vx = vx_i
            if t_end > cur_t + 1e-12:
                tail_dt = t_end - cur_t
                tail_vx = (
                    0.5 * (abs(cur_vx) + abs(fallback_cmd_vx))
                    if (cur_vx is not None and fallback_cmd_vx is not None)
                    else (
                        abs(fallback_cmd_vx)
                        if fallback_cmd_vx is not None
                        else (abs(cur_vx) if cur_vx is not None else 0.0)
                    )
                )
                dist += tail_vx * tail_dt
            return dist
        if fallback_cmd_vx is not None:
            v_eff = (
                0.5 * (abs(prev_cmd_vx) + abs(fallback_cmd_vx))
                if prev_cmd_vx is not None
                else abs(fallback_cmd_vx)
            )
            return v_eff * (t_end - t_start)
        return 0.0

    def _reject_frame(self, reason: str, *, timestamp_s: float, frame_seq: int) -> dict[str, Any]:
        self._stats["frames_rejected"] += 1
        self._rejected_reasons[reason] += 1
        return {
            "accepted": False,
            "reason": reason,
            "timestamp_s": timestamp_s,
            "frame_seq": frame_seq,
        }

    def update_frame(
        self,
        *,
        episode_id: str,
        session_generation: int | None,
        timestamp_s: float,
        frame_seq: int,
        detections: Mapping[str, ColorDetection | tuple[float, float] | None],
        wz_radps: float | None = None,
        cmd_vx_mps: float | None = None,
    ) -> dict[str, Any]:
        """Update all target colors simultaneously from one real head RGB frame."""
        ep = _require_non_empty_str("episode_id", episode_id)
        ts = _require_finite("timestamp_s", timestamp_s, min_value=0.0)
        seq = _require_int("frame_seq", frame_seq, min_value=0)
        wz = None if wz_radps is None else _require_finite("wz_radps", wz_radps)
        vx = None if cmd_vx_mps is None else _require_finite("cmd_vx_mps", cmd_vx_mps)

        self._stats["frames_total"] += 1

        # 1. Episode & generation isolation (zero mutation on rejection)
        if self._active_episode_id is None:
            return self._reject_frame("rejected_no_active_episode", timestamp_s=ts, frame_seq=seq)
        if ep != self._active_episode_id:
            return self._reject_frame("rejected_stale_episode", timestamp_s=ts, frame_seq=seq)
        if session_generation is None or isinstance(session_generation, bool) or not isinstance(session_generation, int):
            return self._reject_frame("rejected_stale_generation", timestamp_s=ts, frame_seq=seq)
        if session_generation < self._session_generation:
            return self._reject_frame("rejected_stale_generation", timestamp_s=ts, frame_seq=seq)
        if session_generation > self._session_generation:
            return self._reject_frame("rejected_future_generation", timestamp_s=ts, frame_seq=seq)

        # 2. Strict frame ordering (reject backward time, out-of-order seq, duplicates)
        if self._last_frame_ts is not None:
            if ts < self._last_frame_ts - 1e-12:
                return self._reject_frame("rejected_time_backward", timestamp_s=ts, frame_seq=seq)
        if self._last_frame_seq is not None:
            if seq < self._last_frame_seq:
                return self._reject_frame("rejected_out_of_order_seq", timestamp_s=ts, frame_seq=seq)
            if seq == self._last_frame_seq:
                return self._reject_frame("rejected_duplicate_seq", timestamp_s=ts, frame_seq=seq)
        if self._last_frame_ts is not None and abs(ts - self._last_frame_ts) <= 1e-12:
            return self._reject_frame("rejected_duplicate_timestamp", timestamp_s=ts, frame_seq=seq)

        # 3. Validate detections mapping for all configured colors before mutating state
        unknown_colors = set(detections.keys()) - self._color_set
        if unknown_colors:
            raise MemoryValidationError(
                f"unknown target colors {sorted(unknown_colors)}; allowed: {list(self._colors)}"
            )
        parsed: dict[str, ColorDetection] = {
            c: ColorDetection.from_hit(detections.get(c)) for c in self._colors
        }

        # 4. Extract strictly causal motion samples in (_last_frame_ts, ts]
        prev_ts = self._last_frame_ts
        causal_motion: list[tuple[float, float, float]] = []
        remaining_motion: list[tuple[float, float, float]] = []
        for m_t, m_w, m_vx in self._motion_buffer:
            if m_t <= ts + 1e-12:
                if prev_ts is None or m_t > prev_ts + 1e-12:
                    causal_motion.append((m_t, m_w, m_vx))
            else:
                # Strictly future motion samples are NEVER consumed for this frame
                remaining_motion.append((m_t, m_w, m_vx))
        self._motion_buffer = remaining_motion

        wz_samples: tuple[tuple[float, float], ...] | None = (
            tuple((m_t, m_w) for m_t, m_w, _ in causal_motion)
            if causal_motion
            else None
        )
        eff_wz = (
            wz
            if wz is not None
            else (causal_motion[-1][1] if causal_motion else None)
        )
        frame_trans_m = self._compute_causal_translation(
            t_start=prev_ts,
            t_end=ts,
            samples=causal_motion,
            fallback_cmd_vx=vx,
            prev_cmd_vx=self._last_motion_cmd_vx,
        )

        # 5. Update every color's independent F11 trackers from this same frame
        per_color_status: dict[str, dict[str, Any]] = {}
        for c in self._colors:
            det = parsed[c]
            sample = MemorySample(
                episode_id=ep,
                target_color=c,
                timestamp_s=ts,
                visible=det.visible,
                bearing_x=det.bearing_x,
                area_ratio=det.area_ratio,
                wz_radps=eff_wz,
                frame_seq=seq,
                detection_confidence=det.detection_confidence,
                session_generation=session_generation,
                wz_samples_radps=wz_samples,
            )
            last_adv = self._last_trackers[c].update(sample)
            gyro_adv = self._gyro_trackers[c].update(sample)
            self._last_advice_pair[c] = (last_adv, gyro_adv)
            self._last_visible[c] = det.visible

            if det.visible:
                self._seen_count[c] += 1
                if self._first_seen_ts[c] is None:
                    self._first_seen_ts[c] = ts
                self._last_seen_ts[c] = ts
                self._last_seen_bearing_x[c] = det.bearing_x
                self._cum_translation_m[c] = 0.0
            elif self._last_seen_ts[c] is not None:
                self._cum_translation_m[c] += frame_trans_m
                if self._cum_translation_m[c] > self._max_translation_m[c]:
                    self._max_translation_m[c] = self._cum_translation_m[c]

            per_color_status[c] = {
                "visible": det.visible,
                "last_dir": last_adv.suggested_direction,
                "gyro_dir": gyro_adv.suggested_direction,
                "gyro_conf": round(gyro_adv.confidence, 6),
                "memory_age_s": (
                    round(ts - self._last_seen_ts[c], 6)
                    if self._last_seen_ts[c] is not None
                    else None
                ),
                "cum_cmd_translation_m": round(self._cum_translation_m[c], 6),
            }

        self._last_frame_ts = ts
        self._last_frame_seq = seq
        if causal_motion:
            self._last_motion_cmd_vx = causal_motion[-1][2]
        elif vx is not None:
            self._last_motion_cmd_vx = vx
        self._stats["frames_accepted"] += 1
        return {
            "accepted": True,
            "reason": "accepted",
            "timestamp_s": ts,
            "frame_seq": seq,
            "per_color": per_color_status,
        }

    def update_from_rgb(
        self,
        *,
        episode_id: str,
        session_generation: int | None,
        timestamp_s: float,
        frame_seq: int,
        rgb: Any,
        detector: Callable[[Any, str], tuple[float, float] | None],
        primary_color: str | None = None,
        primary_hit: tuple[float, float] | None = None,
        wz_radps: float | None = None,
        cmd_vx_mps: float | None = None,
    ) -> dict[str, Any]:
        """Run existing detector on the same real head RGB frame for all colors."""
        dets: dict[str, ColorDetection | tuple[float, float] | None] = {}
        for c in self._colors:
            if primary_color is not None and c == primary_color:
                dets[c] = primary_hit
            else:
                dets[c] = detector(rgb, c)
        return self.update_frame(
            episode_id=episode_id,
            session_generation=session_generation,
            timestamp_s=timestamp_s,
            frame_seq=frame_seq,
            detections=dets,
            wz_radps=wz_radps,
            cmd_vx_mps=cmd_vx_mps,
        )

    def _pending_translation_until(self, now_s: float) -> float:
        if self._last_frame_ts is None or now_s <= self._last_frame_ts + 1e-12:
            return 0.0
        causal = [
            item
            for item in self._motion_buffer
            if self._last_frame_ts + 1e-12 < item[0] <= now_s + 1e-12
        ]
        return self._compute_causal_translation(
            t_start=self._last_frame_ts,
            t_end=now_s,
            samples=causal,
            fallback_cmd_vx=None,
            prev_cmd_vx=self._last_motion_cmd_vx,
        )

    def query_initial_search_direction(
        self,
        *,
        target_color: str,
        now_s: float,
        default_direction: int = 1,
        episode_id: str | None = None,
        session_generation: int | None = None,
        frame_seq: int | None = None,
        step_index: int | None = None,
        current_obs_visible: bool | None = None,
    ) -> DirectionSuggestion:
        """Query conservative F11C-gated initial in-place search direction."""
        if target_color not in self._color_set:
            raise MemoryValidationError(
                f"unsupported target_color {target_color!r}; allowed: {list(self._colors)}"
            )
        now = _require_finite("now_s", now_s, min_value=0.0)
        if default_direction not in (-1, 1):
            raise MemoryValidationError("default_direction must be +1 or -1")

        self._stats["queries_total"] += 1

        seen_frames = self._seen_count[target_color]
        last_seen_ts = self._last_seen_ts[target_color]
        ever_seen = last_seen_ts is not None
        last_seen_bx = self._last_seen_bearing_x[target_color]
        pair = self._last_advice_pair[target_color]
        last_adv = pair[0] if pair is not None else None
        gyro_adv = pair[1] if pair is not None else None
        last_dir = last_adv.suggested_direction if last_adv is not None else 0
        gyro_dir = gyro_adv.suggested_direction if gyro_adv is not None else 0
        conf = gyro_adv.confidence if gyro_adv is not None else 0.0
        est_angle = gyro_adv.estimated_rel_angle_rad if gyro_adv is not None else None

        frame_age_s = (
            now - self._last_frame_ts if self._last_frame_ts is not None else None
        )
        mem_age_s = (
            max(0.0, now - last_seen_ts)
            if (last_seen_ts is not None and now >= last_seen_ts - 1e-12)
            else None
        )
        if (
            gyro_adv is not None
            and gyro_adv.memory_age_s is not None
            and mem_age_s is not None
        ):
            mem_age_s = max(mem_age_s, gyro_adv.memory_age_s)
        cum_trans = self._cum_translation_m[target_color] + (
            self._pending_translation_until(now) if ever_seen else 0.0
        )

        def _emit(
            suggested: int,
            reason: str | None,
            *,
            override_mem_age: float | None = mem_age_s,
            override_frame_age: float | None = frame_age_s,
        ) -> DirectionSuggestion:
            if suggested == 1:
                decision = "suggest_left"
            elif suggested == -1:
                decision = "suggest_right"
            else:
                decision = "abstain"
            applied = bool(self.mode == "assist" and suggested in (-1, 1))
            effective = suggested if applied else default_direction
            would_change = bool(suggested in (-1, 1) and suggested != default_direction)
            changed = bool(applied and suggested != default_direction)

            if suggested in (-1, 1):
                self._stats["suggestions_emitted"] += 1
                if applied:
                    self._stats["suggestions_applied"] += 1
                if would_change:
                    self._stats["would_change_direction"] += 1
                if changed:
                    self._stats["direction_changed"] += 1
            else:
                self._stats["abstains_total"] += 1
                self._abstain_reasons[reason or "abstain_unknown"] += 1

            sugg = DirectionSuggestion(
                decision=decision,
                suggested_direction=suggested,
                abstain_reason=reason,
                mode=self.mode,
                applied=applied,
                default_direction=default_direction,
                effective_direction=effective,
                would_change_direction=would_change,
                changed_direction=changed,
                episode_id=self._active_episode_id,
                session_generation=self._session_generation,
                step_index=step_index,
                target_color=target_color,
                timestamp_s=now,
                frame_seq=self._last_frame_seq,
                memory_age_s=override_mem_age,
                frame_age_s=override_frame_age,
                confidence=conf,
                last_bearing_direction=last_dir,
                gyro_direction=gyro_dir,
                last_seen_bearing_x=last_seen_bx,
                estimated_rel_angle_rad=est_angle,
                cum_cmd_translation_m=cum_trans,
                ever_seen_in_episode=ever_seen,
                seen_frames_in_episode=seen_frames,
                last_seen_timestamp_s=last_seen_ts,
            )
            self._queries.append(sugg.to_dict())
            return sugg

        # Gate 1: Active episode & generation isolation
        if self._active_episode_id is None:
            return _emit(0, "abstain_no_active_episode")
        if episode_id is not None and episode_id != self._active_episode_id:
            return _emit(0, "abstain_stale_episode")
        if session_generation is not None and session_generation != self._session_generation:
            return _emit(0, "abstain_generation_mismatch")

        # Gate 2: Fresh accepted frame & monotonic time
        if self._last_frame_ts is None or self._last_frame_seq is None:
            return _emit(0, "abstain_no_frame")
        if now < self._last_frame_ts - 1e-12:
            return _emit(0, "abstain_time_backward")
        if frame_seq is not None:
            if frame_seq < self._last_frame_seq:
                return _emit(0, "abstain_stale_frame")
            if frame_seq > self._last_frame_seq:
                return _emit(0, "abstain_unprocessed_frame")
        assert frame_age_s is not None
        if frame_age_s > self.config.max_frame_age_s + 1e-12:
            return _emit(0, "abstain_stale_frame")

        # Gate 3: Never override fresh vision
        if current_obs_visible is True or self._last_visible[target_color]:
            return _emit(0, "abstain_target_visible")

        # Gate 4: Target must have been seen in this episode
        if not ever_seen or last_adv is None or gyro_adv is None:
            return _emit(0, "abstain_no_memory")
        if not last_adv.accepted or not gyro_adv.accepted:
            return _emit(0, "abstain_rejected_frame")

        # Gate 5: F11C conservative age bound (<= 0.5 s)
        if mem_age_s is None or mem_age_s > self.config.max_age_s + 1e-12:
            return _emit(0, "abstain_expired")

        # Gate 6: Significant commanded translation guard
        if cum_trans > self.config.max_translation_m + 1e-12:
            return _emit(0, "abstain_translation")

        # Gate 7: Gyro availability & angle reliability
        if self.config.require_gyro and gyro_adv.degraded_no_gyro:
            return _emit(0, "abstain_no_gyro")
        if gyro_adv.status == "abstain_angle_unreliable":
            return _emit(0, "abstain_angle_unreliable")

        # Gate 8: F11C conservative confidence floor (>= 0.65)
        if conf < self.config.min_confidence - 1e-12:
            return _emit(0, "abstain_low_confidence")

        # Gate 9: Deadband / uncertainty check
        if gyro_adv.status == "abstain_deadband" or last_adv.status == "abstain_deadband":
            return _emit(0, "abstain_deadband")
        if gyro_dir not in (-1, 1):
            return _emit(0, "abstain_uncertain")

        # Gate 10: F11C two-direction consensus (last_bearing == gyro_compensated)
        if self.config.require_direction_agreement and last_dir != gyro_dir:
            return _emit(0, "abstain_direction_disagreement")

        return _emit(gyro_dir, None)

    def report(self) -> dict[str, Any]:
        """Return structured telemetry for run.json and benchmark aggregation."""
        if self._active_episode_id is None and self._last_completed_report is not None:
            return dict(self._last_completed_report)
        per_color = {
            c: {
                "seen_frames": self._seen_count[c],
                "first_seen_timestamp_s": (
                    round(self._first_seen_ts[c], 4)
                    if self._first_seen_ts[c] is not None
                    else None
                ),
                "last_seen_timestamp_s": (
                    round(self._last_seen_ts[c], 4)
                    if self._last_seen_ts[c] is not None
                    else None
                ),
                "last_seen_bearing_x": (
                    round(self._last_seen_bearing_x[c], 6)
                    if self._last_seen_bearing_x[c] is not None
                    else None
                ),
                "max_cum_cmd_translation_m": round(self._max_translation_m[c], 6),
                "tracker_stats": {
                    "last_bearing": self._last_trackers[c].stats,
                    "gyro_compensated": self._gyro_trackers[c].stats,
                },
            }
            for c in self._colors
        }
        return {
            "mode": self.mode,
            "episode_id": self._active_episode_id,
            "session_generation": self._session_generation,
            "config": self.config.to_dict(),
            "stats": {
                "frames_total": self._stats["frames_total"],
                "frames_accepted": self._stats["frames_accepted"],
                "frames_rejected": self._stats["frames_rejected"],
                "motion_samples_accepted": self._stats["motion_samples_accepted"],
                "motion_samples_rejected": self._stats["motion_samples_rejected"],
                "queries_total": self._stats["queries_total"],
                "suggestions_emitted": self._stats["suggestions_emitted"],
                "suggestions_applied": self._stats["suggestions_applied"],
                "would_change_direction": self._stats["would_change_direction"],
                "direction_changed": self._stats["direction_changed"],
                "abstains_total": self._stats["abstains_total"],
            },
            "abstain_reasons": dict(sorted(self._abstain_reasons.items())),
            "rejected_reasons": dict(sorted(self._rejected_reasons.items())),
            "per_color": per_color,
            "queries": list(self._queries),
        }
