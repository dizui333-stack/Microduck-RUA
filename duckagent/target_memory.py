"""F11A/F11B Short-Term Target Memory (offline advisory prototype).

Pure Python 3.11 standard library module. Maintains short-term relative target
bearing memory across temporary RGB occlusion using ONLY:
  - monotonic timestamps (seconds)
  - target color and episode/stage/session-generation identity
  - RGB detection visibility, normalized horizontal bearing_x, and area_ratio
  - simulated body yaw angular velocity history (wz_radps / causal wz_samples_radps, optional)

Strictly forbidden (never accepted or computed here):
  - world robot pose truth (qpos, x, y, yaw)
  - world target coordinates (mocap_pos, target_x, target_y)
  - scene/case names or future frames

Strictly advisory outputs ONLY:
  - search direction suggestion (+1 left/CCW, -1 right/CW) or abstain (0)
  - NEVER fabricates visible observations, ground results, arrival claims,
    or robot control commands.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

MEMORY_MODES: frozenset[str] = frozenset(
    {"no_memory", "last_bearing", "gyro_compensated"}
)
PROJECTION_MODELS: frozenset[str] = frozenset({"perspective", "linear"})
DEFAULT_ALLOWED_COLORS: tuple[str, ...] = ("red", "green")


class MemoryValidationError(ValueError):
    """Raised when configuration or observation inputs violate memory contracts."""


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle to (-pi, pi]."""
    wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped == -math.pi else wrapped


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _require_non_empty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MemoryValidationError(f"{name} must be a non-empty str")
    return value


def _require_optional_non_empty_str(name: str, value: Any) -> str | None:
    if value is None:
        return None
    return _require_non_empty_str(name, value)


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise MemoryValidationError(f"{name} must be bool, got {type(value).__name__}")
    return value


def _require_finite_float(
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


def _require_optional_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float | None:
    if value is None:
        return None
    return _require_finite_float(
        name,
        value,
        min_value=min_value,
        max_value=max_value,
        strict_min=strict_min,
    )


def _require_optional_int(name: str, value: Any, *, min_value: int = 0) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise MemoryValidationError(f"{name} must be int (not bool)")
    if value < min_value:
        raise MemoryValidationError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_optional_wz_samples(
    value: Any,
    *,
    max_timestamp_s: float,
) -> tuple[tuple[float, float], ...] | None:
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) == 0:
        raise MemoryValidationError(
            "wz_samples_radps must be a non-empty sequence of (timestamp_s, wz_radps) pairs"
        )
    out: list[tuple[float, float]] = []
    prev_t: float | None = None
    for idx, item in enumerate(value):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise MemoryValidationError(
                f"wz_samples_radps[{idx}] must be a (timestamp_s, wz_radps) pair"
            )
        t_i = _require_finite_float(
            f"wz_samples_radps[{idx}][0]", item[0], min_value=0.0
        )
        w_i = _require_finite_float(f"wz_samples_radps[{idx}][1]", item[1])
        if t_i > max_timestamp_s + 1e-12:
            raise MemoryValidationError(
                f"wz_samples_radps[{idx}] timestamp {t_i} exceeds sample timestamp {max_timestamp_s} (future sample forbidden)"
            )
        if prev_t is not None and t_i <= prev_t + 1e-12:
            raise MemoryValidationError(
                f"wz_samples_radps timestamps must be strictly increasing ({t_i} <= {prev_t})"
            )
        prev_t = t_i
        out.append((t_i, w_i))
    return tuple(out)


@dataclass(frozen=True)
class MemoryConfig:
    """Frozen configuration for ShortTermTargetMemory."""

    mode: str = "gyro_compensated"
    hfov_deg: float = 96.0
    projection: str = "perspective"
    allowed_colors: tuple[str, ...] = DEFAULT_ALLOWED_COLORS

    # Freshness and decay parameters
    max_memory_age_s: float = 2.5
    tau_time_s: float = 1.8
    tau_yaw_rad: float = 3.0
    tau_no_gyro_extra_s: float = 3.0
    min_confidence: float = 0.25

    # Bearing / angle uncertainty and deadbands
    direction_deadband_rad: float = 0.06  # ~3.4 deg around front center
    behind_deadband_rad: float = 0.175  # ~10 deg around directly behind (+/-pi)
    base_angle_std_rad: float = 0.04
    gyro_rw_std_rad_per_sqrt_s: float = 0.08
    gyro_bias_std_radps: float = 0.14
    gyro_scale_std_frac: float = 0.12
    no_gyro_drift_std_radps: float = 0.35
    max_angle_std_rad: float = 0.78  # ~45 deg 1-sigma cap
    max_gyro_step_dt_s: float = 0.60  # guard integration across huge time gaps

    # Observation quality weighting
    ref_area_ratio: float = 0.0030
    edge_bearing_start: float = 0.85
    visible_ema_alpha: float = 0.85
    visible_ema_max_dt_s: float = 0.25
    visible_ema_max_jump_rad: float = 0.35
    history_maxlen: int = 64

    def __post_init__(self) -> None:
        if self.mode not in MEMORY_MODES:
            raise MemoryValidationError(
                f"mode must be one of {sorted(MEMORY_MODES)}, got {self.mode!r}"
            )
        if self.projection not in PROJECTION_MODELS:
            raise MemoryValidationError(
                f"projection must be one of {sorted(PROJECTION_MODELS)}, got {self.projection!r}"
            )
        if not self.allowed_colors or not all(
            isinstance(c, str) and c.strip() for c in self.allowed_colors
        ):
            raise MemoryValidationError("allowed_colors must be non-empty tuple of strings")
        _require_finite_float("hfov_deg", self.hfov_deg, min_value=10.0, max_value=170.0)
        _require_finite_float("max_memory_age_s", self.max_memory_age_s, min_value=0.0, strict_min=True)
        _require_finite_float("tau_time_s", self.tau_time_s, min_value=0.0, strict_min=True)
        _require_finite_float("tau_yaw_rad", self.tau_yaw_rad, min_value=0.0, strict_min=True)
        _require_finite_float("tau_no_gyro_extra_s", self.tau_no_gyro_extra_s, min_value=0.0, strict_min=True)
        _require_finite_float("min_confidence", self.min_confidence, min_value=0.0, max_value=1.0, strict_min=True)
        _require_finite_float("direction_deadband_rad", self.direction_deadband_rad, min_value=0.0, max_value=1.0)
        _require_finite_float("behind_deadband_rad", self.behind_deadband_rad, min_value=0.0, max_value=1.0)
        _require_finite_float("base_angle_std_rad", self.base_angle_std_rad, min_value=0.0)
        _require_finite_float("gyro_rw_std_rad_per_sqrt_s", self.gyro_rw_std_rad_per_sqrt_s, min_value=0.0)
        _require_finite_float("gyro_bias_std_radps", self.gyro_bias_std_radps, min_value=0.0)
        _require_finite_float("gyro_scale_std_frac", self.gyro_scale_std_frac, min_value=0.0)
        _require_finite_float("no_gyro_drift_std_radps", self.no_gyro_drift_std_radps, min_value=0.0)
        _require_finite_float("max_angle_std_rad", self.max_angle_std_rad, min_value=0.05, max_value=math.pi)
        _require_finite_float("max_gyro_step_dt_s", self.max_gyro_step_dt_s, min_value=0.0, strict_min=True)
        _require_finite_float("ref_area_ratio", self.ref_area_ratio, min_value=0.0, max_value=1.0, strict_min=True)
        _require_finite_float("edge_bearing_start", self.edge_bearing_start, min_value=0.0, max_value=1.0)
        _require_finite_float("visible_ema_alpha", self.visible_ema_alpha, min_value=0.0, max_value=1.0, strict_min=True)
        _require_finite_float("visible_ema_max_dt_s", self.visible_ema_max_dt_s, min_value=0.0)
        _require_finite_float("visible_ema_max_jump_rad", self.visible_ema_max_jump_rad, min_value=0.0)
        if isinstance(self.history_maxlen, bool) or not isinstance(self.history_maxlen, int) or self.history_maxlen < 1:
            raise MemoryValidationError("history_maxlen must be int >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "hfov_deg": self.hfov_deg,
            "projection": self.projection,
            "allowed_colors": list(self.allowed_colors),
            "max_memory_age_s": self.max_memory_age_s,
            "tau_time_s": self.tau_time_s,
            "tau_yaw_rad": self.tau_yaw_rad,
            "tau_no_gyro_extra_s": self.tau_no_gyro_extra_s,
            "min_confidence": self.min_confidence,
            "direction_deadband_rad": self.direction_deadband_rad,
            "behind_deadband_rad": self.behind_deadband_rad,
            "base_angle_std_rad": self.base_angle_std_rad,
            "gyro_rw_std_rad_per_sqrt_s": self.gyro_rw_std_rad_per_sqrt_s,
            "gyro_bias_std_radps": self.gyro_bias_std_radps,
            "gyro_scale_std_frac": self.gyro_scale_std_frac,
            "no_gyro_drift_std_radps": self.no_gyro_drift_std_radps,
            "max_angle_std_rad": self.max_angle_std_rad,
            "max_gyro_step_dt_s": self.max_gyro_step_dt_s,
            "ref_area_ratio": self.ref_area_ratio,
            "edge_bearing_start": self.edge_bearing_start,
            "visible_ema_alpha": self.visible_ema_alpha,
            "visible_ema_max_dt_s": self.visible_ema_max_dt_s,
            "visible_ema_max_jump_rad": self.visible_ema_max_jump_rad,
            "history_maxlen": self.history_maxlen,
        }


@dataclass(frozen=True)
class MemorySample:
    """Strictly causal non-privileged observation input for ShortTermTargetMemory.

    Contains ONLY timestamp, episode/stage/target identity, RGB detection
    visibility + bearing_x + area_ratio, and optional body yaw angular rate.
    """

    episode_id: str
    target_color: str
    timestamp_s: float
    visible: bool
    bearing_x: float | None = None
    area_ratio: float | None = None
    wz_radps: float | None = None
    frame_seq: int | None = None
    stage_id: str | None = None
    detection_confidence: float | None = None
    session_generation: int | None = None
    wz_samples_radps: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str("episode_id", self.episode_id)
        _require_non_empty_str("target_color", self.target_color)
        ts = _require_finite_float("timestamp_s", self.timestamp_s, min_value=0.0)
        object.__setattr__(self, "timestamp_s", ts)
        vis = _require_bool("visible", self.visible)
        b = _require_optional_finite_float(
            "bearing_x", self.bearing_x, min_value=-1.0, max_value=1.0
        )
        a = _require_optional_finite_float(
            "area_ratio", self.area_ratio, min_value=0.0, max_value=1.0, strict_min=True
        )
        wz = _require_optional_finite_float("wz_radps", self.wz_radps)
        seq = _require_optional_int("frame_seq", self.frame_seq, min_value=0)
        stage = _require_optional_non_empty_str("stage_id", self.stage_id)
        det_conf = _require_optional_finite_float(
            "detection_confidence", self.detection_confidence, min_value=0.0, max_value=1.0
        )
        gen = _require_optional_int(
            "session_generation", self.session_generation, min_value=0
        )
        wz_samples = _require_optional_wz_samples(
            self.wz_samples_radps, max_timestamp_s=ts
        )

        if vis:
            if b is None or a is None:
                raise MemoryValidationError(
                    "visible=True requires non-null bearing_x and area_ratio"
                )
        else:
            if b is not None or a is not None or det_conf is not None:
                raise MemoryValidationError(
                    "visible=False requires bearing_x, area_ratio, and detection_confidence to be None"
                )

        object.__setattr__(self, "bearing_x", b)
        object.__setattr__(self, "area_ratio", a)
        object.__setattr__(self, "wz_radps", wz)
        object.__setattr__(self, "frame_seq", seq)
        object.__setattr__(self, "stage_id", stage)
        object.__setattr__(self, "detection_confidence", det_conf)
        object.__setattr__(self, "session_generation", gen)
        object.__setattr__(self, "wz_samples_radps", wz_samples)


@dataclass(frozen=True)
class SearchAdvice:
    """Advisory-only output: search direction suggestion or abstain.

    Intentionally omits any observation fields (visible/bearing_x/area_ratio),
    grounding verdicts, arrival flags, or control commands (vx/wz/duration_ms).
    """

    decision: str  # "suggest_left" | "suggest_right" | "abstain"
    suggested_direction: int  # +1 (left/CCW), -1 (right/CW), 0 (abstain)
    status: str
    accepted: bool
    confidence: float
    memory_age_s: float | None
    estimated_rel_angle_rad: float | None
    estimated_angle_std_rad: float | None
    last_seen_bearing_x: float | None
    last_seen_area_ratio: float | None
    integrated_yaw_rad: float
    mode_requested: str
    mode_effective: str
    degraded_no_gyro: bool
    reset_event: str | None
    episode_id: str
    target_color: str
    stage_id: str | None
    timestamp_s: float
    session_generation: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "suggested_direction": self.suggested_direction,
            "status": self.status,
            "accepted": self.accepted,
            "confidence": round(self.confidence, 6),
            "memory_age_s": round(self.memory_age_s, 6) if self.memory_age_s is not None else None,
            "estimated_rel_angle_rad": (
                round(self.estimated_rel_angle_rad, 6)
                if self.estimated_rel_angle_rad is not None
                else None
            ),
            "estimated_angle_std_rad": (
                round(self.estimated_angle_std_rad, 6)
                if self.estimated_angle_std_rad is not None
                else None
            ),
            "last_seen_bearing_x": (
                round(self.last_seen_bearing_x, 6)
                if self.last_seen_bearing_x is not None
                else None
            ),
            "last_seen_area_ratio": (
                round(self.last_seen_area_ratio, 6)
                if self.last_seen_area_ratio is not None
                else None
            ),
            "integrated_yaw_rad": round(self.integrated_yaw_rad, 6),
            "mode_requested": self.mode_requested,
            "mode_effective": self.mode_effective,
            "degraded_no_gyro": self.degraded_no_gyro,
            "reset_event": self.reset_event,
            "episode_id": self.episode_id,
            "target_color": self.target_color,
            "stage_id": self.stage_id,
            "timestamp_s": round(self.timestamp_s, 6),
            "session_generation": self.session_generation,
        }


def bearing_x_to_rel_angle_rad(
    bearing_x: float,
    *,
    hfov_deg: float = 96.0,
    projection: str = "perspective",
) -> float:
    """Convert normalized image bearing_x in [-1, 1] to robot-frame azimuth (rad).

    Sign convention (consistent with sim_vision.py and synthetic.py):
      - bearing_x < 0 (left side of image)  -> rel_angle_rad > 0 (CCW / left)
      - bearing_x > 0 (right side of image) -> rel_angle_rad < 0 (CW / right)
    """
    b = _require_finite_float("bearing_x", bearing_x, min_value=-1.0, max_value=1.0)
    half_rad = math.radians(hfov_deg) / 2.0
    if projection == "perspective":
        return -math.atan(b * math.tan(half_rad))
    if projection == "linear":
        return -b * half_rad
    raise MemoryValidationError(f"unsupported projection: {projection!r}")


class ShortTermTargetMemory:
    """Causal short-term relative target bearing memory with occlusion decay."""

    def __init__(self, config: MemoryConfig | None = None) -> None:
        self.config = config if config is not None else MemoryConfig()
        self._allowed_colors = frozenset(self.config.allowed_colors)

        self._active_episode_id: str | None = None
        self._active_target_color: str | None = None
        self._active_stage_id: str | None = None

        self._session_generation: int = 0
        self._active_sample_generation: int | None = None
        self._session_bound: bool = False
        self._stage_bound: bool = False
        self._target_color_bound: bool = False
        self._episode_has_accepted_frame: bool = False
        self._retired_episode_ids: dict[str, None] = {}
        self._retired_stage_ids: set[str | None] = set()
        self._max_retired_episodes: int = 4096

        self._last_timestamp_s: float | None = None
        self._last_frame_seq: int | None = None
        self._last_wz_radps: float | None = None

        self._has_memory: bool = False
        self._last_seen_timestamp_s: float | None = None
        self._last_seen_bearing_x: float | None = None
        self._last_seen_area_ratio: float | None = None
        self._initial_confidence: float = 0.0
        self._visible_streak: int = 0

        self._est_rel_angle_rad: float | None = None
        self._integrated_yaw_rad: float = 0.0
        self._cum_abs_yaw_rad: float = 0.0
        self._no_gyro_occl_time_s: float = 0.0
        self._degraded_no_gyro: bool = False
        self._gyro_gap_flag: bool = False

        self._detection_history: deque[tuple[float, float, float]] = deque(
            maxlen=self.config.history_maxlen
        )
        self._gyro_history: deque[tuple[float, float | None]] = deque(
            maxlen=self.config.history_maxlen
        )

        self._stats: dict[str, int] = {
            "frames_total": 0,
            "frames_accepted": 0,
            "frames_rejected": 0,
            "rejected_out_of_order_timestamp": 0,
            "rejected_out_of_order_seq": 0,
            "rejected_duplicate_seq": 0,
            "rejected_duplicate_timestamp": 0,
            "rejected_stale_episode": 0,
            "rejected_stale_stage": 0,
            "rejected_stale_generation": 0,
            "rejected_future_generation": 0,
            "rejected_target_color_mismatch": 0,
            "cross_round_resets": 0,
            "identity_resets": 0,
            "manual_resets": 0,
            "explicit_session_switches": 0,
            "explicit_stage_switches": 0,
            "visible_updates": 0,
            "occluded_queries": 0,
            "suggestions_left": 0,
            "suggestions_right": 0,
            "abstains": 0,
            "expired_queries": 0,
            "degraded_no_gyro_queries": 0,
        }

    @property
    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    @property
    def has_memory(self) -> bool:
        return self._has_memory

    @property
    def active_episode_id(self) -> str | None:
        return self._active_episode_id

    @property
    def active_target_color(self) -> str | None:
        return self._active_target_color

    @property
    def active_stage_id(self) -> str | None:
        return self._active_stage_id

    @property
    def gyro_history(self) -> tuple[tuple[float, float | None], ...]:
        return tuple(self._gyro_history)

    @property
    def detection_history(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(self._detection_history)

    @property
    def last_timestamp_s(self) -> float | None:
        return self._last_timestamp_s

    @property
    def last_frame_seq(self) -> int | None:
        return self._last_frame_seq

    @property
    def session_generation(self) -> int:
        return self._session_generation

    @property
    def active_sample_generation(self) -> int | None:
        return self._active_sample_generation

    @property
    def retired_episode_ids(self) -> frozenset[str]:
        return frozenset(self._retired_episode_ids.keys())

    @property
    def retired_stage_ids(self) -> frozenset[str | None]:
        return frozenset(self._retired_stage_ids)

    @property
    def estimated_rel_angle_rad(self) -> float | None:
        return self._est_rel_angle_rad

    @property
    def initial_confidence(self) -> float:
        return self._initial_confidence

    @property
    def last_seen_timestamp_s(self) -> float | None:
        return self._last_seen_timestamp_s

    @property
    def last_seen_bearing_x(self) -> float | None:
        return self._last_seen_bearing_x

    @property
    def last_seen_area_ratio(self) -> float | None:
        return self._last_seen_area_ratio

    def state_snapshot(self) -> dict[str, Any]:
        """Immutable snapshot of active watermarks, identity, memory, and history."""
        return {
            "active_episode_id": self._active_episode_id,
            "active_target_color": self._active_target_color,
            "active_stage_id": self._active_stage_id,
            "session_generation": self._session_generation,
            "active_sample_generation": self._active_sample_generation,
            "session_bound": self._session_bound,
            "stage_bound": self._stage_bound,
            "target_color_bound": self._target_color_bound,
            "episode_has_accepted_frame": self._episode_has_accepted_frame,
            "retired_episode_ids": frozenset(self._retired_episode_ids.keys()),
            "retired_stage_ids": frozenset(self._retired_stage_ids),
            "last_timestamp_s": self._last_timestamp_s,
            "last_frame_seq": self._last_frame_seq,
            "last_wz_radps": self._last_wz_radps,
            "has_memory": self._has_memory,
            "last_seen_timestamp_s": self._last_seen_timestamp_s,
            "last_seen_bearing_x": self._last_seen_bearing_x,
            "last_seen_area_ratio": self._last_seen_area_ratio,
            "initial_confidence": self._initial_confidence,
            "visible_streak": self._visible_streak,
            "est_rel_angle_rad": self._est_rel_angle_rad,
            "integrated_yaw_rad": self._integrated_yaw_rad,
            "cum_abs_yaw_rad": self._cum_abs_yaw_rad,
            "no_gyro_occl_time_s": self._no_gyro_occl_time_s,
            "degraded_no_gyro": self._degraded_no_gyro,
            "gyro_gap_flag": self._gyro_gap_flag,
            "detection_history": tuple(self._detection_history),
            "gyro_history": tuple(self._gyro_history),
        }

    def _retire_episode_id(self, episode_id: str | None) -> None:
        if episode_id is None:
            return
        if episode_id in self._retired_episode_ids:
            return
        self._retired_episode_ids[episode_id] = None
        while len(self._retired_episode_ids) > self._max_retired_episodes:
            oldest = next(iter(self._retired_episode_ids))
            del self._retired_episode_ids[oldest]

    def _clear_memory_only(self) -> None:
        self._has_memory = False
        self._last_seen_timestamp_s = None
        self._last_seen_bearing_x = None
        self._last_seen_area_ratio = None
        self._initial_confidence = 0.0
        self._visible_streak = 0
        self._est_rel_angle_rad = None
        self._integrated_yaw_rad = 0.0
        self._cum_abs_yaw_rad = 0.0
        self._no_gyro_occl_time_s = 0.0
        self._degraded_no_gyro = False
        self._gyro_gap_flag = False
        self._detection_history.clear()

    def _clear_episode_state_preserve_retired(self) -> None:
        self._clear_memory_only()
        self._active_episode_id = None
        self._active_target_color = None
        self._active_stage_id = None
        self._episode_has_accepted_frame = False
        self._retired_stage_ids.clear()
        self._last_timestamp_s = None
        self._last_frame_seq = None
        self._last_wz_radps = None
        self._gyro_history.clear()

    def start_episode(
        self,
        episode_id: str,
        *,
        target_color: str | None = None,
        stage_id: str | None = None,
        session_generation: int | None = None,
        allow_reuse: bool = False,
    ) -> int:
        """Explicitly bind a new episode session, retiring any prior active episode.

        Clears memory and temporal watermarks (supporting legitimate timestamp/seq
        reset to 0) while rejecting subsequent frames from other or retired episodes.
        """
        ep = _require_non_empty_str("episode_id", episode_id)
        color = _require_optional_non_empty_str("target_color", target_color)
        if color is not None and color not in self._allowed_colors:
            raise MemoryValidationError(
                f"unsupported target_color {color!r}; allowed: {sorted(self._allowed_colors)}"
            )
        stage = _require_optional_non_empty_str("stage_id", stage_id)
        gen = _require_optional_int("session_generation", session_generation, min_value=0)
        if gen is None and self._active_sample_generation is not None:
            raise MemoryValidationError("generation required until reset()")
        if ep in self._retired_episode_ids and not allow_reuse:
            raise MemoryValidationError(
                f"cannot restart retired episode_id {ep!r} without reset() or allow_reuse=True"
            )
        if (
            gen is not None
            and self._active_sample_generation is not None
            and gen <= self._active_sample_generation
        ):
            raise MemoryValidationError(
                f"session_generation must strictly increase ({gen} <= {self._active_sample_generation})"
            )

        prev_ep = self._active_episode_id
        if prev_ep is not None and prev_ep != ep:
            self._retire_episode_id(prev_ep)
            self._stats["cross_round_resets"] += 1
        elif prev_ep == ep and self._episode_has_accepted_frame:
            self._stats["cross_round_resets"] += 1

        if allow_reuse:
            self._retired_episode_ids.pop(ep, None)

        self._clear_episode_state_preserve_retired()
        self._active_episode_id = ep
        self._session_bound = True
        self._active_stage_id = stage
        self._stage_bound = stage is not None
        self._active_target_color = color
        self._target_color_bound = color is not None
        self._session_generation = max(
            self._session_generation + 1,
            gen if gen is not None else 0,
        )
        self._active_sample_generation = gen
        self._stats["explicit_session_switches"] += 1
        return self._session_generation

    def switch_stage(
        self,
        stage_id: str,
        *,
        target_color: str | None = None,
        reset_watermarks: bool = False,
    ) -> int:
        """Explicitly switch active stage within the current episode, retiring prior stage."""
        if self._active_episode_id is None:
            raise MemoryValidationError("cannot switch_stage without an active episode")
        stage = _require_non_empty_str("stage_id", stage_id)
        color = _require_optional_non_empty_str("target_color", target_color)
        if color is not None and color not in self._allowed_colors:
            raise MemoryValidationError(
                f"unsupported target_color {color!r}; allowed: {sorted(self._allowed_colors)}"
            )
        if stage in self._retired_stage_ids:
            raise MemoryValidationError(
                f"cannot roll back to retired stage_id {stage!r} within episode {self._active_episode_id!r}"
            )
        if stage != self._active_stage_id and (
            self._episode_has_accepted_frame or self._stage_bound
        ):
            self._retired_stage_ids.add(self._active_stage_id)

        self._clear_memory_only()
        if reset_watermarks:
            self._last_timestamp_s = None
            self._last_frame_seq = None
            self._last_wz_radps = None
            self._gyro_history.clear()
        self._active_stage_id = stage
        self._stage_bound = True
        if color is not None:
            self._active_target_color = color
            self._target_color_bound = True
        else:
            self._target_color_bound = False
        self._stats["identity_resets"] += 1
        self._stats["explicit_stage_switches"] += 1
        return self._session_generation

    def reset(self, *, count_manual: bool = True) -> None:
        """Full explicit reset clearing memory, identity, watermarks, bindings, and retired sets."""
        self._clear_episode_state_preserve_retired()
        self._session_bound = False
        self._stage_bound = False
        self._target_color_bound = False
        self._active_sample_generation = None
        self._retired_episode_ids.clear()
        if count_manual:
            self._session_generation += 1
            self._stats["manual_resets"] += 1

    def _validate_sample_against_config(self, sample: MemorySample) -> None:
        if not isinstance(sample, MemorySample):
            raise MemoryValidationError(
                f"expected MemorySample, got {type(sample).__name__}"
            )
        if sample.target_color not in self._allowed_colors:
            raise MemoryValidationError(
                f"unsupported target_color {sample.target_color!r}; "
                f"allowed: {sorted(self._allowed_colors)}"
            )

    def _check_ordering_same_episode(self, sample: MemorySample) -> str | None:
        if self._last_timestamp_s is not None:
            if sample.timestamp_s < self._last_timestamp_s - 1e-12:
                return "rejected_out_of_order_timestamp"
        if sample.frame_seq is not None and self._last_frame_seq is not None:
            if sample.frame_seq < self._last_frame_seq:
                return "rejected_out_of_order_seq"
            if sample.frame_seq == self._last_frame_seq:
                return "rejected_duplicate_seq"
        elif self._last_timestamp_s is not None:
            if abs(sample.timestamp_s - self._last_timestamp_s) <= 1e-12:
                return "rejected_duplicate_timestamp"
        return None

    def _compute_initial_confidence(
        self,
        *,
        bearing_x: float,
        area_ratio: float,
        visible_streak: int,
        detection_confidence: float | None,
    ) -> float:
        det_c = 1.0 if detection_confidence is None else detection_confidence
        area_frac = min(1.0, area_ratio / self.config.ref_area_ratio)
        area_factor = 0.60 + 0.40 * area_frac
        if visible_streak <= 1:
            streak_factor = 0.82
        elif visible_streak == 2:
            streak_factor = 0.92
        else:
            streak_factor = 1.0
        edge_excess = max(
            0.0,
            (abs(bearing_x) - self.config.edge_bearing_start)
            / max(1e-6, 1.0 - self.config.edge_bearing_start),
        )
        edge_factor = 1.0 - 0.25 * edge_excess
        return _clamp(det_c * area_factor * streak_factor * edge_factor, 0.05, 1.0)

    def _compute_angle_std(self, age_s: float) -> float:
        cfg = self.config
        if self._last_seen_bearing_x is None or self._last_seen_area_ratio is None:
            return math.pi
        area_scale = 1.0 + 0.5 * max(
            0.0, 1.0 - min(1.0, self._last_seen_area_ratio / cfg.ref_area_ratio)
        )
        edge_scale = 1.0 + 0.35 * max(
            0.0, (abs(self._last_seen_bearing_x) - cfg.edge_bearing_start) / max(1e-6, 1.0 - cfg.edge_bearing_start)
        )
        sigma0 = cfg.base_angle_std_rad * area_scale * edge_scale
        if cfg.mode == "last_bearing":
            # In explicit last_bearing mode, angle std tracks nominal drift with age.
            return math.hypot(sigma0, cfg.gyro_bias_std_radps * age_s)
        var = (
            sigma0 ** 2
            + (cfg.gyro_rw_std_rad_per_sqrt_s * math.sqrt(max(0.0, age_s))) ** 2
            + (cfg.gyro_bias_std_radps * age_s) ** 2
            + (cfg.gyro_scale_std_frac * self._cum_abs_yaw_rad) ** 2
            + (cfg.no_gyro_drift_std_radps * self._no_gyro_occl_time_s) ** 2
        )
        return math.sqrt(var)

    def _effective_mode(self) -> str:
        if self.config.mode == "gyro_compensated" and self._degraded_no_gyro:
            return "last_bearing_degraded_no_gyro"
        return self.config.mode

    def _make_advice(
        self,
        *,
        sample: MemorySample,
        decision: str,
        suggested_direction: int,
        status: str,
        accepted: bool,
        confidence: float,
        memory_age_s: float | None,
        estimated_rel_angle_rad: float | None,
        estimated_angle_std_rad: float | None,
        reset_event: str | None,
    ) -> SearchAdvice:
        return SearchAdvice(
            decision=decision,
            suggested_direction=suggested_direction,
            status=status,
            accepted=accepted,
            confidence=_clamp(confidence, 0.0, 1.0),
            memory_age_s=memory_age_s,
            estimated_rel_angle_rad=estimated_rel_angle_rad,
            estimated_angle_std_rad=estimated_angle_std_rad,
            last_seen_bearing_x=self._last_seen_bearing_x if self._has_memory else None,
            last_seen_area_ratio=self._last_seen_area_ratio if self._has_memory else None,
            integrated_yaw_rad=self._integrated_yaw_rad if self._has_memory else 0.0,
            mode_requested=self.config.mode,
            mode_effective=self._effective_mode(),
            degraded_no_gyro=self._degraded_no_gyro,
            reset_event=reset_event,
            episode_id=sample.episode_id,
            target_color=sample.target_color,
            stage_id=sample.stage_id,
            timestamp_s=sample.timestamp_s,
            session_generation=self._session_generation,
        )

    def _reject(self, sample: MemorySample, reason: str) -> SearchAdvice:
        """Reject frame with zero mutation to active watermarks, memory, or histories."""
        self._stats["frames_rejected"] += 1
        self._stats[reason] += 1
        return self._make_advice(
            sample=sample,
            decision="abstain",
            suggested_direction=0,
            status=reason,
            accepted=False,
            confidence=0.0,
            memory_age_s=(
                max(0.0, self._last_timestamp_s - self._last_seen_timestamp_s)
                if (
                    self._has_memory
                    and self._last_timestamp_s is not None
                    and self._last_seen_timestamp_s is not None
                )
                else None
            ),
            estimated_rel_angle_rad=None,
            estimated_angle_std_rad=None,
            reset_event=None,
        )

    def _integrate_gyro_step(
        self,
        *,
        prev_ts: float | None,
        prev_wz: float | None,
        sample: MemorySample,
        dt_s: float,
    ) -> tuple[bool, bool, float]:
        """Causally integrate angular velocity over (prev_ts, sample.timestamp_s].

        Returns (has_gyro, gap_exceeded, dyaw_rad).
        """
        max_step = self.config.max_gyro_step_dt_s
        if sample.wz_samples_radps is not None:
            dyaw = 0.0
            cur_t = prev_ts
            cur_w = prev_wz
            for t_i, w_i in sample.wz_samples_radps:
                if cur_t is None:
                    cur_t = t_i
                    cur_w = w_i
                    continue
                seg_dt = t_i - cur_t
                if seg_dt <= 1e-12:
                    cur_t = t_i
                    cur_w = w_i
                    continue
                if seg_dt > max_step:
                    return True, True, 0.0
                w_eff = 0.5 * (cur_w + w_i) if cur_w is not None else w_i
                dyaw += w_eff * seg_dt
                cur_t = t_i
                cur_w = w_i
            if cur_t is not None and sample.timestamp_s > cur_t + 1e-12:
                tail_dt = sample.timestamp_s - cur_t
                if tail_dt > max_step:
                    return True, True, 0.0
                if cur_w is not None and sample.wz_radps is not None:
                    tail_w = 0.5 * (cur_w + sample.wz_radps)
                else:
                    tail_w = sample.wz_radps if sample.wz_radps is not None else cur_w
                if tail_w is not None:
                    dyaw += tail_w * tail_dt
            return True, False, dyaw

        if sample.wz_radps is not None:
            if dt_s > max_step:
                return True, True, 0.0
            w_eff = (
                0.5 * (prev_wz + sample.wz_radps)
                if prev_wz is not None
                else sample.wz_radps
            )
            return True, False, w_eff * dt_s

        return False, False, 0.0

    def update(self, sample: MemorySample) -> SearchAdvice:
        """Process one strictly causal frame and return an advisory SearchAdvice."""
        self._validate_sample_against_config(sample)
        self._stats["frames_total"] += 1

        reset_event: str | None = None
        generation_switched = False

        # 1. Explicit generation / epoch check (if bound or carried by sample)
        # A missing generation must never advance an already versioned stream.
        if self._active_sample_generation is not None and sample.session_generation is None:
            return self._reject(sample, "rejected_stale_generation")
        if self._session_bound and self._active_sample_generation is not None:
            if sample.session_generation < self._active_sample_generation:
                return self._reject(sample, "rejected_stale_generation")
            if sample.session_generation > self._active_sample_generation:
                return self._reject(sample, "rejected_future_generation")
        elif sample.session_generation is not None and self._active_sample_generation is not None:
            if sample.session_generation < self._active_sample_generation:
                return self._reject(sample, "rejected_stale_generation")
            if sample.session_generation > self._active_sample_generation:
                if self._active_episode_id is not None:
                    if sample.episode_id != self._active_episode_id:
                        self._retire_episode_id(self._active_episode_id)
                        self._clear_episode_state_preserve_retired()
                        self._stats["cross_round_resets"] += 1
                        reset_event = "cross_round_reset"
                    elif sample.stage_id != self._active_stage_id:
                        if self._episode_has_accepted_frame:
                            self._retired_stage_ids.add(self._active_stage_id)
                        self._clear_memory_only()
                        self._stats["identity_resets"] += 1
                        reset_event = "identity_reset"
                    else:
                        # Same episode restarted under a strictly newer generation (time may reset to 0)
                        self._clear_episode_state_preserve_retired()
                        self._stats["cross_round_resets"] += 1
                        reset_event = "cross_round_reset"
                self._session_generation = max(
                    self._session_generation + 1, sample.session_generation
                )
                self._active_sample_generation = sample.session_generation
                generation_switched = True

        # 2. Session / episode isolation (protects against late frames from retired or unbound episodes)
        if not generation_switched:
            if self._session_bound:
                if sample.episode_id != self._active_episode_id:
                    return self._reject(sample, "rejected_stale_episode")
            elif (
                self._active_episode_id is not None
                and sample.episode_id != self._active_episode_id
            ):
                if sample.episode_id in self._retired_episode_ids:
                    return self._reject(sample, "rejected_stale_episode")
                if (
                    sample.session_generation is not None
                    and self._active_sample_generation is not None
                    and sample.session_generation == self._active_sample_generation
                ):
                    return self._reject(sample, "rejected_stale_episode")
                self._retire_episode_id(self._active_episode_id)
                self._clear_episode_state_preserve_retired()
                self._session_generation += 1
                self._active_sample_generation = sample.session_generation
                self._stats["cross_round_resets"] += 1
                reset_event = "cross_round_reset"

        # 3. Within active episode: enforce stage/color binding, stage rollback guard, and monotonic watermarks
        if self._active_episode_id == sample.episode_id and reset_event is None:
            if self._stage_bound and sample.stage_id != self._active_stage_id:
                return self._reject(sample, "rejected_stale_stage")
            if (
                self._episode_has_accepted_frame
                and sample.stage_id != self._active_stage_id
                and sample.stage_id in self._retired_stage_ids
            ):
                return self._reject(sample, "rejected_stale_stage")
            if (
                self._target_color_bound
                and sample.target_color != self._active_target_color
            ):
                return self._reject(sample, "rejected_target_color_mismatch")

            reject_reason = self._check_ordering_same_episode(sample)
            if reject_reason is not None:
                return self._reject(sample, reject_reason)

            if (
                sample.wz_samples_radps is not None
                and self._last_timestamp_s is not None
                and sample.wz_samples_radps[0][0] < self._last_timestamp_s - 1e-12
            ):
                return self._reject(sample, "rejected_out_of_order_timestamp")

            # Valid within-episode stage / target_color switch (after ordering checks pass)
            if self._episode_has_accepted_frame and (
                sample.target_color != self._active_target_color
                or sample.stage_id != self._active_stage_id
            ):
                if sample.stage_id != self._active_stage_id:
                    self._retired_stage_ids.add(self._active_stage_id)
                self._clear_memory_only()
                self._stats["identity_resets"] += 1
                reset_event = "identity_reset"

        if self._active_episode_id is None:
            self._session_generation = max(
                self._session_generation + 1,
                sample.session_generation if sample.session_generation is not None else 0,
            )
        if sample.session_generation is not None and self._active_sample_generation is None:
            self._active_sample_generation = sample.session_generation

        # Compute causal dt before advancing watermarks
        prev_ts = self._last_timestamp_s
        prev_wz = self._last_wz_radps
        dt_s = (
            sample.timestamp_s - prev_ts
            if (prev_ts is not None and reset_event != "cross_round_reset")
            else 0.0
        )

        # Advance accepted watermarks and identity
        self._active_episode_id = sample.episode_id
        self._active_target_color = sample.target_color
        self._active_stage_id = sample.stage_id
        self._episode_has_accepted_frame = True
        self._last_timestamp_s = sample.timestamp_s
        if sample.frame_seq is not None:
            self._last_frame_seq = sample.frame_seq
        if sample.wz_samples_radps is not None:
            for t_i, w_i in sample.wz_samples_radps:
                self._gyro_history.append((t_i, w_i))
            self._last_wz_radps = (
                sample.wz_radps
                if sample.wz_radps is not None
                else sample.wz_samples_radps[-1][1]
            )
        else:
            self._last_wz_radps = sample.wz_radps
            self._gyro_history.append((sample.timestamp_s, sample.wz_radps))
        self._stats["frames_accepted"] += 1

        # 4. Mode: no_memory (ablation baseline that never retains occluded bearing)
        if self.config.mode == "no_memory":
            if sample.visible:
                self._stats["visible_updates"] += 1
                return self._make_advice(
                    sample=sample,
                    decision="abstain",
                    suggested_direction=0,
                    status="target_visible",
                    accepted=True,
                    confidence=0.0,
                    memory_age_s=0.0,
                    estimated_rel_angle_rad=None,
                    estimated_angle_std_rad=None,
                    reset_event=reset_event,
                )
            self._stats["occluded_queries"] += 1
            self._stats["abstains"] += 1
            return self._make_advice(
                sample=sample,
                decision="abstain",
                suggested_direction=0,
                status="abstain_no_memory",
                accepted=True,
                confidence=0.0,
                memory_age_s=None,
                estimated_rel_angle_rad=None,
                estimated_angle_std_rad=None,
                reset_event=reset_event,
            )

        # 5. Visible detection: refresh memory directly from RGB detection
        if sample.visible:
            assert sample.bearing_x is not None and sample.area_ratio is not None
            measured_angle = bearing_x_to_rel_angle_rad(
                sample.bearing_x,
                hfov_deg=self.config.hfov_deg,
                projection=self.config.projection,
            )
            if (
                self.config.mode == "gyro_compensated"
                and self._has_memory
                and self._est_rel_angle_rad is not None
                and self._visible_streak >= 1
                and 0.0 < dt_s <= self.config.visible_ema_max_dt_s
            ):
                has_gyro, gap_exceeded, dyaw = self._integrate_gyro_step(
                    prev_ts=prev_ts,
                    prev_wz=prev_wz,
                    sample=sample,
                    dt_s=dt_s,
                )
                if has_gyro and not gap_exceeded:
                    pred_angle = wrap_angle(self._est_rel_angle_rad - dyaw)
                else:
                    pred_angle = self._est_rel_angle_rad
                innov = wrap_angle(measured_angle - pred_angle)
                if abs(innov) <= self.config.visible_ema_max_jump_rad:
                    est_angle = wrap_angle(pred_angle + self.config.visible_ema_alpha * innov)
                else:
                    est_angle = measured_angle
            else:
                est_angle = measured_angle

            self._visible_streak += 1
            self._has_memory = True
            self._last_seen_timestamp_s = sample.timestamp_s
            self._last_seen_bearing_x = sample.bearing_x
            self._last_seen_area_ratio = sample.area_ratio
            self._est_rel_angle_rad = est_angle
            self._integrated_yaw_rad = 0.0
            self._cum_abs_yaw_rad = 0.0
            self._no_gyro_occl_time_s = 0.0
            self._degraded_no_gyro = False
            self._gyro_gap_flag = False
            self._initial_confidence = self._compute_initial_confidence(
                bearing_x=sample.bearing_x,
                area_ratio=sample.area_ratio,
                visible_streak=self._visible_streak,
                detection_confidence=sample.detection_confidence,
            )
            self._detection_history.append(
                (sample.timestamp_s, sample.bearing_x, sample.area_ratio)
            )
            self._stats["visible_updates"] += 1
            return self._make_advice(
                sample=sample,
                decision="abstain",
                suggested_direction=0,
                status="target_visible",
                accepted=True,
                confidence=self._initial_confidence,
                memory_age_s=0.0,
                estimated_rel_angle_rad=est_angle,
                estimated_angle_std_rad=self._compute_angle_std(0.0),
                reset_event=reset_event,
            )

        # 6. Occluded / not visible frame: query short-term memory
        self._visible_streak = 0
        self._stats["occluded_queries"] += 1

        if (
            not self._has_memory
            or self._last_seen_timestamp_s is None
            or self._est_rel_angle_rad is None
        ):
            self._stats["abstains"] += 1
            return self._make_advice(
                sample=sample,
                decision="abstain",
                suggested_direction=0,
                status="abstain_no_memory",
                accepted=True,
                confidence=0.0,
                memory_age_s=None,
                estimated_rel_angle_rad=None,
                estimated_angle_std_rad=None,
                reset_event=reset_event,
            )

        age_s = max(0.0, sample.timestamp_s - self._last_seen_timestamp_s)

        # Propagate relative bearing using body angular velocity history if enabled
        if self.config.mode == "gyro_compensated" and dt_s > 0.0:
            has_gyro, gap_exceeded, dyaw = self._integrate_gyro_step(
                prev_ts=prev_ts,
                prev_wz=prev_wz,
                sample=sample,
                dt_s=dt_s,
            )
            if has_gyro:
                if not gap_exceeded:
                    self._est_rel_angle_rad = wrap_angle(self._est_rel_angle_rad - dyaw)
                    self._integrated_yaw_rad += dyaw
                    self._cum_abs_yaw_rad += abs(dyaw)
                else:
                    # Huge timestamp jump cannot be safely integrated
                    self._gyro_gap_flag = True
                    self._no_gyro_occl_time_s += dt_s
            else:
                # Missing angular velocity: degrade explicitly to last-bearing (never fabricate wz)
                self._degraded_no_gyro = True
                self._no_gyro_occl_time_s += dt_s
                self._stats["degraded_no_gyro_queries"] += 1

        # Hard freshness / TTL expiry check
        if age_s > self.config.max_memory_age_s + 1e-12:
            self._stats["abstains"] += 1
            self._stats["expired_queries"] += 1
            return self._make_advice(
                sample=sample,
                decision="abstain",
                suggested_direction=0,
                status="abstain_expired",
                accepted=True,
                confidence=0.0,
                memory_age_s=age_s,
                estimated_rel_angle_rad=None,
                estimated_angle_std_rad=None,
                reset_event=reset_event,
            )

        # Compute decayed confidence and angle uncertainty
        time_decay = math.exp(-age_s / self.config.tau_time_s)
        yaw_decay = (
            math.exp(-self._cum_abs_yaw_rad / self.config.tau_yaw_rad)
            if self.config.mode == "gyro_compensated"
            else 1.0
        )
        no_gyro_decay = (
            math.exp(-self._no_gyro_occl_time_s / self.config.tau_no_gyro_extra_s)
            if self._no_gyro_occl_time_s > 0.0
            else 1.0
        )
        confidence = _clamp(
            self._initial_confidence * time_decay * yaw_decay * no_gyro_decay,
            0.0,
            1.0,
        )
        angle_std = self._compute_angle_std(age_s)

        if self._gyro_gap_flag or angle_std > self.config.max_angle_std_rad:
            self._stats["abstains"] += 1
            return self._make_advice(
                sample=sample,
                decision="abstain",
                suggested_direction=0,
                status="abstain_angle_unreliable",
                accepted=True,
                confidence=confidence,
                memory_age_s=age_s,
                estimated_rel_angle_rad=self._est_rel_angle_rad,
                estimated_angle_std_rad=angle_std,
                reset_event=reset_event,
            )

        if confidence < self.config.min_confidence:
            self._stats["abstains"] += 1
            return self._make_advice(
                sample=sample,
                decision="abstain",
                suggested_direction=0,
                status="abstain_low_confidence",
                accepted=True,
                confidence=confidence,
                memory_age_s=age_s,
                estimated_rel_angle_rad=self._est_rel_angle_rad,
                estimated_angle_std_rad=angle_std,
                reset_event=reset_event,
            )

        est_angle = self._est_rel_angle_rad
        if (
            abs(est_angle) < self.config.direction_deadband_rad
            or abs(est_angle) > math.pi - self.config.behind_deadband_rad
        ):
            self._stats["abstains"] += 1
            return self._make_advice(
                sample=sample,
                decision="abstain",
                suggested_direction=0,
                status="abstain_deadband",
                accepted=True,
                confidence=confidence,
                memory_age_s=age_s,
                estimated_rel_angle_rad=est_angle,
                estimated_angle_std_rad=angle_std,
                reset_event=reset_event,
            )

        if est_angle > 0.0:
            self._stats["suggestions_left"] += 1
            return self._make_advice(
                sample=sample,
                decision="suggest_left",
                suggested_direction=1,
                status="memory_suggestion",
                accepted=True,
                confidence=confidence,
                memory_age_s=age_s,
                estimated_rel_angle_rad=est_angle,
                estimated_angle_std_rad=angle_std,
                reset_event=reset_event,
            )

        self._stats["suggestions_right"] += 1
        return self._make_advice(
            sample=sample,
            decision="suggest_right",
            suggested_direction=-1,
            status="memory_suggestion",
            accepted=True,
            confidence=confidence,
            memory_age_s=age_s,
            estimated_rel_angle_rad=est_angle,
            estimated_angle_std_rad=angle_std,
            reset_event=reset_event,
        )
