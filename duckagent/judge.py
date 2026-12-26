"""Independent goal-zone judge for synthetic episodes.

Evaluates true distance, linear/angular speed, and continuous dwell duration
strictly from simulator truth samples. Never exposes truth to the planner and
cannot be mutated by finish().

Continuous dwell rule (Task B.1):
- The first sample satisfying distance and speed criteria initializes dwell_s = 0.0.
- dwell_s accumulates dt ONLY across consecutive samples that BOTH satisfy criteria.
- Any sample leaving the zone, exceeding speed limits, or losing target presence
  resets dwell_s = 0.0 immediately.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from duckagent.contracts import ContractValidationError, JudgeVerdict


@dataclass(frozen=True)
class JudgeConfig:
    """Thresholds for independent goal-zone settling verification."""

    min_distance_m: float = 0.30
    max_distance_m: float = 0.50
    max_linear_speed_mps: float = 0.03
    max_angular_speed_radps: float = 0.10
    required_hold_s: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "min_distance_m",
            "max_distance_m",
            "max_linear_speed_mps",
            "max_angular_speed_radps",
            "required_hold_s",
        ):
            val = getattr(self, name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val < 0.0
            ):
                raise ContractValidationError(f"{name} must be a finite float >= 0")
        if self.min_distance_m >= self.max_distance_m:
            raise ContractValidationError("min_distance_m must be < max_distance_m")
        if self.required_hold_s <= 0.0:
            raise ContractValidationError("required_hold_s must be > 0")

    def to_dict(self) -> dict[str, float]:
        return {
            "min_distance_m": float(self.min_distance_m),
            "max_distance_m": float(self.max_distance_m),
            "max_linear_speed_mps": float(self.max_linear_speed_mps),
            "max_angular_speed_radps": float(self.max_angular_speed_radps),
            "required_hold_s": float(self.required_hold_s),
        }


@dataclass(frozen=True)
class TruthSample:
    """Simulator ground-truth snapshot sent exclusively to the judge."""

    t_s: float
    robot_x: float
    robot_y: float
    robot_yaw: float
    vx_mps: float
    wz_radps: float
    target_x: float
    target_y: float
    target_present: bool


@dataclass
class _EpisodeJudgeState:
    last_t_s: float | None = None
    prev_in_zone_and_steady: bool = False
    dwell_s: float = 0.0
    max_dwell_s: float = 0.0
    ever_reached: bool = False
    first_reached_t_s: float | None = None
    currently_satisfied: bool = False
    in_zone_and_steady: bool = False
    last_distance_m: float | None = None
    last_vx_mps: float = 0.0
    last_wz_radps: float = 0.0
    last_target_present: bool = False
    samples_recorded: int = 0


class GoalZoneJudge:
    """Independent read-only evaluator implementing JudgeProtocol."""

    def __init__(self, config: JudgeConfig | None = None) -> None:
        self.config: JudgeConfig = config if config is not None else JudgeConfig()
        self._episodes: dict[str, _EpisodeJudgeState] = {}

    def start_episode(self, episode_id: str) -> None:
        self._episodes[episode_id] = _EpisodeJudgeState()

    def record_truth(self, episode_id: str, sample: TruthSample) -> None:
        """Ingest one simulator truth sample (host/world-only, never planner)."""
        st = self._episodes.setdefault(episode_id, _EpisodeJudgeState())
        if st.last_t_s is not None and sample.t_s < st.last_t_s:
            raise ValueError(
                f"non-monotonic truth sample time {sample.t_s} < {st.last_t_s}"
            )
        dt = 0.0 if st.last_t_s is None else (sample.t_s - st.last_t_s)
        st.last_t_s = sample.t_s
        st.samples_recorded += 1
        st.last_vx_mps = sample.vx_mps
        st.last_wz_radps = sample.wz_radps
        st.last_target_present = sample.target_present

        if not sample.target_present:
            st.last_distance_m = None
            st.in_zone_and_steady = False
            st.prev_in_zone_and_steady = False
            st.dwell_s = 0.0
            st.currently_satisfied = False
            return

        dist = math.hypot(
            sample.target_x - sample.robot_x,
            sample.target_y - sample.robot_y,
        )
        st.last_distance_m = dist
        in_dist = self.config.min_distance_m <= dist <= self.config.max_distance_m
        steady = (
            abs(sample.vx_mps) < self.config.max_linear_speed_mps
            and abs(sample.wz_radps) < self.config.max_angular_speed_radps
        )
        in_zone_and_steady = in_dist and steady
        st.in_zone_and_steady = in_zone_and_steady

        if in_zone_and_steady:
            if st.prev_in_zone_and_steady:
                st.dwell_s += dt
                if st.dwell_s > st.max_dwell_s:
                    st.max_dwell_s = st.dwell_s
            else:
                # First qualifying sample starts continuous dwell timer at 0.0
                st.dwell_s = 0.0
        else:
            st.dwell_s = 0.0

        st.prev_in_zone_and_steady = in_zone_and_steady
        st.currently_satisfied = st.dwell_s + 1e-9 >= self.config.required_hold_s
        if st.currently_satisfied and not st.ever_reached:
            st.ever_reached = True
            st.first_reached_t_s = sample.t_s
        elif st.currently_satisfied:
            st.ever_reached = True

    def evaluate(self, episode_id: str) -> JudgeVerdict:
        """Read-only verdict queried by ToolRuntime on finish(outcome='success')."""
        st = self._episodes.get(episode_id)
        if st is None or st.samples_recorded == 0:
            return JudgeVerdict(
                satisfied=False,
                reason="no_truth_samples_recorded",
                details={"samples_recorded": 0},
            )
        if not st.last_target_present:
            reason = "target_not_present"
        elif st.currently_satisfied:
            reason = "goal_zone_settled"
        elif not st.in_zone_and_steady:
            reason = "not_in_zone_or_not_steady"
        else:
            reason = "insufficient_dwell_time"

        return JudgeVerdict(
            satisfied=st.currently_satisfied,
            reason=reason,
            details={
                "distance_m": (
                    round(st.last_distance_m, 6)
                    if st.last_distance_m is not None
                    else None
                ),
                "vx_mps": round(st.last_vx_mps, 6),
                "wz_radps": round(st.last_wz_radps, 6),
                "dwell_s": round(st.dwell_s, 6),
                "max_dwell_s": round(st.max_dwell_s, 6),
                "ever_reached": st.ever_reached,
                "first_reached_t_s": (
                    round(st.first_reached_t_s, 6)
                    if st.first_reached_t_s is not None
                    else None
                ),
                "target_present": st.last_target_present,
            },
        )

    def summary(self, episode_id: str) -> dict[str, Any]:
        """Host-only episode metrics for offline logs and CSV reports."""
        verdict = self.evaluate(episode_id)
        st = self._episodes.get(episode_id)
        return {
            "end_success": verdict.satisfied,
            "ever_reached": st.ever_reached if st is not None else False,
            "first_reached_t_s": verdict.details.get("first_reached_t_s"),
            "reason": verdict.reason,
            "final_distance_m": verdict.details.get("distance_m"),
            "final_vx_mps": verdict.details.get("vx_mps"),
            "final_wz_radps": verdict.details.get("wz_radps"),
            "final_dwell_s": verdict.details.get("dwell_s"),
            "max_dwell_s": verdict.details.get("max_dwell_s"),
            "target_present": verdict.details.get("target_present"),
            "samples_recorded": st.samples_recorded if st is not None else 0,
        }


__all__ = ["GoalZoneJudge", "JudgeConfig", "TruthSample"]
