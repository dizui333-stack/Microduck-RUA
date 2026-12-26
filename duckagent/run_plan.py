"""F8.2 / F8.1 continuous multi-step skill plan executor and CLI.

Initializes Walker and World exactly once per run and executes validated
find / approach / wait steps continuously across physics and simulation time,
while isolating frames, action IDs, Observer state, and Judge dwell timers
across steps.

F8.1 additions:
- Preserves in-flight interrupted action events (Cancelled or exception) without
  fabricating completed receipts, counting attempted vs completed calls separately.
- Separates command_zero, physical_settled, and settle_reason via an independent
  bounded zero-command tail settling phase using speed-only thresholds.
- Refuses silent overwrite of existing output directories and allocates unique
  output directories automatically when --out is omitted.
- Strict per-case suite verification via duckagent.plan_verify.evaluate_plan_case.
"""

from __future__ import annotations

import argparse
from .integration_options import PlanAlgorithms
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Mapping

import mujoco as mj
import numpy as np

from .contracts import ToolRequest
from .memory_f17 import MEMORY_MODES_F17, MultiTargetMemoryF17
from .plan_verify import (
    CLI_EXIT_FAIL,
    CLI_EXIT_OVERWRITE,
    CLI_EXIT_PASS,
    CLI_EXIT_PLAN_INVALID,
    REQUIRED_ANGULAR_SPEED_RADPS,
    REQUIRED_DWELL_S,
    REQUIRED_LINEAR_SPEED_MPS,
    classify_plan_verification,
    evaluate_plan_case,
)
from .runtime import RuntimeConfig, ToolRuntime
from .sim_nav import (
    CASES,
    Cancelled,
    RGBBackend,
    World,
    run_approach_stage,
)
from .sim_policy import Walker
from .sim_vision import arena, lighting
from .skill_plan import (
    PlanStep,
    PlanValidationError,
    SkillPlan,
    UnsupportedPlanError,
    load_skill_plan,
    parse_skill_plan,
)

DEFAULT_FIND_TIMEOUT_S = 15.0
DEFAULT_APPROACH_TIMEOUT_S = 40.0
DEFAULT_GLOBAL_TIMEOUT_S = 120.0
DEFAULT_TAIL_SETTLE_MAX_S = 6.0
FIND_REQUIRED_FRAMES = 3

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples" / "f8"
DEFAULT_CLI_RUNS_DIR = Path("duckagent/results/f8/cli_runs")
DEFAULT_SUITE_RUNS_DIR = Path("duckagent/results/f8/suite_runs")
DEFAULT_GUI_RUNS_DIR = Path("duckagent/results/f8/gui_runs")

_MEMORY_RUN_COUNTER = 0


def _next_memory_episode_id() -> tuple[str, int]:
    global _MEMORY_RUN_COUNTER
    _MEMORY_RUN_COUNTER += 1
    return f"plan_mem_ep_{_MEMORY_RUN_COUNTER}", _MEMORY_RUN_COUNTER


def allocate_run_dir(base_dir: Path, prefix: str = "run") -> Path:
    """Atomically allocate a new unique output directory that never overwrites existing runs."""
    base_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = "".join(
        ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in prefix
    ).strip("_") or "run"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for idx in range(1, 10000):
        candidate = base_dir / f"{stamp}_{safe_prefix}_{idx:03d}"
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"unable to allocate unique run directory under {base_dir}")


def _ensure_no_overwrite(out_dir: Path, marker_files: tuple[str, ...] = ("run.json", "trace.npz", "suite_summary.json")) -> None:
    if not out_dir.exists():
        return
    for name in marker_files:
        if (out_dir / name).exists():
            raise FileExistsError(f"输出目录已存在实验结果，拒绝静默覆盖：{out_dir}")


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _robot_yaw(world: World) -> float:
    rot = world.w.rotation()
    return float(math.atan2(rot[1, 0], rot[0, 0]))


def _robot_speed(world: World) -> dict[str, float]:
    return {
        "linear_mps": round(float(np.linalg.norm(world.w.data.qvel[:2])), 6),
        "angular_radps": round(float(world.w.data.qvel[5]), 6),
    }


def _segment_duration_s(tool: str, args: Mapping[str, Any]) -> float:
    if tool == "move":
        return float(args["duration_ms"]) / 1000.0
    if tool in ("observe", "stop"):
        return 0.1
    return 0.0


def _count_events(evs: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    attempted = len(evs)
    completed = sum(1 for e in evs if e.get("receipt") is not None)
    interrupted_no_receipt = attempted - completed
    observer_interrupts = sum(
        1
        for e in evs
        if e.get("receipt") is not None
        and e["receipt"]["result"]["status"] == "interrupted"
    )
    return attempted, completed, interrupted_no_receipt, observer_interrupts


def _append_plan_event(
    events: list[dict[str, Any]],
    *,
    step_index: int,
    episode_id: str,
    step: PlanStep,
    start_tick: int,
    end_tick: int,
    phase: str,
    color: str,
    req: ToolRequest,
    receipt: Any = None,
    exc: BaseException | None = None,
) -> None:
    if receipt is not None:
        events.append(
            {
                "step_index": step_index,
                "episode_id": episode_id,
                "skill": step.skill,
                "target": step.target,
                "start": start_tick,
                "end": end_tick,
                "phase": phase,
                "color": color,
                "event_status": "completed",
                "request": req.to_dict(),
                "receipt": receipt.to_dict(),
            }
        )
    else:
        events.append(
            {
                "step_index": step_index,
                "episode_id": episode_id,
                "skill": step.skill,
                "target": step.target,
                "start": start_tick,
                "end": end_tick,
                "phase": phase,
                "color": color,
                "event_status": "cancelled" if isinstance(exc, Cancelled) else "aborted_exception",
                "interrupted_by": type(exc).__name__ if exc is not None else "BaseException",
                "error": (str(exc) or type(exc).__name__) if exc is not None else "interrupted",
                "request": req.to_dict(),
                "receipt": None,
            }
        )


def _run_find_step(
    world: World,
    backend: RGBBackend,
    step: PlanStep,
    step_index: int,
    episode_id: str,
    *,
    find_timeout_s: float,
    global_deadline_s: float,
    events: list[dict[str, Any]],
    initial_search_direction_fn: Callable[[Any, float, int], int] | None = None,
) -> dict[str, Any]:
    """Execute in-place visual scan until 3 consecutive distinct fresh RGB frames detect target."""
    assert step.target is not None
    target = step.target
    start_t = world.clock.now()
    start_tick = world.tick
    start_contacts = world.contacts
    step_deadline = start_t + find_timeout_s
    deadline = min(step_deadline, global_deadline_s)
    tool_budget = 160
    runtime = ToolRuntime(
        backend,
        clock=world.clock,
        judge=world.judge,
        config=RuntimeConfig(tool_budget=tool_budget),
    )
    runtime.start_episode(episode_id)

    algorithms = world.algorithms
    confirmed: list[dict[str, Any]] = []
    seen_seqs: set[int] = set()
    had_seen = False
    last_bearing = 0.0
    missing = 0
    grounded = False
    initial_direction_queried = False
    initial_search_dir: int | None = None
    max_abs_vx_cmd = 0.0
    stage_events_start = len(events)
    seq = 0
    stop_reason = "find_failed"
    succeeded = False
    error: str | None = None

    def _exec(tool: str, args: dict[str, Any], phase: str) -> Any:
        nonlocal seq, max_abs_vx_cmd
        if tool == "move":
            if float(args["vx"]) != 0.0:
                raise RuntimeError("find skill violated in-place constraint: vx != 0.0")
            max_abs_vx_cmd = max(max_abs_vx_cmd, abs(float(args["vx"])))
        seq += 1
        if tool == "move" and phase == "find_scan":
            args = algorithms.scan(world.clock.now(), args, runtime.latest_observation, step_index, seq)
        else:
            algorithms.observe(world.clock.now(), runtime.latest_observation)
        req = ToolRequest(episode_id, f"s{step_index}_r{seq}", seq, tool, args)
        t0 = world.tick
        world.phase = phase
        res = None
        exc_info: BaseException | None = None
        try:
            res = runtime.execute(req)
            algorithms.observe(world.clock.now(), runtime.latest_observation)
        except BaseException as exc:
            exc_info = exc
            raise
        finally:
            _append_plan_event(
                events,
                step_index=step_index,
                episode_id=episode_id,
                step=step,
                start_tick=t0,
                end_tick=world.tick,
                phase=phase,
                color=target,
                req=req,
                receipt=res,
                exc=exc_info,
            )
        return res

    while True:
        obs = runtime.latest_observation
        if obs is not None and obs.capture_seq not in seen_seqs:
            seen_seqs.add(obs.capture_seq)
            age_s = round(world.clock.now() - obs.received_mono_s, 6)
            fresh = 0.0 <= age_s <= runtime.config.max_obs_age_s + 1e-9
            if obs.visible and fresh:
                had_seen = True
                missing = 0
                last_bearing = float(obs.bearing_x)
                confirmed.append(
                    {
                        "observation_id": obs.observation_id,
                        "capture_seq": obs.capture_seq,
                        "sim_time_s": round(obs.received_mono_s, 4),
                        "age_s": age_s,
                        "bearing_x": round(float(obs.bearing_x), 6),
                        "area_ratio": round(float(obs.area_ratio), 6),
                    }
                )
            else:
                confirmed.clear()
                missing += 1

        # Decide next action strictly from latest RGB observation
        if (
            initial_search_direction_fn is not None
            and not initial_direction_queried
            and obs is not None
        ):
            initial_direction_queried = True
            suggested = initial_search_direction_fn(obs, world.clock.now(), 1)
            if not obs.visible and not had_seen and suggested in (-1, 1):
                initial_search_dir = suggested

        if obs is None:
            tool, args, phase = "observe", {}, "find_scan"
        elif len(confirmed) >= FIND_REQUIRED_FRAMES:
            if not grounded:
                tool = "ground"
                args = {"query": target, "observation_id": obs.observation_id}
                phase = "acquire"
            else:
                now = world.clock.now()
                if now + 0.1 <= deadline + 1e-6:
                    res = _exec("stop", {}, "brake")
                    if res.execution_uncertain or res.status == "rejected":
                        stop_reason = "runtime_error"
                        error = res.error
                        break
                elif not backend.source.is_closed:
                    backend.source.preempt_stop(reason="find_complete")
                succeeded = not world.fallen and (world.contacts - start_contacts) == 0
                stop_reason = (
                    "found_3_consecutive_frames" if succeeded else "unsafe_contact_or_fall"
                )
                break
        elif len(confirmed) == 1:
            tool, args, phase = "stop", {}, "find_hold"
        elif len(confirmed) == 2:
            tool, args, phase = "observe", {}, "find_hold"
        else:
            if had_seen and missing <= 2:
                tool, args, phase = "stop", {}, "brake"
            else:
                if had_seen and missing <= 6:
                    direction = 1.0 if last_bearing < 0.0 else -1.0
                    wz = 0.52 * direction
                elif initial_search_dir in (-1, 1):
                    wz = (0.45 if missing == 1 else 0.80) * float(initial_search_dir)
                else:
                    wz = -0.45 if missing == 1 else 0.80
                tool = "move"
                args = {
                    "vx": 0.0,
                    "wz": float(np.clip(wz, -0.8, 0.8)),
                    "duration_ms": 300,
                    "observation_id": obs.observation_id,
                }
                phase = "find_scan"

        # Check step & global timeout before every control segment
        now = world.clock.now()
        est_dur = _segment_duration_s(tool, args)
        if (
            now >= deadline - 1e-6
            or (est_dur > 0.0 and now + est_dur > deadline + 1e-6)
            or runtime.budget_used >= tool_budget - 1
        ):
            if now >= global_deadline_s - 1e-6 or now + est_dur > global_deadline_s + 1e-6:
                stop_reason = "global_timeout"
            elif now >= step_deadline - 1e-6 or now + est_dur > step_deadline + 1e-6:
                stop_reason = "find_timeout"
            else:
                stop_reason = "tool_budget_exhausted"
            if not backend.source.is_closed:
                backend.source.preempt_stop(reason=stop_reason)
            if now + 0.1 <= deadline + 1e-6:
                _exec("stop", {}, "brake")
            error = stop_reason
            break

        res = _exec(tool, args, phase)
        if tool == "ground" and res.status == "completed" and res.result.data.get("found"):
            grounded = True
        if res.execution_uncertain or res.status == "rejected":
            stop_reason = "runtime_rejected" if res.status == "rejected" else "execution_uncertain"
            error = res.error
            if not backend.source.is_closed:
                backend.source.preempt_stop(reason=stop_reason)
            break

    end_t = world.clock.now()
    evidence_frames = confirmed[:FIND_REQUIRED_FRAMES]
    distinct_seqs = [f["capture_seq"] for f in evidence_frames]
    strictly_increasing = len(distinct_seqs) == FIND_REQUIRED_FRAMES and all(
        a < b for a, b in zip(distinct_seqs, distinct_seqs[1:])
    )
    if succeeded and not strictly_increasing:
        succeeded = False
        stop_reason = "insufficient_distinct_frames"

    attempted, completed, interrupted_no_rcpt, obs_interrupts = _count_events(
        events[stage_events_start:]
    )
    end_speed = _robot_speed(world)

    return {
        "step_index": step_index,
        "episode_id": episode_id,
        "skill": "find",
        "target": target,
        "seconds": None,
        "status": "succeeded" if succeeded else "failed",
        "stop_reason": stop_reason,
        "start_time_s": round(start_t, 4),
        "end_time_s": round(end_t, 4),
        "duration_s": round(end_t - start_t, 4),
        "start_tick": start_tick,
        "end_tick": world.tick,
        "tool_calls": attempted,
        "attempted_tool_calls": attempted,
        "completed_tool_calls": completed,
        "interrupted_tool_calls": interrupted_no_rcpt,
        "interrupts": obs_interrupts,
        "criteria": {
            "localization_succeeded": bool(succeeded),
            "required_consecutive_frames": FIND_REQUIRED_FRAMES,
            "confirmed_count": len(evidence_frames),
            "distinct_capture_seqs": distinct_seqs,
            "strictly_increasing_seqs": strictly_increasing,
            "detected_frames": evidence_frames,
            "max_obs_age_s": runtime.config.max_obs_age_s,
            "in_place_only": max_abs_vx_cmd == 0.0,
            "max_abs_vx_cmd": round(max_abs_vx_cmd, 6),
            "grounded": grounded,
            "step_end_robot_speed": end_speed,
            "collisions_in_step": world.contacts - start_contacts,
            "fallen": bool(world.fallen),
        },
        "error": error,
    }


def _run_approach_step(
    world: World,
    backend: RGBBackend,
    step: PlanStep,
    step_index: int,
    episode_id: str,
    *,
    approach_timeout_s: float,
    global_deadline_s: float,
    events: list[dict[str, Any]],
    initial_search_direction_fn: Callable[[Any, float, int], int] | None = None,
) -> dict[str, Any]:
    """Execute visual-servo approach stage reusing shared sim_nav stage logic and GoalZoneJudge."""
    assert step.target is not None
    target = step.target
    start_t = world.clock.now()
    start_tick = world.tick
    start_contacts = world.contacts

    stage = run_approach_stage(
        world,
        backend,
        target,
        episode_id,
        follow_s=0.0,
        step_limit_s=approach_timeout_s,
        global_deadline_s=global_deadline_s,
        tool_budget=300,
        max_calls=360,
        seq_start=1,
        action_id_prefix=f"s{step_index}_r",
        step_index=step_index,
        strict_segment_budget=True,
        events=events,
        initial_search_direction_fn=initial_search_direction_fn,
    )

    end_t = world.clock.now()
    judge = stage["judge"]
    collisions_in_step = world.contacts - start_contacts
    succeeded = bool(
        stage["stop_reason"] == "finish_success"
        and judge["end_success"]
        and not world.fallen
        and collisions_in_step == 0
    )

    if succeeded:
        stop_reason = "goal_zone_settled"
    elif stage["timeout_reason"] is not None:
        stop_reason = stage["timeout_reason"]
    elif stage["stop_reason"] == "finish_lost":
        stop_reason = "target_lost"
    elif world.recovery is not None and world.recovery.failure:
        stop_reason = world.recovery.failure
    elif collisions_in_step > 0:
        stop_reason = "collision"
    elif world.fallen:
        stop_reason = "fallen"
    else:
        stop_reason = stage["stop_reason"] or "approach_failed"

    if not backend.source.is_closed:
        backend.source.preempt_stop(reason=stop_reason)

    return {
        "step_index": step_index,
        "episode_id": episode_id,
        "skill": "approach",
        "target": target,
        "seconds": None,
        "status": "succeeded" if succeeded else "failed",
        "stop_reason": stop_reason,
        "start_time_s": round(start_t, 4),
        "end_time_s": round(end_t, 4),
        "duration_s": round(end_t - start_t, 4),
        "start_tick": start_tick,
        "end_tick": world.tick,
        "tool_calls": stage["attempted_calls"],
        "attempted_tool_calls": stage["attempted_calls"],
        "completed_tool_calls": stage["completed_calls"],
        "interrupted_tool_calls": stage["interrupted_calls"],
        "interrupts": stage["interrupts"],
        "criteria": {
            "judge": judge,
            "collisions_in_step": collisions_in_step,
            "fallen": bool(world.fallen),
        },
        "error": None if succeeded else (stage["error"] or stop_reason),
    }


def _run_wait_step(
    world: World,
    backend: RGBBackend,
    step: PlanStep,
    step_index: int,
    episode_id: str,
    *,
    global_deadline_s: float,
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Hold zero velocity and step MuJoCo physics + 10Hz RGB for integer simulation seconds."""
    assert step.seconds is not None
    wait_seconds = step.seconds
    start_t = world.clock.now()
    start_tick = world.tick
    start_contacts = world.contacts
    x0, y0 = float(world.w.data.qpos[0]), float(world.w.data.qpos[1])
    yaw0 = _robot_yaw(world)

    chunks = wait_seconds * 10
    runtime = ToolRuntime(
        backend,
        clock=world.clock,
        judge=world.judge,
        config=RuntimeConfig(tool_budget=max(120, chunks + 16)),
    )
    runtime.start_episode(episode_id)

    stage_events_start = len(events)
    max_linear_speed = float(np.linalg.norm(world.w.data.qvel[:2]))
    max_abs_wz = abs(float(world.w.data.qvel[5]))
    stop_reason = "wait_completed"
    succeeded = True
    error: str | None = None

    for idx in range(chunks):
        now = world.clock.now()
        if now + 0.1 > global_deadline_s + 1e-6:
            stop_reason = "global_timeout"
            succeeded = False
            error = stop_reason
            if not backend.source.is_closed:
                backend.source.preempt_stop(reason=stop_reason)
            break

        tool = "stop" if idx == 0 else "observe"
        seq = idx + 1
        req = ToolRequest(episode_id, f"s{step_index}_r{seq}", seq, tool, {})
        t0 = world.tick
        world.phase = "wait"
        res = None
        exc_info: BaseException | None = None
        try:
            res = runtime.execute(req)
        except BaseException as exc:
            exc_info = exc
            raise
        finally:
            _append_plan_event(
                events,
                step_index=step_index,
                episode_id=episode_id,
                step=step,
                start_tick=t0,
                end_tick=world.tick,
                phase="wait",
                color=world.color,
                req=req,
                receipt=res,
                exc=exc_info,
            )
        max_linear_speed = max(
            max_linear_speed, float(np.linalg.norm(world.w.data.qvel[:2]))
        )
        max_abs_wz = max(max_abs_wz, abs(float(world.w.data.qvel[5])))
        if res.execution_uncertain or res.status == "rejected":
            stop_reason = "runtime_error"
            succeeded = False
            error = res.error or stop_reason
            if not backend.source.is_closed:
                backend.source.preempt_stop(reason=stop_reason)
            break

    end_t = world.clock.now()
    end_tick = world.tick
    actual_wait_s = round(end_t - start_t, 4)
    x1, y1 = float(world.w.data.qpos[0]), float(world.w.data.qpos[1])
    yaw1 = _robot_yaw(world)
    net_drift_m = math.hypot(x1 - x0, y1 - y0)
    yaw_drift_rad = _wrap_angle(yaw1 - yaw0)

    if end_tick > start_tick:
        seg = np.asarray(world.trace[start_tick:end_tick], dtype=np.float64)
        drifts = np.hypot(seg[:, 0] - x0, seg[:, 1] - y0)
        max_drift_m = float(drifts.max())
        max_abs_vx_cmd = float(np.abs(seg[:, -2]).max())
        max_abs_wz_cmd = float(np.abs(seg[:, -1]).max())
    else:
        max_drift_m = 0.0
        max_abs_vx_cmd = 0.0
        max_abs_wz_cmd = 0.0

    all_zero_cmds = max_abs_vx_cmd == 0.0 and max_abs_wz_cmd == 0.0
    collisions_in_step = world.contacts - start_contacts
    if succeeded and (
        actual_wait_s + 1e-6 < float(wait_seconds)
        or not all_zero_cmds
        or world.fallen
        or collisions_in_step > 0
    ):
        succeeded = False
        stop_reason = "wait_criteria_failed"
        error = stop_reason

    attempted, completed, interrupted_no_rcpt, obs_interrupts = _count_events(
        events[stage_events_start:]
    )

    return {
        "step_index": step_index,
        "episode_id": episode_id,
        "skill": "wait",
        "target": None,
        "seconds": wait_seconds,
        "status": "succeeded" if succeeded else "failed",
        "stop_reason": stop_reason,
        "start_time_s": round(start_t, 4),
        "end_time_s": round(end_t, 4),
        "duration_s": actual_wait_s,
        "start_tick": start_tick,
        "end_tick": end_tick,
        "tool_calls": attempted,
        "attempted_tool_calls": attempted,
        "completed_tool_calls": completed,
        "interrupted_tool_calls": interrupted_no_rcpt,
        "interrupts": obs_interrupts,
        "criteria": {
            "target_seconds": wait_seconds,
            "actual_wait_s": actual_wait_s,
            "start_xy": [round(x0, 6), round(y0, 6)],
            "end_xy": [round(x1, 6), round(y1, 6)],
            "net_drift_m": round(net_drift_m, 6),
            "max_drift_m": round(max_drift_m, 6),
            "yaw_drift_rad": round(yaw_drift_rad, 6),
            "max_linear_speed_mps": round(max_linear_speed, 6),
            "final_linear_speed_mps": round(
                float(np.linalg.norm(world.w.data.qvel[:2])), 6
            ),
            "max_abs_wz_radps": round(max_abs_wz, 6),
            "final_abs_wz_radps": round(abs(float(world.w.data.qvel[5])), 6),
            "max_abs_vx_cmd": round(max_abs_vx_cmd, 6),
            "max_abs_wz_cmd": round(max_abs_wz_cmd, 6),
            "all_zero_commands": all_zero_cmds,
            "collisions_in_step": collisions_in_step,
            "fallen": bool(world.fallen),
        },
        "error": error,
    }


def _make_skipped_step(
    step_index: int,
    step: PlanStep,
    *,
    reason: str,
    now_s: float,
    tick: int,
) -> dict[str, Any]:
    return {
        "step_index": step_index,
        "episode_id": f"plan_step_{step_index}",
        "skill": step.skill,
        "target": step.target,
        "seconds": step.seconds,
        "status": "skipped",
        "stop_reason": reason,
        "start_time_s": round(now_s, 4),
        "end_time_s": round(now_s, 4),
        "duration_s": 0.0,
        "start_tick": tick,
        "end_tick": tick,
        "tool_calls": 0,
        "attempted_tool_calls": 0,
        "completed_tool_calls": 0,
        "interrupted_tool_calls": 0,
        "interrupts": 0,
        "criteria": {},
        "error": None,
    }


def _run_tail_settle(
    world: World,
    backend: RGBBackend,
    *,
    close_reason: str,
    tail_settle_max_s: float,
    can_settle: Callable[[], bool] | None,
    physics_unsafe: bool,
) -> dict[str, Any]:
    """Run bounded zero-command physical settling phase after preempt-stopping commands.

    Never resets robot pose, never writes qvel directly, and never reads target
    position truth. Records speed-only continuous dwell using GoalZoneJudge thresholds.
    """
    if not backend.source.is_closed:
        backend.source.preempt_stop(reason=close_reason)

    task_end_tick = world.tick
    tail_start_tick = world.tick
    tail_start_time_s = round(world.clock.now(), 4)
    pre_tail_speed = _robot_speed(world)

    physical_settled = False
    settle_reason = "unverified"
    dwell_s = 0.0
    max_dwell_s = 0.0
    prev_steady = False
    tail_all_zero = True

    if can_settle is not None and not can_settle():
        settle_reason = "window_closed_unverified"
    elif physics_unsafe or world.fallen or bool(world.w.data.warning.number.any()):
        settle_reason = "unsafe_sim_state_unverified"
    elif tail_settle_max_s <= 0.0:
        settle_reason = "settle_disabled_unverified"
    else:
        max_ticks = int(round(tail_settle_max_s / 0.02))
        world.phase = "brake"
        try:
            for tick_idx in range(max_ticks):
                if tick_idx % 5 == 0 and can_settle is not None and not can_settle():
                    settle_reason = "window_closed_unverified"
                    break
                cmd = backend.source.poll()
                if not cmd.is_zero:
                    tail_all_zero = False
                    settle_reason = "nonzero_command_during_tail"
                    break
                if world.smooth_stop and tick_idx >= 100:
                    world.advance(cmd.vx, cmd.wz, smooth_stop=True)
                    world.smoothed_ticks += 1
                else:
                    world.advance(cmd.vx, cmd.wz)
                if world.tick % 5 == 0:
                    # Keep 10 Hz RGB archive aligned with trace without invoking preview/cancel
                    world.image()

                lin = float(np.linalg.norm(world.w.data.qvel[:2]))
                ang = abs(float(world.w.data.qvel[5]))
                steady = (
                    lin < REQUIRED_LINEAR_SPEED_MPS
                    and ang < REQUIRED_ANGULAR_SPEED_RADPS
                )
                if steady:
                    if prev_steady:
                        dwell_s += 0.02
                        if dwell_s > max_dwell_s:
                            max_dwell_s = dwell_s
                    else:
                        dwell_s = 0.0
                else:
                    dwell_s = 0.0
                prev_steady = steady

                if dwell_s + 1e-9 >= REQUIRED_DWELL_S:
                    physical_settled = True
                    settle_reason = "settled_in_tail"
                    break
            else:
                settle_reason = "settle_timeout"
        except Exception as exc:
            physical_settled = False
            settle_reason = f"settle_physics_error:{type(exc).__name__}"

    zero_snap = backend.close(reason=close_reason)
    tail_end_tick = world.tick
    tail_end_time_s = round(world.clock.now(), 4)
    settle_elapsed_s = round(tail_end_time_s - tail_start_time_s, 4)

    if tail_end_tick > tail_start_tick:
        seg = np.asarray(world.trace[tail_start_tick:tail_end_tick], dtype=np.float64)
        tail_all_zero = tail_all_zero and bool(
            float(np.abs(seg[:, -2]).max()) == 0.0
            and float(np.abs(seg[:, -1]).max()) == 0.0
        )

    last_trace_cmd = (
        {"vx": float(world.trace[-1][-2]), "wz": float(world.trace[-1][-1])}
        if world.trace
        else {"vx": 0.0, "wz": 0.0}
    )
    final_speed = _robot_speed(world)
    command_zero = bool(zero_snap.is_zero and backend.source.is_closed)

    return {
        "command_zero": command_zero,
        "verified_zero": command_zero,
        "physical_settled": bool(physical_settled),
        "settle_reason": settle_reason,
        "source_closed": bool(backend.source.is_closed),
        "observer_closed": bool(backend.monitor.is_closed),
        "task_end_tick": task_end_tick,
        "tail_start_tick": tail_start_tick,
        "tail_end_tick": tail_end_tick,
        "tail_start_time_s": tail_start_time_s,
        "tail_end_time_s": tail_end_time_s,
        "settle_elapsed_s": settle_elapsed_s,
        "tail_max_s": float(tail_settle_max_s),
        "thresholds": {
            "max_linear_speed_mps": REQUIRED_LINEAR_SPEED_MPS,
            "max_angular_speed_radps": REQUIRED_ANGULAR_SPEED_RADPS,
            "required_hold_s": REQUIRED_DWELL_S,
        },
        "tail_all_zero_commands": bool(tail_all_zero),
        "tail_dwell_s": round(dwell_s, 4),
        "tail_max_dwell_s": round(max_dwell_s, 4),
        "pre_tail_robot_speed": pre_tail_speed,
        "final_robot_speed": final_speed,
        "last_trace_cmd": last_trace_cmd,
        "poll_snapshot": zero_snap.to_dict(),
    }


def execute_plan(
    walker: Walker,
    renderer: mj.Renderer,
    plan_input: SkillPlan | str | Mapping[str, Any],
    *,
    case: str = "search",
    shift: float = 0.0,
    out: Path | None = None,
    preview: Callable[[World, np.ndarray, Any], None] | None = None,
    find_timeout_s: float = DEFAULT_FIND_TIMEOUT_S,
    approach_timeout_s: float = DEFAULT_APPROACH_TIMEOUT_S,
    global_timeout_s: float = DEFAULT_GLOBAL_TIMEOUT_S,
    tail_settle_max_s: float = DEFAULT_TAIL_SETTLE_MAX_S,
    can_settle: Callable[[], bool] | None = None,
    reraise_cancel: bool = True,
    on_step_change: Callable[[int, int, PlanStep, str], None] | None = None,
    navigation: str = "baseline",
    recovery: bool = False,
    memory_mode: str = "off",
    switch_scan: bool = False,
    bearing_scan: bool = False,
    adaptive_budget: bool = False,
    smooth_stop: bool = False,
    on_report: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute a validated SkillPlan continuously in one World/Walker instance."""
    if adaptive_budget and not bearing_scan:
        raise ValueError("adaptive_budget requires bearing_scan")
    if bearing_scan and (not switch_scan or memory_mode != "off"):
        raise ValueError("bearing_scan requires switch_scan and memory_mode=off")
    if switch_scan and memory_mode == "assist":
        raise ValueError("select only one search controller")
    if memory_mode not in MEMORY_MODES_F17:
        raise ValueError(
            f"memory_mode must be one of {sorted(MEMORY_MODES_F17)}, got {memory_mode!r}"
        )
    plan = (
        plan_input
        if isinstance(plan_input, SkillPlan)
        else parse_skill_plan(plan_input)
    )
    if case not in CASES or not math.isfinite(shift):
        raise ValueError("invalid case or shift")
    for name, val in (
        ("find_timeout_s", find_timeout_s),
        ("approach_timeout_s", approach_timeout_s),
        ("global_timeout_s", global_timeout_s),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be a finite positive number")
    if isinstance(tail_settle_max_s, bool) or not isinstance(tail_settle_max_s, (int, float)) or not math.isfinite(tail_settle_max_s) or tail_settle_max_s < 0.0:
        raise ValueError("tail_settle_max_s must be a finite number >= 0")

    if out is not None:
        _ensure_no_overwrite(out, ("run.json", "trace.npz"))

    initial_color = next((s.target for s in plan.steps if s.target is not None), "red")
    world = World(walker, renderer, case, initial_color, shift, preview=preview, episode_id="plan_step_1")
    backend = RGBBackend(world)
    from . import sim_nav
    world.algorithms = PlanAlgorithms(navigation, sim_nav.detect)
    if recovery is True:
        from .closed_recovery import RecoveryGate
        world.recovery = RecoveryGate(len(plan.steps))
    backend.detector = world.algorithms.detect
    world.rate_listener = world.algorithms.tick
    world.smooth_stop = smooth_stop
    world.smoothed_ticks = 0
    if switch_scan:
        from .switch_scan_r9 import SwitchScan
        if bearing_scan:
            from .bearing_scan_r10 import BearingScan
            world.switch_scan = BearingScan(world.algorithms.tick,backend.detector)
            world.switch_scan.adaptive_budget=adaptive_budget
            backend.frame_listener = world.switch_scan.frame
        else:
            world.switch_scan = SwitchScan(world.algorithms.tick)
        world.rate_listener = world.switch_scan.tick

    memory: MultiTargetMemoryF17 | None = None
    memory_ep_id: str | None = None
    memory_gen: int = 0
    if memory_mode != "off":
        memory = MultiTargetMemoryF17(mode=memory_mode)
        memory_ep_id, memory_gen = _next_memory_episode_id()
        memory.start_episode(memory_ep_id, session_generation=memory_gen)
        if navigation == "enhanced":
            from .vision_hybrid_f9 import detect_detail

            def _passive_detect(rgb: np.ndarray, color: str) -> tuple[float, float] | None:
                return detect_detail(rgb, color).result
        else:
            _passive_detect = sim_nav.detect

        def _on_motion(t_s: float, cmd_vx: float, _cmd_wz: float, body_wz: float) -> None:
            assert memory is not None
            memory.record_motion_sample(t_s, body_wz, cmd_vx_mps=cmd_vx)

        def _on_frame(
            rgb: np.ndarray,
            obs: Any,
            primary_color: str,
            primary_hit: tuple[float, float] | None,
            cmd_vx: float,
            body_wz: float,
        ) -> None:
            assert memory is not None and memory_ep_id is not None
            memory.update_from_rgb(
                episode_id=memory_ep_id,
                session_generation=memory_gen,
                timestamp_s=float(obs.received_mono_s),
                frame_seq=int(obs.capture_seq),
                rgb=rgb,
                detector=_passive_detect,
                primary_color=primary_color,
                primary_hit=primary_hit,
                wz_radps=body_wz,
                cmd_vx_mps=cmd_vx,
            )

        world.motion_listener = _on_motion
        backend.frame_listener = _on_frame

    completed_plan_targets: set[str] = set()
    events: list[dict[str, Any]] = []
    step_records: list[dict[str, Any]] = []
    total_steps = len(plan.steps)
    overall_status = "succeeded"
    overall_reason = "plan_completed"
    failed_step_index: int | None = None
    cancelled_exc: Cancelled | None = None
    close_reason = "plan_completed"
    physics_unsafe = False
    current_step_index = 0
    current_step_start_t = 0.0
    current_step_start_tick = 0
    current_step_events_start = 0

    try:
        for idx, step in enumerate(plan.steps, 1):
            current_step_index = idx
            current_step_start_t = world.clock.now()
            current_step_start_tick = world.tick
            current_step_events_start = len(events)
            step_ep = f"plan_step_{idx}"

            if world.clock.now() >= global_timeout_s - 1e-6:
                overall_status = "failed_stopped"
                overall_reason = "global_timeout"
                failed_step_index = idx
                close_reason = "global_timeout"
                step_records.append(
                    {
                        "step_index": idx,
                        "episode_id": step_ep,
                        "skill": step.skill,
                        "target": step.target,
                        "seconds": step.seconds,
                        "status": "failed",
                        "stop_reason": "global_timeout",
                        "start_time_s": round(current_step_start_t, 4),
                        "end_time_s": round(world.clock.now(), 4),
                        "duration_s": 0.0,
                        "start_tick": current_step_start_tick,
                        "end_tick": world.tick,
                        "tool_calls": 0,
                        "attempted_tool_calls": 0,
                        "completed_tool_calls": 0,
                        "interrupted_tool_calls": 0,
                        "interrupts": 0,
                        "criteria": {},
                        "error": "global_timeout",
                    }
                )
                for rem_idx, rem_step in enumerate(plan.steps[idx:], idx + 1):
                    step_records.append(
                        _make_skipped_step(
                            rem_idx,
                            rem_step,
                            reason="skipped_after_failure",
                            now_s=world.clock.now(),
                            tick=world.tick,
                        )
                    )
                break

            world.algorithms.start(step)
            world.switch_stage(
                color=step.target,
                episode_id=step_ep,
                step_index=idx,
                step_total=total_steps,
                step_desc=step.describe_zh(),
            )
            backend.reset_stage(episode_id=step_ep, step_index=idx)
            if on_step_change is not None:
                on_step_change(idx, total_steps, step, "running")

            if world.switch_scan:
                # Do not extrapolate the initial sweep through an interrupted approach.
                world.switch_scan.begin(idx, step.target, step.skill,
                    interrupted=bool(world.recovery and world.recovery.events))
            step_dir_fn: Callable[[Any, float, int], int] | None = None
            is_secondary_target = bool(
                step.target is not None
                and any(prev != step.target for prev in completed_plan_targets)
            )
            if (
                memory is not None
                and is_secondary_target
                and step.skill in ("find", "approach")
                and step.target is not None
            ):
                target_for_query = step.target
                step_idx_for_query = idx

                def _query_initial_dir(obs: Any, now_s: float, default_dir: int) -> int:
                    assert memory is not None and memory_ep_id is not None
                    suggestion = memory.query_initial_search_direction(
                        target_color=target_for_query,
                        now_s=now_s,
                        default_direction=default_dir,
                        episode_id=memory_ep_id,
                        session_generation=memory_gen,
                        frame_seq=int(obs.capture_seq),
                        step_index=step_idx_for_query,
                        current_obs_visible=bool(obs.visible),
                    )
                    return suggestion.suggested_direction if suggestion.applied else 0

                step_dir_fn = _query_initial_dir

            if step.skill == "find":
                rec = _run_find_step(
                    world,
                    backend,
                    step,
                    idx,
                    step_ep,
                    find_timeout_s=find_timeout_s,
                    global_deadline_s=global_timeout_s,
                    events=events,
                    initial_search_direction_fn=step_dir_fn,
                )
            elif step.skill == "approach":
                rec = _run_approach_step(
                    world,
                    backend,
                    step,
                    idx,
                    step_ep,
                    approach_timeout_s=approach_timeout_s,
                    global_deadline_s=global_timeout_s,
                    events=events,
                    initial_search_direction_fn=step_dir_fn,
                )
            else:
                rec = _run_wait_step(
                    world,
                    backend,
                    step,
                    idx,
                    step_ep,
                    global_deadline_s=global_timeout_s,
                    events=events,
                )

            step_records.append(rec)
            if rec["status"] == "succeeded" and step.target is not None:
                completed_plan_targets.add(step.target)
            if world.recovery is not None and rec["status"]=="succeeded":
                world.recovery.finish_step(idx,world.clock.now())
            if on_step_change is not None:
                on_step_change(idx, total_steps, step, rec["status"])

            if rec["status"] != "succeeded":
                overall_status = "failed_stopped"
                overall_reason = f"step_{idx}_{rec['stop_reason']}"
                failed_step_index = idx
                close_reason = rec["stop_reason"]
                for rem_idx, rem_step in enumerate(plan.steps[idx:], idx + 1):
                    step_records.append(
                        _make_skipped_step(
                            rem_idx,
                            rem_step,
                            reason="skipped_after_failure",
                            now_s=world.clock.now(),
                            tick=world.tick,
                        )
                    )
                break
    except Cancelled as exc:
        cancelled_exc = exc
        overall_status = "cancelled"
        overall_reason = "cancelled"
        close_reason = "cancelled"
        if not backend.source.is_closed:
            backend.source.preempt_stop(reason="cancelled")
        if current_step_index >= 1 and len(step_records) < current_step_index:
            step = plan.steps[current_step_index - 1]
            step_evs = events[current_step_events_start:]
            attempted, completed, interrupted_no_rcpt, obs_interrupts = _count_events(step_evs)
            step_records.append(
                {
                    "step_index": current_step_index,
                    "episode_id": f"plan_step_{current_step_index}",
                    "skill": step.skill,
                    "target": step.target,
                    "seconds": step.seconds,
                    "status": "cancelled",
                    "stop_reason": "cancelled",
                    "start_time_s": round(current_step_start_t, 4),
                    "end_time_s": round(world.clock.now(), 4),
                    "duration_s": round(world.clock.now() - current_step_start_t, 4),
                    "start_tick": current_step_start_tick,
                    "end_tick": world.tick,
                    "tool_calls": attempted,
                    "attempted_tool_calls": attempted,
                    "completed_tool_calls": completed,
                    "interrupted_tool_calls": interrupted_no_rcpt,
                    "interrupts": obs_interrupts,
                    "criteria": {},
                    "error": "cancelled",
                }
            )
            for rem_idx, rem_step in enumerate(
                plan.steps[current_step_index:], current_step_index + 1
            ):
                step_records.append(
                    _make_skipped_step(
                        rem_idx,
                        rem_step,
                        reason="skipped_after_cancel",
                        now_s=world.clock.now(),
                        tick=world.tick,
                    )
                )
    except Exception as exc:
        overall_status = "failed_stopped"
        overall_reason = f"runtime_exception:{type(exc).__name__}"
        failed_step_index = current_step_index or 1
        close_reason = "runtime_exception"
        physics_unsafe = True
        if not backend.source.is_closed:
            backend.source.preempt_stop(reason="runtime_exception")
        if current_step_index >= 1 and len(step_records) < current_step_index:
            step = plan.steps[current_step_index - 1]
            step_evs = events[current_step_events_start:]
            attempted, completed, interrupted_no_rcpt, obs_interrupts = _count_events(step_evs)
            step_records.append(
                {
                    "step_index": current_step_index,
                    "episode_id": f"plan_step_{current_step_index}",
                    "skill": step.skill,
                    "target": step.target,
                    "seconds": step.seconds,
                    "status": "failed",
                    "stop_reason": overall_reason,
                    "start_time_s": round(current_step_start_t, 4),
                    "end_time_s": round(world.clock.now(), 4),
                    "duration_s": round(world.clock.now() - current_step_start_t, 4),
                    "start_tick": current_step_start_tick,
                    "end_tick": world.tick,
                    "tool_calls": attempted,
                    "attempted_tool_calls": attempted,
                    "completed_tool_calls": completed,
                    "interrupted_tool_calls": interrupted_no_rcpt,
                    "interrupts": obs_interrupts,
                    "criteria": {},
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            for rem_idx, rem_step in enumerate(
                plan.steps[current_step_index:], current_step_index + 1
            ):
                step_records.append(
                    _make_skipped_step(
                        rem_idx,
                        rem_step,
                        reason="skipped_after_failure",
                        now_s=world.clock.now(),
                        tick=world.tick,
                    )
                )
    finally:
        world.rate_listener = None
        world.motion_listener = None
        backend.frame_listener = None
        if memory is not None:
            memory_report: dict[str, Any] = {"enabled": True, **memory.end_episode()}
        else:
            memory_report = {"mode": "off", "enabled": False}
        task_elapsed_s = round(world.clock.now(), 4)
        task_end_tick = world.tick
        stop_evidence = _run_tail_settle(
            world,
            backend,
            close_reason=close_reason,
            tail_settle_max_s=tail_settle_max_s,
            can_settle=can_settle,
            physics_unsafe=physics_unsafe,
        )
        settle_elapsed_s = stop_evidence["settle_elapsed_s"]
        total_elapsed_s = stop_evidence["tail_end_time_s"]

        skipped_steps = [
            rec["step_index"] for rec in step_records if rec["status"] == "skipped"
        ]
        completed_steps = sum(1 for rec in step_records if rec["status"] == "succeeded")
        attempted_total, completed_total, interrupted_total, obs_interrupts_total = _count_events(events)
        extra_lag_ms = round((world.w.motor.history.maxlen - 2) * 5)
        lag_substeps = max(0, int(world.w.motor.history.maxlen - 2))
        report: dict[str, Any] = {
            "schema": "duckagent.plan_run.v2",
            "navigation": world.algorithms.report(),
            **({"r10": {"decisions": world.switch_scan.decisions, "adaptive_budget":adaptive_budget}} if bearing_scan else {}),
            **({"r9": dict(smooth_stop=smooth_stop, smoothed_ticks=world.smoothed_ticks,
                           switch_scan=switch_scan, scans=world.switch_scan.events if switch_scan else [])}
               if smooth_stop or switch_scan else {}),
            "recovery": dict(enabled=world.recovery is not None,
                             events=world.recovery.events if world.recovery else []),
            "memory": memory_report,
            "out_dir": str(out) if out is not None else None,
            "plan": plan.to_dict(),
            "scene": {
                "case": case,
                "lag": lag_substeps,
                "extra_lag_ms": extra_lag_ms,
                "shift": float(shift),
            },
            "limits": {
                "find_timeout_s": float(find_timeout_s),
                "approach_timeout_s": float(approach_timeout_s),
                "global_timeout_s": float(global_timeout_s),
                "tail_settle_max_s": float(tail_settle_max_s),
            },
            "summary": {
                "status": overall_status,
                "success": overall_status == "succeeded",
                "failed_stopped": overall_status == "failed_stopped",
                "cancelled": overall_status == "cancelled",
                "stop_reason": overall_reason,
                "failed_step_index": failed_step_index,
                "completed_steps": completed_steps,
                "total_steps": total_steps,
                "skipped_steps": skipped_steps,
                "elapsed_s": task_elapsed_s,
                "task_elapsed_s": task_elapsed_s,
                "settle_elapsed_s": settle_elapsed_s,
                "total_elapsed_s": total_elapsed_s,
                "task_end_tick": task_end_tick,
                "total_ticks": world.tick,
                "frames": len(world.frames),
                "tool_calls": attempted_total,
                "attempted_tool_calls": attempted_total,
                "completed_tool_calls": completed_total,
                "interrupted_tool_calls": interrupted_total,
                "interrupts": obs_interrupts_total,
                "collisions": int(world.contacts),
                "fallen": bool(world.fallen),
                "command_zero": stop_evidence["command_zero"],
                "physical_settled": stop_evidence["physical_settled"],
                "settle_reason": stop_evidence["settle_reason"],
            },
            "stop_evidence": stop_evidence,
            "final_zero_command": stop_evidence,
            "steps": step_records,
        }
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out / "trace.npz",
                states=np.asarray(world.trace) if world.trace else np.zeros((0, 0)),
                rgb=np.asarray(world.frames) if world.frames else np.zeros((0, 0, 0, 0), dtype=np.uint8),
            )
            payload = dict(report)
            payload["events"] = events
            payload["detections"] = backend.log
            (out / "run.json").write_text(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                    default=lambda x: x.item(),
                ),
                encoding="utf-8",
            )
        if on_report is not None:
            on_report(report)
        if cancelled_exc is not None:
            setattr(cancelled_exc, "report", report)

    if cancelled_exc is not None and reraise_cancel:
        raise cancelled_exc
    return report


def build_f8_suite_specs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return canonical F8 suite specifications (6 core cases + 2 stress cases)."""
    core_specs = [
        {
            "name": "01_red_wait_green",
            "plan": EXAMPLES_DIR / "red_wait_green.json",
            "case": "search",
            "lag": 0,
            "shift": 0.0,
            "expected_status": "succeeded",
            "require_physical_settled": True,
            "cancel_at_s": None,
        },
        {
            "name": "02_green_then_red",
            "plan": EXAMPLES_DIR / "green_then_red.json",
            "case": "search",
            "lag": 0,
            "shift": 0.0,
            "expected_status": "succeeded",
            "require_physical_settled": True,
            "cancel_at_s": None,
        },
        {
            "name": "03_find_red",
            "plan": EXAMPLES_DIR / "find_red.json",
            "case": "search",
            "lag": 0,
            "shift": 0.0,
            "expected_status": "succeeded",
            "require_physical_settled": True,
            "cancel_at_s": None,
        },
        {
            "name": "04_wait_then_green",
            "plan": EXAMPLES_DIR / "wait_then_green.json",
            "case": "search",
            "lag": 0,
            "shift": 0.0,
            "expected_status": "succeeded",
            "require_physical_settled": True,
            "cancel_at_s": None,
        },
        {
            "name": "05_lost_red_then_green",
            "plan": EXAMPLES_DIR / "red_then_green.json",
            "case": "lost",
            "lag": 0,
            "shift": 0.0,
            "expected_status": "failed_stopped",
            "expected_failed_step_index": 1,
            "expected_step_stop_reason": "target_lost",
            "expected_skipped_steps": [2],
            "require_physical_settled": True,
            "cancel_at_s": None,
        },
        {
            "name": "06_cancel_during_wait",
            "plan": EXAMPLES_DIR / "wait_then_green.json",
            "case": "search",
            "lag": 0,
            "shift": 0.0,
            "expected_status": "cancelled",
            "expected_cancel_step_index": 1,
            "expected_cancel_skill": "wait",
            "expected_skipped_steps": [2],
            "require_physical_settled": True,
            "cancel_at_s": 0.8,
        },
    ]

    stress_specs = [
        {
            "name": "stress_shift_006",
            "plan": EXAMPLES_DIR / "red_wait_green.json",
            "case": "search",
            "lag": 0,
            "shift": 0.06,
            "expected_status": "succeeded",
            "require_physical_settled": True,
            "cancel_at_s": None,
        },
        {
            "name": "stress_lag_4",
            "plan": EXAMPLES_DIR / "red_wait_green.json",
            "case": "search",
            "lag": 4,
            "shift": 0.0,
            "expected_status": "succeeded",
            "require_physical_settled": True,
            "cancel_at_s": None,
        },
    ]
    return core_specs, stress_specs


def build_case_expectation(
    spec: Mapping[str, Any],
    *,
    expected_plan: SkillPlan | None = None,
) -> dict[str, Any]:
    """Build strict verification expectation with independently loaded canonical plan and scene."""
    plan_obj = expected_plan if expected_plan is not None else load_skill_plan(spec["plan"])
    lag = int(spec["lag"])
    return {
        **spec,
        "expected_plan": plan_obj,
        "expected_scene": {
            "case": spec["case"],
            "lag": lag,
            "extra_lag_ms": lag * 5,
            "shift": float(spec["shift"]),
        },
        "strict_full_report": True,
    }


def run_f8_suite(out_root: Path) -> dict[str, Any]:
    """Batch reproduction entrypoint for F8.4 / F8.1 / F8.2 (6 core cases + 2 stress cases)."""
    _ensure_no_overwrite(out_root, ("suite_summary.json",))
    out_root.mkdir(parents=True, exist_ok=True)

    core_specs, stress_specs = build_f8_suite_specs()

    def _run_group(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for spec in specs:
            plan_obj = load_skill_plan(spec["plan"])
            w = Walker(lag=spec["lag"], decorate=arena)
            lighting(w.scene)
            preview_fn = None
            if spec["cancel_at_s"] is not None:
                cutoff = float(spec["cancel_at_s"])

                def _cancel_preview(world: World, _rgb: np.ndarray, _obs: Any) -> None:
                    if world.clock.now() >= cutoff - 1e-9:
                        raise Cancelled()

                preview_fn = _cancel_preview

            case_out = out_root / spec["name"]
            with mj.Renderer(w.model, 144, 256) as renderer:
                rep = execute_plan(
                    w,
                    renderer,
                    plan_obj,
                    case=spec["case"],
                    shift=spec["shift"],
                    out=case_out,
                    preview=preview_fn,
                    reraise_cancel=False,
                )
            full_saved = json.loads((case_out / "run.json").read_text(encoding="utf-8"))
            # Independently reload expected canonical plan from disk to verify saved record
            expected_plan = load_skill_plan(spec["plan"])
            expectation = build_case_expectation(spec, expected_plan=expected_plan)
            verification = classify_plan_verification(full_saved, expectation)
            matched = verification["overall_passed"]
            verification_failures = verification["failures"]
            row = {
                "name": spec["name"],
                "plan_path": str(spec["plan"]),
                "out_dir": str(case_out),
                "expected_status": spec["expected_status"],
                "expected_plan": expected_plan.to_dict(),
                "expected_scene": expectation["expected_scene"],
                "matched_expectation": matched,
                "overall_passed": matched,
                "verification_status": verification["verification_status"],
                "settle_status": verification["settle_status"],
                "verification_failures": verification_failures,
                "scene": rep["scene"],
                "summary": rep["summary"],
                "stop_evidence": rep["stop_evidence"],
                "final_zero_command": rep["final_zero_command"],
                "steps": rep["steps"],
            }
            rows.append(row)
            s = rep["summary"]
            fail_tag = "" if matched else f" FAILS={verification_failures}"
            print(
                f"{spec['name']}: status={s['status']} expected={spec['expected_status']} "
                f"overall_passed={matched} verify_status={verification['verification_status']} "
                f"steps={s['completed_steps']}/{s['total_steps']} "
                f"task={s['task_elapsed_s']:.2f}s settle={s['settle_elapsed_s']:.2f}s "
                f"cmd_zero={s['command_zero']} phys_settled={s['physical_settled']} "
                f"settle_reason={s['settle_reason']} reason={s['stop_reason']}{fail_tag}",
                flush=True,
            )
        return rows

    core_rows = _run_group(core_specs)
    stress_rows = _run_group(stress_specs)

    default_success_rows = core_rows[:4]
    expected_exit_rows = core_rows[4:]
    stress_failed_cases = [
        {
            "name": r["name"],
            "verification_status": r["verification_status"],
            "settle_status": r["settle_status"],
            "settle_reason": r["summary"].get("settle_reason"),
            "verification_failures": r["verification_failures"],
        }
        for r in stress_rows
        if not r["matched_expectation"]
    ]
    core_failed_cases = [
        {
            "name": r["name"],
            "verification_status": r["verification_status"],
            "settle_status": r["settle_status"],
            "settle_reason": r["summary"].get("settle_reason"),
            "verification_failures": r["verification_failures"],
        }
        for r in core_rows
        if not r["matched_expectation"]
    ]
    suite_report = {
        "core_default_layout_success": {
            "passed": sum(1 for r in default_success_rows if r["matched_expectation"]),
            "total": len(default_success_rows),
        },
        "core_expected_exit": {
            "passed": sum(1 for r in expected_exit_rows if r["matched_expectation"]),
            "total": len(expected_exit_rows),
        },
        "stress": {
            "passed": sum(1 for r in stress_rows if r["matched_expectation"]),
            "total": len(stress_rows),
            "failed_cases": stress_failed_cases,
        },
        "core_failed_cases": core_failed_cases,
        "core_results": core_rows,
        "stress_results": stress_rows,
    }
    (out_root / "suite_summary.json").write_text(
        json.dumps(suite_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return suite_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Execute a validated F8 composable skill plan in CPU MuJoCo."
    )
    parser.add_argument("--recovery", action="store_true",help="Enable bounded Observer recovery on interrupted approaches")
    parser.add_argument("--navigation", choices=("baseline","enhanced"), default="baseline")
    parser.add_argument("--adaptive-budget",action="store_true",help="R10.1 bounded scan continuation, includes bearing scan")
    parser.add_argument("--bearing-scan", action="store_true", help="Enable R10 visual bearing search, includes switch scan")
    parser.add_argument("--switch-scan", action="store_true", help="Use gyro-guided secondary approach scan")
    parser.add_argument("--smooth-stop", action="store_true", help="Filter late zero-command tail actions")
    parser.add_argument("--memory-mode", choices=("off", "shadow", "assist"), default="off")
    parser.add_argument("--plan", type=Path, help="Path to skill plan JSON file.")
    parser.add_argument("--case", choices=CASES, default="search")
    parser.add_argument("--lag", type=int, default=0)
    parser.add_argument("--shift", type=float, default=0.0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--find-timeout", type=float, default=DEFAULT_FIND_TIMEOUT_S)
    parser.add_argument("--approach-timeout", type=float, default=DEFAULT_APPROACH_TIMEOUT_S)
    parser.add_argument("--global-timeout", type=float, default=DEFAULT_GLOBAL_TIMEOUT_S)
    parser.add_argument("--tail-settle-max", type=float, default=DEFAULT_TAIL_SETTLE_MAX_S)
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Run all 6 F8.4 core cases plus 2 stress cases into --out (or a new unique directory).",
    )
    args = parser.parse_args(argv)

    if args.adaptive_budget:
        args.bearing_scan = True
    if args.bearing_scan:
        args.switch_scan = True
        if args.memory_mode != "off":
            parser.error("--bearing-scan requires --memory-mode off")
    if args.suite and (args.switch_scan or args.smooth_stop):
        parser.error("R9 options require a single --plan")
    if args.switch_scan and args.memory_mode=="assist":
        parser.error("select only one search controller")
    if args.suite and args.recovery:
        parser.error("--recovery requires a single --plan")
    if args.suite and args.navigation != "baseline":
        parser.error("--navigation enhanced requires a single --plan")
    if args.suite and args.memory_mode != "off":
        parser.error("--memory-mode requires a single --plan")
    if args.suite:
        out_root = args.out if args.out is not None else allocate_run_dir(DEFAULT_SUITE_RUNS_DIR, prefix="suite")
        try:
            suite = run_f8_suite(out_root)
        except FileExistsError as exc:
            print(str(exc), file=sys.stderr)
            return CLI_EXIT_OVERWRITE
        print(f"suite_out={out_root}", flush=True)
        core_ok = (
            suite["core_default_layout_success"]["passed"]
            == suite["core_default_layout_success"]["total"]
            and suite["core_expected_exit"]["passed"]
            == suite["core_expected_exit"]["total"]
        )
        return CLI_EXIT_PASS if core_ok else CLI_EXIT_FAIL

    if args.plan is None:
        parser.error("either --plan <path> or --suite is required")

    try:
        plan = load_skill_plan(args.plan)
    except (UnsupportedPlanError, PlanValidationError, OSError) as exc:
        print(f"计划校验失败，未执行仿真：{exc}", file=sys.stderr)
        return CLI_EXIT_PLAN_INVALID

    if args.out is not None:
        try:
            _ensure_no_overwrite(args.out, ("run.json", "trace.npz"))
        except FileExistsError as exc:
            print(str(exc), file=sys.stderr)
            return CLI_EXIT_OVERWRITE
        run_out = args.out
    else:
        run_out = allocate_run_dir(DEFAULT_CLI_RUNS_DIR, prefix=args.plan.stem)

    walker = Walker(lag=args.lag, decorate=arena)
    lighting(walker.scene)
    with mj.Renderer(walker.model, 144, 256) as renderer:
        report = execute_plan(
            walker,
            renderer,
            plan,
            case=args.case,
            shift=args.shift,
            out=run_out,
            find_timeout_s=args.find_timeout,
            approach_timeout_s=args.approach_timeout,
            global_timeout_s=args.global_timeout,
            tail_settle_max_s=args.tail_settle_max,
            navigation=args.navigation,
            recovery=args.recovery, switch_scan=args.switch_scan, smooth_stop=args.smooth_stop,
            bearing_scan=args.bearing_scan, adaptive_budget=args.adaptive_budget,
            memory_mode=args.memory_mode,
            reraise_cancel=False,
        )

    full_saved = json.loads((run_out / "run.json").read_text(encoding="utf-8"))
    expected_plan = load_skill_plan(args.plan)
    cli_expectation = {
        "expected_plan": expected_plan,
        "expected_scene": {
            "case": args.case,
            "lag": int(args.lag),
            "extra_lag_ms": int(args.lag) * 5,
            "shift": float(args.shift),
        },
        "expected_status": "succeeded",
        "require_physical_settled": True,
        "strict_full_report": True,
    }
    verification = classify_plan_verification(full_saved, cli_expectation)

    summary = report["summary"]
    fail_tag = "" if verification["overall_passed"] else f" verify_fails={verification['failures']}"
    print(
        f"status={summary['status']} overall_passed={verification['overall_passed']} "
        f"verify_status={verification['verification_status']} "
        f"settle_status={verification['settle_status']} "
        f"steps={summary['completed_steps']}/{summary['total_steps']} "
        f"task={summary['task_elapsed_s']:.2f}s settle={summary['settle_elapsed_s']:.2f}s "
        f"calls={summary['attempted_tool_calls']}({summary['completed_tool_calls']} ok) "
        f"cmd_zero={summary['command_zero']} phys_settled={summary['physical_settled']} "
        f"settle_reason={summary['settle_reason']} reason={summary['stop_reason']}"
        f"{fail_tag} out={run_out}",
        flush=True,
    )
    return int(verification["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
