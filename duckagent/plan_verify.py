"""Strict per-case verification for F8 composable plan execution reports (pure stdlib).

Validates full saved plan execution reports without importing MuJoCo or NumPy:
- Independent expected canonical SkillPlan and scene parameter matching
- Step count, 1-based numbering, skill, target/seconds parameters, episode IDs
- Event ownership, globally unique action IDs, per-step sequence numbering,
  request/receipt parity, tick continuity, final tick, cancelled no-receipt,
  observer interrupts (without false positives), and skipped zero-action isolation
- Tail settling interval reconciliation and explicit separation between
  verified settling, unverified settling, and settling/task failures
- Deep ``find`` evidence cross-checked against ``detections`` and ``events``
  (3 consecutive real frame sequence numbers, visibility, step/target ownership,
  freshness, in-place zero-vx moves, and matching ``ground`` receipt)
- Exact ``wait`` duration reconciliation against the canonical plan
- Crash-safe handling of missing, empty, or malformed fields
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from .skill_plan import (
    PlanValidationError,
    SkillPlan,
    UnsupportedPlanError,
    load_skill_plan,
    parse_skill_plan,
    validate_skill_plan_dict,
)

REQUIRED_LINEAR_SPEED_MPS = 0.03
REQUIRED_ANGULAR_SPEED_RADPS = 0.10
REQUIRED_DWELL_S = 1.0
GOAL_MIN_DIST_M = 0.30
GOAL_MAX_DIST_M = 0.50
TICK_DT_S = 0.02
FIND_REQUIRED_FRAMES = 3
DEFAULT_MAX_OBS_AGE_S = 0.5

UNVERIFIED_SETTLE_REASONS: frozenset[str] = frozenset(
    {
        "unverified",
        "settle_disabled_unverified",
        "window_closed_unverified",
    }
)

CLI_EXIT_PASS = 0
CLI_EXIT_FAIL = 1
CLI_EXIT_PLAN_INVALID = 2
CLI_EXIT_OVERWRITE = 3
CLI_EXIT_UNVERIFIED = 4

_FULL_REPORT_TOP_KEYS = (
    "schema",
    "scene",
    "limits",
    "detections",
    "final_zero_command",
    "out_dir",
)
_FULL_SUMMARY_KEYS = (
    "attempted_tool_calls",
    "completed_tool_calls",
    "interrupted_tool_calls",
    "tool_calls",
    "task_end_tick",
    "total_ticks",
    "task_elapsed_s",
    "settle_elapsed_s",
    "total_elapsed_s",
)
_FULL_STOP_KEYS = (
    "task_end_tick",
    "tail_start_tick",
    "tail_end_tick",
    "settle_elapsed_s",
)
_FULL_EXPECTATION_KEYS = (
    "expected_plan",
    "plan",
    "expected_scene",
    "case",
    "lag",
    "shift",
    "extra_lag_ms",
)


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _resolve_expected_plan(
    expectation: Mapping[str, Any],
) -> tuple[SkillPlan | None, str | None]:
    raw = expectation.get("expected_plan")
    if raw is None:
        raw = expectation.get("plan")
    if raw is None:
        return None, None
    try:
        if isinstance(raw, SkillPlan):
            return raw, None
        if isinstance(raw, Path):
            return load_skill_plan(raw), None
        if isinstance(raw, str):
            stripped = raw.strip()
            if stripped.startswith("{"):
                return parse_skill_plan(raw), None
            return load_skill_plan(Path(raw)), None
        if isinstance(raw, Mapping):
            return validate_skill_plan_dict(raw), None
        return None, f"invalid_expected_plan_type: {type(raw).__name__}"
    except (PlanValidationError, UnsupportedPlanError, OSError, ValueError) as exc:
        return None, f"invalid_expected_plan: {exc}"


def _resolve_expected_scene(expectation: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    nested = expectation.get("expected_scene")
    if isinstance(nested, Mapping):
        for key in ("case", "lag", "extra_lag_ms", "shift"):
            if key in nested and nested[key] is not None:
                out[key] = nested[key]
    for key in ("case", "lag", "extra_lag_ms", "shift"):
        if key in expectation and expectation[key] is not None and key not in out:
            out[key] = expectation[key]
    return out


def _is_full_report_mode(
    report: Mapping[str, Any],
    expectation: Mapping[str, Any],
) -> bool:
    explicit = expectation.get("strict_full_report")
    if type(explicit) is bool:
        return explicit
    if expectation.get("expected_status") == "succeeded":
        return True
    for key in _FULL_EXPECTATION_KEYS:
        if expectation.get(key) is not None:
            return True
    for key in _FULL_REPORT_TOP_KEYS:
        if key in report:
            return True
    summary = report.get("summary")
    if isinstance(summary, Mapping) and any(k in summary for k in _FULL_SUMMARY_KEYS):
        return True
    stop_ev = report.get("stop_evidence")
    if isinstance(stop_ev, Mapping) and any(k in stop_ev for k in _FULL_STOP_KEYS):
        return True
    steps = report.get("steps")
    if isinstance(steps, list):
        for st in steps:
            if isinstance(st, Mapping) and any(
                k in st for k in ("episode_id", "start_time_s", "end_time_s")
            ):
                return True
    events = report.get("events")
    if isinstance(events, list):
        for ev in events:
            if isinstance(ev, Mapping) and any(
                k in ev for k in ("request", "episode_id", "skill")
            ):
                return True
    return False


def _validate_step_criteria(
    st: Mapping[str, Any],
    idx: int,
    *,
    canonical_step: Any | None,
    step_evs: list[Mapping[str, Any]],
    det_by_seq: dict[int, Mapping[str, Any]],
    has_detections: bool,
    full_mode: bool,
    failures: list[str],
) -> None:
    skill = st.get("skill")
    crit = st.get("criteria")
    if not isinstance(crit, Mapping):
        failures.append(f"step_{idx}_missing_criteria")
        return

    col = crit.get("collisions_in_step", 0)
    if not _is_strict_int(col) or col != 0:
        failures.append(f"step_{idx}_collision: {col!r}")
    if crit.get("fallen") is not False:
        failures.append(f"step_{idx}_fallen: {crit.get('fallen')!r}")

    if skill == "find":
        if st.get("stop_reason") != "found_3_consecutive_frames":
            failures.append(f"step_{idx}_find_bad_reason: {st.get('stop_reason')!r}")
        if crit.get("localization_succeeded") is not True:
            failures.append(f"step_{idx}_find_localization_not_true")
        max_vx = crit.get("max_abs_vx_cmd")
        if (
            crit.get("in_place_only") is not True
            or not _is_finite_number(max_vx)
            or float(max_vx) != 0.0
        ):
            failures.append(f"step_{idx}_find_not_in_place")
        if crit.get("grounded") is not True:
            failures.append(f"step_{idx}_find_not_grounded")

        req_frames = crit.get("required_consecutive_frames", FIND_REQUIRED_FRAMES)
        if not _is_strict_int(req_frames) or req_frames != FIND_REQUIRED_FRAMES:
            failures.append(
                f"step_{idx}_find_bad_required_frames: {req_frames!r}"
            )
        conf_count = crit.get("confirmed_count")
        if not _is_strict_int(conf_count) or conf_count != FIND_REQUIRED_FRAMES:
            failures.append(f"step_{idx}_find_bad_confirmed_count: {conf_count!r}")

        seqs = crit.get("distinct_capture_seqs")
        valid_seqs = False
        if (
            not isinstance(seqs, list)
            or len(seqs) != FIND_REQUIRED_FRAMES
            or not all(_is_strict_int(s) and s > 0 for s in seqs)
        ):
            failures.append(f"step_{idx}_find_missing_3_distinct_frames: {seqs!r}")
        else:
            strictly_inc = all(a < b for a, b in zip(seqs, seqs[1:]))
            consecutive = all(b == a + 1 for a, b in zip(seqs, seqs[1:]))
            if not strictly_inc:
                failures.append(f"step_{idx}_find_seqs_not_strictly_increasing: {seqs!r}")
            elif not consecutive:
                failures.append(f"step_{idx}_find_seqs_not_consecutive: {seqs!r}")
            else:
                valid_seqs = True
            if crit.get("strictly_increasing_seqs") is not True:
                failures.append(f"step_{idx}_find_strictly_increasing_flag_false")

        max_age = crit.get("max_obs_age_s", DEFAULT_MAX_OBS_AGE_S)
        if not _is_finite_number(max_age) or not (0.0 < float(max_age) <= DEFAULT_MAX_OBS_AGE_S + 1e-6):
            failures.append(f"step_{idx}_find_invalid_max_obs_age: {max_age!r}")
            max_age_f = DEFAULT_MAX_OBS_AGE_S
        else:
            max_age_f = float(max_age)

        det_frames = crit.get("detected_frames")
        valid_frames = False
        if (
            not isinstance(det_frames, list)
            or len(det_frames) != FIND_REQUIRED_FRAMES
            or not all(isinstance(f, Mapping) for f in det_frames)
        ):
            failures.append(f"step_{idx}_find_malformed_detected_frames")
        else:
            frame_seqs = [f.get("capture_seq") for f in det_frames]
            if valid_seqs and frame_seqs != seqs:
                failures.append(
                    f"step_{idx}_find_detected_frames_seq_mismatch: {frame_seqs!r} != {seqs!r}"
                )
            else:
                valid_frames = True

        if not has_detections:
            failures.append(f"step_{idx}_find_missing_detections_evidence")
        elif valid_seqs and valid_frames:
            step_ep = st.get("episode_id") if isinstance(st.get("episode_id"), str) else f"plan_step_{idx}"
            st_start_tick = st.get("start_tick")
            st_end_tick = st.get("end_tick")
            st_t0 = float(st_start_tick) * TICK_DT_S if _is_strict_int(st_start_tick) else None
            st_t1 = float(st_end_tick) * TICK_DT_S if _is_strict_int(st_end_tick) else None
            det_times: list[float] = []

            # Map capture_seq -> first completed event receipt that delivered it
            ev_by_cseq: dict[int, tuple[Mapping[str, Any], Mapping[str, Any]]] = {}
            for ev in step_evs:
                rcpt = ev.get("receipt")
                if not isinstance(rcpt, Mapping):
                    continue
                state = rcpt.get("state")
                if not isinstance(state, Mapping):
                    continue
                obs = state.get("observation")
                if not isinstance(obs, Mapping):
                    continue
                cseq_ev = obs.get("capture_seq")
                if _is_strict_int(cseq_ev) and cseq_ev not in ev_by_cseq:
                    ev_by_cseq[cseq_ev] = (ev, obs)

            for pos_f, frame in enumerate(det_frames, 1):
                cseq = frame.get("capture_seq")
                det = det_by_seq.get(cseq) if _is_strict_int(cseq) else None
                if det is None:
                    failures.append(f"step_{idx}_find_detection_{cseq}_missing")
                    continue
                if det.get("visible") is not True:
                    failures.append(f"step_{idx}_find_detection_{cseq}_not_visible")
                if det.get("episode_id") != step_ep:
                    failures.append(
                        f"step_{idx}_find_detection_{cseq}_episode_mismatch: "
                        f"got {det.get('episode_id')!r}, expected {step_ep!r}"
                    )
                f_obs_id = frame.get("observation_id")
                d_obs_id = det.get("observation_id")
                expected_obs_id = f"s{idx}_f{cseq}"
                if not isinstance(f_obs_id, str) or d_obs_id != f_obs_id:
                    failures.append(
                        f"step_{idx}_find_detection_{cseq}_obs_id_mismatch: "
                        f"det={d_obs_id!r} vs frame={f_obs_id!r}"
                    )
                elif d_obs_id != expected_obs_id:
                    failures.append(
                        f"step_{idx}_find_detection_{cseq}_obs_id_ownership_mismatch: "
                        f"got {d_obs_id!r}, expected {expected_obs_id!r}"
                    )

                det_t = det.get("received_mono_s")
                frame_t = frame.get("sim_time_s")
                if not _is_finite_number(det_t) or not _is_finite_number(frame_t):
                    failures.append(f"step_{idx}_find_detection_{cseq}_invalid_time")
                else:
                    det_tf = float(det_t)
                    frame_tf = float(frame_t)
                    det_times.append(det_tf)
                    if abs(det_tf - frame_tf) > 1e-3:
                        failures.append(
                            f"step_{idx}_find_detection_{cseq}_time_mismatch: "
                            f"det={det_tf} vs frame={frame_tf}"
                        )
                    if st_t0 is not None and st_t1 is not None:
                        if not (st_t0 - 1e-3 <= det_tf <= st_t1 + 1e-3):
                            failures.append(
                                f"step_{idx}_find_detection_{cseq}_time_out_of_step: "
                                f"{det_tf} not in [{st_t0}, {st_t1}]"
                            )

                age = frame.get("age_s")
                if not _is_finite_number(age) or not (0.0 <= float(age) <= max_age_f + 1e-6):
                    failures.append(f"step_{idx}_find_frame_{cseq}_stale_or_invalid_age: {age!r}")

                det_b = det.get("bearing_x")
                det_a = det.get("area_ratio")
                if not _is_finite_number(det_b) or not _is_finite_number(det_a) or float(det_a) <= 0.0:
                    failures.append(f"step_{idx}_find_detection_{cseq}_missing_bbox_metrics")
                else:
                    if _is_finite_number(frame.get("bearing_x")) and abs(float(det_b) - float(frame["bearing_x"])) > 1e-3:
                        failures.append(f"step_{idx}_find_detection_{cseq}_bearing_mismatch")
                    if _is_finite_number(frame.get("area_ratio")) and abs(float(det_a) - float(frame["area_ratio"])) > 1e-3:
                        failures.append(f"step_{idx}_find_detection_{cseq}_area_mismatch")

                # Cross-check frame freshness & visibility against the event receipt that delivered it
                if full_mode and _is_strict_int(cseq):
                    ev_pair = ev_by_cseq.get(cseq)
                    if ev_pair is None:
                        failures.append(f"step_{idx}_find_frame_{cseq}_not_in_step_events")
                    else:
                        ev_rec, ev_obs = ev_pair
                        if ev_obs.get("visible") is not True:
                            failures.append(f"step_{idx}_find_event_obs_{cseq}_not_visible")
                        if ev_obs.get("observation_id") != d_obs_id:
                            failures.append(f"step_{idx}_find_event_obs_{cseq}_id_mismatch")
                        ev_end = ev_rec.get("end")
                        if _is_strict_int(ev_end) and _is_finite_number(det_t):
                            computed_age = float(ev_end) * TICK_DT_S - float(det_t)
                            if not (-1e-3 <= computed_age <= max_age_f + 1e-3):
                                failures.append(
                                    f"step_{idx}_find_frame_{cseq}_event_stale: age={computed_age:.4f}s"
                                )
                            elif _is_finite_number(age) and abs(float(age) - max(0.0, computed_age)) > 0.02 + 1e-3:
                                failures.append(
                                    f"step_{idx}_find_frame_{cseq}_age_mismatch: "
                                    f"recorded={age} vs computed={computed_age:.4f}"
                                )

            if len(det_times) == FIND_REQUIRED_FRAMES:
                if not all(t0 < t1 for t0, t1 in zip(det_times, det_times[1:])):
                    failures.append(f"step_{idx}_find_detection_times_not_increasing: {det_times!r}")

            # Verify matching completed ground event for target ownership & freshness
            if full_mode:
                expected_target = canonical_step.target if canonical_step is not None else st.get("target")
                last_frame = det_frames[-1]
                last_obs_id = last_frame.get("observation_id")
                last_cseq = last_frame.get("capture_seq")
                last_det = det_by_seq.get(last_cseq) if _is_strict_int(last_cseq) else None
                ground_ok = False
                for ev in step_evs:
                    req = ev.get("request")
                    rcpt = ev.get("receipt")
                    if not isinstance(req, Mapping) or not isinstance(rcpt, Mapping):
                        continue
                    if req.get("tool") != "ground":
                        continue
                    req_args = req.get("args")
                    rcpt_res = rcpt.get("result")
                    if not isinstance(req_args, Mapping) or not isinstance(rcpt_res, Mapping):
                        continue
                    rcpt_data = rcpt_res.get("data")
                    if not isinstance(rcpt_data, Mapping):
                        continue
                    if (
                        req_args.get("query") == expected_target
                        and req_args.get("observation_id") == last_obs_id
                        and rcpt_res.get("status") == "completed"
                        and rcpt_data.get("found") is True
                    ):
                        ev_start = ev.get("start")
                        if (
                            _is_strict_int(ev_start)
                            and last_det is not None
                            and _is_finite_number(last_det.get("received_mono_s"))
                        ):
                            g_age = float(ev_start) * TICK_DT_S - float(last_det["received_mono_s"])
                            if not (-1e-3 <= g_age <= max_age_f + 1e-3):
                                failures.append(
                                    f"step_{idx}_find_ground_frame_stale: age={g_age:.4f}s"
                                )
                        ground_ok = True
                        break
                if not ground_ok:
                    failures.append(
                        f"step_{idx}_find_missing_valid_ground_event: "
                        f"target={expected_target!r}, obs_id={last_obs_id!r}"
                    )

    elif skill == "approach":
        if st.get("stop_reason") != "goal_zone_settled":
            failures.append(f"step_{idx}_approach_bad_reason: {st.get('stop_reason')!r}")
        judge = crit.get("judge")
        if not isinstance(judge, Mapping):
            failures.append(f"step_{idx}_approach_missing_judge")
        else:
            if judge.get("end_success") is not True:
                failures.append(f"step_{idx}_judge_end_success_false")
            if judge.get("reason") != "goal_zone_settled":
                failures.append(f"step_{idx}_judge_bad_reason: {judge.get('reason')!r}")
            dist = judge.get("final_distance_m")
            if not _is_finite_number(dist) or not (GOAL_MIN_DIST_M <= float(dist) <= GOAL_MAX_DIST_M):
                failures.append(f"step_{idx}_judge_distance_out_of_zone: {dist!r}")
            vx = judge.get("final_vx_mps")
            wz = judge.get("final_wz_radps")
            if not _is_finite_number(vx) or abs(float(vx)) >= REQUIRED_LINEAR_SPEED_MPS:
                failures.append(f"step_{idx}_judge_vx_too_high: {vx!r}")
            if not _is_finite_number(wz) or abs(float(wz)) >= REQUIRED_ANGULAR_SPEED_RADPS:
                failures.append(f"step_{idx}_judge_wz_too_high: {wz!r}")
            dwell = judge.get("final_dwell_s")
            if not _is_finite_number(dwell) or float(dwell) + 1e-6 < REQUIRED_DWELL_S:
                failures.append(f"step_{idx}_judge_dwell_insufficient: {dwell!r}")
            if judge.get("target_present") is not True:
                failures.append(f"step_{idx}_judge_target_not_present")
            if "samples_recorded" in judge:
                samples = judge.get("samples_recorded")
                if not _is_strict_int(samples) or samples <= 0:
                    failures.append(f"step_{idx}_judge_invalid_samples_recorded: {samples!r}")

    elif skill == "wait":
        if st.get("stop_reason") != "wait_completed":
            failures.append(f"step_{idx}_wait_bad_reason: {st.get('stop_reason')!r}")
        actual_w = crit.get("actual_wait_s")
        target_w = canonical_step.seconds if canonical_step is not None else st.get("seconds")
        crit_target = crit.get("target_seconds")
        if "target_seconds" in crit and (not _is_strict_int(crit_target) or crit_target != target_w):
            failures.append(
                f"step_{idx}_wait_target_seconds_mismatch: got {crit_target!r}, expected {target_w!r}"
            )
        if not _is_finite_number(actual_w) or not _is_strict_int(target_w):
            failures.append(f"step_{idx}_wait_invalid_duration: actual={actual_w!r}, target={target_w!r}")
        else:
            actual_wf = float(actual_w)
            target_wf = float(target_w)
            if actual_wf + 1e-6 < target_wf:
                failures.append(f"step_{idx}_wait_short: {actual_w!r} < {target_w!r}")
            elif abs(actual_wf - target_wf) > TICK_DT_S + 1e-3:
                failures.append(
                    f"step_{idx}_wait_duration_mismatch: actual={actual_w!r} vs plan={target_w!r}"
                )
            dur = st.get("duration_s")
            if _is_finite_number(dur) and abs(float(dur) - target_wf) > TICK_DT_S + 1e-3:
                failures.append(
                    f"step_{idx}_wait_step_duration_mismatch: duration={dur!r} vs plan={target_w!r}"
                )
            st_s = st.get("start_tick")
            st_e = st.get("end_tick")
            if _is_strict_int(st_s) and _is_strict_int(st_e):
                tick_s = (st_e - st_s) * TICK_DT_S
                if abs(tick_s - target_wf) > TICK_DT_S + 1e-3:
                    failures.append(
                        f"step_{idx}_wait_tick_duration_mismatch: ticks_s={tick_s:.4f} vs plan={target_w!r}"
                    )
        if crit.get("all_zero_commands") is not True:
            failures.append(f"step_{idx}_wait_nonzero_commands")
        for cmd_key in ("max_abs_vx_cmd", "max_abs_wz_cmd"):
            if cmd_key in crit:
                cmd_val = crit.get(cmd_key)
                if not _is_finite_number(cmd_val) or float(cmd_val) != 0.0:
                    failures.append(f"step_{idx}_wait_{cmd_key}_nonzero: {cmd_val!r}")
        if not _is_finite_number(crit.get("net_drift_m")) or not _is_finite_number(crit.get("max_drift_m")):
            failures.append(f"step_{idx}_wait_missing_drift")


def evaluate_plan_case(
    report: Mapping[str, Any],
    expectation: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Strictly verify one F8 plan report against per-case expectations.

    Returns ``(passed, failure_reasons)`` without stopping at the first error
    and without raising on missing, empty, or malformed report fields.
    """
    failures: list[str] = []

    if not isinstance(report, Mapping):
        return False, ["report_not_mapping"]
    if not isinstance(expectation, Mapping):
        return False, ["expectation_not_mapping"]

    full_mode = _is_full_report_mode(report, expectation)

    # 1. Plan validation and independent expected-plan comparison
    raw_plan = report.get("plan")
    recorded_plan: SkillPlan | None = None
    if raw_plan is None:
        failures.append("missing_plan")
    elif not isinstance(raw_plan, Mapping):
        failures.append(f"malformed_plan: {type(raw_plan).__name__}")
    else:
        try:
            recorded_plan = validate_skill_plan_dict(raw_plan)
        except (PlanValidationError, UnsupportedPlanError, ValueError, TypeError) as exc:
            failures.append(f"invalid_plan: {exc}")

    expected_plan, exp_plan_err = _resolve_expected_plan(expectation)
    if exp_plan_err is not None:
        failures.append(exp_plan_err)
    if expected_plan is not None and recorded_plan is not None:
        if recorded_plan.to_dict() != expected_plan.to_dict():
            failures.append(
                f"plan_mismatch: recorded_steps={len(recorded_plan.steps)}, "
                f"expected_steps={len(expected_plan.steps)}"
            )
    canonical_plan = expected_plan if expected_plan is not None else recorded_plan

    # 2. Scene validation and expected-scene comparison
    expected_scene = _resolve_expected_scene(expectation)
    scene = report.get("scene")
    if full_mode or expected_scene:
        if scene is None:
            failures.append("missing_scene")
        elif not isinstance(scene, Mapping):
            failures.append(f"malformed_scene: {type(scene).__name__}")
        else:
            sc_case = scene.get("case")
            sc_lag = scene.get("lag")
            sc_lag_ms = scene.get("extra_lag_ms")
            sc_shift = scene.get("shift")
            if type(sc_case) is not str or not sc_case:
                failures.append(f"invalid_scene_case: {sc_case!r}")
            if not _is_strict_int(sc_lag) or sc_lag < 0:
                failures.append(f"invalid_scene_lag: {sc_lag!r}")
            if not _is_strict_int(sc_lag_ms) or sc_lag_ms < 0:
                failures.append(f"invalid_scene_extra_lag_ms: {sc_lag_ms!r}")
            elif _is_strict_int(sc_lag) and sc_lag_ms != sc_lag * 5:
                failures.append(
                    f"scene_lag_ms_inconsistent: lag={sc_lag}, extra_lag_ms={sc_lag_ms}"
                )
            if not _is_finite_number(sc_shift):
                failures.append(f"invalid_scene_shift: {sc_shift!r}")

            if "case" in expected_scene and sc_case != expected_scene["case"]:
                failures.append(
                    f"scene_case_mismatch: got {sc_case!r}, expected {expected_scene['case']!r}"
                )
            if "lag" in expected_scene:
                exp_lag = expected_scene["lag"]
                if not _is_strict_int(sc_lag) or sc_lag != exp_lag:
                    failures.append(
                        f"scene_lag_mismatch: got {sc_lag!r}, expected {exp_lag!r}"
                    )
                exp_lag_ms = expected_scene.get("extra_lag_ms", exp_lag * 5 if _is_strict_int(exp_lag) else None)
                if exp_lag_ms is not None and (not _is_strict_int(sc_lag_ms) or sc_lag_ms != exp_lag_ms):
                    failures.append(
                        f"scene_extra_lag_ms_mismatch: got {sc_lag_ms!r}, expected {exp_lag_ms!r}"
                    )
            elif "extra_lag_ms" in expected_scene:
                exp_lag_ms = expected_scene["extra_lag_ms"]
                if not _is_strict_int(sc_lag_ms) or sc_lag_ms != exp_lag_ms:
                    failures.append(
                        f"scene_extra_lag_ms_mismatch: got {sc_lag_ms!r}, expected {exp_lag_ms!r}"
                    )
            if "shift" in expected_scene:
                exp_shift = expected_scene["shift"]
                if (
                    not _is_finite_number(sc_shift)
                    or not _is_finite_number(exp_shift)
                    or abs(float(sc_shift) - float(exp_shift)) > 1e-6
                ):
                    failures.append(
                        f"scene_shift_mismatch: got {sc_shift!r}, expected {exp_shift!r}"
                    )

    # 3. Summary & safety invariants
    summary = report.get("summary")
    if not isinstance(summary, Mapping):
        failures.append("missing_summary")
        summary = {}

    expected_status = expectation.get("expected_status")
    actual_status = summary.get("status")
    if actual_status != expected_status:
        failures.append(
            f"status_mismatch: got {actual_status!r}, expected {expected_status!r}"
        )

    collisions = summary.get("collisions")
    if not _is_strict_int(collisions) or collisions != 0:
        failures.append(f"nonzero_collisions: {collisions!r}")
    if summary.get("fallen") is not False:
        failures.append(f"robot_fallen: {summary.get('fallen')!r}")

    # 4. Stop evidence & physical settling
    require_settled = bool(expectation.get("require_physical_settled", True))
    stop_ev = report.get("stop_evidence")
    if not isinstance(stop_ev, Mapping):
        failures.append("missing_stop_evidence")
        stop_ev_map: Mapping[str, Any] = {}
    else:
        stop_ev_map = stop_ev
        if stop_ev.get("command_zero") is not True:
            failures.append(f"command_not_zero: {stop_ev.get('command_zero')!r}")
        if stop_ev.get("source_closed") is not True:
            failures.append(f"source_not_closed: {stop_ev.get('source_closed')!r}")
        if stop_ev.get("observer_closed") is not True:
            failures.append(f"observer_not_closed: {stop_ev.get('observer_closed')!r}")

        snap = stop_ev.get("poll_snapshot")
        if not isinstance(snap, Mapping):
            failures.append("missing_poll_snapshot")
        else:
            vx_s, vy_s, wz_s = snap.get("vx"), snap.get("vy"), snap.get("wz")
            if (
                not _is_finite_number(vx_s)
                or not _is_finite_number(vy_s)
                or not _is_finite_number(wz_s)
                or float(vx_s) != 0.0
                or float(vy_s) != 0.0
                or float(wz_s) != 0.0
            ):
                failures.append(
                    f"poll_snapshot_nonzero: vx={vx_s}, vy={vy_s}, wz={wz_s}"
                )

        settle_reason = stop_ev.get("settle_reason")
        phys_settled = stop_ev.get("physical_settled")
        is_unverified_settle = (
            phys_settled is not True
            and isinstance(settle_reason, str)
            and settle_reason in UNVERIFIED_SETTLE_REASONS
        )

        last_cmd = stop_ev.get("last_trace_cmd")
        if not isinstance(last_cmd, Mapping):
            failures.append("missing_last_trace_cmd")
        elif require_settled and not is_unverified_settle:
            l_vx, l_wz = last_cmd.get("vx"), last_cmd.get("wz")
            if (
                not _is_finite_number(l_vx)
                or not _is_finite_number(l_wz)
                or float(l_vx) != 0.0
                or float(l_wz) != 0.0
            ):
                failures.append(
                    f"last_trace_cmd_nonzero: vx={l_vx}, wz={l_wz}"
                )

        if full_mode:
            if "command_zero" in summary and summary.get("command_zero") != stop_ev.get("command_zero"):
                failures.append("summary_stop_command_zero_mismatch")
            if "physical_settled" in summary and summary.get("physical_settled") != phys_settled:
                failures.append("summary_stop_physical_settled_mismatch")
            if "settle_reason" in summary and summary.get("settle_reason") != settle_reason:
                failures.append("summary_stop_settle_reason_mismatch")

        if require_settled:
            if phys_settled is not True:
                if is_unverified_settle:
                    failures.append(
                        f"physical_settle_unverified: reason={settle_reason!r}"
                    )
                else:
                    failures.append(
                        f"physical_not_settled: reason={settle_reason!r}"
                    )
            elif settle_reason != "settled_in_tail":
                failures.append(f"unexpected_settled_reason: {settle_reason!r}")
            if stop_ev.get("tail_all_zero_commands") is not True:
                failures.append("tail_commands_not_all_zero")

            if not is_unverified_settle:
                dwell_s = stop_ev.get("tail_dwell_s")
                if not _is_finite_number(dwell_s) or float(dwell_s) + 1e-6 < REQUIRED_DWELL_S:
                    failures.append(f"tail_dwell_insufficient: {dwell_s!r}")
                spd = stop_ev.get("final_robot_speed")
                if not isinstance(spd, Mapping):
                    failures.append("missing_final_robot_speed")
                else:
                    lin = spd.get("linear_mps")
                    ang = spd.get("angular_radps")
                    if not _is_finite_number(lin) or abs(float(lin)) >= REQUIRED_LINEAR_SPEED_MPS:
                        failures.append(f"final_linear_speed_too_high: {lin!r}")
                    if not _is_finite_number(ang) or abs(float(ang)) >= REQUIRED_ANGULAR_SPEED_RADPS:
                        failures.append(f"final_angular_speed_too_high: {ang!r}")

    # 5. Steps list structure, canonical plan match, ticks/times, call counts
    raw_steps = report.get("steps")
    steps: list[Mapping[str, Any]] = []
    if not isinstance(raw_steps, list):
        failures.append("missing_steps_list")
    elif len(raw_steps) == 0:
        failures.append("empty_steps_list")
    else:
        for pos, item in enumerate(raw_steps, 1):
            if not isinstance(item, Mapping):
                failures.append(f"invalid_step_record_{pos}")
            else:
                steps.append(item)

    if canonical_plan is not None:
        exp_step_count = len(canonical_plan.steps)
        if isinstance(raw_steps, list) and len(raw_steps) != exp_step_count:
            failures.append(
                f"step_count_mismatch: got {len(raw_steps)}, expected {exp_step_count}"
            )
        tot_steps = summary.get("total_steps")
        if not _is_strict_int(tot_steps) or tot_steps != exp_step_count:
            failures.append(
                f"summary_total_steps_mismatch: got {tot_steps!r}, expected {exp_step_count}"
            )

    steps_by_idx: dict[int, Mapping[str, Any]] = {}
    prev_end_tick: int | None = None
    prev_end_time: float | None = None
    skipped_episode_ids: set[str] = set()

    for pos, st in enumerate(steps, 1):
        idx = st.get("step_index")
        if not _is_strict_int(idx) or idx != pos:
            failures.append(f"step_index_mismatch: position={pos}, got={idx!r}")
            idx_key = pos
        else:
            idx_key = idx
            if idx in steps_by_idx:
                failures.append(f"duplicate_step_index: {idx}")
            steps_by_idx[idx] = st

        plan_step = (
            canonical_plan.steps[pos - 1]
            if canonical_plan is not None and pos <= len(canonical_plan.steps)
            else None
        )
        if plan_step is not None:
            if st.get("skill") != plan_step.skill:
                failures.append(
                    f"step_{idx_key}_skill_mismatch: got {st.get('skill')!r}, expected {plan_step.skill!r}"
                )
            if plan_step.skill in ("find", "approach"):
                if st.get("target") != plan_step.target:
                    failures.append(
                        f"step_{idx_key}_target_mismatch: got {st.get('target')!r}, expected {plan_step.target!r}"
                    )
                if st.get("seconds") is not None:
                    failures.append(
                        f"step_{idx_key}_unexpected_seconds: {st.get('seconds')!r}"
                    )
            elif plan_step.skill == "wait":
                if st.get("target") is not None:
                    failures.append(
                        f"step_{idx_key}_unexpected_target: {st.get('target')!r}"
                    )
                if not _is_strict_int(st.get("seconds")) or st.get("seconds") != plan_step.seconds:
                    failures.append(
                        f"step_{idx_key}_seconds_mismatch: got {st.get('seconds')!r}, expected {plan_step.seconds!r}"
                    )

        expected_ep = f"plan_step_{idx_key}"
        if full_mode and st.get("episode_id") != expected_ep:
            failures.append(
                f"step_{idx_key}_episode_id_mismatch: got {st.get('episode_id')!r}, expected {expected_ep!r}"
            )

        s_tick = st.get("start_tick")
        e_tick = st.get("end_tick")
        if not _is_strict_int(s_tick) or not _is_strict_int(e_tick) or s_tick < 0 or e_tick < s_tick:
            failures.append(f"step_{idx_key}_invalid_ticks: {s_tick!r}->{e_tick!r}")
        else:
            if pos == 1 and s_tick != 0:
                failures.append(f"step_1_nonzero_start_tick: {s_tick}")
            if prev_end_tick is not None and s_tick != prev_end_tick:
                failures.append(
                    f"step_{idx_key}_tick_discontinuity: prev_end={prev_end_tick} != start={s_tick}"
                )
            prev_end_tick = e_tick

            dur = st.get("duration_s")
            if not _is_finite_number(dur) or float(dur) < 0.0:
                failures.append(f"step_{idx_key}_invalid_duration: {dur!r}")
            else:
                expected_dur = (e_tick - s_tick) * TICK_DT_S
                if abs(float(dur) - expected_dur) > TICK_DT_S + 1e-3:
                    failures.append(
                        f"step_{idx_key}_duration_tick_mismatch: duration={dur!r} vs ticks_s={expected_dur:.4f}"
                    )

            if full_mode:
                s_time = st.get("start_time_s")
                e_time = st.get("end_time_s")
                if not _is_finite_number(s_time) or not _is_finite_number(e_time) or float(e_time) + 1e-6 < float(s_time):
                    failures.append(f"step_{idx_key}_invalid_times: {s_time!r}->{e_time!r}")
                else:
                    s_tf, e_tf = float(s_time), float(e_time)
                    if abs(s_tf - s_tick * TICK_DT_S) > 1e-3:
                        failures.append(f"step_{idx_key}_start_time_tick_mismatch: {s_tf} vs {s_tick * TICK_DT_S:.4f}")
                    if abs(e_tf - e_tick * TICK_DT_S) > 1e-3:
                        failures.append(f"step_{idx_key}_end_time_tick_mismatch: {e_tf} vs {e_tick * TICK_DT_S:.4f}")
                    if _is_finite_number(dur) and abs((e_tf - s_tf) - float(dur)) > 1e-3:
                        failures.append(f"step_{idx_key}_duration_time_mismatch: {dur} vs {e_tf - s_tf:.4f}")
                    if prev_end_time is not None and abs(s_tf - prev_end_time) > 1e-3:
                        failures.append(
                            f"step_{idx_key}_time_discontinuity: prev_end={prev_end_time} != start={s_tf}"
                        )
                    prev_end_time = e_tf

        # Step call count arithmetic
        att = st.get("attempted_tool_calls")
        comp = st.get("completed_tool_calls")
        intr = st.get("interrupted_tool_calls")
        tc = st.get("tool_calls")
        if (
            not _is_strict_int(att)
            or not _is_strict_int(comp)
            or not _is_strict_int(intr)
            or not _is_strict_int(tc)
            or att < 0
            or comp < 0
            or intr < 0
            or tc < 0
        ):
            failures.append(
                f"step_{idx_key}_invalid_call_counts: tc={tc!r}, att={att!r}, comp={comp!r}, intr={intr!r}"
            )
        else:
            if tc != att:
                failures.append(f"step_{idx_key}_tool_calls_mismatch: tc={tc} != att={att}")
            if att != comp + intr:
                failures.append(
                    f"step_{idx_key}_call_count_sum_mismatch: att={att} != comp={comp} + intr={intr}"
                )
        if full_mode:
            obs_intr = st.get("interrupts")
            if not _is_strict_int(obs_intr) or obs_intr < 0:
                failures.append(f"step_{idx_key}_invalid_observer_interrupts: {obs_intr!r}")
            elif _is_strict_int(comp) and obs_intr > comp:
                failures.append(
                    f"step_{idx_key}_observer_interrupts_exceed_completed: {obs_intr} > {comp}"
                )

        if st.get("status") == "skipped":
            skipped_episode_ids.add(expected_ep)
            for count_key in (
                "tool_calls",
                "attempted_tool_calls",
                "completed_tool_calls",
                "interrupted_tool_calls",
            ):
                val = st.get(count_key, 0)
                if not _is_strict_int(val) or val != 0:
                    failures.append(f"skipped_step_{idx_key}_nonzero_{count_key}: {val!r}")
            if "interrupts" in st and (not _is_strict_int(st["interrupts"]) or st["interrupts"] != 0):
                failures.append(f"skipped_step_{idx_key}_nonzero_interrupts: {st['interrupts']!r}")
            if not _is_finite_number(st.get("duration_s")) or float(st["duration_s"]) != 0.0:
                failures.append(f"skipped_step_{idx_key}_nonzero_duration: {st.get('duration_s')!r}")
            if not (_is_strict_int(s_tick) and _is_strict_int(e_tick) and s_tick == e_tick):
                failures.append(f"skipped_step_{idx_key}_tick_advanced: {s_tick}->{e_tick}")

    # 6. Events validation (presence, ownership, action_ids, tick continuity, counts, receipts)
    raw_events = report.get("events")
    has_events = isinstance(raw_events, list)
    events_by_step: dict[int, list[Mapping[str, Any]]] = {}
    if not has_events:
        failures.append("missing_events" if raw_events is None else f"malformed_events: {type(raw_events).__name__}")
    else:
        seen_action_ids: set[str] = set()
        last_ev_step_idx = 0
        per_step_counter: dict[int, int] = {}

        for ev_i, ev in enumerate(raw_events):
            if not isinstance(ev, Mapping):
                failures.append(f"malformed_event_{ev_i}")
                continue
            ev_step = ev.get("step_index")
            if not _is_strict_int(ev_step) or ev_step not in steps_by_idx:
                failures.append(f"event_{ev_i}_invalid_step_index: {ev_step!r}")
                continue
            if ev_step < last_ev_step_idx:
                failures.append(
                    f"event_{ev_i}_step_order_violation: step {ev_step} after step {last_ev_step_idx}"
                )
            last_ev_step_idx = ev_step
            events_by_step.setdefault(ev_step, []).append(ev)
            per_step_counter[ev_step] = per_step_counter.get(ev_step, 0) + 1
            step_ev_pos = per_step_counter[ev_step]
            st = steps_by_idx[ev_step]

            ev_s = ev.get("start")
            ev_e = ev.get("end")
            if not _is_strict_int(ev_s) or not _is_strict_int(ev_e) or ev_s < 0 or ev_e < ev_s:
                failures.append(f"event_{ev_i}_invalid_ticks: {ev_s!r}->{ev_e!r}")
            else:
                st_s = st.get("start_tick")
                st_e = st.get("end_tick")
                if _is_strict_int(st_s) and _is_strict_int(st_e):
                    if ev_s < st_s or ev_e > st_e:
                        failures.append(
                            f"event_{ev_i}_ticks_out_of_step_{ev_step}_bounds: "
                            f"{ev_s}->{ev_e} outside {st_s}->{st_e}"
                        )

            ev_status = ev.get("event_status")
            rcpt = ev.get("receipt")
            if ev_status == "completed":
                if not isinstance(rcpt, Mapping):
                    failures.append(f"event_{ev_i}_completed_missing_receipt")
            elif ev_status in ("cancelled", "aborted_exception"):
                if rcpt is not None:
                    failures.append(f"event_{ev_i}_{ev_status}_fabricated_receipt")
            elif full_mode or ev_status is not None:
                failures.append(f"event_{ev_i}_invalid_status: {ev_status!r}")

            if full_mode:
                expected_ep = f"plan_step_{ev_step}"
                if ev.get("episode_id") != expected_ep:
                    failures.append(
                        f"event_{ev_i}_episode_id_mismatch: got {ev.get('episode_id')!r}, expected {expected_ep!r}"
                    )
                if ev.get("skill") != st.get("skill"):
                    failures.append(
                        f"event_{ev_i}_skill_mismatch: got {ev.get('skill')!r}, expected {st.get('skill')!r}"
                    )
                if ev.get("target") != st.get("target"):
                    failures.append(
                        f"event_{ev_i}_target_mismatch: got {ev.get('target')!r}, expected {st.get('target')!r}"
                    )
                if st.get("skill") in ("find", "approach") and ev.get("color") != st.get("target"):
                    failures.append(
                        f"event_{ev_i}_color_mismatch: got {ev.get('color')!r}, expected {st.get('target')!r}"
                    )

                req = ev.get("request")
                if not isinstance(req, Mapping):
                    failures.append(f"event_{ev_i}_missing_request")
                else:
                    aid = req.get("action_id")
                    req_seq = req.get("seq")
                    req_tool = req.get("tool")
                    if type(aid) is not str or not aid:
                        failures.append(f"event_{ev_i}_missing_action_id")
                    else:
                        if aid in seen_action_ids:
                            failures.append(f"duplicate_action_id: {aid!r}")
                        seen_action_ids.add(aid)
                        expected_aid = f"s{ev_step}_r{step_ev_pos}"
                        if aid != expected_aid:
                            failures.append(
                                f"event_{ev_i}_action_id_mismatch: got {aid!r}, expected {expected_aid!r}"
                            )
                    if not _is_strict_int(req_seq) or req_seq != step_ev_pos:
                        failures.append(
                            f"event_{ev_i}_seq_mismatch: got {req_seq!r}, expected {step_ev_pos}"
                        )
                    if req.get("episode_id") != expected_ep:
                        failures.append(
                            f"event_{ev_i}_request_episode_id_mismatch: got {req.get('episode_id')!r}"
                        )
                    if type(req_tool) is not str or not req_tool:
                        failures.append(f"event_{ev_i}_missing_tool")
                    else:
                        if st.get("skill") == "find" and req_tool == "move":
                            req_args = req.get("args")
                            if (
                                not isinstance(req_args, Mapping)
                                or not _is_finite_number(req_args.get("vx"))
                                or float(req_args["vx"]) != 0.0
                            ):
                                failures.append(f"event_{ev_i}_find_move_nonzero_vx")
                        elif st.get("skill") == "wait" and req_tool not in ("stop", "observe"):
                            failures.append(f"event_{ev_i}_wait_disallowed_tool: {req_tool!r}")

                    if isinstance(rcpt, Mapping):
                        if rcpt.get("action_id") != aid:
                            failures.append(f"event_{ev_i}_receipt_action_id_mismatch")
                        if rcpt.get("seq") != req_seq:
                            failures.append(f"event_{ev_i}_receipt_seq_mismatch")
                        if rcpt.get("episode_id") != expected_ep:
                            failures.append(f"event_{ev_i}_receipt_episode_id_mismatch")
                        if rcpt.get("tool") != req_tool:
                            failures.append(f"event_{ev_i}_receipt_tool_mismatch")
                        rcpt_res = rcpt.get("result")
                        if not isinstance(rcpt_res, Mapping) or rcpt_res.get("status") not in (
                            "completed",
                            "interrupted",
                            "rejected",
                        ):
                            failures.append(f"event_{ev_i}_invalid_receipt_result")

        # Per-step event reconciliation
        for idx, st in sorted(steps_by_idx.items()):
            s_evs = events_by_step.get(idx, [])
            if st.get("status") == "skipped":
                if s_evs:
                    failures.append(f"skipped_step_{idx}_has_events: count={len(s_evs)}")
                continue

            att = st.get("attempted_tool_calls", 0)
            st_s = st.get("start_tick")
            st_e = st.get("end_tick")
            if (
                (_is_strict_int(att) and att > 0)
                or (_is_strict_int(st_s) and _is_strict_int(st_e) and st_e > st_s)
            ) and not s_evs:
                failures.append(f"step_{idx}_missing_events")

            if s_evs:
                if _is_strict_int(st_e) and s_evs[-1].get("end") != st_e:
                    if st.get("status") == "cancelled":
                        failures.append(
                            f"cancel_step_{idx}_end_tick_gap: event_end={s_evs[-1].get('end')} vs step_end={st_e}"
                        )
                    else:
                        failures.append(
                            f"step_{idx}_last_event_end_tick_mismatch: event_end={s_evs[-1].get('end')} vs step_end={st_e}"
                        )
                if full_mode:
                    if _is_strict_int(st_s) and s_evs[0].get("start") != st_s:
                        failures.append(
                            f"step_{idx}_first_event_start_tick_mismatch: event_start={s_evs[0].get('start')} vs step_start={st_s}"
                        )
                    for j in range(1, len(s_evs)):
                        prev_e = s_evs[j - 1].get("end")
                        curr_s = s_evs[j].get("start")
                        if _is_strict_int(prev_e) and _is_strict_int(curr_s) and curr_s != prev_e:
                            failures.append(
                                f"step_{idx}_event_tick_discontinuity: ev[{j - 1}].end={prev_e} != ev[{j}].start={curr_s}"
                            )
                    for j in range(len(s_evs) - 1):
                        if s_evs[j].get("receipt") is None:
                            failures.append(f"step_{idx}_non_final_event_{j}_missing_receipt")

            if full_mode:
                ev_att = len(s_evs)
                ev_comp = sum(1 for e in s_evs if isinstance(e.get("receipt"), Mapping))
                ev_intr = ev_att - ev_comp
                ev_obs_intr = sum(
                    1
                    for e in s_evs
                    if isinstance(e.get("receipt"), Mapping)
                    and isinstance(e["receipt"].get("result"), Mapping)
                    and e["receipt"]["result"].get("status") == "interrupted"
                )
                if _is_strict_int(st.get("attempted_tool_calls")) and ev_att != st["attempted_tool_calls"]:
                    failures.append(
                        f"step_{idx}_attempted_events_mismatch: events={ev_att} != step={st['attempted_tool_calls']}"
                    )
                if _is_strict_int(st.get("completed_tool_calls")) and ev_comp != st["completed_tool_calls"]:
                    failures.append(
                        f"step_{idx}_completed_events_mismatch: events={ev_comp} != step={st['completed_tool_calls']}"
                    )
                if _is_strict_int(st.get("interrupted_tool_calls")) and ev_intr != st["interrupted_tool_calls"]:
                    failures.append(
                        f"step_{idx}_interrupted_events_mismatch: events={ev_intr} != step={st['interrupted_tool_calls']}"
                    )
                if _is_strict_int(st.get("interrupts")) and ev_obs_intr != st["interrupts"]:
                    failures.append(
                        f"step_{idx}_observer_interrupts_events_mismatch: events={ev_obs_intr} != step={st['interrupts']}"
                    )

        # Summary-level event/call reconciliation in full mode
        if full_mode:
            valid_evs = [e for e in raw_events if isinstance(e, Mapping)]
            tot_att = len(valid_evs)
            tot_comp = sum(1 for e in valid_evs if isinstance(e.get("receipt"), Mapping))
            tot_intr = tot_att - tot_comp
            tot_obs_intr = sum(
                1
                for e in valid_evs
                if isinstance(e.get("receipt"), Mapping)
                and isinstance(e["receipt"].get("result"), Mapping)
                and e["receipt"]["result"].get("status") == "interrupted"
            )
            for s_key, expected_val in (
                ("tool_calls", tot_att),
                ("attempted_tool_calls", tot_att),
                ("completed_tool_calls", tot_comp),
                ("interrupted_tool_calls", tot_intr),
                ("interrupts", tot_obs_intr),
            ):
                got_val = summary.get(s_key)
                if not _is_strict_int(got_val) or got_val != expected_val:
                    failures.append(
                        f"summary_{s_key}_mismatch: got {got_val!r}, expected {expected_val}"
                    )

            step_att_sum = sum(st["attempted_tool_calls"] for st in steps if _is_strict_int(st.get("attempted_tool_calls")))
            if step_att_sum != tot_att:
                failures.append(
                    f"steps_events_total_mismatch: sum_steps={step_att_sum} != events={tot_att}"
                )

    # 7. Tail-settle and summary tick/time reconciliation (full mode)
    if full_mode and steps and stop_ev_map:
        last_step_end = steps[-1].get("end_tick")
        sum_task_end = summary.get("task_end_tick")
        sum_total_ticks = summary.get("total_ticks")
        se_task_end = stop_ev_map.get("task_end_tick")
        se_tail_start = stop_ev_map.get("tail_start_tick")
        se_tail_end = stop_ev_map.get("tail_end_tick")

        if not _is_strict_int(sum_task_end) or (
            _is_strict_int(last_step_end) and sum_task_end != last_step_end
        ):
            failures.append(
                f"summary_task_end_tick_mismatch: summary={sum_task_end!r} vs last_step={last_step_end!r}"
            )
        if not _is_strict_int(se_task_end) or (
            _is_strict_int(sum_task_end) and se_task_end != sum_task_end
        ):
            failures.append(
                f"stop_evidence_task_end_tick_mismatch: stop={se_task_end!r} vs summary={sum_task_end!r}"
            )
        if not _is_strict_int(se_tail_start) or (
            _is_strict_int(sum_task_end) and se_tail_start != sum_task_end
        ):
            failures.append(
                f"tail_start_tick_mismatch: tail_start={se_tail_start!r} vs task_end={sum_task_end!r}"
            )
        if not _is_strict_int(se_tail_end) or not _is_strict_int(sum_total_ticks):
            failures.append(
                f"invalid_tail_or_total_ticks: tail_end={se_tail_end!r}, total={sum_total_ticks!r}"
            )
        else:
            if se_tail_end != sum_total_ticks:
                failures.append(
                    f"tail_end_total_ticks_mismatch: tail_end={se_tail_end} != total={sum_total_ticks}"
                )
            if _is_strict_int(se_tail_start) and se_tail_end < se_tail_start:
                failures.append(
                    f"tail_ticks_inverted: {se_tail_start}->{se_tail_end}"
                )
            if (
                stop_ev_map.get("physical_settled") is True
                and _is_strict_int(se_tail_start)
                and se_tail_end <= se_tail_start
            ):
                failures.append(
                    f"settled_without_tail_ticks: {se_tail_start}->{se_tail_end}"
                )

        t_task = summary.get("task_elapsed_s")
        t_settle = summary.get("settle_elapsed_s")
        t_total = summary.get("total_elapsed_s")
        if _is_finite_number(t_task) and _is_finite_number(t_settle) and _is_finite_number(t_total):
            if abs((float(t_task) + float(t_settle)) - float(t_total)) > 1e-3:
                failures.append(
                    f"elapsed_time_sum_mismatch: task={t_task} + settle={t_settle} != total={t_total}"
                )
            if _is_strict_int(sum_task_end) and abs(float(t_task) - sum_task_end * TICK_DT_S) > 1e-3:
                failures.append(
                    f"task_elapsed_tick_mismatch: {t_task} vs {sum_task_end * TICK_DT_S:.4f}"
                )
            if _is_strict_int(sum_total_ticks) and abs(float(t_total) - sum_total_ticks * TICK_DT_S) > 1e-3:
                failures.append(
                    f"total_elapsed_tick_mismatch: {t_total} vs {sum_total_ticks * TICK_DT_S:.4f}"
                )
            se_settle = stop_ev_map.get("settle_elapsed_s")
            if _is_finite_number(se_settle) and abs(float(se_settle) - float(t_settle)) > 1e-3:
                failures.append(
                    f"stop_evidence_settle_elapsed_mismatch: {se_settle} vs {t_settle}"
                )
        else:
            failures.append(
                f"missing_or_invalid_elapsed_times: task={t_task!r}, settle={t_settle!r}, total={t_total!r}"
            )

    # 8. Detections validation (required in full mode or when any find step exists)
    raw_detections = report.get("detections")
    has_detections = isinstance(raw_detections, list)
    det_by_seq: dict[int, Mapping[str, Any]] = {}
    any_find_step = any(st.get("skill") == "find" for st in steps)
    if full_mode or any_find_step:
        if not has_detections:
            failures.append(
                "missing_detections" if raw_detections is None else f"malformed_detections: {type(raw_detections).__name__}"
            )
        else:
            any_tick_advanced = any(
                _is_strict_int(st.get("start_tick"))
                and _is_strict_int(st.get("end_tick"))
                and st["end_tick"] > st["start_tick"]
                for st in steps
            )
            if any_tick_advanced and len(raw_detections) == 0:
                failures.append("empty_detections")

            prev_det_seq = 0
            prev_det_time: float | None = None
            for d_i, det in enumerate(raw_detections):
                if not isinstance(det, Mapping):
                    failures.append(f"malformed_detection_{d_i}")
                    continue
                d_seq = det.get("capture_seq")
                if not _is_strict_int(d_seq) or d_seq <= 0:
                    failures.append(f"detection_{d_i}_invalid_capture_seq: {d_seq!r}")
                else:
                    if d_seq in det_by_seq:
                        failures.append(f"duplicate_detection_capture_seq: {d_seq}")
                    elif d_seq <= prev_det_seq:
                        failures.append(
                            f"detection_{d_i}_capture_seq_not_increasing: {d_seq} <= {prev_det_seq}"
                        )
                    det_by_seq[d_seq] = det
                    prev_det_seq = d_seq

                d_ep = det.get("episode_id")
                if type(d_ep) is not str or not d_ep:
                    failures.append(f"detection_{d_i}_invalid_episode_id: {d_ep!r}")
                elif d_ep in skipped_episode_ids:
                    failures.append(f"skipped_step_has_detection: ep={d_ep!r}, seq={d_seq!r}")

                d_t = det.get("received_mono_s")
                if not _is_finite_number(d_t) or float(d_t) < 0.0:
                    failures.append(f"detection_{d_i}_invalid_received_mono_s: {d_t!r}")
                else:
                    d_tf = float(d_t)
                    if prev_det_time is not None and d_tf + 1e-6 < prev_det_time:
                        failures.append(
                            f"detection_{d_i}_time_regressed: {d_tf} < {prev_det_time}"
                        )
                    prev_det_time = d_tf

                if type(det.get("visible")) is not bool:
                    failures.append(f"detection_{d_i}_invalid_visible: {det.get('visible')!r}")

    # 9. Summary completed/skipped consistency
    actual_completed_steps = sum(1 for st in steps if st.get("status") == "succeeded")
    actual_skipped_steps = [
        st.get("step_index") for st in steps if st.get("status") == "skipped"
    ]
    if "completed_steps" in summary and summary.get("completed_steps") != actual_completed_steps:
        failures.append(
            f"summary_completed_steps_mismatch: got {summary.get('completed_steps')!r}, actual {actual_completed_steps}"
        )
    if "skipped_steps" in summary and summary.get("skipped_steps") != actual_skipped_steps:
        failures.append(
            f"summary_skipped_steps_mismatch: got {summary.get('skipped_steps')!r}, actual {actual_skipped_steps!r}"
        )

    # 10. Status-specific deep checks
    if expected_status == "succeeded":
        if summary.get("success") is not True:
            failures.append("summary_success_not_true")
        if summary.get("failed_stopped") is True:
            failures.append("summary_failed_stopped_true_on_succeeded")
        if summary.get("cancelled") is True:
            failures.append("summary_cancelled_true_on_succeeded")
        if summary.get("stop_reason") != "plan_completed":
            failures.append(
                f"unexpected_stop_reason: {summary.get('stop_reason')!r}"
            )
        if summary.get("completed_steps") != summary.get("total_steps"):
            failures.append(
                f"incomplete_steps: {summary.get('completed_steps')}/{summary.get('total_steps')}"
            )
        if summary.get("skipped_steps"):
            failures.append(f"unexpected_skipped_steps: {summary.get('skipped_steps')!r}")
        if _is_strict_int(summary.get("interrupted_tool_calls")) and summary["interrupted_tool_calls"] != 0:
            failures.append(
                f"succeeded_has_interrupted_tool_calls: {summary['interrupted_tool_calls']}"
            )
        for pos, st in enumerate(steps, 1):
            idx = st.get("step_index", pos)
            if st.get("status") != "succeeded":
                failures.append(f"step_{idx}_not_succeeded: {st.get('status')!r}")
                continue
            if _is_strict_int(st.get("interrupted_tool_calls")) and st["interrupted_tool_calls"] != 0:
                failures.append(f"step_{idx}_succeeded_has_interrupted_calls: {st['interrupted_tool_calls']}")
            plan_step = (
                canonical_plan.steps[pos - 1]
                if canonical_plan is not None and pos <= len(canonical_plan.steps)
                else None
            )
            _validate_step_criteria(
                st,
                idx if _is_strict_int(idx) else pos,
                canonical_step=plan_step,
                step_evs=events_by_step.get(idx, []) if _is_strict_int(idx) else [],
                det_by_seq=det_by_seq,
                has_detections=has_detections,
                full_mode=full_mode,
                failures=failures,
            )

    elif expected_status == "failed_stopped":
        if summary.get("failed_stopped") is not True or summary.get("success") is not False:
            failures.append("summary_failed_stopped_flags_invalid")
        if summary.get("cancelled") is True:
            failures.append("summary_cancelled_true_on_failed_stopped")
        exp_step = expectation.get("expected_failed_step_index")
        exp_reason = expectation.get("expected_step_stop_reason")
        target_failed_idx = exp_step if _is_strict_int(exp_step) else summary.get("failed_step_index")
        if exp_step is not None:
            if summary.get("failed_step_index") != exp_step:
                failures.append(
                    f"failed_step_index_mismatch: got {summary.get('failed_step_index')!r}, expected {exp_step!r}"
                )
            st = steps_by_idx.get(exp_step)
            if st is None:
                failures.append(f"missing_failed_step_{exp_step}")
            else:
                if st.get("status") != "failed":
                    failures.append(f"step_{exp_step}_status_not_failed: {st.get('status')!r}")
                if exp_reason is not None and st.get("stop_reason") != exp_reason:
                    failures.append(
                        f"step_{exp_step}_stop_reason_mismatch: got {st.get('stop_reason')!r}, expected {exp_reason!r}"
                    )
                if exp_reason == "target_lost":
                    crit = st.get("criteria")
                    judge = crit.get("judge") if isinstance(crit, Mapping) else None
                    if not isinstance(judge, Mapping) or judge.get("target_present") is not False:
                        failures.append(f"step_{exp_step}_lost_judge_target_still_present")
        if _is_strict_int(target_failed_idx):
            for pos, st in enumerate(steps, 1):
                s_idx = st.get("step_index")
                if not _is_strict_int(s_idx):
                    continue
                if s_idx < target_failed_idx:
                    if st.get("status") != "succeeded":
                        failures.append(f"step_{s_idx}_before_failure_not_succeeded: {st.get('status')!r}")
                    else:
                        plan_step = (
                            canonical_plan.steps[pos - 1]
                            if canonical_plan is not None and pos <= len(canonical_plan.steps)
                            else None
                        )
                        _validate_step_criteria(
                            st,
                            s_idx,
                            canonical_step=plan_step,
                            step_evs=events_by_step.get(s_idx, []),
                            det_by_seq=det_by_seq,
                            has_detections=has_detections,
                            full_mode=full_mode,
                            failures=failures,
                        )
                elif s_idx > target_failed_idx and st.get("status") != "skipped":
                    failures.append(f"step_{s_idx}_after_failure_not_skipped: {st.get('status')!r}")
        exp_skipped = expectation.get("expected_skipped_steps")
        if isinstance(exp_skipped, (list, tuple)):
            if summary.get("skipped_steps") != list(exp_skipped):
                failures.append(
                    f"skipped_steps_mismatch: got {summary.get('skipped_steps')!r}, expected {list(exp_skipped)!r}"
                )
            for s_idx in exp_skipped:
                st = steps_by_idx.get(s_idx)
                if st is None or st.get("status") != "skipped":
                    failures.append(f"expected_step_{s_idx}_skipped")
        elif exp_skipped is not None:
            failures.append(f"malformed_expected_skipped_steps: {exp_skipped!r}")

    elif expected_status == "cancelled":
        if summary.get("cancelled") is not True or summary.get("success") is not False:
            failures.append("summary_cancelled_flags_invalid")
        if summary.get("failed_stopped") is True:
            failures.append("summary_failed_stopped_true_on_cancelled")
        if summary.get("stop_reason") != "cancelled":
            failures.append(
                f"cancel_stop_reason_mismatch: got {summary.get('stop_reason')!r}"
            )
        exp_step = expectation.get("expected_cancel_step_index")
        exp_skill = expectation.get("expected_cancel_skill")
        cancelled_steps = [st for st in steps if st.get("status") == "cancelled"]
        target_cancel_idx = (
            exp_step
            if _is_strict_int(exp_step)
            else (cancelled_steps[0].get("step_index") if len(cancelled_steps) == 1 else None)
        )
        if not _is_strict_int(target_cancel_idx):
            failures.append("missing_cancelled_step")
        else:
            st = steps_by_idx.get(target_cancel_idx)
            if st is None:
                failures.append(f"missing_cancelled_step_{target_cancel_idx}")
            else:
                if st.get("status") != "cancelled":
                    failures.append(
                        f"step_{target_cancel_idx}_not_cancelled: got {st.get('status')!r}"
                    )
                if exp_skill is not None and st.get("skill") != exp_skill:
                    failures.append(
                        f"cancel_step_{target_cancel_idx}_skill_mismatch: got {st.get('skill')!r}, expected {exp_skill!r}"
                    )
                if st.get("stop_reason") != "cancelled":
                    failures.append(
                        f"cancel_step_{target_cancel_idx}_reason_mismatch: {st.get('stop_reason')!r}"
                    )
                if not _is_strict_int(st.get("interrupted_tool_calls")) or st["interrupted_tool_calls"] < 1:
                    failures.append(
                        f"cancel_step_{target_cancel_idx}_missing_interrupted_call_count: {st.get('interrupted_tool_calls')!r}"
                    )
                if has_events:
                    step_evs = events_by_step.get(target_cancel_idx, [])
                    if not step_evs:
                        failures.append(f"cancel_step_{target_cancel_idx}_missing_events")
                    else:
                        last_ev = step_evs[-1]
                        if last_ev.get("event_status") != "cancelled":
                            failures.append(
                                f"cancel_step_{target_cancel_idx}_last_event_not_cancelled: {last_ev.get('event_status')!r}"
                            )
                        if last_ev.get("receipt") is not None:
                            failures.append(f"cancel_step_{target_cancel_idx}_fabricated_receipt")
                        if full_mode and last_ev.get("interrupted_by") != "Cancelled":
                            failures.append(
                                f"cancel_step_{target_cancel_idx}_bad_interrupted_by: {last_ev.get('interrupted_by')!r}"
                            )
                        # Note: end_tick gap already checked in per-step event reconciliation
            for pos, st_i in enumerate(steps, 1):
                s_idx = st_i.get("step_index")
                if not _is_strict_int(s_idx):
                    continue
                if s_idx < target_cancel_idx:
                    if st_i.get("status") != "succeeded":
                        failures.append(f"step_{s_idx}_before_cancel_not_succeeded: {st_i.get('status')!r}")
                    else:
                        plan_step = (
                            canonical_plan.steps[pos - 1]
                            if canonical_plan is not None and pos <= len(canonical_plan.steps)
                            else None
                        )
                        _validate_step_criteria(
                            st_i,
                            s_idx,
                            canonical_step=plan_step,
                            step_evs=events_by_step.get(s_idx, []),
                            det_by_seq=det_by_seq,
                            has_detections=has_detections,
                            full_mode=full_mode,
                            failures=failures,
                        )
                elif s_idx > target_cancel_idx and st_i.get("status") != "skipped":
                    failures.append(f"step_{s_idx}_after_cancel_not_skipped: {st_i.get('status')!r}")

        exp_skipped = expectation.get("expected_skipped_steps")
        if isinstance(exp_skipped, (list, tuple)):
            if summary.get("skipped_steps") != list(exp_skipped):
                failures.append(
                    f"skipped_steps_mismatch: got {summary.get('skipped_steps')!r}, expected {list(exp_skipped)!r}"
                )
            for s_idx in exp_skipped:
                st = steps_by_idx.get(s_idx)
                if st is None or st.get("status") != "skipped":
                    failures.append(f"expected_step_{s_idx}_skipped")
        elif exp_skipped is not None:
            failures.append(f"malformed_expected_skipped_steps: {exp_skipped!r}")
    else:
        failures.append(f"unsupported_expected_status: {expected_status!r}")

    return len(failures) == 0, failures


def classify_plan_verification(
    report: Mapping[str, Any],
    expectation: Mapping[str, Any],
) -> dict[str, Any]:
    """Run ``evaluate_plan_case`` and classify overall pass vs unverified vs failed.

    Preserves task/skill completion semantics (``task_status`` / ``task_succeeded``)
    while separately surfacing ``overall_passed``, ``verification_status``
    (``"passed"`` | ``"unverified"`` | ``"failed"``), ``settle_status``, and a
    non-zero CLI exit code whenever overall verification does not pass.
    """
    passed, failures = evaluate_plan_case(report, expectation)
    summary = report.get("summary") if isinstance(report, Mapping) else None
    summary_map = summary if isinstance(summary, Mapping) else {}
    stop_ev = report.get("stop_evidence") if isinstance(report, Mapping) else None
    stop_map = stop_ev if isinstance(stop_ev, Mapping) else {}

    task_status = summary_map.get("status")
    task_succeeded = bool(task_status == "succeeded" and summary_map.get("success") is True)
    phys_settled = stop_map.get("physical_settled")
    settle_reason = stop_map.get("settle_reason")

    if phys_settled is True:
        settle_status = "settled"
    elif isinstance(settle_reason, str) and settle_reason in UNVERIFIED_SETTLE_REASONS:
        settle_status = "unverified"
    else:
        settle_status = "failed"

    if passed:
        verification_status = "passed"
        exit_code = CLI_EXIT_PASS
    elif failures and all(f.startswith("physical_settle_unverified:") for f in failures):
        verification_status = "unverified"
        exit_code = CLI_EXIT_UNVERIFIED
    else:
        verification_status = "failed"
        exit_code = CLI_EXIT_FAIL

    return {
        "task_status": task_status,
        "task_succeeded": task_succeeded,
        "overall_passed": passed,
        "verification_status": verification_status,
        "settle_status": settle_status,
        "settle_reason": settle_reason,
        "failures": failures,
        "exit_code": exit_code,
    }


__all__ = [
    "CLI_EXIT_FAIL",
    "CLI_EXIT_OVERWRITE",
    "CLI_EXIT_PASS",
    "CLI_EXIT_PLAN_INVALID",
    "CLI_EXIT_UNVERIFIED",
    "DEFAULT_MAX_OBS_AGE_S",
    "FIND_REQUIRED_FRAMES",
    "GOAL_MAX_DIST_M",
    "GOAL_MIN_DIST_M",
    "REQUIRED_ANGULAR_SPEED_RADPS",
    "REQUIRED_DWELL_S",
    "REQUIRED_LINEAR_SPEED_MPS",
    "TICK_DT_S",
    "UNVERIFIED_SETTLE_REASONS",
    "classify_plan_verification",
    "evaluate_plan_case",
]
