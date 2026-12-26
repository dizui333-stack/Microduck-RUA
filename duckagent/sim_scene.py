"""MuJoCo CPU scene assembler for Microduck-S288 Sim2Sim (Phase F1).

Loads the read-only upstream MJCF in memory via ``mujoco.MjSpec``, applies
training-matched solver options, flat ground plane, foot collision settings,
and ``S288BamM1Actuator.edit_spec`` pure-torque motor rewrites without modifying
any files under ``microduck-s288/``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np

from duckagent.check_sim import (
    BASELINE_FIXTURE_PATH,
    EXPECTED_POLICY_JOINT_ORDER,
    EXPECTED_STAND_HOME,
    FIT_PARAMS_PATH,
    MANIFEST_PATH,
    MJCF_PATH,
)

# Full-precision training HOME angles (S288_HOME_FRAME == S288_STAND_MODEL_POSITIONS).
S288_HOME_FRAME: dict[str, float] = dict(EXPECTED_STAND_HOME)
POLICY_JOINT_ORDER: tuple[str, ...] = EXPECTED_POLICY_JOINT_ORDER
FREE_JOINT_NAME = "trunk_base_freejoint"
TRUNK_BODY_NAME = "trunk_base"
TERRAIN_GEOM_NAME = "terrain"
LEFT_FOOT_GEOM_NAME = "left_foot_collision"
RIGHT_FOOT_GEOM_NAME = "right_foot_collision"
FOOT_GEOM_NAMES: tuple[str, str] = (LEFT_FOOT_GEOM_NAME, RIGHT_FOOT_GEOM_NAME)

# Training physics & actuator constants matching velocity_baseline.json and microduck_constants.py.
TRAINING_TIMESTEP_S = 0.005
TRAINING_DECIMATION = 4
TRAINING_CONTROL_DT_S = TRAINING_TIMESTEP_S * TRAINING_DECIMATION  # 0.020 s (50 Hz)
DEFAULT_OUTPUT_TORQUE_LIMIT_NM = 0.6
DEFAULT_BASE_INIT_POS = (0.0, 0.0, 0.12)
DEFAULT_BASE_INIT_QUAT = (1.0, 0.0, 0.0, 0.0)
FOOT_CONDIM = 3
FOOT_PRIORITY = 1
FOOT_FRICTION = (1.0, 0.005, 0.0001)
TERRAIN_CONDIM = 3
TERRAIN_PRIORITY = 0
TERRAIN_FRICTION = (1.0, 0.005, 0.0001)
TERRAIN_CONTYPE = 1
TERRAIN_CONAFFINITY = 1
FOOT_CONTYPE = 1
FOOT_CONAFFINITY = 1
TERRAIN_SIZE = (0.0, 0.0, 0.05)

# Mapping from velocity_baseline.json string names to MuJoCo enums.
_INTEGRATOR_MAP = {
    "euler": mujoco.mjtIntegrator.mjINT_EULER,
    "rk4": mujoco.mjtIntegrator.mjINT_RK4,
    "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
}
_SOLVER_MAP = {
    "pgs": mujoco.mjtSolver.mjSOL_PGS,
    "cg": mujoco.mjtSolver.mjSOL_CG,
    "newton": mujoco.mjtSolver.mjSOL_NEWTON,
}
_CONE_MAP = {
    "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
    "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
}
_JACOBIAN_MAP = {
    "dense": mujoco.mjtJacobian.mjJAC_DENSE,
    "sparse": mujoco.mjtJacobian.mjJAC_SPARSE,
    "auto": mujoco.mjtJacobian.mjJAC_AUTO,
}

_INTEGRATOR_NAME = {int(v): k for k, v in _INTEGRATOR_MAP.items()}
_SOLVER_NAME = {int(v): k for k, v in _SOLVER_MAP.items()}
_CONE_NAME = {int(v): k for k, v in _CONE_MAP.items()}
_JACOBIAN_NAME = {int(v): k for k, v in _JACOBIAN_MAP.items()}


@dataclass(frozen=True)
class SceneConfig:
    """Configuration for assembling the Microduck-S288 MuJoCo scene."""

    mjcf_path: Path = MJCF_PATH
    fit_params_path: Path = FIT_PARAMS_PATH
    baseline_fixture_path: Path = BASELINE_FIXTURE_PATH
    manifest_path: Path = MANIFEST_PATH
    include_ground: bool = True
    timestep: float = TRAINING_TIMESTEP_S
    decimation: int = TRAINING_DECIMATION
    integrator: str = "implicitfast"
    solver: str = "newton"
    iterations: int = 10
    ls_iterations: int = 20
    cone: str = "pyramidal"
    impratio: float = 1.0
    tolerance: float = 1e-8
    ls_tolerance: float = 0.01
    ccd_iterations: int = 50
    jacobian: str = "auto"
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    disableflags: int = 0
    enableflags: int = 0
    output_torque_limit_nm: float = DEFAULT_OUTPUT_TORQUE_LIMIT_NM
    base_init_pos: tuple[float, float, float] = DEFAULT_BASE_INIT_POS
    base_init_quat: tuple[float, float, float, float] = DEFAULT_BASE_INIT_QUAT
    passive_init_pos: float = 0.0
    foot_condim: int = FOOT_CONDIM
    foot_priority: int = FOOT_PRIORITY
    foot_friction: tuple[float, float, float] = FOOT_FRICTION


@dataclass(frozen=True)
class JointMapping:
    """Explicit name-based indices for free, active, and passive joints."""

    free_joint_name: str
    free_joint_id: int
    free_qpos_adr: int
    free_dof_adr: int
    trunk_body_id: int
    active_joint_names: tuple[str, ...]
    active_joint_ids: tuple[int, ...]
    active_qpos_adrs: tuple[int, ...]
    active_dof_adrs: tuple[int, ...]
    active_actuator_ids: tuple[int, ...]
    passive_joint_names: tuple[str, ...]
    passive_joint_ids: tuple[int, ...]
    passive_qpos_adrs: tuple[int, ...]
    passive_dof_adrs: tuple[int, ...]
    terrain_geom_id: int | None
    left_foot_geom_id: int
    right_foot_geom_id: int
    left_foot_site_id: int
    right_foot_site_id: int
    imu_site_id: int


@dataclass
class AssembledScene:
    """Compiled MuJoCo model plus index mapping, fit parameters, and audit trail."""

    config: SceneConfig
    model: mujoco.MjModel
    mapping: JointMapping
    fit_params: dict[str, Any]
    home_qpos_active: np.ndarray
    original_snapshot: dict[str, Any]
    final_snapshot: dict[str, Any]
    unknown_notes: dict[str, str]


def load_fit_params(fit_params_path: Path = FIT_PARAMS_PATH) -> dict[str, Any]:
    """Read fitted S288 M4 actuator JSON."""
    params = json.loads(fit_params_path.read_text(encoding="utf-8"))
    if (params.get("model"), params.get("actuator")) != ("m4", "s288_hybrid12"):
        raise ValueError(
            f"Expected m4/s288_hybrid12 fit JSON, got "
            f"{params.get('model')!r}/{params.get('actuator')!r}"
        )
    return params


def load_baseline_mujoco_options(
    baseline_fixture_path: Path = BASELINE_FIXTURE_PATH,
) -> dict[str, Any]:
    """Read training MuJoCo option dict and decimation from velocity_baseline.json."""
    fixture = json.loads(baseline_fixture_path.read_text(encoding="utf-8"))
    env = fixture["env"]
    return {
        "decimation": int(env["decimation"]),
        "mujoco": dict(env["sim"]["mujoco"]),
        "njnt": int(fixture["njnt"]),
        "nu": int(fixture["nu"]),
        "mass": float(fixture["mass"]),
        "model_hashes": dict(fixture["model"]),
    }


def _snapshot_options(model: mujoco.MjModel) -> dict[str, Any]:
    opt = model.opt
    return {
        "timestep": float(opt.timestep),
        "integrator": _INTEGRATOR_NAME.get(int(opt.integrator), int(opt.integrator)),
        "solver": _SOLVER_NAME.get(int(opt.solver), int(opt.solver)),
        "iterations": int(opt.iterations),
        "ls_iterations": int(opt.ls_iterations),
        "cone": _CONE_NAME.get(int(opt.cone), int(opt.cone)),
        "impratio": float(opt.impratio),
        "tolerance": float(opt.tolerance),
        "ls_tolerance": float(opt.ls_tolerance),
        "ccd_iterations": int(opt.ccd_iterations),
        "jacobian": _JACOBIAN_NAME.get(int(opt.jacobian), int(opt.jacobian)),
        "gravity": [float(x) for x in opt.gravity],
        "disableflags": int(opt.disableflags),
        "enableflags": int(opt.enableflags),
    }


def _snapshot_actuators_and_joints(model: mujoco.MjModel) -> dict[str, Any]:
    active_info: list[dict[str, Any]] = []
    for name in POLICY_JOINT_ORDER:
        jid = int(model.joint(name).id)
        dof = int(model.jnt_dofadr[jid])
        aid = int(model.actuator(name).id)
        active_info.append(
            {
                "name": name,
                "joint_id": jid,
                "qpos_adr": int(model.jnt_qposadr[jid]),
                "dof_adr": dof,
                "actuator_id": aid,
                "trnid": [int(x) for x in model.actuator_trnid[aid]],
                "gaintype": int(model.actuator_gaintype[aid]),
                "biastype": int(model.actuator_biastype[aid]),
                "dyntype": int(model.actuator_dyntype[aid]),
                "gainprm_0": float(model.actuator_gainprm[aid, 0]),
                "gainprm_rest_max_abs": float(
                    np.max(np.abs(model.actuator_gainprm[aid, 1:]))
                ),
                "biasprm_max_abs": float(np.max(np.abs(model.actuator_biasprm[aid]))),
                "biasprm_0_2": [float(x) for x in model.actuator_biasprm[aid, :3]],
                "forcelimited": bool(model.actuator_forcelimited[aid]),
                "forcerange": [float(x) for x in model.actuator_forcerange[aid]],
                "ctrllimited": bool(model.actuator_ctrllimited[aid]),
                "ctrlrange": [float(x) for x in model.actuator_ctrlrange[aid]],
                "gear": [float(x) for x in model.actuator_gear[aid]],
                "armature": float(model.dof_armature[dof]),
                "damping": float(model.dof_damping[dof]),
                "frictionloss": float(model.dof_frictionloss[dof]),
                "jnt_range": [float(x) for x in model.jnt_range[jid]],
            }
        )

    passive_info: list[dict[str, Any]] = []
    for jid in range(model.njnt):
        jname = model.joint(jid).name
        if jname.startswith("passive_"):
            dof = int(model.jnt_dofadr[jid])
            passive_info.append(
                {
                    "name": jname,
                    "joint_id": jid,
                    "qpos_adr": int(model.jnt_qposadr[jid]),
                    "dof_adr": dof,
                    "armature": float(model.dof_armature[dof]),
                    "damping": float(model.dof_damping[dof]),
                    "frictionloss": float(model.dof_frictionloss[dof]),
                    "jnt_range": [float(x) for x in model.jnt_range[jid]],
                }
            )

    collisions: list[dict[str, Any]] = []
    for gid in range(model.ngeom):
        ct = int(model.geom_contype[gid])
        ca = int(model.geom_conaffinity[gid])
        if ct or ca:
            collisions.append(
                {
                    "geom_id": gid,
                    "name": model.geom(gid).name,
                    "body": model.body(int(model.geom_bodyid[gid])).name,
                    "type": int(model.geom_type[gid]),
                    "contype": ct,
                    "conaffinity": ca,
                    "condim": int(model.geom_condim[gid]),
                    "priority": int(model.geom_priority[gid]),
                    "friction": [float(x) for x in model.geom_friction[gid]],
                    "group": int(model.geom_group[gid]),
                }
            )

    return {
        "njnt": int(model.njnt),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "total_mass_kg": float(model.body_mass.sum()),
        "options": _snapshot_options(model),
        "active_summary": {
            "count": len(active_info),
            "gaintype_set": sorted({x["gaintype"] for x in active_info}),
            "biastype_set": sorted({x["biastype"] for x in active_info}),
            "dyntype_set": sorted({x["dyntype"] for x in active_info}),
            "gainprm_0_set": sorted({x["gainprm_0"] for x in active_info}),
            "biasprm_max_abs": max(x["biasprm_max_abs"] for x in active_info),
            "forcelimited_all": all(x["forcelimited"] for x in active_info),
            "forcerange_set": sorted({tuple(x["forcerange"]) for x in active_info}),
            "ctrllimited_any": any(x["ctrllimited"] for x in active_info),
            "armature_set": sorted({x["armature"] for x in active_info}),
            "damping_set": sorted({x["damping"] for x in active_info}),
            "frictionloss_set": sorted({x["frictionloss"] for x in active_info}),
        },
        "passive_summary": {
            "count": len(passive_info),
            "armature_set": sorted({x["armature"] for x in passive_info}),
            "damping_set": sorted({x["damping"] for x in passive_info}),
            "frictionloss_set": sorted({x["frictionloss"] for x in passive_info}),
        },
        "active_joints": active_info,
        "passive_joints": passive_info,
        "colliding_geoms": collisions,
    }


def _apply_spec_edits(
    spec: mujoco.MjSpec,
    config: SceneConfig,
    fit_params: dict[str, Any],
    *,
    include_ground: bool,
) -> None:
    """Apply training options, ground plane, foot collisions, and edit_spec motor rewrite."""
    # 1. Physics solver options (matching velocity_baseline.json).
    spec.option.timestep = float(config.timestep)
    spec.option.integrator = _INTEGRATOR_MAP[config.integrator]
    spec.option.solver = _SOLVER_MAP[config.solver]
    spec.option.iterations = int(config.iterations)
    spec.option.ls_iterations = int(config.ls_iterations)
    spec.option.cone = _CONE_MAP[config.cone]
    spec.option.impratio = float(config.impratio)
    spec.option.tolerance = float(config.tolerance)
    spec.option.ls_tolerance = float(config.ls_tolerance)
    spec.option.ccd_iterations = int(config.ccd_iterations)
    spec.option.jacobian = _JACOBIAN_MAP[config.jacobian]
    spec.option.gravity = list(config.gravity)
    spec.option.disableflags = int(config.disableflags)
    spec.option.enableflags = int(config.enableflags)

    # 2. Foot collision config (FULL_COLLISION in microduck_constants.py).
    # Note: unnamed self_collision_only geoms keep contype=2, conaffinity=2
    # so they collide only with each other and never with terrain (contype=1).
    foot_hits: set[str] = set()
    for geom in spec.geoms:
        if geom.name in FOOT_GEOM_NAMES:
            geom.contype = FOOT_CONTYPE
            geom.conaffinity = FOOT_CONAFFINITY
            geom.condim = int(config.foot_condim)
            geom.priority = int(config.foot_priority)
            geom.friction = list(config.foot_friction)
            foot_hits.add(geom.name)
    if foot_hits != set(FOOT_GEOM_NAMES):
        raise RuntimeError(
            f"Missing foot collision geoms in MJCF: expected {FOOT_GEOM_NAMES}, found {sorted(foot_hits)}"
        )

    # 3. Flat ground plane in worldbody (group=0 matches foot_height_scan).
    if include_ground:
        spec.worldbody.add_geom(
            name=TERRAIN_GEOM_NAME,
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            pos=[0.0, 0.0, 0.0],
            size=list(TERRAIN_SIZE),
            contype=TERRAIN_CONTYPE,
            conaffinity=TERRAIN_CONAFFINITY,
            condim=TERRAIN_CONDIM,
            priority=TERRAIN_PRIORITY,
            friction=list(TERRAIN_FRICTION),
            group=0,
        )

    # 4. S288BamM1Actuator.edit_spec pure-torque motor rewrite (s288_bam_m1.py:146-176).
    # torque_limit_scales_with_voltage=False in S288BamM4ActuatorCfg -> limit = 0.6 Nm.
    target_set = set(POLICY_JOINT_ORDER)
    force_limit = float(config.output_torque_limit_nm)
    converted: set[str] = set()
    for mjact in spec.actuators:
        target = mjact.target
        target_name = target.name if hasattr(target, "name") else str(target)
        if target_name not in target_set:
            continue
        mjact.set_to_motor()
        # Explicitly zero stale biasprm from XML <default class="chosen_actuator">
        # and disable inherited ctrlrange clamping so only forcerange=(-0.6, 0.6) applies.
        mjact.biasprm = np.zeros(10, dtype=np.float64)
        mjact.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        mjact.forcerange = (-force_limit, force_limit)
        mjact.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        mjact.ctrlrange = (0.0, 0.0)
        mjact.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        converted.add(target_name)
    if converted != target_set:
        raise RuntimeError(
            f"Actuator rewrite mismatch: missing {sorted(target_set - converted)}"
        )

    armature = float(fit_params["armature"])
    edited_joints: set[str] = set()
    for joint in spec.joints:
        if joint.name in target_set:
            joint.armature = armature
            joint.frictionloss = 0.0
            joint.damping = np.zeros((3, 1), dtype=np.float64)
            edited_joints.add(joint.name)
    if edited_joints != target_set:
        raise RuntimeError(
            f"Joint edit mismatch: missing {sorted(target_set - edited_joints)}"
        )


def _build_joint_mapping(
    model: mujoco.MjModel, *, include_ground: bool
) -> JointMapping:
    free_jid = int(model.joint(FREE_JOINT_NAME).id)
    if int(model.jnt_type[free_jid]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise RuntimeError(f"{FREE_JOINT_NAME} is not a free joint")

    active_jids: list[int] = []
    active_qpos: list[int] = []
    active_dofs: list[int] = []
    active_aids: list[int] = []
    for name in POLICY_JOINT_ORDER:
        if name.startswith("passive_"):
            raise RuntimeError(f"Active joint name unexpectedly passive: {name}")
        jid = int(model.joint(name).id)
        aid = int(model.actuator(name).id)
        if int(model.actuator_trnid[aid, 0]) != jid:
            raise RuntimeError(
                f"Actuator {name!r} targets joint id {model.actuator_trnid[aid, 0]} != {jid}"
            )
        active_jids.append(jid)
        active_qpos.append(int(model.jnt_qposadr[jid]))
        active_dofs.append(int(model.jnt_dofadr[jid]))
        active_aids.append(aid)

    passive_names: list[str] = []
    passive_jids: list[int] = []
    passive_qpos: list[int] = []
    passive_dofs: list[int] = []
    for jid in range(model.njnt):
        jname = model.joint(jid).name
        if jname.startswith("passive_"):
            passive_names.append(jname)
            passive_jids.append(jid)
            passive_qpos.append(int(model.jnt_qposadr[jid]))
            passive_dofs.append(int(model.jnt_dofadr[jid]))

    # Uniqueness and disjointness invariants.
    if len(active_jids) != 14 or len(set(active_jids)) != 14:
        raise RuntimeError("Active joint IDs are not 14 unique entries")
    if len(set(active_qpos)) != 14 or len(set(active_dofs)) != 14:
        raise RuntimeError("Active qpos/dof addresses are not 14 unique entries")
    if len(set(active_aids)) != 14:
        raise RuntimeError("Active actuator IDs are not 14 unique entries")
    if len(passive_jids) != 14 or len(set(passive_jids)) != 14:
        raise RuntimeError(f"Expected 14 passive backlash joints, got {len(passive_jids)}")
    if set(active_jids) & set(passive_jids):
        raise RuntimeError("Active and passive joint ID sets overlap")
    if set(active_qpos) & set(passive_qpos) or set(active_dofs) & set(passive_dofs):
        raise RuntimeError("Active and passive qpos/dof address sets overlap")

    terrain_gid = int(model.geom(TERRAIN_GEOM_NAME).id) if include_ground else None
    return JointMapping(
        free_joint_name=FREE_JOINT_NAME,
        free_joint_id=free_jid,
        free_qpos_adr=int(model.jnt_qposadr[free_jid]),
        free_dof_adr=int(model.jnt_dofadr[free_jid]),
        trunk_body_id=int(model.body(TRUNK_BODY_NAME).id),
        active_joint_names=POLICY_JOINT_ORDER,
        active_joint_ids=tuple(active_jids),
        active_qpos_adrs=tuple(active_qpos),
        active_dof_adrs=tuple(active_dofs),
        active_actuator_ids=tuple(active_aids),
        passive_joint_names=tuple(passive_names),
        passive_joint_ids=tuple(passive_jids),
        passive_qpos_adrs=tuple(passive_qpos),
        passive_dof_adrs=tuple(passive_dofs),
        terrain_geom_id=terrain_gid,
        left_foot_geom_id=int(model.geom(LEFT_FOOT_GEOM_NAME).id),
        right_foot_geom_id=int(model.geom(RIGHT_FOOT_GEOM_NAME).id),
        left_foot_site_id=int(model.site("left_foot").id),
        right_foot_site_id=int(model.site("right_foot").id),
        imu_site_id=int(model.site("imu").id),
    )


def _validate_compiled_model(
    model: mujoco.MjModel,
    mapping: JointMapping,
    config: SceneConfig,
    fit_params: dict[str, Any],
) -> None:
    """Assert post-compile invariants for options, actuators, joints, and collisions."""
    if not np.isclose(model.opt.timestep, config.timestep, rtol=0.0, atol=1e-12):
        raise RuntimeError(f"Compiled timestep {model.opt.timestep} != {config.timestep}")
    if int(model.opt.integrator) != int(_INTEGRATOR_MAP[config.integrator]):
        raise RuntimeError("Compiled integrator mismatch")
    if int(model.opt.solver) != int(_SOLVER_MAP[config.solver]):
        raise RuntimeError("Compiled solver mismatch")

    expected_armature = float(fit_params["armature"])
    limit = float(config.output_torque_limit_nm)
    for aid, dof in zip(mapping.active_actuator_ids, mapping.active_dof_adrs, strict=True):
        if int(model.actuator_gaintype[aid]) != int(mujoco.mjtGain.mjGAIN_FIXED):
            raise RuntimeError(f"Actuator {aid} gaintype is not FIXED")
        if int(model.actuator_biastype[aid]) != int(mujoco.mjtBias.mjBIAS_NONE):
            raise RuntimeError(f"Actuator {aid} biastype is not NONE")
        if int(model.actuator_dyntype[aid]) != int(mujoco.mjtDyn.mjDYN_NONE):
            raise RuntimeError(f"Actuator {aid} dyntype is not NONE")
        if not np.isclose(model.actuator_gainprm[aid, 0], 1.0, atol=1e-12):
            raise RuntimeError(f"Actuator {aid} gainprm[0] != 1.0")
        if float(np.max(np.abs(model.actuator_gainprm[aid, 1:]))) != 0.0:
            raise RuntimeError(f"Actuator {aid} gainprm[1:] non-zero")
        if float(np.max(np.abs(model.actuator_biasprm[aid]))) != 0.0:
            raise RuntimeError(f"Actuator {aid} biasprm non-zero (residual position bias)")
        if not bool(model.actuator_forcelimited[aid]):
            raise RuntimeError(f"Actuator {aid} forcelimited is False")
        if not np.allclose(model.actuator_forcerange[aid], [-limit, limit], atol=1e-12):
            raise RuntimeError(f"Actuator {aid} forcerange mismatch")
        if bool(model.actuator_ctrllimited[aid]):
            raise RuntimeError(f"Actuator {aid} ctrllimited still True")
        if not np.allclose(model.actuator_gear[aid], [1.0, 0, 0, 0, 0, 0], atol=1e-12):
            raise RuntimeError(f"Actuator {aid} gear mismatch")
        if not np.isclose(model.dof_armature[dof], expected_armature, rtol=0.0, atol=1e-15):
            raise RuntimeError(f"Active dof {dof} armature mismatch")
        if not np.isclose(model.dof_damping[dof], 0.0, atol=1e-15):
            raise RuntimeError(f"Active dof {dof} compile-time damping != 0.0")
        if not np.isclose(model.dof_frictionloss[dof], 0.0, atol=1e-15):
            raise RuntimeError(f"Active dof {dof} compile-time frictionloss != 0.0")

    # Verify foot vs terrain collision bitmasks and friction/priority.
    for fgid in (mapping.left_foot_geom_id, mapping.right_foot_geom_id):
        if int(model.geom_condim[fgid]) != config.foot_condim:
            raise RuntimeError(f"Foot geom {fgid} condim mismatch")
        if int(model.geom_priority[fgid]) != config.foot_priority:
            raise RuntimeError(f"Foot geom {fgid} priority mismatch")
        if not np.allclose(model.geom_friction[fgid], config.foot_friction, atol=1e-12):
            raise RuntimeError(f"Foot geom {fgid} friction mismatch")
        if mapping.terrain_geom_id is not None:
            t = mapping.terrain_geom_id
            can_collide = bool(
                (int(model.geom_contype[fgid]) & int(model.geom_conaffinity[t]))
                or (int(model.geom_contype[t]) & int(model.geom_conaffinity[fgid]))
            )
            if not can_collide:
                raise RuntimeError(f"Foot geom {fgid} cannot collide with terrain {t}")


def verify_robot_baseline_hashes(
    config: SceneConfig = SceneConfig(),
) -> dict[str, Any]:
    """Compile robot-only edited spec (no ground plane) and compare all 16 SHA256 hashes
    against ``velocity_baseline.json['model']``.
    """
    baseline = load_baseline_mujoco_options(config.baseline_fixture_path)
    fit_params = load_fit_params(config.fit_params_path)
    spec = mujoco.MjSpec.from_file(str(config.mjcf_path))
    _apply_spec_edits(spec, config, fit_params, include_ground=False)
    robot_model = spec.compile()

    matches: dict[str, bool] = {}
    for field_name, expected_sha in baseline["model_hashes"].items():
        actual_sha = hashlib.sha256(getattr(robot_model, field_name).tobytes()).hexdigest()
        matches[field_name] = actual_sha == expected_sha

    return {
        "all_matched": all(matches.values()),
        "matched_count": sum(1 for v in matches.values() if v),
        "total_count": len(matches),
        "fields": matches,
        "njnt_match": int(robot_model.njnt) == baseline["njnt"],
        "nu_match": int(robot_model.nu) == baseline["nu"],
        "mass_match": bool(
            np.isclose(float(robot_model.body_mass.sum()), baseline["mass"], atol=1e-9)
        ),
    }


def assemble_scene(config: SceneConfig | None = None, *, decorate=None) -> AssembledScene:
    """Load MJCF via MjSpec, apply F1 edits in memory, compile, and validate."""
    cfg = config or SceneConfig()
    fit_params = load_fit_params(cfg.fit_params_path)

    # Snapshot raw XML defaults before editing.
    raw_spec = mujoco.MjSpec.from_file(str(cfg.mjcf_path))
    raw_meshdir = raw_spec.meshdir
    raw_model = raw_spec.compile()
    original_snapshot = _snapshot_actuators_and_joints(raw_model)
    original_snapshot["meshdir"] = raw_meshdir

    # Load fresh MjSpec and apply F1 edits.
    spec = mujoco.MjSpec.from_file(str(cfg.mjcf_path))
    final_meshdir = spec.meshdir
    _apply_spec_edits(spec, cfg, fit_params, include_ground=cfg.include_ground)
    if decorate is not None:
        decorate(spec)
    model = spec.compile()
    mapping = _build_joint_mapping(model, include_ground=cfg.include_ground)
    _validate_compiled_model(model, mapping, cfg, fit_params)

    final_snapshot = _snapshot_actuators_and_joints(model)
    final_snapshot["meshdir"] = final_meshdir
    final_snapshot["decimation"] = int(cfg.decimation)
    final_snapshot["control_dt_s"] = float(cfg.timestep * cfg.decimation)

    home_qpos_active = np.array(
        [S288_HOME_FRAME[name] for name in POLICY_JOINT_ORDER], dtype=np.float64
    )

    unknown_notes = {
        "passive_backlash_init_in_mjlab": (
            "UNKNOWN: S288_HOME_FRAME regex in microduck_constants.py matches passive_* "
            "names too; mjlab is not installed locally to confirm runtime clamping. "
            "F1 initializes all 14 passive backlash joints to 0.0 rad."
        ),
        "bam_stiff_frictionloss_solref_solimp": (
            "UNKNOWN: S288BamM1Actuator.edit_spec calls _set_friction_stiffness(joint) "
            "from external Rhoban/bam (not vendored locally). F1 retains MuJoCo defaults "
            "for dof_solref/dof_solimp and compile-time active dof_damping=0.0, "
            "dof_frictionloss=0.0 (matching velocity_baseline.json SHA256); runtime "
            "friction_viscous=0.008643787962279888 and Stribeck frictionloss belong to F2."
        ),
    }

    return AssembledScene(
        config=cfg,
        model=model,
        mapping=mapping,
        fit_params=fit_params,
        home_qpos_active=home_qpos_active,
        original_snapshot=original_snapshot,
        final_snapshot=final_snapshot,
        unknown_notes=unknown_notes,
    )


def compute_foot_world_z_bounds(
    scene: AssembledScene, data: mujoco.MjData
) -> dict[str, dict[str, float]]:
    """Compute world-frame min/max Z of the left and right foot collision meshes."""
    model = scene.model
    out: dict[str, dict[str, float]] = {}
    for label, gid in (
        ("left_foot_collision", scene.mapping.left_foot_geom_id),
        ("right_foot_collision", scene.mapping.right_foot_geom_id),
    ):
        mid = int(model.geom_dataid[gid])
        vstart = int(model.mesh_vertadr[mid])
        vnum = int(model.mesh_vertnum[mid])
        verts = model.mesh_vert[vstart : vstart + vnum]
        rot = data.geom_xmat[gid].reshape(3, 3)
        pos = data.geom_xpos[gid]
        world_z = verts @ rot[2, :] + pos[2]
        out[label] = {
            "min_z_m": float(world_z.min()),
            "max_z_m": float(world_z.max()),
            "vertex_count": vnum,
        }
    return out


def reset_scene(
    scene: AssembledScene,
    data: mujoco.MjData | None = None,
    *,
    base_pos: tuple[float, float, float] | None = None,
    base_quat: tuple[float, float, float, float] | None = None,
    active_qpos: np.ndarray | None = None,
    passive_qpos: float | np.ndarray | None = None,
) -> tuple[mujoco.MjData, dict[str, Any]]:
    """Deterministically reset MjData to full-precision HOME pose and run mj_forward."""
    if data is None:
        data = mujoco.MjData(scene.model)
    mujoco.mj_resetData(scene.model, data)

    m = scene.mapping
    pos = scene.config.base_init_pos if base_pos is None else base_pos
    quat = scene.config.base_init_quat if base_quat is None else base_quat
    data.qpos[m.free_qpos_adr : m.free_qpos_adr + 3] = pos
    data.qpos[m.free_qpos_adr + 3 : m.free_qpos_adr + 7] = quat

    q_act = scene.home_qpos_active if active_qpos is None else np.asarray(active_qpos, dtype=np.float64)
    if q_act.shape != (14,):
        raise ValueError(f"Expected active_qpos shape (14,), got {q_act.shape}")
    for idx, qadr in enumerate(m.active_qpos_adrs):
        data.qpos[qadr] = float(q_act[idx])

    if passive_qpos is None:
        p_vals = np.full(14, float(scene.config.passive_init_pos), dtype=np.float64)
    elif np.ndim(passive_qpos) == 0:
        p_vals = np.full(14, float(passive_qpos), dtype=np.float64)
    else:
        p_vals = np.asarray(passive_qpos, dtype=np.float64)
    for idx, qadr in enumerate(m.passive_qpos_adrs):
        data.qpos[qadr] = float(p_vals[idx])

    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(scene.model, data)

    foot_z = compute_foot_world_z_bounds(scene, data)
    min_contact_dist = (
        float(min(c.dist for c in data.contact)) if data.ncon > 0 else None
    )
    diagnostics = {
        "time_s": float(data.time),
        "base_pos": [float(x) for x in data.qpos[m.free_qpos_adr : m.free_qpos_adr + 3]],
        "base_quat": [float(x) for x in data.qpos[m.free_qpos_adr + 3 : m.free_qpos_adr + 7]],
        "trunk_up_z": float(data.xmat[m.trunk_body_id, 8]),
        "initial_ncon": int(data.ncon),
        "initial_min_contact_dist_m": min_contact_dist,
        "initial_penetration_m": (
            float(-min(0.0, min_contact_dist)) if min_contact_dist is not None else 0.0
        ),
        "foot_mesh_z_bounds": foot_z,
        "left_foot_site_z_m": float(data.site_xpos[m.left_foot_site_id, 2]),
        "right_foot_site_z_m": float(data.site_xpos[m.right_foot_site_id, 2]),
        "qpos_finite": bool(np.all(np.isfinite(data.qpos))),
        "qvel_finite": bool(np.all(np.isfinite(data.qvel))),
    }
    return data, diagnostics


def run_zero_gravity_axis_probe(
    torque_nm: float = 0.1,
    steps: int = 5,
) -> dict[str, Any]:
    """Verify pure-torque sign, symmetry, and zero-ctrl stillness in zero gravity."""
    cfg = SceneConfig(include_ground=False, gravity=(0.0, 0.0, 0.0))
    scene = assemble_scene(cfg)
    model = scene.model
    mapping = scene.mapping

    # Zero-ctrl drift check at HOME pose (verifies no leftover position servo bias).
    data, _ = reset_scene(scene)
    q0_all = data.qpos.copy()
    for _ in range(steps):
        mujoco.mj_step(model, data)
    zero_ctrl_max_qpos_delta = float(np.max(np.abs(data.qpos - q0_all)))
    zero_ctrl_max_qvel = float(np.max(np.abs(data.qvel)))
    zero_ctrl_max_actuator_force = float(np.max(np.abs(data.actuator_force)))

    # Saturation check: ctrl = +-2.0 Nm must clamp to +-0.6 Nm.
    data, _ = reset_scene(scene)
    data.ctrl[:] = 2.0
    mujoco.mj_forward(model, data)
    pos_sat = [float(x) for x in data.actuator_force]
    data.ctrl[:] = -2.0
    mujoco.mj_forward(model, data)
    neg_sat = [float(x) for x in data.actuator_force]

    per_joint: list[dict[str, Any]] = []
    for idx, name in enumerate(mapping.active_joint_names):
        qadr = mapping.active_qpos_adrs[idx]
        dadr = mapping.active_dof_adrs[idx]
        aid = mapping.active_actuator_ids[idx]

        # +torque
        data, _ = reset_scene(scene)
        q_init = float(data.qpos[qadr])
        data.ctrl[aid] = float(torque_nm)
        mujoco.mj_forward(model, data)
        qfrc_pos = float(data.qfrc_actuator[dadr])
        for _ in range(steps):
            mujoco.mj_step(model, data)
        dq_pos = float(data.qpos[qadr]) - q_init
        v_pos = float(data.qvel[dadr])

        # -torque
        data, _ = reset_scene(scene)
        data.ctrl[aid] = -float(torque_nm)
        mujoco.mj_forward(model, data)
        qfrc_neg = float(data.qfrc_actuator[dadr])
        for _ in range(steps):
            mujoco.mj_step(model, data)
        dq_neg = float(data.qpos[qadr]) - q_init
        v_neg = float(data.qvel[dadr])

        per_joint.append(
            {
                "index": idx,
                "name": name,
                "qfrc_pos_nm": qfrc_pos,
                "qfrc_neg_nm": qfrc_neg,
                "dq_pos_rad": dq_pos,
                "dq_neg_rad": dq_neg,
                "vel_pos_rad_s": v_pos,
                "vel_neg_rad_s": v_neg,
                "sign_ok": bool(dq_pos > 0.0 and dq_neg < 0.0 and v_pos > 0.0 and v_neg < 0.0),
                "symmetry_err_rad": abs(dq_pos + dq_neg),
            }
        )

    return {
        "torque_nm": float(torque_nm),
        "steps": int(steps),
        "zero_ctrl_max_qpos_delta": zero_ctrl_max_qpos_delta,
        "zero_ctrl_max_qvel": zero_ctrl_max_qvel,
        "zero_ctrl_max_actuator_force": zero_ctrl_max_actuator_force,
        "saturation_pos_ok": bool(np.allclose(pos_sat, cfg.output_torque_limit_nm, atol=1e-12)),
        "saturation_neg_ok": bool(np.allclose(neg_sat, -cfg.output_torque_limit_nm, atol=1e-12)),
        "all_14_sign_ok": all(item["sign_ok"] for item in per_joint),
        "max_symmetry_err_rad": max(item["symmetry_err_rad"] for item in per_joint),
        "per_joint": per_joint,
    }


def run_open_loop_rollout(
    scene: AssembledScene,
    steps: int = 400,
) -> dict[str, Any]:
    """Run headless open-loop pure-torque rollout (ctrl=0) with free base on flat terrain."""
    model = scene.model
    mapping = scene.mapping
    data, init_diag = reset_scene(scene)

    floor_id = mapping.terrain_geom_id
    feet = {
        mapping.left_foot_geom_id: "left",
        mapping.right_foot_geom_id: "right",
    }

    hits: set[str] = set()
    first_contact_step: dict[str, int] = {}
    all_contact_pairs: set[tuple[str, str]] = set()
    latencies_ms: list[float] = []
    min_base_z = float(data.qpos[mapping.free_qpos_adr + 2])
    max_base_z = min_base_z
    min_up_z = float(data.xmat[mapping.trunk_body_id, 8])
    first_fall_step: int | None = None
    all_finite = True

    for step in range(1, steps + 1):
        t0 = time.perf_counter_ns()
        mujoco.mj_step(model, data)
        latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)

        if not (
            np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
            and np.all(np.isfinite(data.qacc))
            and np.all(np.isfinite(data.qfrc_actuator))
        ):
            all_finite = False

        base_z = float(data.qpos[mapping.free_qpos_adr + 2])
        up_z = float(data.xmat[mapping.trunk_body_id, 8])
        min_base_z = min(min_base_z, base_z)
        max_base_z = max(max_base_z, base_z)
        min_up_z = min(min_up_z, up_z)
        # Standard upright tilt threshold cos(35 deg) ~= 0.819152.
        if first_fall_step is None and up_z < float(np.cos(np.deg2rad(35.0))):
            first_fall_step = step

        for c in data.contact:
            g1, g2 = int(c.geom1), int(c.geom2)
            n1 = model.geom(g1).name or f"geom_{g1}"
            n2 = model.geom(g2).name or f"geom_{g2}"
            all_contact_pairs.add((n1, n2))
            if floor_id is not None and floor_id in (g1, g2):
                for g in (g1, g2):
                    if g in feet:
                        side = feet[g]
                        hits.add(side)
                        if side not in first_contact_step:
                            first_contact_step[side] = step

    total_wall_ms = float(sum(latencies_ms))
    sim_seconds = float(data.time)
    realtime_factor = (
        (sim_seconds * 1000.0) / total_wall_ms if total_wall_ms > 0.0 else float("inf")
    )

    return {
        "policy_control": False,
        "ctrl_mode": "open_loop_zero_torque",
        "steps": int(steps),
        "sim_seconds": sim_seconds,
        "expected_sim_seconds": float(steps * model.opt.timestep),
        "initial_diagnostics": init_diag,
        "floor_contacts": sorted(hits),
        "both_feet_contacted": hits == {"left", "right"},
        "first_contact_step": first_contact_step,
        "observed_contact_pairs": [list(p) for p in sorted(all_contact_pairs)],
        "all_finite": all_finite,
        "warnings": [int(x) for x in data.warning.number.tolist()],
        "warnings_total": int(sum(int(x) for x in data.warning.number.tolist())),
        "final_base_pos": [
            float(x) for x in data.qpos[mapping.free_qpos_adr : mapping.free_qpos_adr + 3]
        ],
        "min_base_z_m": min_base_z,
        "max_base_z_m": max_base_z,
        "final_up_z": float(data.xmat[mapping.trunk_body_id, 8]),
        "min_up_z": min_up_z,
        "fell_under_gravity": first_fall_step is not None,
        "first_fall_step_35deg": first_fall_step,
        "step_latency_ms": {
            "p50": float(np.percentile(latencies_ms, 50)),
            "p95": float(np.percentile(latencies_ms, 95)),
            "p99": float(np.percentile(latencies_ms, 99)),
            "max": float(max(latencies_ms)),
            "total_wall_ms": total_wall_ms,
        },
        "realtime_factor": realtime_factor,
    }


def check_reset_repeatability(scene: AssembledScene, steps: int = 20) -> dict[str, Any]:
    """Verify two independent reset -> rollout runs produce bit-identical states."""
    d1, _ = reset_scene(scene)
    for _ in range(steps):
        mujoco.mj_step(scene.model, d1)
    qpos_1 = d1.qpos.copy()
    qvel_1 = d1.qvel.copy()

    # Reuse the same MjData after dirtying it to test in-place reset determinism.
    d1.qpos[:] += 0.05
    d1.qvel[:] += 0.2
    d2, _ = reset_scene(scene, d1)
    for _ in range(steps):
        mujoco.mj_step(scene.model, d2)

    return {
        "steps": int(steps),
        "qpos_bit_identical": bool(np.array_equal(qpos_1, d2.qpos)),
        "qvel_bit_identical": bool(np.array_equal(qvel_1, d2.qvel)),
        "max_qpos_diff": float(np.max(np.abs(qpos_1 - d2.qpos))),
        "max_qvel_diff": float(np.max(np.abs(qvel_1 - d2.qvel))),
    }


def _check_home_vs_manifest_metadata(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta_vals = [
        float(v) for v in manifest["metadata"]["default_joint_pos"].split(",")
    ]
    exact_vals = [S288_HOME_FRAME[n] for n in POLICY_JOINT_ORDER]
    diffs = [abs(a - b) for a, b in zip(exact_vals, meta_vals, strict=True)]
    return {
        "source": "S288_HOME_FRAME (10-decimal full precision, not 3-decimal ONNX metadata)",
        "exact_home": dict(S288_HOME_FRAME),
        "max_abs_diff_vs_3dec_metadata_rad": float(max(diffs)),
    }


def build_f1_report(steps: int = 400) -> dict[str, Any]:
    """Assemble scene and run all F1 verification checks for JSON export."""
    cfg = SceneConfig()
    baseline = load_baseline_mujoco_options(cfg.baseline_fixture_path)
    scene = assemble_scene(cfg)
    hash_check = verify_robot_baseline_hashes(cfg)
    rollout = run_open_loop_rollout(scene, steps=steps)
    zero_g = run_zero_gravity_axis_probe(torque_nm=0.1, steps=5)
    repeatability = check_reset_repeatability(scene, steps=20)
    home_check = _check_home_vs_manifest_metadata(cfg.manifest_path)

    # Compare final compiled options against velocity_baseline.json.
    final_opts = scene.final_snapshot["options"]
    expected_opts = baseline["mujoco"]
    option_matches = {
        "timestep": bool(np.isclose(final_opts["timestep"], expected_opts["timestep"], atol=1e-12)),
        "decimation": scene.final_snapshot["decimation"] == baseline["decimation"],
        "integrator": final_opts["integrator"] == expected_opts["integrator"],
        "solver": final_opts["solver"] == expected_opts["solver"],
        "iterations": final_opts["iterations"] == expected_opts["iterations"],
        "ls_iterations": final_opts["ls_iterations"] == expected_opts["ls_iterations"],
        "cone": final_opts["cone"] == expected_opts["cone"],
        "impratio": bool(np.isclose(final_opts["impratio"], expected_opts["impratio"], atol=1e-12)),
        "tolerance": bool(np.isclose(final_opts["tolerance"], expected_opts["tolerance"], atol=1e-15)),
        "ls_tolerance": bool(np.isclose(final_opts["ls_tolerance"], expected_opts["ls_tolerance"], atol=1e-12)),
        "ccd_iterations": final_opts["ccd_iterations"] == expected_opts["ccd_iterations"],
        "jacobian": final_opts["jacobian"] == expected_opts["jacobian"],
        "gravity": bool(np.allclose(final_opts["gravity"], expected_opts["gravity"], atol=1e-12)),
        "disableflags": final_opts["disableflags"] == 0 and expected_opts["disableflags"] == [],
        "enableflags": final_opts["enableflags"] == 0 and expected_opts["enableflags"] == [],
    }

    return {
        "phase": "F1",
        "mujoco_version": mujoco.__version__,
        "numpy_version": np.__version__,
        "hardware_opened": False,
        "mjcf_path": str(cfg.mjcf_path),
        "fit_params_path": str(cfg.fit_params_path),
        "fit_params": scene.fit_params,
        "mapping": asdict(scene.mapping),
        "home_precision_check": home_check,
        "original_scene": scene.original_snapshot,
        "final_scene": scene.final_snapshot,
        "baseline_option_matches": {
            "all_matched": all(option_matches.values()),
            "fields": option_matches,
        },
        "robot_baseline_hash_check": hash_check,
        "zero_gravity_probe": zero_g,
        "reset_repeatability": repeatability,
        "open_loop_rollout": rollout,
        "unknown_notes": scene.unknown_notes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run headless CPU MuJoCo verification (always headless; flag accepted for CLI contract).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=400,
        help="Number of 5 ms physics substeps for the open-loop rollout (default: 400).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("duckagent/results/f1"),
        help="Output directory for scene.json (default: duckagent/results/f1).",
    )
    args = parser.parse_args(argv)
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")

    report = build_f1_report(steps=args.steps)
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "scene.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    rollout = report["open_loop_rollout"]
    hash_chk = report["robot_baseline_hash_check"]
    zg = report["zero_gravity_probe"]
    rep = report["reset_repeatability"]
    print(
        json.dumps(
            {
                "output": str(out_file),
                "baseline_options_ok": report["baseline_option_matches"]["all_matched"],
                "robot_hashes_matched": f"{hash_chk['matched_count']}/{hash_chk['total_count']}",
                "zero_g_all_14_sign_ok": zg["all_14_sign_ok"],
                "zero_ctrl_max_qpos_delta": zg["zero_ctrl_max_qpos_delta"],
                "reset_bit_identical": rep["qpos_bit_identical"] and rep["qvel_bit_identical"],
                "rollout_steps": rollout["steps"],
                "sim_seconds": rollout["sim_seconds"],
                "floor_contacts": rollout["floor_contacts"],
                "first_contact_step": rollout["first_contact_step"],
                "warnings_total": rollout["warnings_total"],
                "all_finite": rollout["all_finite"],
                "fell_under_gravity": rollout["fell_under_gravity"],
                "final_base_z_m": rollout["final_base_pos"][2],
                "final_up_z": rollout["final_up_z"],
                "p95_step_ms": rollout["step_latency_ms"]["p95"],
                "realtime_factor": rollout["realtime_factor"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
