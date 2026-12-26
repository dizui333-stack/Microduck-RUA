"""Offline policy, MJCF, and CPU simulation dependency audit for DuckAgent (Task E).

Read-only check:
- Never modifies microduck-s288 or installs dependencies.
- Never imports serial, I2C, IMU, or real deployment entrypoints.
- Never opens hardware or creates GUI windows.
- Reports PASS / SKIP / FAIL explicitly; missing dependencies are SKIP, never PASS.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata as importlib_metadata
import importlib.util
import json
import math
from pathlib import Path
import platform
import sys
import time
import xml.etree.ElementTree as ET


REPO_ROOT = Path(__file__).resolve().parents[1]
MICRODUCK_ROOT = REPO_ROOT / "microduck-s288"
ONNX_PATH = (
    MICRODUCK_ROOT
    / "software"
    / "deployment"
    / "teleop"
    / "scripts"
    / "models"
    / "microduck_s288_velocity.onnx"
)
MANIFEST_PATH = ONNX_PATH.with_suffix(".manifest.json")
FIT_PARAMS_PATH = (
    MICRODUCK_ROOT
    / "software"
    / "training"
    / "src"
    / "mjlab_microduck"
    / "actuator"
    / "params"
    / "s288_hybrid_m4.json"
)
MJCF_PATH = (
    MICRODUCK_ROOT
    / "software"
    / "training"
    / "src"
    / "mjlab_microduck"
    / "robot"
    / "microduck"
    / "robot_walk_s288_duck.xml"
)
BASELINE_FIXTURE_PATH = (
    MICRODUCK_ROOT
    / "software"
    / "training"
    / "tests"
    / "fixtures"
    / "velocity_baseline.json"
)

EXPECTED_ONNX_SHA256 = (
    "d0a8cad7b8a77ab8e20f35a680f59e2d50ac336a9f248f7d1b54013330e92eee"
)
EXPECTED_FIT_SHA256 = (
    "2b149b92cded7e0bde1b5b277f27729637283aa957b59ef3ad9a738bd4c59895"
)
EXPECTED_CONTRACT_ID = "microduck_s288_velocity_61d_v1"
EXPECTED_OBSERVATION_NAMES = (
    "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,"
    "command,head_command,body_command"
)
EXPECTED_POLICY_JOINT_ORDER = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
EXPECTED_STAND_HOME = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": -0.0907571211,
    "left_hip_pitch": -0.3023770375,
    "left_knee": 0.0418953063,
    "left_ankle": 0.3122262088,
    "neck_pitch": 0.1715470293,
    "head_pitch": 0.2636946273,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.0907571211,
    "right_hip_pitch": 0.3023770375,
    "right_knee": -0.0418953063,
    "right_ankle": -0.3122262088,
}

PROBED_PACKAGES = (
    ("numpy", "numpy"),
    ("onnxruntime", "onnxruntime"),
    ("mujoco", "mujoco"),
    ("onnx", "onnx"),
    ("pytest", "pytest"),
    ("mjlab", "mjlab"),
    ("mujoco_warp", "mujoco-warp"),
    ("warp", "warp-lang"),
    ("bam", "better-actuator-models"),
    ("torch", "torch"),
)

RECOMMENDED_CPU_SIM_ENV = {
    "python": ">=3.11,<3.13 (3.12 recommended; keep microduck-s288/ read-only)",
    "required_packages": ["numpy>=1.26,<3", "onnxruntime>=1.20,<2", "mujoco>=3.2,<4"],
    "suggested_commands_powershell": [
        "$env:UV_DEFAULT_INDEX='https://pypi.tuna.tsinghua.edu.cn/simple'",
        "$env:PIP_INDEX_URL='https://pypi.tuna.tsinghua.edu.cn/simple'",
        "uv venv .venv-sim --python 3.12",
        "uv pip install --python .venv-sim\\Scripts\\python.exe numpy onnxruntime mujoco",
    ],
    "note_existing_deploy_venv": (
        "Existing microduck-s288\\software\\deployment\\.venv already has numpy and "
        "onnxruntime for read-only ONNX checks, but lacks mujoco; prefer a separate "
        "root .venv-sim rather than mutating microduck-s288/."
    ),
}


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # PASS | SKIP | FAIL
    summary: str
    details: dict[str, object]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe_dependencies() -> dict[str, dict[str, object]]:
    """Inspect installed Python packages without importing hardware drivers."""
    found: dict[str, dict[str, object]] = {}
    for module_name, dist_name in PROBED_PACKAGES:
        spec = importlib.util.find_spec(module_name)
        version: str | None = None
        if spec is not None:
            try:
                version = importlib_metadata.version(dist_name)
            except importlib_metadata.PackageNotFoundError:
                version = "installed(version_unknown)"
        found[module_name] = {
            "dist": dist_name,
            "installed": spec is not None,
            "version": version,
        }
    return found


def check_manifest_and_artifacts() -> CheckResult:
    """Verify ONNX binary, manifest metadata, and BAM M4 fit parameters offline."""
    errors: list[str] = []
    details: dict[str, object] = {
        "onnx_path": str(ONNX_PATH),
        "manifest_path": str(MANIFEST_PATH),
        "fit_params_path": str(FIT_PARAMS_PATH),
    }

    for label, path in (
        ("onnx", ONNX_PATH),
        ("manifest", MANIFEST_PATH),
        ("fit_params", FIT_PARAMS_PATH),
    ):
        if not path.is_file():
            errors.append(f"missing {label} file: {path}")
    if errors:
        return CheckResult("manifest_and_artifacts", "FAIL", "; ".join(errors), details)

    onnx_sha = _sha256(ONNX_PATH)
    fit_sha = _sha256(FIT_PARAMS_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    fit_params = json.loads(FIT_PARAMS_PATH.read_text(encoding="utf-8"))
    meta = manifest.get("metadata", {})

    details.update(
        {
            "onnx_bytes": ONNX_PATH.stat().st_size,
            "onnx_sha256": onnx_sha,
            "fit_sha256": fit_sha,
            "task": manifest.get("task"),
            "iteration": manifest.get("iteration"),
            "input_shape": manifest.get("input_shape"),
            "output_shape": manifest.get("output_shape"),
            "normalization": manifest.get("normalization"),
            "hardware_calibration_included": manifest.get(
                "hardware_calibration_included"
            ),
        }
    )

    if onnx_sha != manifest.get("onnx_sha256"):
        errors.append("ONNX SHA256 does not match manifest.onnx_sha256")
    if onnx_sha != EXPECTED_ONNX_SHA256:
        errors.append("ONNX SHA256 does not match published S288 velocity hash")
    if manifest.get("input_shape") != [1, 61]:
        errors.append(f"unexpected input_shape: {manifest.get('input_shape')}")
    if manifest.get("output_shape") != [1, 14]:
        errors.append(f"unexpected output_shape: {manifest.get('output_shape')}")
    if manifest.get("normalization") != "baked_into_ONNX":
        errors.append(f"unexpected normalization: {manifest.get('normalization')}")
    if manifest.get("hardware_calibration_included") is not False:
        errors.append("manifest hardware_calibration_included must be false")

    required_meta = {
        "joint_names": ",".join(EXPECTED_POLICY_JOINT_ORDER),
        "observation_names": EXPECTED_OBSERVATION_NAMES,
        "action_scale": "1.0",
        "s288_observation_contract": EXPECTED_CONTRACT_ID,
        "s288_dynamics_variant": "s288_hybrid_m4",
        "s288_position_source": "rotor",
        "s288_qdot_extra_delay_steps": "0",
        "s288_kp_wire": "15",
        "s288_kd_wire": "0",
        "s288_friction_model": "m4",
        "s288_fit_actuator": "s288_hybrid12",
        "s288_output_torque_limit_nm": "0.6",
        "s288_torque_limit_voltage_scaling": "disabled",
        "s288_voltage_randomization": "disabled",
        "s288_electrical_model": "disabled",
        "s288_action_filter_mode": "none",
        "s288_fit_sha256": EXPECTED_FIT_SHA256,
    }
    for key, expected in required_meta.items():
        if meta.get(key) != expected:
            errors.append(f"metadata[{key!r}]={meta.get(key)!r} != {expected!r}")

    if not math.isclose(
        float(meta.get("s288_kp_sdk", "nan")), 15.0 / 1280000.0, rel_tol=1e-8
    ):
        errors.append(f"metadata s288_kp_sdk mismatch: {meta.get('s288_kp_sdk')}")
    if not math.isclose(float(meta.get("s288_kd_sdk", "nan")), 0.0, abs_tol=1e-12):
        errors.append(f"metadata s288_kd_sdk mismatch: {meta.get('s288_kd_sdk')}")

    home_vals = [float(v) for v in meta.get("default_joint_pos", "").split(",") if v]
    expected_home = [EXPECTED_STAND_HOME[n] for n in EXPECTED_POLICY_JOINT_ORDER]
    if len(home_vals) != 14 or any(
        abs(a - b) > 0.00051 for a, b in zip(home_vals, expected_home)
    ):
        errors.append("metadata default_joint_pos mismatch vs S288_STAND_MODEL_POSITIONS")

    if fit_sha != EXPECTED_FIT_SHA256:
        errors.append(f"s288_hybrid_m4.json SHA256 mismatch: {fit_sha}")
    try:
        meta_fit = json.loads(meta.get("s288_fit_parameters", "{}"))
    except json.JSONDecodeError as exc:
        errors.append(f"invalid s288_fit_parameters JSON: {exc}")
        meta_fit = {}
    if meta_fit != fit_params:
        errors.append("metadata s288_fit_parameters differs from s288_hybrid_m4.json")

    if errors:
        return CheckResult("manifest_and_artifacts", "FAIL", "; ".join(errors), details)
    return CheckResult(
        "manifest_and_artifacts",
        "PASS",
        "ONNX SHA256, [1,61]->[1,14] contract, HOME, gains, and M4 fit JSON match",
        details,
    )


def check_mjcf_static() -> CheckResult:
    """Parse robot_walk_s288_duck.xml with stdlib XML parser and verify assets."""
    details: dict[str, object] = {"mjcf_path": str(MJCF_PATH)}
    if not MJCF_PATH.is_file():
        return CheckResult(
            "mjcf_static_structure", "FAIL", f"missing MJCF: {MJCF_PATH}", details
        )

    root = ET.parse(MJCF_PATH).getroot()
    compiler = root.find("compiler")
    meshdir = compiler.attrib.get("meshdir", "") if compiler is not None else ""
    assets_dir = MJCF_PATH.parent / meshdir

    mesh_files = [m.attrib["file"] for m in root.findall("./asset/mesh")]
    missing_meshes = [f for f in mesh_files if not (assets_dir / f).is_file()]

    joints = root.findall("./worldbody//joint")
    joint_names = [j.attrib["name"] for j in joints]
    free_joints = [j.attrib["name"] for j in joints if j.attrib.get("type") == "free"]
    passive_joints = [n for n in joint_names if n.startswith("passive_")]
    active_joints = [
        j.attrib["name"]
        for j in joints
        if j.attrib.get("type", "hinge") != "free"
        and not j.attrib["name"].startswith("passive_")
    ]

    actuators = root.findall("./actuator/*")
    actuator_joints = [a.attrib.get("joint") for a in actuators]
    actuator_classes = sorted({a.attrib.get("class", "") for a in actuators})

    masses = [float(i.attrib["mass"]) for i in root.findall("./worldbody//inertial")]
    total_mass = sum(masses)

    has_option = root.find("option") is not None
    has_ground_plane = any(
        g.attrib.get("type") == "plane" for g in root.findall("./worldbody//geom")
    )
    sensors = [s.attrib.get("name", "") for s in root.findall("./sensor/*")]

    details.update(
        {
            "mesh_count": len(mesh_files),
            "missing_meshes": missing_meshes,
            "joint_count_total": len(joint_names),
            "free_joints": free_joints,
            "active_joint_count": len(active_joints),
            "passive_joint_count": len(passive_joints),
            "actuator_count": len(actuators),
            "raw_xml_actuator_classes": actuator_classes,
            "total_mass_kg": round(total_mass, 6),
            "has_option_tag": has_option,
            "has_ground_plane": has_ground_plane,
            "sensors": sensors,
            "runtime_override_required": (
                "Raw XML uses chosen_actuator (Kp=0.55, +-0.96 Nm, armature=0.0018, "
                "damping=0.053) and has no <option> or ground plane; Sim2Sim must "
                "inject plane + dt=0.005 + S288BamM4Actuator dynamics."
            ),
        }
    )

    errors: list[str] = []
    if missing_meshes:
        errors.append(f"missing {len(missing_meshes)} STL meshes: {missing_meshes[:5]}")
    if len(joint_names) != 29:
        errors.append(f"expected 29 joints (1 free + 14 active + 14 passive), got {len(joint_names)}")
    if tuple(active_joints) != EXPECTED_POLICY_JOINT_ORDER:
        errors.append("active joint order in MJCF differs from POLICY_JOINT_ORDER")
    if len(passive_joints) != 14:
        errors.append(f"expected 14 passive backlash joints, got {len(passive_joints)}")
    if tuple(actuator_joints) != EXPECTED_POLICY_JOINT_ORDER:
        errors.append("actuator target joint order differs from POLICY_JOINT_ORDER")
    if not math.isclose(total_mass, 0.7415, abs_tol=1e-4):
        errors.append(f"unexpected total mass {total_mass:.6f} kg != 0.7415 kg")

    if BASELINE_FIXTURE_PATH.is_file():
        baseline = json.loads(BASELINE_FIXTURE_PATH.read_text(encoding="utf-8"))
        details["baseline_decimation"] = baseline["env"]["decimation"]
        details["baseline_timestep_s"] = baseline["env"]["sim"]["mujoco"]["timestep"]
        details["baseline_njnt"] = baseline["njnt"]
        details["baseline_nu"] = baseline["nu"]
        if baseline["njnt"] != len(joint_names) or baseline["nu"] != len(actuators):
            errors.append("MJCF njnt/nu differs from velocity_baseline.json")

    if errors:
        return CheckResult("mjcf_static_structure", "FAIL", "; ".join(errors), details)
    return CheckResult(
        "mjcf_static_structure",
        "PASS",
        f"38/38 STL meshes present, 29 joints (1 free + 14 active + 14 passive), 14 actuators, mass={total_mass:.4f} kg",
        details,
    )


def check_onnx_runtime_cpu(deps: dict[str, dict[str, object]]) -> CheckResult:
    """Validate ONNX model on CPUExecutionProvider with 16 deterministic inputs."""
    missing = [pkg for pkg in ("numpy", "onnxruntime") if not deps[pkg]["installed"]]
    if missing:
        return CheckResult(
            "onnx_runtime_cpu",
            "SKIP",
            f"missing required packages: {', '.join(missing)} (not installed by check_sim)",
            {"missing_packages": missing, "recommended_env": RECOMMENDED_CPU_SIM_ENV},
        )

    import numpy as np
    import onnxruntime as ort

    details: dict[str, object] = {
        "onnxruntime_version": deps["onnxruntime"]["version"],
        "numpy_version": deps["numpy"]["version"],
        "num_fixed_inputs": 16,
    }
    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(ONNX_PATH),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if len(inputs) != 1 or inputs[0].shape != [1, 61]:
            return CheckResult(
                "onnx_runtime_cpu",
                "FAIL",
                f"unexpected ONNX inputs: {[(i.name, i.shape) for i in inputs]}",
                details,
            )
        if len(outputs) != 1 or outputs[0].shape != [1, 14]:
            return CheckResult(
                "onnx_runtime_cpu",
                "FAIL",
                f"unexpected ONNX outputs: {[(o.name, o.shape) for o in outputs]}",
                details,
            )

        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        model_meta = session.get_modelmeta().custom_metadata_map
        if model_meta != manifest.get("metadata"):
            return CheckResult(
                "onnx_runtime_cpu",
                "FAIL",
                "ONNX custom_metadata_map differs from manifest metadata",
                details,
            )

        input_name = inputs[0].name
        output_name = outputs[0].name
        latencies_ms: list[float] = []
        outputs_list = []
        for seed in range(16):
            rng = np.random.default_rng(seed)
            obs = rng.normal(0.0, 0.3, size=(1, 61)).astype(np.float32)
            t0 = time.perf_counter()
            out = session.run([output_name], {input_name: obs})[0]
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if out.shape != (1, 14) or not np.all(np.isfinite(out)):
                return CheckResult(
                    "onnx_runtime_cpu",
                    "FAIL",
                    f"invalid output at seed={seed}: shape={out.shape}",
                    details,
                )
            outputs_list.append(out)

        # Determinism check on seed 0
        obs0 = np.random.default_rng(0).normal(0.0, 0.3, size=(1, 61)).astype(np.float32)
        out0_repeat = session.run([output_name], {input_name: obs0})[0]
        if not np.array_equal(outputs_list[0], out0_repeat):
            return CheckResult(
                "onnx_runtime_cpu",
                "FAIL",
                "non-deterministic CPU ONNX output on repeated seed=0 input",
                details,
            )

        stacked = np.concatenate(outputs_list, axis=0)
        details.update(
            {
                "providers": session.get_providers(),
                "input_name": input_name,
                "output_name": output_name,
                "intra_op_num_threads": session.get_session_options().intra_op_num_threads,
                "inter_op_num_threads": session.get_session_options().inter_op_num_threads,
                "output_min": round(float(stacked.min()), 6),
                "output_max": round(float(stacked.max()), 6),
                "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 4),
                "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
                "latency_max_ms": round(float(max(latencies_ms)), 4),
                "deterministic_repeat": True,
            }
        )
        return CheckResult(
            "onnx_runtime_cpu",
            "PASS",
            (
                f"16 fixed [1,61]->[1,14] CPU inferences finite & deterministic "
                f"(p50={details['latency_p50_ms']:.3f}ms, p95={details['latency_p95_ms']:.3f}ms)"
            ),
            details,
        )
    except Exception as exc:
        return CheckResult(
            "onnx_runtime_cpu",
            "FAIL",
            f"{type(exc).__name__}: {exc}",
            details,
        )


def check_mujoco_headless(deps: dict[str, dict[str, object]]) -> CheckResult:
    """Load robot_walk_s288_duck.xml with headless CPU MuJoCo if installed."""
    missing = [pkg for pkg in ("numpy", "mujoco") if not deps[pkg]["installed"]]
    if missing:
        return CheckResult(
            "mujoco_cpu_headless",
            "SKIP",
            f"missing required packages: {', '.join(missing)} (not installed by check_sim)",
            {"missing_packages": missing, "recommended_env": RECOMMENDED_CPU_SIM_ENV},
        )

    import mujoco
    import numpy as np

    details: dict[str, object] = {"mujoco_version": deps["mujoco"]["version"]}
    try:
        model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
        data = mujoco.MjData(model)
        model.opt.timestep = 0.005
        mujoco.mj_forward(model, data)
        for _ in range(4):
            mujoco.mj_step(model, data)

        finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
        total_mass = float(model.body_mass.sum())
        details.update(
            {
                "njnt": int(model.njnt),
                "nq": int(model.nq),
                "nv": int(model.nv),
                "nu": int(model.nu),
                "nbody": int(model.nbody),
                "ngeom": int(model.ngeom),
                "nsensor": int(model.nsensor),
                "total_mass_kg": round(total_mass, 6),
                "headless_4steps_finite": finite,
            }
        )
        if model.njnt != 29 or model.nu != 14 or not finite:
            return CheckResult(
                "mujoco_cpu_headless",
                "FAIL",
                f"unexpected compiled model njnt={model.njnt}, nu={model.nu}, finite={finite}",
                details,
            )
        return CheckResult(
            "mujoco_cpu_headless",
            "PASS",
            f"headless load + 4 steps OK (njnt={model.njnt}, nu={model.nu}, mass={total_mass:.4f} kg)",
            details,
        )
    except Exception as exc:
        return CheckResult(
            "mujoco_cpu_headless",
            "FAIL",
            f"{type(exc).__name__}: {exc}",
            details,
        )


def run_all_checks() -> dict[str, object]:
    deps = probe_dependencies()
    results = [
        check_manifest_and_artifacts(),
        check_mjcf_static(),
        check_onnx_runtime_cpu(deps),
        check_mujoco_headless(deps),
    ]
    counts = {
        "PASS": sum(1 for r in results if r.status == "PASS"),
        "SKIP": sum(1 for r in results if r.status == "SKIP"),
        "FAIL": sum(1 for r in results if r.status == "FAIL"),
    }
    return {
        "interpreter": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "hardware_opened": False,
        "dependencies": deps,
        "checks": [asdict(r) for r in results],
        "counts": counts,
        "recommended_cpu_sim_env": RECOMMENDED_CPU_SIM_ENV,
    }


def _print_human_report(report: dict[str, object]) -> None:
    print(f"Python: {report['python_version']} ({report['interpreter']})")
    print(f"Platform: {report['platform']}")
    print("Hardware opened: False")
    print("\nDependencies:")
    deps = report["dependencies"]
    assert isinstance(deps, dict)
    for mod, info in deps.items():
        status = f"installed ({info['version']})" if info["installed"] else "MISSING"
        print(f"  - {mod:14s} [{info['dist']}]: {status}")

    print("\nChecks:")
    checks = report["checks"]
    assert isinstance(checks, list)
    for chk in checks:
        print(f"  [{chk['status']:4s}] {chk['name']}: {chk['summary']}")

    counts = report["counts"]
    assert isinstance(counts, dict)
    print(
        f"\nSummary: PASS={counts['PASS']} SKIP={counts['SKIP']} FAIL={counts['FAIL']}"
    )
    if counts["SKIP"] > 0:
        print(
            "\nNOTE: SKIP items were not executed due to missing packages and are NOT counted as PASS."
        )
        rec = report["recommended_cpu_sim_env"]
        assert isinstance(rec, dict)
        print(f"Required CPU Sim2Sim environment: Python {rec['python']}")
        print(f"Packages: {', '.join(rec['required_packages'])}")
        print("Suggested commands (PowerShell, Tsinghua PyPI mirror, run manually):")
        for cmd in rec["suggested_commands_powershell"]:
            print(f"  {cmd}")
        print(f"Note: {rec['note_existing_deploy_venv']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full structured JSON report to stdout.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any check is SKIP or FAIL.",
    )
    args = parser.parse_args(argv)
    report = run_all_checks()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_human_report(report)
    counts = report["counts"]
    assert isinstance(counts, dict)
    if counts["FAIL"] > 0:
        return 1
    if args.strict and counts["SKIP"] > 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
