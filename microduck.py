"""Unified entry point for the Microduck CPU simulation. No implicit API calls."""
import argparse
import hashlib
import importlib.metadata as packages
import json
from pathlib import Path
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parent


def check_files(manifest):
    problems = []
    hashes = json.loads((BASE / "checks" / manifest).read_text(encoding="utf8"))
    for name, digest in hashes.items():
        path = BASE / name
        if not path.is_file():
            problems.append("Missing " + name)
            continue
        data = path.read_bytes()
        if path.suffix in (".xml", ".json", ".py", ".csv"):
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            problems.append("Hash mismatch " + name)
    if problems:
        raise RuntimeError(f"{len(problems)} file checks failed. " + ", ".join(problems[:3]) +
                           ". See README.md for the pinned microduck-s288 checkout.")
    print(f"{manifest} OK ({len(hashes)} files)", flush=True)


def doctor():
    check_files("frozen.json")
    print("Python", sys.version.split()[0])
    for name in ("mujoco", "numpy", "onnxruntime", "imageio-ffmpeg"):
        print(name, packages.version(name))
    from duckagent.sim_r13 import Walker, arena, lighting, mj, Session
    robot = Walker(lag=0, decorate=arena)
    lighting(robot.scene)
    with mj.Renderer(robot.model, 144, 256) as eye:
        session = Session(robot, eye, "search", lambda: False, None)
        observation = session.observe("green")
        robot.tick()
        if (not observation["visible"] or robot.last.shape != (14,) or
                robot.session.get_providers()[0] != "CPUExecutionProvider"):
            raise RuntimeError("Camera or CPU policy check failed")
    print("CPU policy, head RGB, green detection and one simulation tick OK")


def module(*args):
    subprocess.run([sys.executable, "-B", "-m", *args], check=True, cwd=BASE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["demo", "doctor", "verify", "test", "smoke", "evaluate", "report"],
                        nargs="?", default="demo")
    parser.add_argument("--out", type=Path, help="new folder for smoke/evaluate only")
    args = parser.parse_args()
    cmd = args.command
    if args.out and cmd not in ("smoke", "evaluate"):
        parser.error("--out requires smoke or evaluate")
    if cmd == "report":
        import webbrowser
        if not webbrowser.open((BASE / "index.html").as_uri()):
            raise RuntimeError("Open index.html in a local browser")
    elif cmd == "verify":
        check_files("evidence.json")
        module("checks.metrics")
        from checks.portfolio import render
        if render() != (BASE / "index.html").read_text(encoding="utf8"):
            raise RuntimeError("Rebuild the report with python -m checks.portfolio")
        print("Paired missions and stress report verified")
    elif cmd == "doctor":
        doctor()
    else:
        check_files("frozen.json")
        if cmd == "demo":
            module("duckagent.lab_r17")
        elif cmd == "test":
            for suite in ("tests", "sim_tests"):
                for pattern in ("test_r17.py", "test_safety.py", "test_r19.py", "test_paired.py"):
                    if (BASE/"duckagent"/suite/pattern).is_file():
                        module("unittest", "discover", "-s", "duckagent/"+suite, "-p", pattern)
            module("unittest", "discover", "-s", "checks", "-p", "test_*.py")
        else:
            out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="microduck-")) / cmd
            out.mkdir(exist_ok=False, parents=True)
            print(out, flush=True)
            if cmd == "smoke":
                module("duckagent.smoke_r17", str(out))
            else:
                module("duckagent.eval_r17", str(out / "scenarios"))
                module("duckagent.holdout_r17", str(out / "holdout"))
                from checks.metrics import offline
                print(json.dumps(offline(out), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        sys.exit(f"{type(error).__name__}: {error}")

