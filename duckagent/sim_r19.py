"""R19 adapter. Host controls perturbations. The planner receives colors, ticks and receipts only."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .core.dispatch import Port, execute, Revoked
from .mission_r19 import parse, ARMS
from .sim_nav import layout
from .sim_r13 import Session, Walker, arena, lighting, mj

SCENES = ("search", "swapped", "lost", "returning", "both", "recover", "late_loss")


def arrange(case, t, shift):
    if case == "swapped":
        red, green, screen = layout("search", t, shift)
        return green, red, screen
    if case == "returning":
        red, green, screen = layout("lost", t, shift)
        if t >= 18:
            red[2] = green[2]
        return red, green, screen
    if case == "both":
        red, green, screen = layout("search", t, shift)
        red[:2] = [.93, -.08 + shift]
        return red, green, screen
    if case == "late_loss":
        red, green, screen = layout("search", t, shift)
        if t >= 18:
            red[2] = -2.
        return red, green, screen
    return layout(case, t, shift)


def simulate(text, out, *, arm="memory", scene="search", lag=0, shift=0., followup=None,
             cancelled=lambda: False):
    if scene not in SCENES or lag not in (0,3,4) or not -.15 <= shift <= .15:
        raise ValueError("unsupported setup")
    goals = parse(text)
    if arm not in ARMS:
        raise ValueError("arm")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    walker = Walker(lag=lag, decorate=arena)
    walker.scenario_layout = arrange
    lighting(walker.scene)
    with mj.Renderer(walker.model, 144, 256) as eye:
        robot = Session(walker, eye, scene, cancelled, None)
        robot.interrupting = False
        # Session constructs World at offset zero. Apply the test fixture before frame 0.
        robot.world.shift = shift
        robot.world.place()
        try:
            report,frames,log = execute(robot,goals,cancelled=cancelled,version=1,arm=arm,followup=followup)
        except Revoked:
            return dict(reason="cancelled",visits=[],replans=0,sim_s=robot.world.tick/50,
                        contacts=robot.world.contacts,fallen=bool(robot.world.fallen),events=[])
        w = robot.world
        states = np.asarray(w.trace).reshape(-1,46)
        velocities = log.array()
        pictures = np.asarray([w.frames[i] for _,i in frames])
        report.update(text=text, scene=scene, lag=lag, shift=shift, ticks=w.tick,
                      sim_s=w.tick/50, contacts=w.contacts, fallen=bool(w.fallen),
                      warning=bool(w.w.data.warning.number.any()),
                      velocity_sha256=hashlib.sha256(velocities.tobytes()).hexdigest(),
                      initial=hashlib.sha256(pictures[:1].tobytes()).hexdigest(),
                      trajectory=hashlib.sha256(states.tobytes()).hexdigest())
        np.savez_compressed(out/"trace.npz", states=states, velocities=velocities, rgb=pictures,
                            camera_ticks=np.array([i for i,_ in frames]))
        (out/"run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                               allow_nan=False), encoding="utf8")
        return report

