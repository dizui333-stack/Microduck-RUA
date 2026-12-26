"""CPU approximation of the training S288 Hybrid M4 model (no hardware I/O)."""
from collections import deque
import math
import mujoco as mj
import numpy as np


class M4:
    """Owns dynamic parameters of one scene. Do not share a model across rollouts."""
    def __init__(self, scene, lag=4):
        if type(lag) is not int or lag not in (0, 3, 4, 5, 6):
            raise ValueError("extra lag must be 0 or 3..6 physics steps")
        self.m = scene.model
        self.p = scene.fit_params
        self.q = np.array(scene.mapping.active_qpos_adrs)
        self.v = np.array(scene.mapping.active_dof_adrs)
        self.a = np.array(scene.mapping.active_actuator_ids)
        delay = self.p["command_delay"] / self.m.opt.timestep
        self.frac = delay - math.floor(delay)
        self.history = deque(maxlen=lag + math.floor(delay) + 2)
        self.k = 288.35**2 * self.p["ratio"] * 15 / 1280000
        self.reset()

    def reset(self):
        self.history.clear()
        # Rhoban/bam 62bd8ce, bam/mjlab.py:225-232. Only the active DOFs.
        self.m.dof_solref[self.v] = (-5e4, -200.)
        self.m.dof_solimp[self.v] = (.99, .9999, .001, .5, 2.)
        self.m.dof_damping[self.v] = self.p["friction_viscous"]
        self.m.dof_frictionloss[self.v] = 0.

    def delayed(self, target):
        x = np.asarray(target, dtype=float).copy()
        if x.shape != (14,) or not np.isfinite(x).all():
            raise ValueError("invalid joint target")
        if not self.history:
            self.history.extend([x] * self.history.maxlen)
        else:
            self.history.append(x)
        return self.frac * self.history[0] + (1 - self.frac) * self.history[1]

    def friction(self, motor, external, velocity):
        p = self.p
        load = np.abs(external - motor)
        s = np.exp(-(np.abs(velocity)/p["dtheta_stribeck"])**p["alpha"])
        return (p["friction_base"] + p["load_friction_base"]*load
                + s*(p["friction_stribeck"] + p["load_friction_stribeck"]*load))

    def step(self, d, target):
        goal = self.delayed(target)
        torque = np.clip(self.k * (goal - d.qpos[self.q]), -.6, .6)
        # Previous solve: remove only the DOF's own dry friction, retaining contacts.
        own = np.zeros(self.m.nv)
        rows = slice(d.ne, d.ne + d.nf)
        dry = d.efc_type[rows] == mj.mjtConstraint.mjCNSTR_FRICTION_DOF
        own[d.efc_id[rows][dry]] = d.efc_force[rows][dry]
        external = (d.qfrc_constraint - d.qfrc_bias - own)[self.v]
        self.m.dof_frictionloss[self.v] = self.friction(
            d.qfrc_actuator[self.v], external, d.qvel[self.v])
        d.ctrl[self.a] = torque
        mj.mj_step(self.m, d)
