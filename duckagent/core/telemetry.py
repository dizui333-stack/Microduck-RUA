"""Side-channel telemetry, sampled after each 50 Hz step. No changes to physics."""
import hashlib
import numpy as np


class VelocityLog:
    def __init__(self, world, listener=None):
        self.rows = []
        self.world = world
        self.listener = listener
        world.motion_listener = self.sample

    def sample(self, *args):
        v = self.world.w.data.qvel
        self.rows.append((float(v[0]),float(v[1]),float(v[5])))
        if self.listener:
            self.listener(*args)

    def array(self):
        return np.asarray(self.rows,dtype=np.float64).reshape(-1,3)


def digest(data):
    return hashlib.sha256(data.tobytes()).hexdigest()


def check_stop(states, velocities, start, end):
    """Mirror run_plan._run_tail_settle. The first steady sample starts the clock at zero."""
    if not 0 <= start < end <= len(states) or end > len(velocities):
        raise ValueError("tail boundary")
    segment = velocities[start:end]
    zero = not np.any(np.asarray(states[start:end])[:,-2:])
    steady = (np.linalg.norm(segment[:,:2],axis=1)<.03) & (np.abs(segment[:,2])<.10)
    longest = streak = 0
    for good in steady:
        streak = streak+1 if good else 0
        longest = max(streak,longest)
    return bool(zero), bool(streak>=51), max(0,longest-1)*.02


def audit_receipt(states, velocities, e):
    zero, settled, dwell = check_stop(states,velocities,e["tail_start"],e["tick"])
    if not zero or settled!=e["settled"] or abs(dwell-e["dwell"])>1e-7:
        raise ValueError("tail telemetry and receipt disagree")
    if e["safe"] and not (settled and e["stopped"]):
        raise ValueError("unsafe receipt")

