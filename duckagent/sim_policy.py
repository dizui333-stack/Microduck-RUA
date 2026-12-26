"""50 Hz velocity policy, exclusively for an in-memory MuJoCo scene."""
import mujoco as mj
import numpy as np
import onnxruntime as ort
from .check_sim import ONNX_PATH
from .sim_scene import assemble_scene, reset_scene, TRAINING_DECIMATION
from .sim_s288 import M4


class Walker:
    def __init__(self, lag=4, clip=True, dq_lag=1, *, decorate=None):
        if dq_lag not in (0, 1):
            raise ValueError("dq_lag must be 0 or 1 policy period")
        self.dq_lag = dq_lag
        self.scene = s = assemble_scene(decorate=decorate)
        self.model = s.model
        self.data = mj.MjData(s.model)
        self.motor = M4(s, lag)
        self.clip = clip
        # Deployment rounds the MJCF joint bounds to four decimals.
        self.limits = np.round(s.model.jnt_range[list(s.mapping.active_joint_ids)].T, 4)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(ONNX_PATH), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.reset()

    def reset(self):
        self.motor.reset()
        reset_scene(self.scene, self.data)
        self.last = np.zeros(14, dtype=np.float32)
        self.dq = np.zeros(14)
        self.clipped = 0

    def rotation(self):
        # xmat lags qpos by one integration substep unless forward is recomputed.
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, self.data.qpos[3:7])
        return mat.reshape(3, 3)

    def observe(self, vx, wz):
        if not (-.4 <= vx <= .4 and -1 <= wz <= 1):
            raise ValueError("command outside velocity policy range")
        x = np.zeros((1,61), dtype=np.float32)
        x[0,:3] = self.data.qvel[3:6]
        x[0,3:6] = -self.rotation()[2]
        x[0,6:20] = self.data.qpos[self.motor.q] - self.scene.home_qpos_active
        x[0,20:34] = self.dq if self.dq_lag else self.data.qvel[self.motor.v]
        x[0,34:48] = self.last
        x[0,48:51] = vx, 0., wz
        if not np.isfinite(x).all():
            raise FloatingPointError("nonfinite observation")
        return x

    def tick(self, vx=0., wz=0., *, smooth_stop=False):
        obs = self.observe(vx, wz)
        action = self.session.run(None, {self.input: obs})[0]
        if action.shape != (1,14) or not np.isfinite(action).all():
            raise FloatingPointError("bad policy output")
        self.dq = self.data.qvel[self.motor.v].copy()
        if smooth_stop:
            if vx or wz:
                raise ValueError("tail smoothing requires zero command")
            # Feedback must describe the filtered action actually issued.
            self.last = .9 * action[0] + .1 * self.last
        else:
            self.last = action[0].copy()
        target = self.scene.home_qpos_active + self.last
        if self.clip:
            limited = np.clip(target, *self.limits)
            self.clipped += int(np.count_nonzero(limited != target))
            target = limited
        for _ in range(TRAINING_DECIMATION):
            self.motor.step(self.data, target)
        return obs
