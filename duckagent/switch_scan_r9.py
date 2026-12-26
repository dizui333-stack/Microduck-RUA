"""Experimental scan for an unseen next target, using relative gyro rotation only."""
import math


class SwitchScan:
    def __init__(self, listener):
        self.listener = listener
        self.yaw = 0.
        self.previous_target = None
        self.events = []
        self.active = False

    def tick(self, t, cmd, rate):
        self.listener(t, cmd, rate)
        self.yaw = math.remainder(self.yaw + rate * .02, math.tau)

    def begin(self, index, target, skill, *, interrupted=False):
        self.active = (not interrupted and skill == "approach" and self.previous_target is not None
                       and self.previous_target != target)
        if target is not None:
            self.previous_target = target
        self.index = index
        self.start_yaw = self.yaw
        # When facing away, sweep back toward the initial field of view.
        self.direction = -1 if self.yaw > math.pi / 4 else 1

    def speed(self, missing):
        if missing == 1:
            self.events.append(dict(step=self.index, yaw=self.start_yaw, direction=self.direction))
        return self.direction * (.69 if self.direction == 1 and missing < 10 else .8)

