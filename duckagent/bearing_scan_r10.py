"""Passive RGB bearings and body gyro only. No scene or pose input."""
from collections import deque
import math
from .switch_scan_r9 import SwitchScan


class BearingScan(SwitchScan):
    def __init__(self, listener, detector):
        super().__init__(listener)
        self.detector = detector
        self.samples = {color: deque(maxlen=4) for color in ("red","green")}
        self.now = 0.
        self.frame_time = -1.
        self.decisions = []
        self.adaptive_budget = False

    def tick(self,t,cmd,rate):
        super().tick(t,cmd,rate)
        self.now = t

    def frame(self,rgb,obs,primary,hit,vx,rate):
        t = obs.received_mono_s
        if t <= self.frame_time or not 0 <= self.now-t <= .15:
            return
        self.frame_time = t
        other = "green" if primary=="red" else "red"
        measurement = self.detector(rgb,other)
        if not measurement:
            return
        x,area = measurement
        if not (-1 <= x <= 1 and .0004 <= area <= .25):
            return
        # Camera FOV is vertical, pixel bearing normalized to [-1,1].
        offset = -math.atan(x * (16/9) * math.tan(math.radians(32)))
        self.samples[other].append((t,self.yaw+offset))

    def begin(self,index,target,skill,*,interrupted=False):
        super().begin(index,target,skill,interrupted=interrupted)
        if not self.active:
            return
        recent = [(t,b) for t,b in self.samples[target] if 0 <= self.now-t <= 18.]
        reason = "insufficient_rgb"
        original = self.direction
        if len(recent)>=3 and recent[-1][0]-recent[0][0] <= .6:
            angles = [math.remainder(b-self.yaw,math.tau) for _,b in recent]
            if max(angles)-min(angles) < .3 and all(.35 < abs(a) < 2.85 for a in angles):
                self.direction = 1 if sum(angles)>0 else -1
                reason = "bearing"
            else:
                reason = "uncertain_bearing"
        elif not recent and 0 < self.yaw < math.pi/3:
            # With no sighting in the traversed sector, continue the short left sweep.
            self.direction = 1
            reason = "continue_sweep"
        self.decisions.append(dict(step=index, reason=reason, default=original,
                                   chosen=self.direction, samples=len(recent),
                                   age=self.now-recent[-1][0] if recent else None))

    def extra_budget(self):
        # Only an initial, already moving sweep may continue. Never restart a terminal stop.
        progress=self.direction*math.remainder(self.yaw-self.start_yaw,math.tau)
        count=20 if .30 <= progress < 2.85 else 0
        if self.events:
            self.events[-1].update(progress_at_limit=progress,extra_scans=count)
        return count

    def speed(self,missing):
        speed=super().speed(missing)
        if missing==8:
            progress=self.direction*math.remainder(self.yaw-self.start_yaw, math.tau)
            self.events[-1]["progress"]=progress
        return speed

