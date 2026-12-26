"""Host-side authorization. Never derive a grant from a proposed skill."""
from dataclasses import dataclass
from ..mission_r19 import COLORS, LOSSES, MAX_ACTIONS, MAX_GOALS, DEADLINE


@dataclass(frozen=True)
class Grant:
    version: int
    goal: int
    number: int
    tick: int
    skill: str
    target: str = ""
    seconds: int = 0

    def action(self):
        if self.skill == "wait":
            return dict(skill="wait", seconds=self.seconds)
        return dict(skill=self.skill, target=self.target)


class Authority:
    """Owned by the simulation thread. Only authenticated host input may extend the plan."""
    def __init__(self, goals, version, arm):
        if type(version) is not int or version < 1 or arm not in ("fixed","reactive","memory"):
            raise ValueError("invalid revision or mode")
        self.version = version
        self.arm = arm
        self.goals = []
        self.pending = []
        self.visits = []
        self.repaired = set()
        self.alternative = {}
        self.must_find = False
        self.found = False
        self.opening = self.checkpoint = None
        self.waited = False
        self.last_tick = -1
        self.number = 0
        self.active = self.grant = None
        self.closed = False
        self.extend(goals)

    def extend(self, goals):
        if (self.closed or self.pending or self.active or not goals or
                len(goals)+len(self.goals)>MAX_GOALS):
            raise PermissionError("cannot extend this plan")
        self.pending.extend(range(len(self.goals)+1, len(self.goals)+len(goals)+1))
        self.goals.extend(goals)

    def revoke(self):
        self.closed = True
        self.grant = self.active = None

    def _loss(self):
        idx = self.pending[0]
        goal = self.goals[idx-1]
        self.found = False
        if self.arm == "fixed" or idx in self.repaired:
            self.revoke()
            return
        self.repaired.add(idx)
        if goal.alternative in COLORS:
            self.alternative[idx] = goal.alternative
        elif goal.retry:
            self.must_find = True
        elif (goal.kind in ("patrol", "partner") and len(self.pending)>1 and
              self.pending[1] == idx + (1 if goal.kind=="patrol" else -1)
              and self.pending[1] not in self.repaired):
            self.pending[:2] = self.pending[1], idx
        else:
            self.revoke()

    def observe(self, tick, visible):
        if type(tick) is not int or tick < max(0,self.last_tick) or self.active:
            raise PermissionError("invalid observation")
        visible = frozenset(visible)
        if not visible.issubset(COLORS):
            raise ValueError("unknown color")
        self.last_tick = tick
        self.grant = None
        if self.opening is None:
            self.opening = visible
        if self.waited:
            self.checkpoint = visible
            self.waited = False
        if self.closed or not self.pending or self.number>=MAX_ACTIONS or tick>=DEADLINE-5:
            return
        idx = self.pending[0]
        goal = self.goals[idx-1]
        if (self.arm != "fixed" and goal.kind=="patrol" and not self.found and
                self.pending[1:2]==[idx+1] and idx not in self.repaired and
                idx+1 not in self.repaired and goal.target not in visible and
                self.goals[idx].target in visible):
            self.pending[:2] = idx+1, idx
            idx += 1
            goal = self.goals[idx-1]
        target = self.alternative.get(idx, goal.target)
        if goal.kind == "first":
            target = self.visits[0] if self.visits else None
        elif goal.kind in ("opening","checkpoint"):
            saved = self.opening if goal.kind=="opening" else self.checkpoint
            target = next(iter(saved)) if self.arm=="memory" and saved and len(saved)==1 else None
        if goal.kind=="wait":
            if type(goal.seconds) is int and 1 <= goal.seconds <= 5:
                self.grant = Grant(self.version,idx,self.number+1,tick,"wait",seconds=goal.seconds)
        elif target in COLORS:
            if self.found and target not in visible:
                self._loss()
                return
            skill = "find" if self.must_find or target not in visible else "approach"
            self.grant = Grant(self.version,idx,self.number+1,tick,skill,target)

    def consume(self, action, *, version, goal, number, tick):
        g = self.grant
        if (self.closed or self.active or g is None or type(action) is not dict or
                any(type(v) is not int for v in (version,goal,number,tick)) or
                (version,goal,number,tick)!=(g.version,g.goal,g.number,g.tick)
                or action != g.action() or any(type(v) is not type(action[k]) for k,v in g.action().items())):
            raise PermissionError("not authorized for this skill, goal, frame or version")
        self.active, self.grant = g, None
        self.number = number
        return g

    def finish(self, g, receipt):
        if self.closed or self.active is not g or g is None:
            raise PermissionError("unmatched receipt")
        self.active = None
        if (type(receipt.get("tick")) is not int or receipt["tick"] <= g.tick
                or type(receipt.get("ok")) is not bool
                or (receipt["ok"] and receipt["reason"] != {
                    "find":"found_3_consecutive_frames","wait":"wait_completed",
                    "approach":"goal_zone_settled"}[g.skill])):
            self.revoke()
            raise PermissionError("invalid receipt")
        self.last_tick = receipt["tick"]
        if not all(receipt[k] is True for k in ("safe","stopped","settled")):
            self.revoke()
        elif not receipt["ok"]:
            if receipt["reason"] in LOSSES:
                self._loss()
            else:
                self.revoke()
        elif g.skill=="find":
            self.must_find = False
            self.found = True
        else:
            self.found = self.must_find = False
            self.pending.pop(0)
            if g.skill=="wait":
                self.waited = True
            else:
                self.visits.append(g.target)

