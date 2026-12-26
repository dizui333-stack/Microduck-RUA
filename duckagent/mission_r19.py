"""R19. Bounded, simulation-only mission planning. No scene labels, coordinates or scoring inputs."""
from dataclasses import dataclass, field, asdict
import re

COLORS = ("green", "red")
NAMES = dict(绿球="green", 红球="red")
LOSSES = {"target_lost", "find_timeout", "search_budget", "recovery_timeout"}
ARMS = ("fixed", "reactive", "memory")
MAX_GOALS = 8
MAX_ACTIONS = 20
DEADLINE = 6000  # 120 s, separate tail-stop budget inside the frozen executor


@dataclass(frozen=True)
class Goal:
    kind: str
    target: str = ""
    seconds: int = 0
    alternative: str = ""
    retry: bool = False


def parse(text):
    """Full match only. A patrol gives permission to defer one visit, never to skip it."""
    if not isinstance(text, str) or not 1 <= len(text) <= 180:
        raise ValueError("请使用 1 至 180 字的任务指令")
    result = []
    for part in re.split(r"[，,；;]", text.strip().removesuffix("。")):
        item = re.sub(r"^(?:先|再|然后|最后)", "", part.strip(), count=1)
        if item in ("回到首站", "去开场看到的球", "去上次等待时看到的球"):
            result.append(Goal({"回到首站": "first", "去开场看到的球": "opening",
                                "去上次等待时看到的球": "checkpoint"}[item]))
        elif m := re.fullmatch("等待([1-5])秒", item):
            result.append(Goal("wait", seconds=int(m[1])))
        elif m := re.fullmatch("巡访(红球|绿球)和(红球|绿球)", item):
            a, b = map(NAMES.get, m.groups())
            if a == b:
                raise ValueError("巡访需要两个不同目标")
            result.extend((Goal("patrol", a), Goal("partner", b)))
        elif m := re.fullmatch("去(红球|绿球)(?:（(?:(允许重找一次)|找不到改去(红球|绿球))）)?", item):
            a, again, b = m.groups()
            if a == b:
                raise ValueError("替代目标必须不同")
            result.append(Goal("visit", NAMES[a], alternative=NAMES.get(b, ""), retry=bool(again)))
        else:
            raise ValueError("不支持的步骤，请核对指令：" + item[:30])
    if len(result) > MAX_GOALS:
        raise ValueError("最多八个子任务")
    return tuple(result)


@dataclass
class Objects:
    opening: tuple | None = None
    checkpoint: tuple | None = None
    last_seen: dict = field(default_factory=dict)
    sightings: dict = field(default_factory=dict)
    current: tuple = ()
    tick: int = -1

    def update(self, tick, visible, *, checkpoint=False):
        if type(tick) is not int or tick < 0 or tick < self.tick or not set(visible) <= set(COLORS):
            raise ValueError("invalid camera observation")
        self.current = tuple(sorted(set(visible)))
        if self.opening is None:
            self.opening = self.current
        if checkpoint:
            self.checkpoint = self.current
        for color in self.current:
            if self.last_seen.get(color) != tick:
                self.sightings[color] = self.sightings.get(color, 0) + 1
            self.last_seen[color] = tick
        self.tick = tick

    def unique(self, key):
        frame = {"opening": self.opening, "checkpoint": self.checkpoint}[key]
        return frame[0] if frame and len(frame) == 1 else None


def run(text, port, *, arm="memory", followup=None):
    """port exposes only sense(), act(), cancelled(). Followup is called AFTER the prefix."""
    if arm not in ARMS:
        raise ValueError("unknown planner")
    return run_goals(parse(text),port,arm=arm,followup=followup)


def run_goals(plan, port, *, arm="memory", followup=None, version=None):
    goals = list(plan)
    completed = []
    visits = []
    events = []
    memory = Objects() if arm == "memory" else None
    pending = list(enumerate(goals, 1))
    visible = ()
    tick = -1
    actions = replans = 0

    def record(kind, **kw):
        events.append(dict(kind=kind, tick=tick, **kw))

    def finish(reason):
        return dict(arm=arm, reason=reason, steps=len(goals), completed=completed,
                    visits=visits, actions=actions, replans=replans, events=events,
                    pending=[i for i, _ in pending], memory=asdict(memory) if memory else None)

    def sense(checkpoint=False):
        nonlocal tick, visible
        now, colors = port.sense()
        if type(now) is not int or now < 0 or now < tick or not set(colors) <= set(COLORS):
            raise ValueError("invalid observation")
        tick, visible = now, tuple(sorted(set(colors)))
        if memory:
            memory.update(tick, visible, checkpoint=checkpoint)
        record("camera", visible=visible, checkpoint=checkpoint)

    def replan(cause, **kw):
        nonlocal replans
        replans += 1
        record("replan", cause=cause, **kw)

    def step(action):
        nonlocal actions, tick
        if port.cancelled():
            return "cancelled"
        if actions >= MAX_ACTIONS or tick >= DEADLINE - 5:
            return "budget"
        actions += 1
        record("dispatch", goal=idx, number=actions, action=action)
        binding = {} if version is None else dict(version=version,goal=idx,number=actions)
        receipt = port.act(action, len(completed) + 1, **binding)
        if type(receipt["tick"]) is not int or receipt["tick"] < tick:
            return "bad_receipt"
        tick = receipt["tick"]
        record("receipt", goal=idx, number=actions, **{k:v for k,v in receipt.items() if k!="tick"})
        if not all(receipt[k] is True for k in ("safe", "stopped", "settled")):
            return "unsafe"
        if port.cancelled() or receipt["reason"] == "cancelled":
            return "cancelled"
        if receipt["ok"] is not True:
            return receipt["reason"] if receipt["reason"] in LOSSES else "failed"
        expected = {"find": "found_3_consecutive_frames", "approach": "goal_zone_settled",
                    "wait": "wait_completed"}[action["skill"]]
        if receipt["reason"] != expected:
            return "bad_receipt"
        sense(checkpoint=action["skill"] == "wait")
        return None

    if port.cancelled():
        return finish("cancelled")
    sense()
    record("plan", goals=[asdict(g) for g in goals])
    ranked = set()
    repairs = set()
    while True:
        if port.cancelled():
            return finish("cancelled")
        if not pending:
            if not followup:
                return finish("done")
            continuation = followup()
            followup = None
            if port.cancelled():
                return finish("cancelled")
            if not continuation:
                return finish("done")
            try:
                extra = parse(continuation)
            except ValueError:
                return finish("invalid_followup")
            if len(goals) + len(extra) > MAX_GOALS:
                return finish("invalid_followup")
            pending.extend(enumerate(extra, len(goals)+1))
            goals.extend(extra)
            record("append", goals=[asdict(g) for g in extra])
            sense()
        idx, goal = pending[0]
        if goal.kind == "patrol" and idx not in ranked:
            ranked.add(idx)
            if arm != "fixed" and goal.target not in visible and pending[1][1].target in visible:
                pending[:2] = pending[1], pending[0]
                replan("visible_first", order=[x for x,_ in pending[:2]])
                continue
        target = goal.target
        if goal.kind == "first":
            target = visits[0] if visits else None
        elif goal.kind in ("opening", "checkpoint"):
            target = memory.unique(goal.kind) if memory else None
            record("recall", source=goal.kind, target=target)
        if goal.kind == "wait":
            err = step(dict(skill="wait", seconds=goal.seconds))
        elif not target:
            return finish("ask")
        else:
            err = None
            if target not in visible or (idx in repairs and goal.retry):
                err = step(dict(skill="find", target=target))
                if not err and target not in visible:
                    err = "target_lost"
            if not err:
                err = step(dict(skill="approach", target=target))
        if err:
            if err not in LOSSES or arm == "fixed" or idx in repairs:
                return finish(err)
            repairs.add(idx)
            if goal.alternative:
                pending[0] = (idx, Goal("visit", goal.alternative))
                replan("substitute", goal=idx, failed=target, target=goal.alternative)
            elif goal.retry:
                replan("reacquire", goal=idx, target=target)
            elif (goal.kind in ("patrol", "partner") and len(pending)>1
                  and pending[1][0] == idx + (1 if goal.kind=="patrol" else -1)
                  and pending[1][0] not in repairs):
                pending[:2] = pending[1], pending[0]
                replan("defer", goal=idx, order=[x for x,_ in pending[:2]])
            else:
                return finish(err)
            sense()
            continue
        if port.cancelled():
            return finish("cancelled")
        if target:
            visits.append(target)
        completed.append(idx)
        pending.pop(0)
        record("complete", goal=idx, target=target, remaining=[i for i,_ in pending])

