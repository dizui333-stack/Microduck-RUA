"""Causal, advisory-only recovery. One instance per plan, no tool dispatch."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Feedback:
    episode: str
    action_id: str
    step: int
    completed: int
    kind: str
    time_s: float
    remaining_s: float
    observed_s: float | None = None
    visible: bool | None = None
    stopped: bool | None = None
    allow_search: bool = False
    terminal: bool = False
    cancelled: bool = False
    collision: bool = False
    fallen: bool = False
    uncertain: bool = False

@dataclass(frozen=True)
class Advice:
    action: str
    reason: str

def number(v):
    return type(v) in (float,int) and isfinite(v) and v >= 0

class Recovery:
    """A new id and fresh observation are required for each retry."""
    def __init__(self, episode, steps):
        if not isinstance(episode,str) or not episode or type(steps)!=int or steps<1:
            raise ValueError("invalid plan identity or size")
        self.episode,self.steps=episode,steps
        self.seen={}
        self.prefix=0
        self.last_time=-1
        self.last_obs=-1
        self.retries=0
        self.rechecks=0
        self.closed=None

    def stop(self, reason):
        self.closed=Advice("stop",reason)
        return self.closed

    def decide(self,e):
        if self.closed and self.closed.action=="stop":
            return self.closed
        if not isinstance(e,Feedback):
            return self.stop("missing_feedback")
        for flag in ("cancelled","collision","fallen","uncertain"):
            if getattr(e,flag) is not False:
                return self.stop(flag)
        if self.closed:
            return self.closed
        if e.episode!=self.episode or not isinstance(e.action_id,str) or not e.action_id:
            return self.stop("identity")
        if e.action_id in self.seen:
            if self.seen[e.action_id]!=e:
                return self.stop("conflict")
            return Advice("ignore","duplicate")
        if not number(e.time_s) or e.time_s<self.last_time:
            return self.stop("out_of_order")
        if (type(e.completed)!=int or type(e.step)!=int or
            e.completed!=self.prefix or
            not 1<=e.step<=self.steps or e.step!=e.completed+1):
            return self.stop("prefix")
        if type(e.terminal)!=bool:
            return self.stop("unknown_state")
        self.seen[e.action_id]=e
        self.prefix=e.completed
        self.last_time=e.time_s
        if e.kind=="step_done" and not e.terminal and e.step<self.steps:
            self.prefix+=1
            return Advice("keep_complete","step_finished")
        if e.kind=="complete" and e.terminal and e.stopped is not True:
            return self.stop("stop_unverified")
        if e.kind=="complete" and e.terminal and e.step==self.steps and e.stopped is True:
            self.closed=Advice("keep_complete","verified")
            return self.closed
        if e.terminal or e.kind not in ("miss","judge_retry","interrupted"):
            return self.stop("terminal" if e.terminal else "unknown_error")
        if not number(e.remaining_s) or e.remaining_s<.1:
            return self.stop("budget")
        if (not number(e.observed_s) or not 0<=e.time_s-e.observed_s<=.5
                or type(e.visible)!=bool):
            return self.stop("stale_or_missing")
        if e.observed_s<=self.last_obs:
            return self.stop("reused_observation")
        self.last_obs=e.observed_s
        if e.stopped is not True:
            return self.stop("stop_unverified")
        if e.kind=="miss" and not e.visible and e.allow_search is True:
            if self.retries>=2 or e.remaining_s<.4:
                return self.stop("search_budget")
            self.retries+=1
            return Advice("suggest_search","fresh_miss")
        if self.rechecks>=2:
            return self.stop("observe_budget")
        self.rechecks+=1
        return Advice("request_observation","confirm_again")

