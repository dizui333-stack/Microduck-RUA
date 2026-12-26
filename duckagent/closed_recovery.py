"""Optional pre-terminal recovery gate for interrupted approach commands."""
from .recovery_decision_f12 import Recovery, Feedback

class RecoveryGate:
    def __init__(self, steps):
        self.policy = Recovery("composition", steps)
        self.events = []
        self.pending = False
        self.streak = 0
        self.failure = None
        self.started = None
        self.recheck = False

    def finish_step(self, i, t):
        if i < self.policy.steps:
            verdict = self.policy.decide(Feedback("composition", f"done/{i}", i, i-1,
                                                  "step_done", t, 0))
            if verdict.action != "keep_complete":
                raise RuntimeError("invalid recovery prefix")

    def log(self, t, i, kind, **extra):
        self.events.append(dict(time=round(t,4),step=i,kind=kind,**extra))

    def interrupt(self, t, i):
        self.started=t
        self.pending=True
        self.recheck=False
        self.streak=0
        self.log(t,i,"observer_loss")

    def sample(self, vx, wz, linear, angular):
        if self.pending:
            steady = vx==wz==0 and linear<.03 and abs(angular)<.10
            self.streak = self.streak+1 if steady else 0

    def next_tool(self, i, now, deadline, obs, direction, seq, remaining_calls):
        """Return a ToolRuntime request specification or None to resume visual servo."""
        def abort(reason):
            self.log(now,i,"stop",reason=reason)
            self.failure=reason
            self.pending=False
            return "finish",{"outcome":"abort"},"abort"
        if remaining_calls<2 or deadline-now<.1-1e-8:
            return abort("recovery_budget")
        if obs is None or not 0<=now-obs.received_mono_s<=.5:
            return abort("stale_observation")
        if now-self.started>=6.0-1e-8:
            return abort("recovery_timeout")
        if self.streak<51:
            return "stop",{},"recovery_brake"
        if self.recheck and obs.visible:
            self.pending=False
            self.log(now,i,"reacquired",observation=obs.observation_id)
            return None
        kind="miss" if self.recheck else "interrupted"
        event=Feedback("composition",f"check/{i}/{seq}",i,i-1,kind,now,
                       min(deadline,self.started+6)-now,obs.received_mono_s,
                       bool(obs.visible),True,True)
        advice=self.policy.decide(event)
        self.log(now,i,advice.action,reason=advice.reason,observation=obs.observation_id,
                 dwell=round((self.streak-1)*.02,3),visible=bool(obs.visible))
        if advice.action=="request_observation":
            self.recheck=True
            return "observe",{},"recovery_check"
        if advice.action=="suggest_search":
            self.streak=0
            return "move",dict(vx=0.,wz=.69*direction,duration_ms=300,
                               observation_id=obs.observation_id),"recovery_search"
        self.failure=advice.reason
        self.pending=False
        if advice.reason=="search_budget" and self.policy.retries>=2:
            return "finish",{"outcome":"lost"},"abort"
        return "finish",{"outcome":"abort"},"abort"

