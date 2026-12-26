"""Persistent simulation for R11. Only the high-level driver is new."""
from pathlib import Path
import json
import numpy as np
import mujoco as mj
from .agent_r11 import run
from .sim_nav import World, RGBBackend, Cancelled
from .sim_vision import detect, lighting, arena
from .sim_policy import Walker
from .integration_options import PlanAlgorithms
from .skill_plan import PlanStep
from .closed_recovery import RecoveryGate
from .run_plan import _run_find_step, _run_approach_step, _run_wait_step, _run_tail_settle


class Session:
    def __init__(self, walker, eye, case, cancelled, preview):
        def monitor(world,rgb,obs):
            if cancelled():
                raise Cancelled()
            if preview:
                preview(rgb)
        self.world=World(walker,eye,case,"red",0.,preview=monitor)
        w=self.world
        w.algorithms=PlanAlgorithms("enhanced",detect)
        w.rate_listener=w.algorithms.tick
        w.smooth_stop=False
        w.smoothed_ticks=0
        self.actions=[]
        self.snapshots=[]
        self.closed=False
        self.preview=preview

    def remaining(self):
        return 120.-self.world.clock.now()

    def observe(self,target):
        if self.closed:
            raise RuntimeError("no observation after unsafe stop")
        w=self.world
        self.snapshots.append(dict(frame=len(w.frames),tick=w.tick))
        rgb=w.image()
        if self.preview:
            self.preview(rgb)
        hit=w.algorithms.detect(rgb,target) if target else None
        return dict(sim_s=round(w.clock.now(),3),target=target,visible=bool(hit),
                    bearing_x=round(float(hit[0]),3) if hit else None,
                    area=round(float(hit[1]),5) if hit else None)

    def act(self,action,index):
        if self.closed or self.remaining()<.1:
            raise RuntimeError("closed or expired")
        w=self.world
        ep=f"r11_{len(self.actions)+1}"
        color=action.get("target",w.color)
        w.switch_stage(color,ep,index)
        # Each skill has its own command source. Seed the fixed controller with
        # the already verified prefix so interruptions on goal 2+ remain valid.
        w.recovery=RecoveryGate(index)
        for done in range(1,index):
            w.recovery.finish_step(done,w.clock.now())
        rotation=0.
        def sample(t,cmd,rate):
            nonlocal rotation
            rotation+=.02*rate
            w.algorithms.tick(t,cmd,rate)
        w.rate_listener=sample
        backend=RGBBackend(w)
        backend.reset_stage(ep,index)
        backend.detector=w.algorithms.detect
        events=[]
        start=w.tick
        first_frame=len(w.frames)
        rec={"status":"failed","stop_reason":"executor_error"}
        try:
            if action["skill"]=="observe":
                w.phase="observe"
                backend.observe(ep)
                rec={"status":"succeeded","stop_reason":"observed"}
            else:
                step=PlanStep(**action)
                w.algorithms.start(step)
                kw=dict(global_deadline_s=120.,events=events)
                fn={"find":_run_find_step,"approach":_run_approach_step,"wait":_run_wait_step}[step.skill]
                if step.skill=="approach":
                    kw["approach_timeout_s"]=40.
                elif step.skill=="find":
                    kw["find_timeout_s"]=15.
                rec=fn(w,backend,step,index,ep,**kw)
        except (Cancelled,KeyboardInterrupt):
            rec["stop_reason"]="cancelled"
        except Exception:
            rec["stop_reason"]="executor_error"
        finally:
            try:
                evidence=_run_tail_settle(w,backend,close_reason=rec["stop_reason"],
                    tail_settle_max_s=6.,can_settle=None,physics_unsafe=bool(w.fallen or w.contacts))
            finally:
                backend.close(reason="turn_end")
        safe=bool(evidence["physical_settled"] and evidence["command_zero"] and
                  evidence["tail_all_zero_commands"] and not w.fallen and not w.contacts
                  and not w.w.data.warning.number.any() and rec["stop_reason"]!="executor_error")
        self.closed=not safe or rec["stop_reason"]=="cancelled"
        self.actions.append(dict(episode=ep,index=index,action=action,start_tick=start,end_tick=w.tick,
                                 first_frame=first_frame,events=events,record=rec,recovery=w.recovery.events,stop=evidence))
        return dict(ok=rec["status"]=="succeeded",reason=rec["stop_reason"],safe=safe,
                    sim_s=round((w.tick-start)*.02,2),interrupts=int(rec.get("interrupts",0)),
                    turn_rad=round(rotation,3),stopped=evidence["command_zero"],settled=evidence["physical_settled"])


def simulate(plan, policy, case, lag, out, *, cancelled=lambda:False, preview=None, planning=None, **options):
    if case not in ("search","recover","lost","green") or lag not in (0,3,4):
        raise ValueError("invalid scenario")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    walker=Walker(lag=lag,decorate=arena)
    lighting(walker.scene)
    with mj.Renderer(walker.model,144,256) as eye:
        robot=Session(walker,eye,case,cancelled,preview)
        report=run(plan,robot,policy,cancelled=cancelled,**options)
        w=robot.world
        report.update(case=case,lag_ms=lag*5,sim_s=round(w.tick*.02,3),contacts=w.contacts,
                      fallen=bool(w.fallen),actions=robot.actions,snapshots=robot.snapshots)
        if planning is not None:
            report["planning"]=planning
            report["known_tokens"]+=planning["tokens"] or 0
            p=planning["cost"]
            cost=report["estimated_cny"]
            report["estimated_cny"]=([round(cost[0]+p,8),round(cost[1]+2*p,8)]
                if p is not None and cost is not None else None)
            report["usage_complete"]=report["estimated_cny"] is not None
        report["api_calls"]=0 if policy.name.startswith("offline_") else report["calls"]+int(planning is not None)
        np.savez_compressed(out/"trace.npz",states=np.asarray(w.trace),rgb=np.asarray(w.frames))
        (out/"run.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
        return report


if __name__=="__main__":
    import sys
    from .agent_r11 import OfflinePolicy
    from .skill_plan import parse_skill_plan
    for case,targets in [("search",["green","red"]),("search",["red","green"]),
                         ("recover",["red"]),("lost",["red","green"])]:
        plan=parse_skill_plan(dict(steps=[dict(skill="approach",target=t) for t in targets],on_failure="stop"))
        r=simulate(plan,OfflinePolicy(),case,0,Path(sys.argv[1])/(case+"_"+targets[0]),allow_recovery=True)
        print(case,targets,r["reason"],r["completed"],r["replans"],
              [a["record"]["stop_reason"] for a in r["actions"]],flush=True)

