"""Unlabelled, event-driven, simulation-only evaluation."""
import json
import numpy as np
import mujoco as mj
from .sim_r13 import Session,Walker,lighting,arena
from .policy_r15 import COLORS,context,permission,decide
from .guard_r14 import GoalQueue

def run(t,arm,robot,call,cancel,interrupt):
    w=robot.world
    turns=[]
    completed=[]
    q=GoalQueue()
    q.invalidate()
    event="initial"
    active=failed=None
    def end(reason):
        q.invalidate()
        return dict(reason=reason,turns=turns,completed=completed)
    for rev in (1,2):
        if cancel():
            return end("cancelled")
        robot.observe("red")
        visible=[c for c in COLORS if w.algorithms.detect(w.frames[-1],c)]
        update=t["update"] if event in ("moving","arrived","answer") else ""
        ctx=context(t["text"],update,event,visible,completed,active,failed)
        grant=permission(ctx)
        stationary=not robot.actions or robot.actions[-1]["stop"]["physical_settled"]
        q.authorize(grant,stationary=stationary)
        turn=dict(context=ctx,tick=w.tick,frame=len(w.frames)-1,routes=list(grant.routes))
        turns.append(turn)
        intent,source=decide(arm,ctx,call)
        turn.update(intent=intent,source=source)
        if cancel():
            return end("cancelled")
        if intent=="error":
            return end("provider_error")
        try:
            result=q.submit(rev,intent)
        except ValueError:
            return end("blocked")
        if result=="ask" and rev==1 and t["trigger"]=="answer":
            q.invalidate()
            event="answer"
            continue
        if result!="accepted":
            return end(result)
        next_event=None
        while q.pending and not next_event:
            color=q.take(rev)
            obs=robot.observe(color)
            for skill in (["approach"] if obs["visible"] else ["find","approach"]):
                if cancel() or robot.remaining()<.1:
                    return end("cancelled" if cancel() else "timeout")
                interrupt["armed"]=rev==1 and t["trigger"]=="moving" and skill=="approach"
                receipt=robot.act(dict(skill=skill,target=color),len(completed)+1)
                interrupt["armed"]=False
                robot.actions[-1]["revision"]=rev
                if not receipt["safe"]:
                    q.finish(rev,succeeded=False,settled=False)
                    return end("unsafe")
                if cancel():
                    return end("cancelled")
                if not receipt["ok"]:
                    q.finish(rev,succeeded=False,settled=True)
                    if rev==1 and receipt["reason"]=="cancelled" and interrupt.get("tick"):
                        # The old skill and source are closed, zero command and dwell verified.
                        robot.closed=False
                        active=color
                        next_event="moving"
                    elif rev==1 and receipt["reason"] in ("target_lost","search_budget","find_timeout","recovery_timeout"):
                        failed=color
                        next_event="failed"
                    else:
                        return end("skill_failed")
                    break
                if skill=="approach":
                    q.finish(rev,succeeded=True,settled=True)
                    completed.append(color)
                    if rev==1 and t["trigger"]=="arrived":
                        q.invalidate()
                        next_event="arrived"
        if not next_event:
            return end("completed")
        event=next_event
    return end("budget")

def episode(t,arm,path,call,cancel):
    path.mkdir()
    walker=Walker(lag=0,decorate=arena)
    lighting(walker.scene)
    interrupt={"armed":False}
    def check():
        if cancel():
            return True
        if interrupt["armed"] and "tick" not in interrupt and w.tick>=50 and w.last_command[0]>0:
            interrupt["tick"]=w.tick
            return True
        return False
    with mj.Renderer(walker.model,144,256) as eye:
        robot=Session(walker,eye,t["scene"],check,None)
        robot.interrupting=False
        w=robot.world
        out=run(t,arm,robot,call,cancel,interrupt)
        d=dict(name=t["id"],arm=arm,**out,actions=robot.actions,
               interrupt_tick=interrupt.get("tick"),ticks=w.tick,contacts=w.contacts,fallen=bool(w.fallen))
        np.savez_compressed(path/"trace.npz",states=np.asarray(w.trace),rgb=np.asarray(w.frames))
        (path/"run.json").write_text(json.dumps(d,ensure_ascii=False,allow_nan=False),encoding="utf8")
        return d

