"""R17 simulation owner. All MuJoCo access stays on one thread."""
import time,queue,threading
import numpy as np
import mujoco as mj
from .runtime_r17 import Cloud,resolve,review
from .policy_r15 import context,permission,COLORS
import re
from .policy_r15 import other,normalize
from .core.intents import answer_scope,alternative,REPLY,ASK
from .mission_r19 import parse,Goal,LOSSES
from .core.dispatch import execute as execute_mission, Revoked
from .core.telemetry import VelocityLog
from .sim_r13 import Session,Walker,arena,lighting
from .nav_live import external

class Unsafe(Exception):
    pass

class Engine:
    def __init__(self,mail,emit,*,cloud=None,timeout=12,speed=1,paint=None):
        self.mail=mail
        self.emit=emit
        self.cloud=cloud or Cloud()
        self.timeout=timeout
        self.speed=speed
        self.paint=paint
        self.question=self.history=None
        self.ledgers=[]
        self.seq=0
        self.active=None
        self.last_frame=0

    def notice(self,status,**fields):
        self.emit(dict(status=status,seq=self.seq,revision=self.seq,tick=self.w.tick,**fields))

    def stale(self):
        return not self.mail.current(self.seq)

    def pace(self,*args):
        if self.speed:
            now=time.monotonic()
            self.next_tick=max(self.next_tick+.02/self.speed,now-.1)
            if self.next_tick>now:
                time.sleep(self.next_tick-now)

    def show(self,rgb):
        if self.paint and time.monotonic()-self.last_frame>=.075:
            self.last_frame=time.monotonic()
            self.paint(self.w.tick,rgb,external(self.w,self.camera))

    def observe(self):
        rgb=self.w.image()
        self.show(rgb)
        return [c for c in COLORS if self.w.algorithms.detect(rgb,c)]

    def idle(self,channel,start):
        # Only zero commands while waiting. Verify a full second of low speeds before motion.
        initial=self.w.tick
        self.w.recovery=None
        self.w.rate_listener=None
        settled=0
        result=None
        ended=None
        self.next_tick=time.monotonic()
        outcome=None
        while True:
            now=time.monotonic()
            if self.stale():
                outcome="obsolete"
            if outcome is None and result is None:
                try:
                    when,msg=channel.get_nowait()
                    if when-start>self.timeout:
                        outcome="timeout"
                    else:
                        result=msg
                except queue.Empty:
                    if now-start>self.timeout:
                        outcome="timeout"
            if result is not None or outcome:
                if ended is None:
                    ended=self.w.tick
                if settled>=51:
                    break
                if self.w.tick-ended>=300:
                    raise Unsafe("idle_unsettled")
            if self.robot.remaining()<.1:
                raise Unsafe("budget")
            self.w.advance(0.,0.)
            if self.w.contacts or self.w.fallen:
                raise Unsafe("physics")
            vel=self.w.w.data.qvel
            settled=settled+1 if np.linalg.norm(vel[:2])<.03 and abs(vel[5])<.1 else 0
            if self.w.tick%5==0:
                self.show(self.w.image())
            if not self.speed and self.w.tick%5==0:
                time.sleep(.001)
        self.notice("hold",start=initial,zero=bool(not np.asarray(self.w.trace[initial:])[:,-2:].any()),
                    dwell=settled,elapsed=round(time.monotonic()-start,3))
        if outcome:
            self.notice(outcome)
            return None
        self.notice("reply",**result)
        return result["intent"]

    def decide(self,order,event):
        # Never send text from a previous order. The host retains only a typed
        # clarification constraint for the same mode and the next short answer.
        visible=self.observe()
        ctx=context(order.text,"",event,visible,[],self.active if event=="moving" else None)
        ctx["revision"]=self.seq
        proposal,source=resolve(ctx,order.mode)
        self.notice("decision",source=source,event=event,visible=visible,routes=list(permission(ctx).routes))
        if self.stale():
            return None
        if proposal is None:
            start=time.monotonic()
            channel,code=self.cloud.launch(order.key,dict(ctx,visible=list(visible)))
            if channel is None:
                self.notice(code)
                return None
            self.notice("waiting",calls=self.cloud.calls)
            proposal=self.idle(channel,start)
            if proposal is None or proposal=="error":
                return None
            visible=self.observe()
        if self.stale():
            return None
        choice,question=review(ctx,proposal,visible)
        self.notice("choice",proposal=proposal,choice=choice,question=question)
        if choice=="ask":
            self.question=(order.mode,answer_scope(order.text))
            return None
        if choice in ("stop","error"):
            self.notice("stopped")
            return None
        return choice

    def on_skill(self,status,**fields):
        if status=="skill":
            self.next_tick=time.monotonic()
            self.active=fields["target"] or None
        self.notice(status,**fields)

    def execute(self,order):
        if order.seq != self.seq+1:
            self.question=self.history=self.active=None
        self.seq=order.seq
        question,self.question=self.question,None
        previous,self.history=self.history,None
        if order.mode=="stop":
            self.active=None
            self.mail.acknowledge(order.seq)
            self.notice("stopped")
            return
        if self.stale():
            return
        if self.robot.remaining()<1:
            raise Unsafe("budget")
        answer=bool(question and question[0]==order.mode and re.fullmatch(REPLY,normalize(order.text)))
        event="answer" if answer else "moving" if self.active else "initial"
        try:
            plan=parse(order.text)
        except ValueError:
            plan=()
        # Multi-step grammar is compiled locally; it never asks a model for grants.
        if plan and (len(plan)>1 or plan[0].kind!="visit" or plan[0].retry or plan[0].alternative):
            if (len(plan)==1 and plan[0].kind in ("checkpoint","first","opening")
                    and previous and previous[0]==order.mode):
                key=plan[0].kind
                candidates=previous[1].get(key)
                if not candidates or len(candidates)!=1:
                    self.question=(order.mode,"")
                    self.notice("choice",proposal="ask",choice="ask",question=ASK)
                    self.active=None
                    return
                plan=(Goal("visit",candidates[0]),)
            self.notice("plan",count=len(plan))
        else:
            choice=self.decide(order,event)
            if not choice or self.stale():
                self.active=None
                return
            route=choice.split("_")
            alt=alternative(order.text,route[0])
            if answer and question[1]=="other":
                alt=other(route[0])
            plan=tuple(Goal("visit",color,alternative=alt if i==0 else "")
                       for i,color in enumerate(route))
        if self.stale():
            return
        try:
            report,frames,_=execute_mission(self.robot,plan,version=self.seq,cancelled=self.stale,
                                        log=self.velocity,notify=self.on_skill)
        except Revoked:
            return
        self.ledgers.append(dict(version=self.seq,report=report,frames=frames))
        reason=report["reason"]
        if reason=="unsafe":
            raise Unsafe("unsettled")
        if reason=="cancelled" or self.stale():
            # A cancelled skill closes the session after its verified zero tail.
            if self.robot.closed and reason=="cancelled":
                self.robot.closed=False
            return
        self.active=None
        if reason=="done":
            saved=report["memory"] or {}
            self.history=(order.mode,dict(opening=saved.get("opening"),checkpoint=saved.get("checkpoint"),
                                          first=report["visits"][:1]))
            self.notice("done",goals=report["visits"])
        elif reason=="ask":
            self.question=(order.mode,"")
            self.notice("choice",choice="ask",proposal="ask",question=ASK)
        elif reason in LOSSES:
            self.notice("stopped")
        else:
            self.notice("budget" if reason=="budget" else "failed")


    def serve(self,scene="search"):
        if scene not in ("search","recover","lost"):
            raise ValueError("scene")
        walker=Walker(lag=0,decorate=arena)
        lighting(walker.scene)
        with mj.Renderer(walker.model,144,256) as eye:
            self.camera=mj.Renderer(walker.model,360,576) if self.paint else None
            try:
                self.robot=Session(walker,eye,scene,self.stale,self.show)
                self.robot.interrupting=False
                self.w=self.robot.world
                self.velocity=VelocityLog(self.w,self.pace)
                self.next_tick=time.monotonic()
                self.notice("ready",visible=self.observe())
                while True:
                    self.mail.wake.wait()
                    order=self.mail.take()
                    if order is None:
                        continue
                    self.execute(order)
                    self.show(self.w.image())
                    if order.mode=="stop" and self.mail.closing:
                        break
                    order=None
            except Unsafe as e:
                self.notice(str(e))
            finally:
                if self.camera:
                    self.camera.close()

