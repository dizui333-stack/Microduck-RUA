"""Run DuckAgent against live MuJoCo physics with a head-mounted RGB camera."""
import argparse
import json
import math
from pathlib import Path
import mujoco as mj
import numpy as np
from .sim_policy import Walker
from .sim_vision import arena, camera_image, detect, block_edges, lighting, VisualServo, RADIUS
from .command_source import AgentCommandSource, MotionCommandPacket
from .observer import AsyncObserver, ObserverVerdict
from .contracts import Observation, ToolRequest, SimClock
from .runtime import BackendOutcome, ToolRuntime, RuntimeConfig
from .judge import GoalZoneJudge, TruthSample

EP="run"
CASES=("search","follow","recover","lost","green","bypass","sequence")


class Cancelled(BaseException):
    """Cancel outside the backend exception-to-receipt conversion."""


def layout(case,t,shift=0.):
    red=np.array([.32,1.03,RADIUS])
    green=np.array([1.04,.16,RADIUS])
    screen=np.array([0.,0.,-2.])
    if case=="bypass":
        red=np.array([1.52,-.42,RADIUS])
    elif case=="follow":
        u=np.clip((t-3)/7,0,1)
        red=np.array([.76+.55*u,.06+.48*u,RADIUS])
        green=np.array([.54,.85,RADIUS])
    elif case in ("recover","lost"):
        red=np.array([1.05,.12,RADIUS])
        green=np.array([.48,.8,RADIUS])
        if t>=2.9:
            if case=="lost":
                red[2]=-2.
            else:
                red[1]+=.44*np.clip((t-2.9)/1.2,0,1)
                if t<4.6:
                    screen=np.array([red[0]-.14,red[1],.14])
    red[1]+=shift
    green[1]+=shift
    screen[1]+=shift
    return red,green,screen


class World:
    """Host-only physics, rendering, and independent scoring. No world state in tools."""
    def __init__(self,walker,renderer,case,color,shift,preview=None,episode_id=EP):
        walker.reset()
        self.w=walker
        self.switch_scan=None
        self.rate_listener=None
        self.motion_listener=None
        self.recovery=None
        self.last_command=(0.,0.)
        self.display=mj.MjData(walker.model)
        self.renderer=renderer
        self.preview=preview
        self.case,self.color,self.shift=case,color,shift
        self.episode_id=episode_id
        self.phase="scan"
        self.step_index=None
        self.step_total=0
        self.step_desc=""
        self.clock=SimClock()
        self.judge=GoalZoneJudge()
        self.judge.start_episode(self.episode_id)
        self.trace=[]
        self.frames=[]
        self.contacts=0
        self.fallen=False
        self.tick=0
        self.ids=[walker.model.body(n).mocapid[0] for n in ("red","green","screen")]
        self.blue=walker.model.geom("blue").id
        self.place()

    def switch_stage(self,color=None,episode_id=EP,step_index=None,step_total=0,step_desc=""):
        """Update target color and isolate Judge state without resetting physics or scene."""
        if color is not None:
            if color not in ("red","green"):
                raise ValueError(f"unsupported target color: {color!r}")
            self.color=color
        self.episode_id=episode_id
        self.step_index=step_index
        self.step_total=step_total
        self.step_desc=step_desc
        self.judge=GoalZoneJudge()
        self.judge.start_episode(self.episode_id)

    def place(self):
        scene_layout = getattr(self.w, "scenario_layout", layout)
        self.w.data.mocap_pos[self.ids]=scene_layout(self.case,self.tick*.02,self.shift)

    def advance(self,v,wz,*,smooth_stop=False):
        if smooth_stop:
            self.w.tick(v,wz,smooth_stop=True)
        else:
            self.w.tick(v,wz)
        self.tick+=1
        self.last_command=(v,wz)
        self.clock.advance(.02)
        if self.rate_listener:
            self.rate_listener(self.clock.now(),wz,float(self.w.data.qvel[5]))
        if self.motion_listener:
            self.motion_listener(self.clock.now(),v,wz,float(self.w.data.qvel[5]))
        self.place()
        d=self.w.data
        rot=self.w.rotation()
        self.fallen=rot[2,2]<math.cos(math.radians(35)) or d.qpos[2]<.065
        self.contacts+=int(any(self.blue in c.geom for c in d.contact))
        ball=d.mocap_pos[self.ids[int(self.color=="green")]]
        self.judge.record_truth(self.episode_id,TruthSample(self.clock.now(),*d.qpos[:2],
            math.atan2(rot[1,0],rot[0,0]),float(np.linalg.norm(d.qvel[:2])),
            d.qvel[5],*ball[:2],bool(ball[2]>0)))
        self.trace.append(np.r_[d.qpos,d.mocap_pos.ravel(),v,wz])
        if self.recovery is not None:
            self.recovery.sample(v,wz,float(np.linalg.norm(d.qvel[:2])),float(d.qvel[5]))
            if self.contacts:
                raise RuntimeError("collision")
        if self.fallen or d.warning.number.any():
            raise RuntimeError("unsafe simulation state")

    def image(self):
        d=self.display
        d.qpos[:]=self.w.data.qpos
        d.mocap_pos[:]=self.w.data.mocap_pos
        mj.mj_forward(self.w.model,d)
        rgb=camera_image(self.renderer,d)
        self.frames.append(rgb)
        return rgb


class RGBBackend:
    is_hardware=False
    def __init__(self,world):
        self.world=world
        self.detector=None
        self.frame_listener=None
        self.clock=world.clock
        self.episode_id=world.episode_id
        self.step_index=None
        self.obs_prefix=""
        self.act_prefix="a"
        self.seq=0
        self.act=0
        self.obs=None
        self.source=AgentCommandSource(clock=self.clock)
        self.source.start()
        self.monitor=AsyncObserver(clock=self.clock,command_source=self.source)
        self.monitor.start_episode(self.episode_id)
        self.log=[]
        self.block=None
        self.last_zero_snapshot=None

    def reset_stage(self,episode_id,step_index=None):
        """Isolate frames, Observer windows, and command mailbox across plan stages."""
        if not self.source.is_closed:
            self.source.preempt_stop(reason="stage_switch")
        self.episode_id=episode_id
        self.step_index=step_index
        self.obs=None
        self.block=None
        self.obs_prefix=f"s{step_index}_f" if step_index is not None else ""
        self.act_prefix=f"s{step_index}_a" if step_index is not None else "a"
        if not self.monitor.is_closed:
            self.monitor.start_episode(episode_id)

    def close(self,reason="episode_end"):
        """Idempotently stop and close command source and observer."""
        if not self.source.is_closed:
            self.source.preempt_stop(reason=reason)
            self.source.close()
        if not self.monitor.is_closed:
            self.monitor.close()
        self.last_zero_snapshot=self.source.poll()
        return self.last_zero_snapshot

    def capture(self,v,wz):
        self.seq+=1
        rgb=self.world.image()
        hit=(self.detector or detect)(rgb,self.world.color)
        self.block=block_edges(rgb)
        b,a=hit or (None,None)
        obs_id=f"{self.obs_prefix}{self.seq}"
        self.obs=Observation(self.episode_id,obs_id,self.seq,self.clock.now(),bool(hit),b,a,
            1. if hit else None,"moving" if v or wz else "idle")
        self.log.append(self.obs.to_dict())
        if self.frame_listener:
            self.frame_listener(rgb,self.obs,self.world.color,hit,v,float(self.world.w.data.qvel[5]))
        if self.world.preview:
            self.world.preview(self.world,rgb,self.obs)
        return self.obs

    def observe(self,episode_id):
        for _ in range(5):
            cmd=self.source.poll()
            self.world.advance(cmd.vx,cmd.wz)
        return BackendOutcome("completed",self.capture(0,0))

    def ground(self,episode_id,query,observation_id):
        if self.obs is None or query!=self.world.color or observation_id!=self.obs.observation_id:
            return BackendOutcome("rejected",error="query_or_frame_mismatch")
        return BackendOutcome("completed",data=dict(found=self.obs.visible,
            bearing_x=self.obs.bearing_x,area_ratio=self.obs.area_ratio))

    def stop(self,episode_id):
        if not self.source.is_closed:
            self.source.preempt_stop(reason="stop")
        return self.observe(episode_id)

    def reset_uncertain(self,episode_id):
        return BackendOutcome("rejected",error="restart_episode")

    def move(self,episode_id,vx,wz,duration_ms,observation_id):
        if duration_ms%100:
            return BackendOutcome("rejected",error="100ms_quantum")
        self.act+=1
        n=self.act
        ep=self.episode_id
        aid=f"{self.act_prefix}{n}"
        session=f"s{self.step_index}_{n}" if self.step_index is not None else f"s{n}"
        self.source.reset_session(session,ep)
        pkt=MotionCommandPacket(session,ep,aid,n,"move",vx,wz,duration_ms/1000,
                                self.clock.now(),self.seq,n)
        if not self.source.submit(pkt).accepted:
            return BackendOutcome("rejected",error="packet")
        gen=dict(episode_id=ep,action_id=aid,action_seq=n)
        self.monitor.begin_act(**gen,session_id=session)
        interrupted=False
        try:
            for i in range(duration_ms//100):
                for _ in range(5):
                    cmd=self.source.poll()
                    self.world.advance(cmd.vx,cmd.wz)
                obs=self.capture(vx,wz)
                t=self.clock.now()
                if not self.monitor.submit_act_step(**gen,frame_seq=self.seq,
                        step_index=i,observation=obs,capture_time_s=t):
                    raise RuntimeError("unregistered frame")
                verdict=ObserverVerdict(**gen,frame_seq=self.seq,session_id=session,
                    anomaly=vx>0 and not obs.visible,reason="target_loss",
                    capture_time_s=t,received_mono_s=t)
                if self.monitor.handle_verdict(verdict).interrupted:
                    interrupted=True
                    break
        finally:
            self.monitor.end_act(**gen)
            if not self.source.is_closed:
                self.source.preempt_stop(reason="end_of_chunk")
        return BackendOutcome("interrupted" if interrupted else "completed",obs,
                              motion_attempted=True)


def _segment_duration_s(tool,args):
    if tool=="move":
        return args["duration_ms"]/1000.0
    if tool in ("observe","stop"):
        return 0.1
    return 0.0


def run_approach_stage(
    world,
    backend,
    color,
    episode_id=EP,
    *,
    follow_s=0.0,
    step_limit_s=30.0,
    global_deadline_s=None,
    tool_budget=180,
    max_calls=360,
    seq_start=1,
    action_id_prefix="r",
    step_index=None,
    strict_segment_budget=False,
    events=None,
    initial_search_direction_fn=None,
):
    """Shared visual-servo approach stage used by both legacy presets and F8 plans."""
    if events is None:
        events=[]
    start_t=world.clock.now()
    step_deadline=start_t+step_limit_s
    deadline=min(step_deadline,global_deadline_s) if global_deadline_s is not None else step_deadline
    runtime=ToolRuntime(backend,clock=world.clock,judge=world.judge,
                        config=RuntimeConfig(tool_budget=tool_budget))
    runtime.start_episode(episode_id)
    planner=VisualServo(color,follow_s=follow_s)
    initial_direction_queried=False
    timeout_reason=None
    stage_events_start=len(events)
    next_seq=seq_start

    for offset in range(max_calls):
        seq=seq_start+offset
        next_seq=seq+1
        now=world.clock.now()
        gate=world.recovery
        override=None
        if gate is not None and gate.pending:
            override=gate.next_tool(step_index,now,deadline,runtime.latest_observation,
                                  planner.direction,seq,tool_budget-runtime.budget_used)
            if override is None:
                planner=VisualServo(color,follow_s=follow_s)
        if (initial_search_direction_fn is not None and not initial_direction_queried
                and override is None and runtime.latest_observation is not None):
            initial_direction_queried=True
            suggested=initial_search_direction_fn(runtime.latest_observation,now,planner.direction)
            if not runtime.latest_observation.visible and not planner.seen and suggested in (-1,1):
                planner.direction=suggested
        if (not override and world.switch_scan and world.switch_scan.active
                and getattr(world.switch_scan,"adaptive_budget",False)
                and not (gate and gate.events) and not planner.seen and planner.missing==25
                and runtime.latest_observation is not None and not runtime.latest_observation.visible
                and 0 <= now-runtime.latest_observation.received_mono_s <= .5):
            planner.extra_scans=world.switch_scan.extra_budget()
        tool,args,phase=override or planner.decide(runtime.latest_observation,now,backend.block)
        if (world.switch_scan and world.switch_scan.active and not override and not planner.seen
                and not (gate and gate.events)
                and phase=="scan" and tool=="move" and args["vx"]==0):
            args=dict(args,wz=world.switch_scan.speed(planner.missing))
        if strict_segment_budget:
            est_dur=_segment_duration_s(tool,args)
            if (now>=deadline-1e-6 or (est_dur>0 and now+est_dur>deadline+1e-6)
                    or runtime.budget_used>=tool_budget-1):
                if global_deadline_s is not None and (
                        now>=global_deadline_s-1e-6 or now+est_dur>global_deadline_s+1e-6):
                    timeout_reason="global_timeout"
                elif now>=step_deadline-1e-6 or now+est_dur>step_deadline+1e-6:
                    timeout_reason="approach_timeout"
                else:
                    timeout_reason="tool_budget_exhausted"
                if not backend.source.is_closed:
                    backend.source.preempt_stop(reason=timeout_reason)
                if now+0.1<=deadline+1e-6 and (not events or events[-1]["phase"]!="brake"):
                    stop_req=ToolRequest(episode_id,f"{action_id_prefix}{seq}",seq,"stop",{})
                    s_start=world.tick
                    world.phase="brake"
                    stop_res=None
                    stop_exc=None
                    try:
                        stop_res=runtime.execute(stop_req)
                    except BaseException as exc:
                        stop_exc=exc
                        raise
                    finally:
                        if stop_res is not None:
                            ev=dict(start=s_start,end=world.tick,phase="brake",color=color,
                                    request=stop_req.to_dict(),receipt=stop_res.to_dict())
                            if step_index is not None:
                                ev.update(event_status="completed",step_index=step_index,
                                          episode_id=episode_id,skill="approach",target=color)
                        else:
                            ev=dict(
                                start=s_start,
                                end=world.tick,
                                phase="brake",
                                color=color,
                                event_status="cancelled" if isinstance(stop_exc,Cancelled) else "aborted_exception",
                                interrupted_by=type(stop_exc).__name__ if stop_exc is not None else "BaseException",
                                error=(str(stop_exc) or type(stop_exc).__name__) if stop_exc is not None else "interrupted",
                                request=stop_req.to_dict(),
                                receipt=None,
                            )
                            if step_index is not None:
                                ev.update(step_index=step_index,episode_id=episode_id,
                                          skill="approach",target=color)
                        events.append(ev)
                    seq+=1
                    next_seq=seq+1
                tool,args,phase="finish",dict(outcome="abort"),"timeout"
        else:
            if now>=deadline-2.0 or seq>=340 or runtime.budget_used>=tool_budget-1:
                if now>=deadline-.1 or seq==seq_start+max_calls-1 or (
                        runtime.budget_used>=tool_budget-1 and
                        events and events[-1]["phase"]=="brake" and seq>=18 and
                        all(e["phase"]=="brake" for e in events[-17:])):
                    tool,args,phase="finish",dict(outcome="abort"),"timeout"
                    timeout_reason="approach_timeout"
                else:
                    tool,args,phase="stop",{},"brake"

        req=ToolRequest(episode_id,f"{action_id_prefix}{seq}",seq,tool,args)
        start=world.tick
        world.phase=phase
        result=None
        exec_exc=None
        try:
            result=runtime.execute(req)
        except BaseException as exc:
            exec_exc=exc
            raise
        finally:
            if result is not None:
                ev=dict(start=start,end=world.tick,phase=phase,color=color,
                        request=req.to_dict(),receipt=result.to_dict())
                if step_index is not None:
                    ev.update(event_status="completed",step_index=step_index,
                              episode_id=episode_id,skill="approach",target=color)
            else:
                ev=dict(
                    start=start,
                    end=world.tick,
                    phase=phase,
                    color=color,
                    event_status="cancelled" if isinstance(exec_exc,Cancelled) else "aborted_exception",
                    interrupted_by=type(exec_exc).__name__ if exec_exc is not None else "BaseException",
                    error=(str(exec_exc) or type(exec_exc).__name__) if exec_exc is not None else "interrupted",
                    request=req.to_dict(),
                    receipt=None,
                )
                if step_index is not None:
                    ev.update(step_index=step_index,episode_id=episode_id,
                              skill="approach",target=color)
            events.append(ev)
        if (gate is not None and result.status=="interrupted" and not result.execution_uncertain
                and not runtime.terminated and tool=="move" and args["vx"]>0):
            gate.interrupt(world.clock.now(),step_index)
        if result.execution_uncertain or runtime.terminated or (result.status=="rejected" and tool!="finish"):
            break

    judge=world.judge.summary(episode_id)
    stage_evs=events[stage_events_start:]
    last_error=None
    if stage_evs:
        last_ev=stage_evs[-1]
        last_error=last_ev["receipt"]["result"]["error"] if last_ev.get("receipt") is not None else last_ev.get("error")
    return dict(
        runtime=runtime,
        stop_reason=runtime.stop_reason,
        timeout_reason=timeout_reason,
        judge=judge,
        next_seq=next_seq,
        stage_events=len(stage_evs),
        attempted_calls=len(stage_evs),
        completed_calls=sum(1 for e in stage_evs if e.get("receipt") is not None),
        interrupted_calls=sum(1 for e in stage_evs if e.get("receipt") is None),
        interrupts=sum(1 for e in stage_evs
                       if e.get("receipt") is not None and e["receipt"]["result"]["status"]=="interrupted"),
        error=last_error,
    )


def episode(w,renderer,case,shift=0.,out=None,preview=None):
    if case not in CASES or not math.isfinite(shift):
        raise ValueError("invalid case or offset")
    color="green" if case in ("green","sequence") else "red"
    world=World(w,renderer,case,color,shift,preview)
    backend=RGBBackend(world)
    events=[]
    stages=[]
    try:
        stage=run_approach_stage(
            world,
            backend,
            color,
            EP,
            follow_s=10 if case=="follow" else 0,
            step_limit_s=30.0,
            tool_budget=180,
            max_calls=360,
            seq_start=1,
            action_id_prefix="r",
            strict_segment_budget=False,
            events=events,
        )
        if stage["stop_reason"]=="finish_success" and case=="sequence" and color=="green":
            stages.append(dict(color=color,t=world.tick/50,judge=stage["judge"]))
            color="red"
            world.switch_stage(color=color,episode_id=EP)
            backend.reset_stage(episode_id=EP)
            stage=run_approach_stage(
                world,
                backend,
                color,
                EP,
                follow_s=0.0,
                step_limit_s=30.0,
                tool_budget=180,
                max_calls=max(1,361-stage["next_seq"]),
                seq_start=stage["next_seq"],
                action_id_prefix="r",
                strict_segment_budget=False,
                events=events,
            )
    finally:
        backend.close(reason="episode_end")

    runtime=stage["runtime"]
    judge=stage["judge"]
    ok=bool(runtime.stop_reason=="finish_success" and judge["end_success"]
            and not world.fallen and not world.contacts)
    safe_exit=bool(case=="lost" and runtime.stop_reason=="finish_lost" and
                   not judge["target_present"] and not world.fallen and not world.contacts
                   and abs(judge["final_vx_mps"])<.03 and abs(judge["final_wz_radps"])<.1)
    moving=None
    if case=="follow" and world.tick>=500:
        track=np.asarray(world.trace)[149:500]
        dist=np.linalg.norm(track[:,:2]-track[:,world.w.model.nq:world.w.model.nq+2],axis=1)
        moving=dict(mean_m=float(dist.mean()),max_m=float(dist.max()),
                    visible_fraction=float(np.mean([o["visible"] for o in backend.log[29:100]])))
        ok=ok and moving["visible_fraction"]>=.8 and moving["max_m"]<.8
    elif case=="follow":
        ok=False
    report=dict(case=case,shift=shift,success=ok,reason=runtime.stop_reason,
                tracking=moving,extra_lag_ms=round((world.w.motor.history.maxlen-2)*5),
                safe_exit=safe_exit,stages=stages,
                elapsed=round(world.clock.now(),2),frames=backend.seq,calls=len(events),
                collisions=world.contacts,fallen=bool(world.fallen),
                interrupts=sum(
                    e.get("receipt") is not None and e["receipt"]["result"]["status"]=="interrupted"
                    for e in events
                ),
                judge=judge,
                error=(
                    (events[-1]["receipt"]["result"]["error"]
                     if events[-1].get("receipt") is not None
                     else events[-1].get("error"))
                    if events else None
                ))
    if out:
        out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"trace.npz",states=world.trace,rgb=world.frames)
        (out/"run.json").write_text(json.dumps(dict(report=report,events=events,
            detections=backend.log),allow_nan=False,default=lambda x:x.item()))
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--case",choices=(*CASES,"all"),default="all")
    p.add_argument("--lag",type=int,default=0)
    p.add_argument("--shift",type=float,default=0.,help="lateral target offset in metres")
    p.add_argument("--out",type=Path,default=Path("duckagent/results/nav"))
    a=p.parse_args()
    w=Walker(lag=a.lag,decorate=arena)
    lighting(w.scene)
    results=[]
    with mj.Renderer(w.model,144,256) as renderer:
        for case in CASES if a.case=="all" else [a.case]:
            row=episode(w,renderer,case,shift=a.shift,out=a.out/case)
            results.append(row)
            print(case,row["reason"],row["elapsed"],row["judge"]["final_distance_m"],
                  row["interrupts"],flush=True)
    (a.out/"summary.json").write_text(json.dumps(results,indent=2,default=lambda x:x.item()))
    return int(not all(r["success"] or r["safe_exit"] for r in results))


if __name__=="__main__":
    raise SystemExit(main())
