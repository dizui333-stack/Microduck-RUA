"""R11 skill-level agent. No physics imports, no model-generated code execution."""
from dataclasses import dataclass
import json
import time
from .skill_plan import SkillPlan

MAX_CALLS = 16
RETRYABLE = {"target_lost", "find_timeout", "search_budget", "recovery_timeout"}
STOP = {"skill":"stop"}
OBSERVE = {"skill":"observe"}


@dataclass(frozen=True)
class Reply:
    action: dict
    tokens: int | None = None
    cost: float | None = None


def choices(step, state, observed, located, retry):
    if state == "lost":
        return [dict(skill="find",target=step.target),STOP] if retry else [STOP]
    actions=[step.to_dict()]
    if step.target and not observed:
        actions.append(OBSERVE)
    if step.skill=="approach" and not located:
        actions.append(dict(skill="find",target=step.target))
    return actions+[STOP]


def validate(action, allowed):
    if not isinstance(action,dict) or not any(
        a==action and all(type(v) is type(a[k]) for k,v in action.items()) for a in allowed
    ):
        raise ValueError("outside approved scope")
    return dict(action)


class OfflinePolicy:
    """Deterministic protocol fixture. Never presented as model output."""
    name="offline_rule"
    def decide(self,ctx):
        allowed=ctx["allowed"]
        action=allowed[0]
        if ctx["state"]=="ready" and action["skill"]=="approach" and not ctx["observation"]["visible"]:
            action=next((a for a in allowed if a["skill"]=="find"),action)
        return Reply(action)


class OfflineRecovery:
    """Direct first attempt, select a search only after a recoverable failure."""
    name="offline_recovery"

    def decide(self,ctx):
        return Reply(ctx["allowed"][0])


def run(plan: SkillPlan, robot, policy, *, allow_recovery=False,
        cancelled=lambda:False, emit=lambda event:None, max_calls=MAX_CALLS):
    if not isinstance(plan,SkillPlan) or type(max_calls)!=int or not 1<=max_calls<=MAX_CALLS:
        raise ValueError("invalid plan or budget")
    idx=0
    history=[]
    turns=[]
    retries=0
    state="ready"
    observed=located=False
    now=time.monotonic
    started=now()
    reason="turn_limit"
    for seq in range(1,max_calls+1):
        if cancelled():
            reason="cancelled"
            break
        if robot.remaining() < .1:
            reason="sim_budget"
            break
        step=plan.steps[idx]
        allowed=choices(step,state,observed,located,allow_recovery and retries==0)
        try:
            obs=robot.observe(step.target)
        except Exception:
            reason="observation_error"
            break
        ctx=dict(turn=seq,step=idx+1,goals=plan.to_dict()["steps"],completed=idx,
                 state=state,remaining_calls=max_calls-seq+1,sim_left=round(robot.remaining(),2),
                 observation=obs,recent=history[-3:],allowed=allowed)
        if cancelled():
            reason="cancelled"
            break
        t=now()
        turn={"context":ctx,"tokens":None,"cost":None}
        turns.append(turn)
        emit({"event":"request","context":ctx})
        if cancelled():
            turns.pop()
            reason="cancelled"
            break
        try:
            reply=policy.decide(json.loads(json.dumps(ctx,allow_nan=False)))
            turn.update(tokens=reply.tokens,cost=reply.cost)
            action=validate(reply.action,allowed)
        except Exception:
            reason="invalid_or_failed_reply"
            break
        finally:
            turn["latency_s"]=round(now()-t,4)
        if cancelled() or now()-t>20:
            reason="cancelled" if cancelled() else "stale_reply"
            break
        turn["action"]=action
        if action==STOP:
            reason="agent_stop"
            break
        recovering=state=="lost"
        if recovering:
            retries+=1
        emit({"event":"action","action":action,"recovery":recovering})
        if cancelled():
            reason="cancelled"
            break
        try:
            result=robot.act(action,idx+1)
        except Exception:
            reason="execution_error"
            break
        turn["receipt"]=result
        emit({"event":"receipt","receipt":result})
        history.append(dict(action=action,receipt=result))
        if cancelled() or result["reason"]=="cancelled":
            reason="cancelled"
            break
        if not result["safe"]:
            reason="unsafe_or_unsettled"
            break
        if not result["ok"]:
            if (allow_recovery and retries==0 and not recovering and action==step.to_dict()
                    and step.target and result["reason"] in RETRYABLE):
                state="lost"
                continue
            reason="skill_failed"
            break
        if action==step.to_dict():
            idx+=1
            if idx==len(plan.steps):
                reason="completed"
                break
            observed=located=False
            state="ready"
        elif action==OBSERVE:
            observed=True
        else:
            located=True
            state="reacquired" if recovering else "located"
    known=all(t["cost"] is not None for t in turns)
    offline=policy.name.startswith("offline_")
    amount=sum(t["cost"] or 0 for t in turns)
    return dict(mode=policy.name,approved_goals=plan.to_dict()["steps"],allow_recovery=allow_recovery,
        reason=reason,completed=idx,success=reason=="completed",replans=retries,calls=len(turns),
        wall_s=round(now()-started,4),decision_s=round(sum(t["latency_s"] for t in turns),4),
        known_tokens=sum(t["tokens"] or 0 for t in turns),
        usage_complete=known or offline,estimated_cny=([0.,0.] if offline else
                              [round(amount,8),round(2*amount,8)] if known else None),
        turns=turns)

