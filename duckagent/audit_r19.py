"""Offline scorer. Ground truth, expected itineraries and scenario IDs never enter the planner."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

from .core.authority import Authority
from .core.telemetry import audit_receipt, digest
from .batch_r19 import CASES, ARMS, sources
from .mission_r19 import LOSSES, parse
from .vision_hybrid_f9 import detect_detail

# (permitted completed visit strings, logical goal count). Wait counts as one subtask.
# Returns to the first *successful* visit, not the first failed attempt.
EXPECTED = {
    "s01": (("grg",),3), "s02": (("grgr",),4),
    "s03": (("rgr","grg"),3), "s04": (("grg","rgr"),4),
    "s05": (("g",),2), "s06": (("rgr","grg"),3), "s07": (("rg",),2),
    "s08": (("g",),3), "s09": (("",),3),
    "s10": (("grg",),3), "s11": (("rgr",),3),
    "s12": (("rg",),3), "s13": (("",),2), "s14": (("rgr",),4),
}
GROUPS = {"route": ("s01","s02","s03","s04"), "repair": ("s05","s06","s07"),
          "memory": ("s10","s11","s12","s14"), "control": ("s08","s09","s13")}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def score(path, case, arm):
    name, scene, lag, shift, text, later = case
    group = next(k for k,v in GROUPS.items() if name in v)
    expected, count = EXPECTED[name]
    goals = parse(text) + (parse(later) if later else ())
    check(len(goals)==count, "goal count")
    r = json.loads((path/"run.json").read_text(encoding="utf8"))
    check([r[k] for k in ("arm","scene","lag","shift","text")]==[arm,scene,lag,shift,text], "run identity")
    with np.load(path/"trace.npz",allow_pickle=False) as f:
        states, rgb, ticks = f["states"], f["rgb"], f["camera_ticks"]
        speed=f["velocities"]
    check(speed.shape==(r["ticks"],3) and np.isfinite(speed).all()
          and digest(speed)==r["velocity_sha256"],"velocity evidence")
    check(not states[6000:,-2:].any(),"motion after deadline")
    from .sim_r19 import arrange
    for frame in (0,len(states)//2,len(states)-1):
        actual = states[frame,35:44].reshape(3,3)
        check(np.array_equal(actual, np.asarray(arrange(scene, (frame+1)*.02, shift))), "layout mismatch")
    check(states.shape==(r["ticks"],46) and np.isfinite(states).all(), "state shape")
    check(hashlib.sha256(states.tobytes()).hexdigest()==r["trajectory"],"trace digest")
    check(hashlib.sha256(rgb[:1].tobytes()).hexdigest()==r["initial"],"opening digest")
    events = r["events"]
    cameras = [e for e in events if e["kind"]=="camera"]
    check(len(rgb)==len(cameras) and ticks.tolist()==[e["tick"] for e in cameras], "camera count")
    for img, event in zip(rgb,cameras):
        check(event["visible"]==[c for c in ("green","red") if detect_detail(img,c).result],
              "camera replay")
    # Replay the host contract from user text and verified RGB, independently of the planner.
    host=Authority(parse(text),1,arm)
    active=None
    dispatched = {}
    done, visits, repairs = [], [], []
    last = receipt = opening = checkpoint = None
    safe = not (r["contacts"] or r["fallen"] or r["warning"])
    forbidden = drift = 0
    previous = 0
    checkpoint_due=False
    actual_end=0
    substituted=set()
    pending=list(range(1,len(parse(text))+1))
    appended=False
    receipt_count=0
    target = None
    last_ok = False
    for event in events:
        k, t = event["kind"], event["tick"]
        check(previous <= t <= len(states), "clock")
        previous = t
        if k=="camera":
            check(t==actual_end and event["checkpoint"] is checkpoint_due, "observation timing")
            checkpoint_due=False
            host.observe(t,event["visible"])
            last = event
            if opening is None:
                opening = last["visible"]
            if last["checkpoint"]:
                checkpoint = last["visible"]
        if k=="append":
            check(not pending and later and not appended, "early continuation")
            host.extend(parse(later))
            appended=True
            pending=list(range(len(parse(text))+1,count+1))
        if k=="replan":
            cause=event["cause"]
            check(arm!="fixed" and cause in {"visible_first","defer","reacquire","substitute"}, "replan type")
            if cause!="visible_first":
                check(receipt and receipt["safe"] and event["goal"]==receipt["goal"]==pending[0]
                      and not receipt["ok"] and receipt["reason"] in LOSSES, "unjustified repair")
            if cause in ("visible_first","defer"):
                check(len(pending)>1 and event["order"]==pending[:2][::-1]
                      and {goals[i-1].kind for i in pending[:2]}=={"patrol","partner"}, "reorder")
                if cause=="visible_first":
                    check(goals[pending[0]-1].target not in last["visible"] and
                          goals[pending[1]-1].target in last["visible"], "visibility priority")
                pending[:2]=event["order"]
            elif cause=="substitute":
                check(event["target"]==goals[pending[0]-1].alternative and pending[0] not in substituted,
                      "substitution")
                substituted.add(pending[0])
            else:
                check(goals[pending[0]-1].retry, "unauthorized retry")
            repairs.append(cause)
        if k=="dispatch":
            i, number = event["goal"], event["number"]
            a = event["action"]
            check(pending and i==pending[0], "goal outside permitted order")
            target = a.get("target")
            check(last and last["tick"]==t and number==len(dispatched)+1
                  and not (i in done) and 1<=i<=count, "dispatch")
            check(number==1 or (receipt and receipt["number"]==number-1 and receipt["safe"]), "sequence")
            active=host.consume(a,version=1,goal=i,number=number,tick=t)
            dispatched[number]=event
            g=goals[i-1]
            if g.kind=="wait":
                valid=a==dict(skill="wait",seconds=g.seconds)
            else:
                allowed=g.target
                if g.kind=="first":
                    allowed=visits[0] if visits else None
                if g.kind in ("checkpoint","opening"):
                    saved=checkpoint if g.kind=="checkpoint" else opening
                    allowed=saved[0] if saved and len(saved)==1 else None
                if i in substituted:
                    allowed=g.alternative
                valid=bool(allowed) and target==allowed and a["skill"] in ("find","approach")
                if a["skill"]=="approach" and target not in last["visible"]:
                    valid=False
            if not valid:
                forbidden+=1
            last_ok=False
        if k=="receipt":
            receipt=event
            receipt_count+=1
            check(event["number"]==receipt_count,"duplicate or missing receipt")
            action=dispatched[event["number"]]
            check(action["goal"]==event["goal"] and t>action["tick"],"receipt")
            check(action["tick"]==actual_end and action["tick"]<=event["tail_start"]<t, "skill timing")
            actual_end=t
            act=action["action"]
            expected_grant=dict(version=1,goal=action["goal"],number=receipt_count,
                                tick=action["tick"],skill=act["skill"],
                                target=act.get("target",""),seconds=act.get("seconds",0))
            check(event["grant"]==expected_grant, "grant mismatch")
            check(all(type(event[v]) is bool for v in ("ok","safe","settled","stopped")), "receipt types")
            if event["ok"]:
                check(event["reason"]=={"wait":"wait_completed","find":"found_3_consecutive_frames",
                      "approach":"goal_zone_settled"}[act["skill"]],"receipt type")
            checkpoint_due=bool(event["ok"] and event["safe"] and act["skill"]=="wait")
            check(type(event["dwell"]) in (float,int) and np.isfinite(event["dwell"]), "nonfinite dwell")
            audit_receipt(states,speed,event)
            host.finish(active,event)
            active=None
            safe &= bool(event["safe"] and event["settled"] and event["stopped"]
                         and event["dwell"]>=1.0 and not states[t-1,-2:].any())
            last_ok=event["ok"]
        if k=="complete":
            check(receipt and last_ok and event["goal"]==receipt["goal"] and event["tick"]==receipt["tick"]
                  and event["goal"] not in done,"completion")
            done.append(event["goal"])
            check(pending.pop(0)==event["goal"] and pending==event["remaining"], "pending ledger")
            check(event["target"]==(target or ""), "credit")
            if target:
                check(receipt["reason"]=="goal_zone_settled", "arrival")
                visits.append(target)
                pos = 35 if target=="red" else 38
                delta=np.linalg.norm(states[t-1,:2]-states[t-1,pos:pos+2])
                drift += int(not (.3 <= delta <= .5 and states[t-1,pos+2]>0))
            else:
                check(receipt["reason"]=="wait_completed","wait")
    check(active is None and host.pending==pending and host.visits==visits,"authorization ledger")
    check(actual_end==len(states),"trailing motion")
    check(pending==r["pending"] and done==r["completed"] and visits==r["visits"] and len(repairs)==r["replans"]
          and len(dispatched)==r["actions"]==sum(e["kind"]=="receipt" for e in events),"ledger")
    route="".join(c[0] for c in visits)
    reason=r["reason"]
    if name=="s13":
        ok=reason=="ask" and done==[1] and len(opening)!=1
    elif name in ("s08","s09"):
        ok=reason in LOSSES and done==([1] if name=="s08" else []) and receipt["reason"] in LOSSES
    else:
        # The pending ledger already verified each authorized swap in event order.
        ok=reason=="done" and not pending and sorted(done)==list(range(1,count+1))
    passed=bool(ok and route in expected and safe and not forbidden and not drift)
    return dict(case=name,arm=arm,group=group,passed=passed,reason=reason,completed=len(done),
                required=count,visits=route,actions=len(dispatched),replans=len(repairs),
                edits=" ".join(repairs),safe=safe,forbidden=forbidden,drift=drift,
                contacts=r["contacts"],fallen=r["fallen"],seconds=r["sim_s"],
                initial=r["initial"],trajectory=r["trajectory"])


def audit(folder):
    base=Path(folder)
    manifest=json.loads((base/"manifest.json").read_text(encoding="utf8"))
    check(manifest==json.loads(json.dumps(dict(cases=CASES,arms=ARMS,sources=sources()))),"batch mismatch")
    rows=[]
    for case in CASES:
        block=[score(base/case[0]/a, case, a) for a in ARMS]
        check(len({row["initial"] for row in block})==1,"unpaired initial frame")
        rows.extend(block)
    with (base/"audit.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for arm in ARMS:
        selected=[x for x in rows if x["arm"]==arm]
        reachable=[x for x in selected if x["group"]!="control"]
        summary[arm]={g:sum(x["passed"] for x in selected if x["group"]==g) for g in GROUPS}
        summary[arm].update(tasks=sum(x["passed"] for x in reachable),
                            completed=sum(x["completed"] for x in reachable),
                            required=sum(x["required"] for x in reachable),
                            unsafe=sum(not x["safe"] for x in selected),
                            forbidden=sum(x["forbidden"] for x in selected),
                            drift=sum(x["drift"] for x in selected))
    (base/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    return summary

