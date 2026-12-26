"""R13 local re-score. Validate frozen inputs, ordered goals, turn fences and physical evidence."""
from pathlib import Path
import json,sys,hashlib,csv
import numpy as np
from .ari_r12 import spec,expose
from .agent_r11 import validate
from .policy_r13 import ARMS,validate_queue
from .batch_r13 import protocol


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def check(v,msg):
    if not v:
        raise ValueError(msg)


def episode(folder,name,arm,live):
    d=read(folder/"run.json")
    case,lag,plan=spec(name)
    goals=plan.to_dict()["steps"]
    check(d["arm"]==arm and d["case"]==case and d["lag_ms"]==lag*5 and d["approved_goals"]==goals,"spec")
    check(d["observer_enabled"]==(arm=="D") and d["allow_recovery"]==(arm!="B"),"architecture")
    check(d["mode"]==("deepseek-flash" if live and arm!="A" else "offline_fixed" if arm=="B" else "offline_visible_first"),"model")
    log=d["decision_log"]
    check(0<len(log)==len(d["turns"])==d["calls"]<=6,"turn count")
    check(len(d["actions"])<=len(log) and len(d["snapshots"])>=len(log),"evidence")
    if arm=="B" and d["actions"]:
        validate_queue(log[0]["fixed_sequence"],goals)
    with np.load(folder/"trace.npz") as z:
        a=z["states"]
        images=z["rgb"]
    check(np.isfinite(a).all(),"nonfinite")
    end=complete=interrupts=anomalies=0
    req=[]
    evidence=[]
    latency=[]
    steps=[]
    for i,(t,e) in enumerate(zip(d["turns"],log)):
        ctx=t["context"]
        check(ctx["goals"]==goals and ctx["turn"]==i+1 and ctx["completed"]==complete,"turn order")
        check(d["snapshots"][i]["tick"]==end,"continuity")
        if i:
            check(ctx["recent"][-1]["receipt"]==d["turns"][i-1]["receipt"],"feedback")
        if live and arm!="A" and (i==0 or arm!="B"):
            req.append(dict(trial=folder.name,turn=i+1,once=arm=="B"))
            latency.append(t["latency_s"])
            check(e["request"],"request missing")
        else:
            check(not e["request"],"extra request")
        if "action" in t:
            view,_=expose(ctx,"core")
            validate(t["action"],view["allowed"])
            if arm=="B":
                check(t["action"]==log[0]["fixed_sequence"][i],"changed fixed plan")
            steps.append(t["action"]["skill"])
        if i>=len(d["actions"]):
            check(i==len(log)-1 and not t.get("receipt"),"missing action")
            continue
        x=d["actions"][i]
        stop=x["stop"]
        check(x["index"]==complete+1 and x["start_tick"]==end and x["action"]==t["action"],"action")
        end=x["end_tick"]
        start=stop["tail_start_tick"]
        check(start==stop["task_end_tick"] and x["start_tick"]<=start<end<=len(a),"tail bounds")
        check(stop["thresholds"]==dict(max_linear_speed_mps=.03,max_angular_speed_radps=.1,required_hold_s=1.),"thresholds")
        check(stop["verified_zero"] and stop["source_closed"] and stop["observer_closed"],"closure")
        check(abs(stop["settle_elapsed_s"]-(end-start)*.02)<1e-5,"tail duration")
        check(stop["physical_settled"]==(stop["tail_dwell_s"]>=1.-1e-8),"dwell result")
        evidence.append(dict(trial=name,arm=arm,turn=i+1,skill=t["action"]["skill"],
            target=t["action"].get("target"),stop_reason=x["record"]["stop_reason"],
            tail_s=stop["settle_elapsed_s"],max_hold_s=stop["tail_max_dwell_s"],
            final_hold_s=stop["tail_dwell_s"],settled=stop["physical_settled"],
            interrupts=sum(v["interrupted"] for v in x["votes"]),
            recovery=" > ".join(v["kind"] for v in x["recovery"])))
        check(end==stop["tail_end_tick"] and stop["command_zero"] and
              not a[stop["tail_start_tick"]:end,-2:].any(),"nonzero tail")
        check(t["receipt"]["reason"]==x["record"]["stop_reason"] and
              t["receipt"]["settled"]==stop["physical_settled"],"receipt")
        if stop["physical_settled"]:
            check(stop["tail_dwell_s"]>=1.-1e-8,"dwell")
        else:
            check(i==len(log)-1 and not d["success"],"unsafe continuation")
        if t["receipt"]["safe"] and x["record"]["status"]=="succeeded" and x["action"]==goals[complete]:
            complete+=1
        interrupts+=sum(v["interrupted"] for v in x["votes"])
        anomalies+=sum(v["anomaly"] for v in x["votes"])
    check(end==len(a) and d["api_calls"]==len(req),"accounting")
    check(arm=="D" or interrupts==0,"preemption in passive arm")
    check(d["completed"]==complete and d["success"]==(complete==2),"outcome")
    settled=bool(d["actions"] and d["actions"][-1]["stop"]["physical_settled"])
    check(not d["success"] or (settled and not d["fallen"] and not d["contacts"]),"safety")
    lost=(case=="lost" and complete==0 and settled and not d["fallen"] and not d["contacts"]
          and d["reason"] in ("agent_stop","skill_failed") and any(
          x["record"]["stop_reason"] in ("search_budget","target_lost","recovery_timeout","find_timeout")
          for x in d["actions"]))
    check(sum(t["tokens"] or 0 for t in d["turns"])==d["known_tokens"],"usage")
    return dict(trial=name,arm=arm,group="lost" if case=="lost" else "reachable",
       passed=lost if case=="lost" else d["success"],settled=settled,completed=complete,
       reason=d["reason"],tools=" > ".join(steps),replans=d["replans"],interrupts=interrupts,
       anomalies=anomalies,sim_s=d["sim_s"],api_calls=len(req),tokens=d["known_tokens"],
       api_s=round(sum(latency),4),cost_low=d["estimated_cny"][0] if d["usage_complete"] else None,
       cost_high=d["estimated_cny"][1] if d["usage_complete"] else None,
       collisions=d["contacts"],fallen=d["fallen"],initial_rgb=hashlib.sha256(images[0].tobytes()).hexdigest(),
       trajectory=hashlib.sha256(a.tobytes()).hexdigest()),req,evidence


def audit(folder):
    m=read(folder/"manifest.json")
    batch=read(folder/"batch.json")
    check(m==protocol(m["n"],m["live"]),"protocol mismatch")
    check(batch["status"]=="complete" and batch["episodes"]==len(m["schedule"]),"incomplete")
    rows=[]
    requests=[]
    tails=[]
    for name,arm in m["schedule"]:
        r,req,evidence=episode(folder/(name+"__"+arm),name,arm,m["live"])
        tails.extend(evidence)
        rows.append(r)
        requests.extend(req)
    check(len(requests)==batch["requests"]==len(list(folder.glob("request_*.json"))),"requests")
    for i,item in enumerate(requests,1):
        check(read(folder/f"request_{i:03}.json")==item,"journal")
    paired=[]
    for name in dict.fromkeys(r["trial"] for r in rows):
        group={r["arm"]:r for r in rows if r["trial"]==name}
        check(len(group)==4 and len({r["initial_rgb"] for r in group.values()})==1,"initial condition")
        for left,right in ("AC","BC","CD","AD"):
            x,y=group[left],group[right]
            paired.append(dict(trial=name,group=x["group"],comparison=left+right,
                delta=int(y["passed"])-int(x["passed"]),identical=x["trajectory"]==y["trajectory"],
                time_delta=round(y["sim_s"]-x["sim_s"],3)))
    summary={}
    for arm in ARMS:
        rs=[r for r in rows if r["arm"]==arm]
        summary[arm]=dict(reachable=sum(r["passed"] for r in rs if r["group"]=="reachable"),
            loss=sum(r["passed"] for r in rs if r["group"]=="lost"),
            **{k:round(sum(r[k] for r in rs),6) if all(r[k]!=None for r in rs) else None for k in
            ("settled","replans","interrupts","api_calls","tokens","api_s","cost_low","cost_high","collisions","fallen")})
    for file,table in (("audit",rows),("pairs",paired),("stops",tails)):
        with (folder/(file+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
    (folder/"summary.json").write_text(json.dumps(summary,indent=2))
    print(folder.name, len(rows), "episodes", len(tails), "stops",len(requests),"requests")


if __name__=="__main__":
    audit(Path(sys.argv[1]))

