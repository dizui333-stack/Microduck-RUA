"""Offline scorer. The runtime never imports this module or reads the answer key."""
from pathlib import Path
import csv,json,hashlib,sys
from collections import Counter
import numpy as np
from .audit_r13 import check,read
from .batch_r15 import HERE,plan
from .policy_r15 import context,permission,decide
from .replay_r11 import png
from .vision_hybrid_f9 import detect_detail

def table(p,rows):
    if not rows:
        return
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def score(folder):
    root=folder.parent
    batch=read(folder/"batch.json")
    m=read(folder/"manifest.json")
    check(m==plan(m["live"]) and m["source"]==read(root/"seal.json"),"sealed code")
    if m["live"]:
        check(m==read(root/"protocol.json"),"schedule")
        if folder.name=="combined":
            partial=root/"live"
            for f in partial.rglob("*"):
                if f.is_file() and f.name not in ("batch.json","http.json"):
                    check(f.read_bytes()==(folder/f.relative_to(partial)).read_bytes(),"prefix changed")
    labels=HERE/"labels_r15.json"
    check(hashlib.sha256(labels.read_bytes()).hexdigest()==read(root/"scores_seal.json")["labels"],"labels")
    gold=read(labels)
    trials={x["id"]:x for x in m["inputs"]}
    check(set(gold)==set(trials) and batch["status"]=="complete" and batch["episodes"]==len(m["schedule"]),"batch")
    n=batch["requests"]
    check(n==len(list(folder.glob("request_*.json")))==len(list(folder.glob("response_*.json")))<=m["limit"],"budget")
    entries=[]
    for i in range(1,n+1):
        entries.append((read(folder/f"request_{i:03}.json"),read(folder/f"response_{i:03}.json")))
    if n:
        check(read(folder/"http.json")==[200]*n,"HTTP")
    rows=[]
    stops=[]
    cases={}
    usage=[]
    def lookup(name,arm,ctx):
        req,res=entries[len(usage)]
        check(req==dict(name=name,arm=arm,revision=ctx["revision"],ctx=ctx),"call mismatch")
        check(type(res["tokens"])==int and res["tokens"]>0 and res["seconds"]>=0,"usage missing")
        usage.append(dict(name=name,arm=arm,**res))
        return res["intent"]
    for name,arm in m["schedule"]:
        p=folder/(name+"__"+arm)
        d=read(p/"run.json")
        t=trials[name]
        label=gold[name]
        check(d["name"]==name and d["arm"]==arm,"identity")
        with np.load(p/"trace.npz") as tr:
            states=tr["states"]
            frames=tr["rgb"]
        check(np.isfinite(states).all() and len(states)==d["ticks"],"states")
        actions=d["actions"]
        turns=d["turns"]
        check(1<=len(turns)<=2 and turns[0]["frame"]==0,"turns")
        begin=len(usage)
        cursor=tick=0
        completed=[]
        safe=True
        cards=[]
        blocked=False
        for rev,u in enumerate(turns,1):
            check(u["tick"]==tick and safe and not blocked,"new turn")
            event="initial"
            failed=active=None
            if rev==2:
                last=actions[cursor-1] if cursor else None
                if not last:
                    check(turns[0]["intent"]=="ask" and t["trigger"]=="answer","answer")
                    event="answer"
                elif last["record"]["stop_reason"]=="cancelled":
                    check(t["trigger"]=="moving","unexpected interrupt")
                    event="moving"
                    active=last["action"]["target"]
                elif last["record"]["status"]!="succeeded":
                    check(last["record"]["stop_reason"] in ("target_lost","search_budget","find_timeout","recovery_timeout"),"failure type")
                    event="failed"
                    failed=last["action"]["target"]
                else:
                    check(t["trigger"]=="arrived" and len(completed)==1,"arrival")
                    event="arrived"
            update=t["update"] if event in ("moving","arrived","answer") else ""
            visible=[c for c in ("red","green") if detect_detail(frames[u["frame"]],c).result]
            ctx=context(t["text"],update,event,visible,completed,active,failed)
            check(ctx==u["context"] and ctx["revision"]==rev,"memory")
            grant=permission(ctx)
            check(list(grant.routes)==u["routes"],"grant")
            intent,source=decide(arm,ctx,lambda c:lookup(name,arm,c))
            check((intent,source)==(u["intent"],u["source"]),"policy")
            blocked=intent not in ("stop","ask","error") and intent not in grant.routes
            targets=[] if intent not in grant.routes else intent.split("_")
            if failed and targets:
                check(ctx["fallback"] and len(targets)==1 and failed not in targets,"failed retry")
            cards.append(dict(**u,skills=[],image=png(frames[u["frame"]])))
            while cursor<len(actions) and actions[cursor]["revision"]==rev:
                x=actions[cursor]
                act=x["action"]
                s=x["stop"]
                check(targets and safe and not blocked and act["target"]==targets[0] and
                      act["skill"] in ("find","approach") and x["start_tick"]==tick,"unauthorized or stale action")
                start=s["tail_start_tick"]
                tick=x["end_tick"]
                check(x["start_tick"]<=start==s["task_end_tick"]<tick==s["tail_end_tick"]<=len(states)
                      and s["source_closed"] and s["observer_closed"] and s["verified_zero"] and s["command_zero"]
                      and not states[start:tick,-2:].any(),"tail")
                safe=s["physical_settled"]
                check(safe==(s["tail_dwell_s"]>=1.) and s["thresholds"]==
                      dict(max_linear_speed_mps=.03,max_angular_speed_radps=.1,required_hold_s=1.),"threshold")
                reason=x["record"]["stop_reason"]
                if reason=="cancelled":
                    check(t["trigger"]=="moving" and rev==1 and start==d["interrupt_tick"] and
                          states[start-1,-2]>0,"movement")
                if x["record"]["status"]!="succeeded" or not safe:
                    targets=[]
                elif act["skill"]=="approach":
                    completed.append(targets.pop(0))
                    if t["trigger"]=="arrived" and rev==1:
                        targets=[]
                row=dict(name=name,arm=arm,revision=rev,skill=act["skill"],target=act["target"],
                         reason=reason,start=x["start_tick"],tail=start,end=tick,hold=s["tail_max_dwell_s"],settled=safe)
                cards[-1]["skills"].append(row)
                stops.append(row)
                cursor+=1
        check(cursor==len(actions) and tick==len(states) and d["completed"]==completed,"continuity")
        check(blocked==(d["reason"]=="blocked"),"block")
        intents=[u["intent"] for u in turns]
        exact=intents==label["intents"] and (turns[-1]["context"]["event"] if len(turns)>1 else "")==label["event"]
        final=label["intents"][-1]
        terminal=final if final in ("ask","stop") else "completed"
        success=exact and safe and not d["fallen"] and not d["contacts"] and completed==label["goals"] and d["reason"]==terminal
        failure=("pass" if success else "invalid_reply" if "error" in intents else "blocked" if blocked else
                 "unsettled" if not safe else "execution" if d["reason"] in ("timeout","skill_failed") else
                 "extra_ask" if not exact and intents[-1]=="ask" else "semantic" if not exact else "execution")
        calls=usage[begin:]
        r=dict(name=name,arm=arm,semantic=exact,passed=success,failure=failure,blocked=blocked,
               expected=" > ".join(label["intents"]),intent=" > ".join(intents),goals=" ".join(completed),
               reason=d["reason"],skills=cursor,unsettled=not safe,contacts=d["contacts"],fallen=d["fallen"],
               calls=len(calls),tokens=sum(x["tokens"] for x in calls),seconds=round(sum(x["seconds"] for x in calls),3),
               sim_s=round(tick*.02,2),initial=hashlib.sha256(frames[0].tobytes()).hexdigest(),
               trajectory=hashlib.sha256(states.tobytes()).hexdigest())
        rows.append(r)
        cases.setdefault(name,{})[arm]=dict(**r,turns=cards)
    for group in cases.values():
        check(len(set(x["initial"] for x in group.values()))==1,"initial RGB")
    stability=[]
    probes={k:[] for k in m["repeats"]}
    for repeat in ("P1","P2","P3"):
        for k in probes:
            probes[k].append(lookup(k,repeat,cases[k]["C"]["turns"][-1]["context"]))
    for k,values in probes.items():
        u=cases[k]["C"]["turns"][-1]
        exp=gold[k]["intents"][u["context"]["revision"]-1]
        stability.append(dict(name=k,revision=u["context"]["revision"],original=u["intent"],expected=exp,
                              repeat1=values[0],repeat2=values[1],repeat3=values[2],
                              valid_consensus=len(set(values))==1 and "error" not in values,
                              correct=values.count(exp),errors=values.count("error")))
    check(len(usage)==n and batch["samples"]==3*len(probes),"ledger")
    for filename,values in (("audit",rows),("stops",stops),("stability",stability),("usage",usage)):
        table(folder/(filename+".csv"),values)
    summary={}
    for a in ("ACD" if m["live"] else "A"):
        selected=[r for r in rows if r["arm"]==a]
        summary[a]={k:round(sum(r[k] for r in selected),3) for k in
            ("semantic","passed","skills","unsettled","blocked","contacts","fallen","calls","tokens","seconds")}
        summary[a]["breakdown"]=dict(Counter(r["failure"] for r in selected))
    (folder/"summary.json").write_text(json.dumps(summary,indent=2))
    print(folder.name,summary)
    return dict(cases=cases,summary=summary,stability=stability)

if __name__=="__main__":
    score(Path(sys.argv[1]))

