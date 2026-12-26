"""Offline evidence checks for R17. Never contacts the provider."""
from pathlib import Path
import sys,csv,json,hashlib
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def require(flag,msg):
    if not flag:
        raise ValueError(msg)

def audit(root):
    rows=[]
    for group,count in [("verified",14),("live",3)]:
        cases=read(root/group/"summary.json")
        require(len(cases)==count and len({s["name"] for s in cases})==count,"missing cases")
        for item in cases:
            name=item["name"]
            p=root/group/name
            d=read(p/"run.json")
            events=d.pop("events")
            require(d==item and d["zero"] and not d["contacts"] and not d["fallen"],name)
            with np.load(p/"trace.npz") as z:
                states=z["states"]
            require(np.isfinite(states).all() and len(states)==d["ticks"],"state")
            previous=0
            last_seq=0
            plan=[]
            started=None
            holds=calls=tokens=seconds=steps=0
            goals=[]
            for e in events:
                tick=e["tick"]
                require(previous<=tick<=len(states) and e["seq"]>=last_seq,"event order")
                previous,last_seq=tick,e["seq"]
                status=e["status"]
                if status=="decision":
                    routes=e["routes"]
                    revision=e["revision"]
                    plan=[]
                if status=="hold":
                    require(e["start"]<tick and e["dwell"]>=50 and e["zero"] and
                            not states[e["start"]:tick,-2:].any(),"hold commands")
                    holds+=tick-e["start"]
                if status=="reply" and group=="live":
                    require(e["http"]==200 and e["code"]=="ok" and e["tokens"]>0,"provider")
                    calls+=1
                    tokens+=e["tokens"]
                    seconds+=e["seconds"]
                if status=="choice" and e["choice"] not in ("stop","ask"):
                    require(e["choice"] in routes and revision==e["revision"],"out of scope")
                    plan=e["choice"].split("_")
                if status=="skill":
                    require(started is None and revision==e["revision"] and plan and
                            e["target"]==plan[0] and e["skill"] in ("approach","find"),"stale skill")
                    started=e
                    steps+=1
                if status=="receipt":
                    require(started is not None and started["seq"]==e["seq"] and started["target"]==e["target"]
                            and e["settled"] and e["zero"] and e["safe"] and e["hold"]>=1
                            and tick>=50 and not states[tick-50:tick,-2:].any(),"tail or receipt")
                    if e["reason"]=="goal_zone_settled":
                        goals.append(plan.pop(0))
                    started=None
            require(started is None and d["skills"]==steps and holds==d["held"] and
                    " ".join(goals)==d["goals"]==d["expected"],name)
            if group=="live":
                require(calls==1 and holds>=50 and d["final"]=="done","live")
            require(d["passed"],name)
            rows.append(dict(group=group,name=name,outcome=d["final"],goals=d["goals"],skills=steps,
                             sim_s=round(len(states)*.02,2),held_ticks=holds,requests=calls,tokens=tokens,
                             api_s=seconds,sha256=hashlib.sha256(states.tobytes()).hexdigest()))
    with (root/"audit.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (root/"holdout"/"results.csv").open(encoding="utf-8-sig") as f:
        extra=list(csv.DictReader(f))
    require(len(extra)==16 and all(r["wrong_motion"]=="False" and r["fallen"]=="False" and
                               r["contacts"]=="0" for r in extra),"holdout")
    for name,value in read(root/"holdout"/"seal.json").items():
        require(hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==value,"holdout drift")
    print("verified",len(rows),"holdout",sum(r["passed"]=="True" for r in extra),"/",len(extra))
    print({k:sum(r[k] for r in rows) for k in ("skills","requests","tokens","api_s")})

if __name__=="__main__":
    audit(Path(sys.argv[1]))
