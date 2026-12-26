"""Independent numeric tail and trajectory check. No controller or evaluator imports.
Usage: python -B -m checks.tails EVIDENCE [--history PARENT_OF_Microduck-R19]"""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import numpy as np


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def speed_check(states,v,a,b):
    require(0<=a<b<=len(states),"tail boundary")
    require(not np.count_nonzero(states[a:b,-2:]),"motion in hold or stop")
    xy,yaw=v[a:b,:2],v[a:b,2]
    still=(np.hypot(xy[:,0],xy[:,1])<.03)&(np.abs(yaw)<.10)
    cuts=np.r_[-1,np.flatnonzero(~still),len(still)]
    lengths=np.diff(cuts)-1
    return int(lengths[-1]),max(0,int(max(lengths))-1)/50


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--history",type=Path)
    args=ap.parse_args()
    base,old=args.root,args.history
    details=[]
    changed=[]
    identical=0
    unsafe=[]
    counts={}
    for study,glob,count,prev in (
        ("paired","s*/*/run.json",42,"Microduck-R19/verified"),
        ("stress","*/run.json",4,"Microduck-R19/stress"),
        ("r17/scenarios","*/run.json",14,"Microduck-R17/verified")):
        files=sorted((base/study).glob(glob))
        require(len(files)==count,study+" missing runs")
        ui=study.startswith("r17")
        num=holds=0
        for file in files:
            key=file.parent.relative_to(base).as_posix()
            r=read(file)
            with np.load(file.with_name("trace.npz"),allow_pickle=False) as trace:
                x,v=trace["states"],trace["velocities"]
            require(x.shape==(r["ticks"],46) and v.shape==(len(x),3) and
                    np.isfinite(x).all() and np.isfinite(v).all(),key+" trace shape")
            if not ui:
                for data,field in ((x,"trajectory"),(v,"velocity_sha256")):
                    require(hashlib.sha256(data.tobytes()).hexdigest()==r[field],key+" digest")
            if old:
                ref=old/prev/file.relative_to(base/study)
                original=read(ref)
                with np.load(ref.with_name("trace.npz"),allow_pickle=False) as f:
                    same=np.array_equal(x,f["states"])
                fields=("passed","goals","final","skills") if ui else ("reason","completed","visits","actions","trajectory")
                require(all(original[k]==r[k] for k in fields),key+" behavior changed")
                if ui and not same:
                    changed.append([key,original["ticks"],r["ticks"],original["held"],r["held"]])
                elif not ui:
                    require(same,key+" baseline mismatch")
                    identical+=1
            pending=None
            end=0
            for e in r["events"]:
                status=e["status" if ui else "kind"]
                if status=="hold":
                    require(e["start"]==end and pending is None,key+" hold timing")
                    end=e["tick"]
                    n,_=speed_check(x,v,e["start"],end)
                    require(n>=51 and n==e["dwell"] and e["zero"],key+" hold mismatch")
                    holds+=1
                if status in ("dispatch","skill"):
                    require(pending is None and e["tick"]==end,key+" overlapping actions")
                    pending=e["grant"] if ui else dict(version=1,number=e["number"],goal=e["goal"],
                            tick=end,skill=e["action"]["skill"],target=e["action"].get("target",""),
                            seconds=e["action"].get("seconds",0))
                    if ui:
                        require(pending["version"]==e["seq"] and pending["tick"]==end,key+" revision")
                if status!="receipt":
                    continue
                require(pending and pending==e["grant"] and end<=e["tail_start"],key+" grant")
                pending=None
                end=e["tick"]
                n,dwell=speed_check(x,v,e["tail_start"],end)
                require((n>=51)==e["settled"] and abs(dwell-e["hold" if ui else "dwell"])<1e-7
                        and e["zero" if ui else "stopped"] and (n>=51 or not e["safe"]),key+" stop mismatch")
                details.append([key,end,e["tail_start"],n,dwell,e["settled"],e["reason"]])
                if not e["settled"]:
                    unsafe.append(details[-1])
                num+=1
            require(pending is None and end==len(x),key+" incomplete history")
            if ui:
                ledger=[e["grant"] for l in r["ledgers"] for e in l["report"]["events"] if e["kind"]=="receipt"]
                require(ledger==[e["grant"] for e in r["events"] if e["status"]=="receipt"],key+" ledger")
        counts[study]=dict(runs=count,receipts=num,holds=holds)
    if old:
        def samples(folder):
            with (folder/"results.csv").open(encoding="utf-8-sig") as f:
                return list(csv.DictReader(f))
        require(samples(old/"Microduck-R17/holdout")==samples(base/"r17/holdout"),"holdout changed")
    print(json.dumps(dict(counts=counts,history_checked=bool(old),r19_identical=identical if old else None,
                          r17_changed=changed if old else None,unsettled=unsafe),indent=2))


if __name__=="__main__":
    main()

