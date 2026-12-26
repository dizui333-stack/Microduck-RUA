"""Self-contained replay from physical state traces. No remote assets."""
import json
import csv
from pathlib import Path
import numpy as np
from .replay_r11 import png
from .batch_r19 import CASES, ARMS


def build(folder):
    folder=Path(folder)
    with (folder/"audit.csv").open(encoding="utf-8-sig") as f:
        stats={(r["case"],r["arm"]):r for r in csv.DictReader(f)}
    table={}
    for case in CASES:
        key=case[0]
        table[key]=dict(text=case[4],later=case[5],scene=case[1],runs={})
        for arm in ARMS:
            d=folder/key/arm
            r=json.loads((d/"run.json").read_text(encoding="utf8"))
            with np.load(d/"trace.npz") as f:
                frames=iter(f["rgb"])
                states=f["states"]
                for e in r["events"]:
                    if e["kind"]=="camera":
                        e["image"]=png(next(frames))
                trace=[[i+1,*np.round(states[i,[0,1,35,36,37,38,39,40]],3).tolist()]
                       for i in sorted(set(range(0,len(states),5))|{len(states)-1})]
            table[key]["runs"][arm]=dict(trace=trace, events=r["events"],stats=stats[key,arm])
    page=Path(__file__).with_name("replay_r19.html").read_text(encoding="utf8")
    payload=json.dumps(table,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    (folder/"R19.html").write_text(page.replace("__TABLE__",payload),encoding="utf8")

