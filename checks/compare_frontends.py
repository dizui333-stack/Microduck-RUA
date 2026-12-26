"""Offline round-trip comparison. Read-only against the R19.1 paired folder."""
from pathlib import Path
import threading
import json
import hashlib
import sys
import numpy as np

from duckagent.sim_r17 import Engine
from duckagent.runtime_r17 import Mailbox, Cloud
from duckagent.batch_r19 import CASES


def run(root,case):
    name,scene,lag,shift,text,later=case
    path=root/name/"memory"
    ref=json.loads((path/"run.json").read_text(encoding="utf8"))
    mail=Mailbox()
    orders=iter([text]+([later] if later else []))
    events=[]
    def emit(e):
        events.append(e)
        if e["status"] in ("ready","done"):
            order=next(orders,None)
            if order:
                mail.submit(order)
            else:
                mail.cancel(True)
        elif e["status"] in ("choice","failed","budget","unsettled"):
            mail.cancel(True)
    engine=Engine(mail,emit,speed=0,cloud=Cloud(limit=0))
    timer=threading.Timer(90,lambda:mail.cancel(True))
    timer.start()
    try:
        engine.serve(scene)
    finally:
        timer.cancel()
    x=np.asarray(engine.w.trace)
    visits=[g for e in events if e["status"]=="done" for g in e["goals"]]
    versions=[l["version"] for l in engine.ledgers]
    with np.load(path/"trace.npz",allow_pickle=False) as f:
        states_equal=np.array_equal(f["states"],x)
        velocities_equal=np.array_equal(f["velocities"],engine.velocity.array())
    row=dict(case=name,versions=versions,visits=visits,states_equal=states_equal,
             velocities_equal=velocities_equal,calls=engine.cloud.calls,
             trajectory=hashlib.sha256(x.tobytes()).hexdigest())
    print(json.dumps(row),flush=True)
    if visits!=ref["visits"] or versions!=([1,2] if later else [1]) or not (
            states_equal and velocities_equal and not engine.cloud.calls):
        raise ValueError("divergent desktop and batch paths")


if __name__=="__main__":
    for c in CASES:
        if c[0] in ("s01","s10","s12"):
            run(Path(sys.argv[1]),c)

