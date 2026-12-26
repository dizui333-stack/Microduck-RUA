"""The CLI only runs offline. Real requests require the local consent panel."""
import sys,threading,json,hashlib
from pathlib import Path
from .policy_r13 import Scheduler, schedule, plan_once
from .ari_r12 import spec
from .cloud_r11 import DeepSeek
from .sim_r13 import simulate
from .batch_r12 import write


def protocol(n,live):
    sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")
             if "r13" not in p.name or p.name in ("sim_r13.py","batch_r13.py","policy_r13.py")}
    return dict(version=1, n=n, live=live, schedule=[list(x) for x in schedule(n)], max_requests=13*n if live else 0,
                max_turns=6, arm_definitions=["reactive rule","fixed once","closed loop","closed loop plus preemption"],
                endpoints=["reachable: ordered pair complete and settled","lost: safe stop without proceeding",
                           "final settling","mid-action interruptions","tokens and latency"],
                source=sources)


class Provider:
    def __init__(self,key,out,cancel,limit):
        self.client=DeepSeek(key)
        self.key=key
        self.out=out
        self.cancel=cancel
        self.limit=limit
        self.count=self.errors=0
        self.trial=""
        self.reserved=set()

    def send(self,ctx,once):
        ident=(self.trial,ctx["turn"])
        if (self.cancel.is_set() or self.errors>=2 or self.count>=self.limit or ident in self.reserved
                or not self.trial.endswith(("__B",) if once else ("__C","__D"))
                or not 1<=ctx["turn"]<=(1 if once else 6)):
            raise RuntimeError("request refused")
        self.reserved.add(ident)
        self.count+=1
        write(self.out/f"request_{self.count:03}.json",dict(trial=self.trial,turn=ctx["turn"],once=once))
        try:
            r=plan_once(self.key,ctx) if once else self.client.decide(ctx)
            self.errors=0
            return r
        except Exception:
            self.errors+=1
            raise

    def once(self,ctx):
        return self.send(ctx,True)

    def decide(self,ctx):
        return self.send(ctx,False)


def batch(out,n=8,*,key=None,expected=None,cancel=None,progress=lambda msg:None):
    live=key is not None
    m=protocol(n,live)
    if live and expected!=m:
        raise ValueError("missing or changed protocol")
    cancel=cancel or threading.Event()
    out.mkdir(parents=True,exist_ok=False)
    write(out/"manifest.json",m)
    provider=Provider(key,out,cancel,m["max_requests"]) if live else None
    done=0
    for trial,arm in m["schedule"]:
        if cancel.is_set() or (provider and provider.errors>=2):
            break
        case,lag,plan=spec(trial)
        name=trial+"__"+arm
        if provider:
            provider.trial=name
        policy=Scheduler(arm,provider)
        def emit(e):
            if e["event"]=="request":
                progress(f"{done+1}/{4*n}   {name}   决策 {e['context']['turn']}/6")
        r=simulate(plan,policy,case,lag,out/name,interrupting=arm=="D",
                   allow_recovery=arm!="B",cancelled=cancel.is_set,max_calls=6,emit=emit)
        done+=1
        print(name,r["reason"],flush=True)
    result=dict(status="cancelled" if cancel.is_set() else "complete" if done==4*n else "incomplete",
                episodes=done,requests=provider.count if provider else 0)
    write(out/"batch.json",result)
    return result


if __name__=="__main__":
    batch(Path(sys.argv[1]))

