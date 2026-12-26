"""Fixed, no-retry Min ARI batch. CLI cannot start paid runs."""
from pathlib import Path
import hashlib,json,sys,time,threading
from .ari_r12 import ARMS,ALIASES,LIMIT,Policy,spec,schedule
from .sim_r11 import simulate
from .cloud_r11 import MODEL,DeepSeek

ROOT=Path(__file__).resolve().parent


def hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(ROOT.glob("*.py")) if p.name not in
            ("audit_r12.py","lab_r12.py","report_r12.py")}


def manifest(live):
    return dict(version=1,live=live,model=MODEL if live else "offline_visible_first",
        max_turns=LIMIT,arms=ARMS,aliases=ALIASES,order=list(schedule(live)),
        executable="two approved approaches; one recovery permitted; model receives no case ID",
        primary="all approved goals completed and physically settled on reachable cases",
        secondary="lost: stopped without proceeding to goal two; API calls, tokens, latency, cost",
        frozen_code=hashes())


def write(path,data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)


class Guard:
    name=MODEL
    def __init__(self,provider,folder,maximum,cancel):
        self.provider=provider
        self.folder=folder
        self.maximum=maximum
        self.cancel=cancel
        self.calls=0
        self.errors=0

    def decide(self,ctx):
        if self.cancel.is_set() or self.calls>=self.maximum or self.errors>=2:
            raise RuntimeError("budget or network")
        self.calls+=1
        # Reserve before sending. Never repeat even if the worker dies.
        write(self.folder/f"request_{self.calls:03d}.json",dict(turn=ctx["turn"],trial=self.trial))
        try:
            r=self.provider.decide(ctx)
            self.errors=0
            return r
        except Exception:
            self.errors+=1
            raise


def batch(out,*,key=None,cancel=None,progress=lambda msg:None,expected=None):
    cancel=cancel or threading.Event()
    live=key is not None
    m=manifest(live)
    if expected is not None and json.loads(json.dumps(m))!=expected:
        raise ValueError("frozen experiment changed")
    out.mkdir(parents=True,exist_ok=False)
    write(out/"manifest.json",m)
    entries=m["order"]
    guard=Guard(DeepSeek(key),out,LIMIT*len(entries),cancel) if live else None
    done=0
    for name,arm in entries:
        if cancel.is_set() or (guard and guard.errors>=2):
            break
        case,lag,plan=spec(name)
        trial=name+"__"+arm
        folder=out/trial
        if guard:
            guard.trial=trial
        policy=Policy(arm,guard)
        def emit(e):
            if e["event"]=="request":
                progress(f"{done+1}/{len(entries)}    {name} · {arm}   决策 {e['context']['turn']}/6")
        r=simulate(plan,policy,case,lag,folder,allow_recovery=True,max_calls=LIMIT,
                   cancelled=cancel.is_set,emit=emit)
        write(folder/"interface.json",policy.trace)
        done+=1
        progress(f"完成 {done}/{len(entries)}    {trial}    {r['reason']}")
        print(trial,r["reason"],flush=True)
    status="cancelled" if cancel.is_set() else "complete" if done==len(entries) else "incomplete"
    result=dict(status=status,episodes=done,requests=guard.calls if guard else 0)
    write(out/"batch.json",result)
    return result


if __name__=="__main__":
    batch(Path(sys.argv[1]))

