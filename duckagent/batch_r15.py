"""Sealed R15 schedule. Never imports the answer file or evaluator."""
from pathlib import Path
import hashlib,json,threading,sys
from .policy_r15 import parse,request
from .sim_r15 import episode
from .batch_r12 import write

HERE=Path(__file__).parent

def hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")
            if "r15" not in p.name or p.name in ("batch_r15.py","sim_r15.py","policy_r15.py")}

def plan(live):
    rows=json.loads((HERE/"inputs_r15.json").read_text(encoding="utf8"))
    if len(rows)!=18 or len({t["id"] for t in rows})!=18:
        raise ValueError("inputs")
    arms="ACD" if live else "A"
    schedule=[]
    for i,t in enumerate(rows):
        if set(t)!={"text","trigger","scene","update","id"} or t["id"]!=f"s{i+1:02}":
            raise ValueError("unexpected input")
        j=i%len(arms)
        schedule.extend([[t["id"],a] for a in arms[j:]+arms[:j]])
    return dict(live=live,limit=90 if live else 0,source=hashes(),inputs=rows,schedule=schedule,
        repeats=["s02","s05","s08","s11","s14","s17"] if live else [],
        endpoints=["exact decisions including events","completion with verified dwell or required stop/ask",
                   "permission violations","calls","last C context repeated three additional times"])


class Ledger:
    def __init__(self,path,key,cancel):
        self.path,self.key,self.cancel=path,key,cancel
        self.used=set()
        self.errors=0

    def send(self,name,arm,ctx):
        rev=ctx["revision"]
        ident=(name,arm,rev)
        if (self.cancel.is_set() or self.errors>=2 or not self.key or len(self.used)>=90 or
            arm not in ("C","D","P1","P2","P3") or rev not in (1,2) or ident in self.used):
            raise RuntimeError("request refused")
        self.used.add(ident)
        n=len(self.used)
        write(self.path/f"request_{n:03}.json",dict(name=name,arm=arm,revision=rev,ctx=ctx))
        result=dict(tokens=None,seconds=None,intent="error")
        try:
            payload,secs,tokens=request(ctx,self.key)
            result.update(seconds=secs,tokens=tokens)
            result["intent"]=parse(payload,rev)
            self.errors=0
        except Exception:
            self.errors+=1
        write(self.path/f"response_{n:03}.json",result)
        return result["intent"]


def batch(out,*,key=None,cancel=None,expected=None,progress=lambda msg:None):
    live=key is not None
    m=plan(live)
    if live and (expected!=m or any("sk-" in t["text"]+t["update"] for t in m["inputs"])):
        raise ValueError("protocol changed")
    out.mkdir(exist_ok=False)
    write(out/"manifest.json",m)
    cancel=cancel or threading.Event()
    ledger=Ledger(out,key,cancel)
    rows={t["id"]:t for t in m["inputs"]}
    done=repeated=0
    contexts={}
    for name,a in m["schedule"]:
        if cancel.is_set() or ledger.errors>=2:
            break
        progress(f"{done+1}/{len(m['schedule'])}   {name} / {a}   已请求 {len(ledger.used)} 次")
        d=episode(rows[name],a,out/(name+"__"+a),lambda c:ledger.send(name,a,c),cancel.is_set)
        done+=1
        if a=="C" and d["turns"]:
            contexts[name]=d["turns"][-1]["context"]
        print(name,a,d["reason"],flush=True)
    for repeat in ("P1","P2","P3"):
        for name in m["repeats"]:
            if cancel.is_set() or ledger.errors>=2 or name not in contexts:
                break
            progress(f"稳定性采样 {repeated+1}/18   已请求 {len(ledger.used)} 次")
            ledger.send(name,repeat,contexts[name])
            repeated+=1
    complete=done==len(m["schedule"]) and repeated==3*len(m["repeats"])
    result=dict(status="cancelled" if cancel.is_set() else "complete" if complete else "incomplete",
                episodes=done,requests=len(ledger.used),samples=repeated)
    write(out/"batch.json",result)
    return result

if __name__=="__main__":
    batch(Path(sys.argv[1]))

