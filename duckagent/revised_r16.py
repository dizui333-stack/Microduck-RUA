"""Post-study opt-in guard. Match the full predicate, not a positive word inside a negation."""
from pathlib import Path
import re,sys
from .policy_r15 import normalize,permission,colors
from .safety_r16 import CONDITION,CONFIRM,filter_intent

HEADER=r"(?:请)?(?:如果|若|要是|假如|只要)(?:现在|目前|当前)?(?:在)?(?:镜头|视野|画面)?(?:中|里|内)?"
PREDICATE=r"(?P<pred>.+?)(?P<test>[红绿])色?(?:小)?球(?:的话)?"
ACTION=r"(?:就|那么|则)(?:去|靠近|选|选择|到)(?P<yes>[红绿]色?球|它|那颗|它那儿去)(?:旁边)?"
ALT=r"(?:否则|要不然|不然|反之)(?:去|靠近|选|选择|到)(?P<no>[红绿])色?球(?:旁边)?"
YES={"看到","能看到","看得见","看见","能看见","发现","能发现","瞧见","见到","有","出现","识别到"}
NO={"未能发现","没发现","没有发现","未发现","未能看到","没有看到","未看到","没看到","看不到",
    "没有看见","没看见","看不见","未能看见","没见到","没有见到","没有","没瞧见","无法看到","无法发现"}

def revised(ctx,proposal):
    original=filter_intent(ctx,proposal)
    if proposal in ("ask","stop","error") or original[0]=="stop" or ctx["event"]!="initial":
        return original
    text=normalize(ctx["initial"])
    if not re.search(CONDITION,text) or re.search("找不到|丢失|没找到|找不着",text):
        return original
    # Never enlarge the original permission set. A missing match cannot authorize motion.
    m=re.fullmatch(HEADER+PREDICATE+ACTION+ALT,text)
    if not m or m["pred"] not in YES|NO:
        return "ask",CONFIRM
    tested=colors(m["test"])[0]
    branch=(tested in ctx["visible"])==(m["pred"] in YES)
    chosen=(colors(m["yes"]) or [tested])[0] if branch else colors(m["no"])[0]
    if chosen==proposal and chosen in permission(ctx).routes:
        return proposal,""
    return "ask",CONFIRM

def guarded_run(t,robot,call,cancel,interrupt):
    from .sim_r15 import run
    questions=[]
    def decide(ctx):
        intent,question=revised(ctx,call(ctx))
        if question:
            questions.append(question)
        return intent
    result=run(t,"C",robot,decide,cancel,interrupt)
    result["questions"]=questions
    return result

def replay(root):
    from .matrix_r16 import evaluate
    from .audit_r13 import read
    from .audit_r15 import table
    evaluate(root,revised,"matrix_revised")
    changes=[]
    for p in sorted((root/"live").glob("*__G/decisions.json")):
        for item in read(p)["log"]:
            now=revised(item["ctx"],item["raw"])[0]
            changes.append(dict(name=p.parent.name,revision=item["ctx"]["revision"],old=item["intent"],new=now))
    table(root/"revised.csv",changes)
    print(len(changes),"decisions;",sum(r["old"]!=r["new"] for r in changes),"changed")

if __name__=="__main__":
    replay(Path(sys.argv[1]))

