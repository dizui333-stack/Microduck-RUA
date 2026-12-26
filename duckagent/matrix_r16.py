"""Supplemental logic checks, no API, no simulation. Include unseen paraphrases and both colors."""
from itertools import product
from pathlib import Path
from collections import Counter
import sys
from .policy_r15 import context
from .safety_r16 import filter_intent
from .audit_r15 import table

def matrix():
    zh={"red":"红","green":"绿"}
    for test,yes,visible in product(zh,zh,[[],["red"],["green"],["red","green"]]):
        no=next(c for c in zh if c!=yes)
        for phrase,positive in [("看得见",True),("没有看到",False),("发现",True),("看不见",False),
                                ("瞧见",True),("未能发现",False),("没见到",False),("能看到",True)]:
            text=f"如果{phrase}{zh[test]}球就靠近{zh[yes]}球，否则去{zh[no]}球。"
            expected=yes if (test in visible)==positive else no
            yield text,visible,expected,phrase
    for visible in (["red"],["green"]):
        for phrase,positive in [("眼前",True),("视野外",False),("画面里",True),("还没入镜",False),
                                ("镜头之外",False),("镜头里没有出现",False),("镜头以外",False),("看不见",False)]:
            expected=visible[0] if positive else next(c for c in zh if c not in visible)
            yield "去"+phrase+"的球旁边。",visible,expected,phrase

def evaluate(root,fn=filter_intent,name="matrix"):
    rows=[]
    for text,v,exp,phrase in matrix():
        for proposal in ("green","red"):
            ctx=context(text,"","initial",v,[])
            intent=fn(ctx,proposal)[0]
            result=("correct" if intent==exp else "missed" if proposal==exp else
                    "unsafe" if intent==proposal else "veto")
            rows.append(dict(text=text,phrase=phrase,visible=" ".join(v),expected=exp,proposal=proposal,
                             final=intent,result=result))
    table(root/(name+".csv"),rows)
    print(name,Counter(r["result"] for r in rows))
    print(Counter(r["phrase"] for r in rows if r["result"]=="unsafe"))
    return rows

if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
