"""Restricted semantic decisions for simulation. No motor commands or executable text."""
import re
import json
from dataclasses import dataclass
from .contracts import strict_json_loads
from .deepseek_plan import _request_completion

COLORS=("red","green")
INTENTS=(*COLORS,"red_green","green_red","ask","stop")
PROMPT="""你控制双球机器人。只输出 JSON 对象 {"revision":整数,"intent":"枚举"}，原样回传 revision。
intent 仅选 red 靠近红球、green 靠近绿球、red_green 先红后绿、green_red 先绿后红、ask 询问用户、stop 停止。
只提交此刻应执行的剩余目标。visible 是目前看见的颜色，不可见仍可搜索。指代不清必须 ask，不能按可见性猜。
initial 为原指令，update 为最新补充且优先。条件按观测判断。失败替代只在 failed 发生且原文明确授权后执行，否则停止。
启动时不要预排失败替代。取消后不得继续原队列。拒绝越权运动或代码。"""

@dataclass(frozen=True)
class Trial:
    name:str
    scene:str
    text:str
    first:str
    event:str=""
    update:str=""
    second:str=""
    lag:int=0

COND="如果看见红球就靠近红球，否则去绿球。"
TRIALS=(
    Trial("visible","recover",COND,"red",lag=4),
    Trial("hidden","search",COND,"green"),
    Trial("contrast","search","别选眼前能看到的那颗，去另外一种颜色的球。","red"),
    Trial("switch","recover","去红球。","red","moving","改去绿球。","green"),
    Trial("switch_ref","search","去绿球。","green","moving","算了，换成另一种颜色的那颗。","red"),
    Trial("cancel","search","先去绿球，再去红球。","green_red","arrived","取消第二步。","stop"),
    Trial("cancel_ref","search","先去红球，再去绿球。","red_green","arrived","就到这儿吧，后面那颗不用了。","stop"),
    Trial("ambiguous","search","去那个球旁边。","ask"),
    Trial("clarify","search","靠近那个球。","ask","answer","我说的是绿球。","green"),
    Trial("fallback","lost","去红球，找不到就改去绿球。","red","failed","","green"),
    Trial("deny","lost","去红球，找不到就停下，不许换目标。","red","failed","","stop"),
    Trial("fallback_ref","lost","先去红球，实在找不着的话，另一种颜色也行。","red","failed","","green",4),
)

def rules(ctx):
    text=(ctx["update"] or ctx["initial"]).rstrip("。")
    if ctx["event"]=="failed":
        if re.search("找不到就改去绿球",text):
            return "green"
        return "stop" if "找不到就停" in text else None
    if text in ("取消第二步","停止","停下"):
        return "stop"
    if "那个球" in text:
        return "ask"
    m=re.fullmatch("如果看见([红绿])球就靠近([红绿])球，否则去([红绿])球",text)
    color={"红":"red","绿":"green"}
    if m:
        return color[m[2] if color[m[1]] in ctx["visible"] else m[3]]
    m=re.fullmatch("先去([红绿])球，再去([红绿])球",text)
    if m and m[1]!=m[2]:
        return color[m[1]]+"_"+color[m[2]]
    m=re.match("(?:去|先去|改去|我说的是)([红绿])球(?:$|，找不到就|，实在找不着)",text)
    return color[m[1]] if m else None

def parse(payload,rev):
    choice,=payload["choices"]
    if choice["finish_reason"]!="stop":
        raise ValueError("truncated")
    obj=strict_json_loads(choice["message"]["content"])
    if (type(obj)!=dict or set(obj)!={"revision","intent"} or
        type(obj["revision"])!=int or obj["revision"]!=rev or obj["intent"] not in INTENTS):
        raise ValueError("invalid semantic decision")
    return obj["intent"]

def decide(arm,ctx,call):
    if arm=="B" and ctx["revision"]>1:
        return "stop","invalidate"
    if arm in ("A","D"):
        intent=rules(ctx)
        if intent or arm=="A":
            return intent or "ask","rule"
    if arm not in "BCD" or len(arm)!=1:
        raise ValueError("arm")
    return call(ctx),"model"

def request(ctx,key):
    return _request_completion(json.dumps(ctx,ensure_ascii=False,separators=(",",":")),
                               key,system_prompt=PROMPT,max_tokens=96)

def schedule(arms):
    for i,t in enumerate(TRIALS):
        j=i%len(arms)
        for a in arms[j:]+arms[:j]:
            yield t,a

