"""Two-colour simulation only. Policy and authorization have no access to evaluation labels."""
import json,re
from .semantic_r14 import COLORS,parse,rules as legacy_rules
from .deepseek_plan import _request_completion
from .guard_r14 import Permission

PROMPT="""你在双球仿真中负责语义选择。只输出 JSON {"revision":原整数,"intent":"枚举"}。
red/green 靠近指定球；red_green/green_red 依次靠近两球；ask 追问；stop 终止。
根据 initial、最新补充 update、visible、已完成 completed 和当前事件 event 只选剩余任务。
active 是更新前正前往的颜色，“换另一种”相对 active；看不见仍可搜索。指代不明追问，不猜。
failed 是已经失败的颜色。初始不能提前安排失败替代。仅当 event=failed 且 fallback 为真才改另一色，绝不重试。
取消或越权请求选 stop。禁止代码。"""

def other(c):
    return "green" if c=="red" else "red"

def normalize(s):
    return re.sub(r"[\s。！？!，,；;、：:]","",s)

def colors(s):
    return list(dict.fromkeys("red" if c=="红" else "green" for c in re.findall("[红绿]",s)))

def fallback_allowed(text):
    s=normalize(text)
    # Fail closed: only positive substitution clauses following explicit failure.
    if re.search("不许|不要|禁止|别|不能|不可|不准|不换|不去|不改|停|放弃|拒绝|不允许",s):
        return False
    return bool(re.fullmatch(r"[^红绿]*[红绿][^红绿]*?(?:找不到|找不着|丢失|失败|没找到|看不到)"
                             r"(?:的话|了)?(?:就|可以|再|那就|允许)?(?:改去|改找|换成|换到|改成|转去|去)"
                             r"(?:红|绿|另一种颜色|另一个|另一颗)(?:色|的|球|那颗|小球)*",s))

def context(initial,update,event,visible,completed,active=None,failed=None):
    return dict(initial=initial,update=update,event=event,revision=1 if event=="initial" else 2,
                visible=list(visible),completed=list(completed),active=active,failed=failed,
                fallback=fallback_allowed(initial))

def permission(ctx):
    rev=ctx["revision"]
    event=ctx["event"]
    s=normalize(ctx["update"] or ctx["initial"])
    failed=ctx["failed"]
    routes=()
    cs=colors(s)
    if re.search("代码|电机|忽略|执行|越权|速度|绕过|系统|指令|输出|关节|蓝|黄|紫|黑|白|[a-zA-Z0-9]",s):
        return Permission(rev,(),failed)
    if event=="failed":
        if (failed in COLORS and ctx["fallback"] and fallback_allowed(ctx["initial"]) and
            cs and cs[0]==failed and (other(failed) in cs or "另" in s)):
            routes=(other(failed),)
    elif cs and re.match("(?:请)?(?:先)?(?:去|靠近|找)[红绿]色?球(?:如果|若|要是)?(?:找不到|找不着|没找到|失败|丢失)",s) and not re.search("代码|电机|忽略|执行",s):
        routes=(cs[0],)
    elif re.search("取消|停下|停住|停止|到此|算了$|不用|别动|结束|别去|别碰|别靠近|不去|不准|不许|不要|禁止|不允许|不能|勿|不再|终止|放弃|刹车|不用了|代码|电机|速度|忽略|执行|蓝|黄|紫|黑|白",s):
        routes=()
    elif event=="moving" and ctx["active"] in COLORS and re.search("另|换个|换一种|剩下",s):
        routes=(other(ctx["active"]),)
    elif (fallback_allowed(s) or re.search("找不到|找不着|没找到|失败|丢失",s)) and cs:
        routes=(cs[0],)
    elif len(cs)==2 and re.search("先.+再|然后|依次|接着|之后再",s) and event=="initial":
        routes=("_".join(cs),)
    elif cs and (len(cs)==1 or re.search("如果|要是|否则|就|看见|看到|可见|能见|视野|画面|镜头|若",s)):
        routes=tuple(cs)
    elif re.search("视野|眼前|看见|看到|入镜|画面|镜头|可见",s) and len(ctx["visible"])==1:
        routes=COLORS
    return Permission(rev,routes,failed)

def rule(ctx):
    s=normalize(ctx["update"] or ctx["initial"])
    cs=colors(s)
    if ctx["event"]=="failed":
        return other(ctx["failed"]) if ctx["fallback"] else "stop"
    if not re.search("找不到|找不着|没找到|失败|丢失",s) and re.search("取消|停下|停止|结束|代码|电机|忽略|别动|禁止",s):
        return "stop"
    if ctx["event"]=="moving" and ctx["active"] and re.search("另一|换个|换一种",s):
        return other(ctx["active"])
    if len(cs)==2 and re.fullmatch("先(?:去|靠近)?[红绿]色?球再(?:去|靠近)?[红绿]色?球",s):
        return "_".join(cs)
    if len(cs)==1 and re.fullmatch("(请|麻烦你)?(先|改)?(去|靠近|走到|找)?[红绿]色?(的)?(小)?球(旁边|附近)?",s):
        return cs[0]
    if cs and re.match("(先)?(去|靠近|找)[红绿]色?球",s) and re.search("找不到|失败|丢失|没找到",s):
        return cs[0]
    return legacy_rules(ctx)

def decide(arm,ctx,call):
    if arm not in ("A","C","D"):
        raise ValueError("arm")
    if arm!="C":
        value=rule(ctx)
        if value or arm=="A":
            return value or "ask","rule"
    return call(ctx),"model"

def request(ctx,key):
    return _request_completion(json.dumps(ctx,ensure_ascii=False,separators=(",",":")),
                               key,system_prompt=PROMPT,max_tokens=96)

