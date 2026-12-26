"""Small, closed language for a two-colour simulator. No free-form motion defaults."""
import re
from ..policy_r15 import normalize, permission, rule, other, fallback_allowed
from ..safety_r16 import ASK, CONDITION, scope
def revised(ctx,proposal):
    from ..revised_r16 import revised as check
    return check(ctx,proposal)

# Only this entire form can turn a stop word into a contingency, never a prefix.
ON_LOSS = r"(?:如果|若|要是)?(?:找不到|没找到|失败|丢失|找不着)(?:的话)?(?:就)?"
PRIMARY = r"(?:请)?(?:先)?(?:去|靠近|找)[红绿]色?球"
STOP_IF_LOST = PRIMARY + ON_LOSS + r"(?:停下|停止|停住|别动)(?:禁止换球|不允许去别处)?"
CANCEL = r"算了|撤销|取消|停止|停下|停住|停手|急停|刹车|别动|结束|作废|终止|别走|不要动|不许动|先停|停一停"
REPLY = r"(?:我说的是|我是指|是|选)?[红绿]色?(?:的)?(?:小)?球"
POINT = r"(?:请)?(?:去|靠近|找)那(?:一)?颗球"
RELATIVE = r"(?:换个目标)?(?:去|换成|改去)?(?:另一种颜色|另外一颗|另一颗|另一个|换一种颜色)(?:的)?(?:那颗|球|小球)?"
VISUAL = (r"(?:请|带我|我想|我想去的是)?(?:选|靠近|去|朝|走到|到)?(?:当前|目前|现在|还)?"
          r"(?:画面中唯一能看到|眼前|视野里|视野内|画面里|镜头里|可见|画面之外|视野之外|视野外|画面外|没入镜|镜头里没出现)"
          r"的?(?:那|这)?(?:一)?(?:颗|个)?(?:小)?球?(?:跟前|旁边|走过去)?")
DIRECT = (r"(?:请|麻烦你)?(?:先|改)?(?:去|靠近|走到|找)?[红绿]色?(?:的)?(?:小)?球(?:旁边|附近)?"
          r"|先(?:去|靠近)?[红绿]色?球再(?:去|靠近)?[红绿]色?球")
# A positive navigation request is necessary even in cloud mode. A colour alone
# inside an unknown sentence is not authorization.
NATURAL = (r"(?:请|麻烦|麻烦你|带我|我想让你|我想|能否)?(?:先)?(?:慢慢|慢慢地)?"
           r"(?:靠近|前往|找|走向|走到|去|到)[红绿]色?(?:的)?小?球(?:边上|附近|那里去|旁边|那边)?"
           r"(?:(?:然后再|再|接着|然后)(?:到|去|靠近)[红绿]色?(?:的)?小?球(?:旁边)?)?"
           r"|请依次走向[红绿]球和[红绿]球")


def is_stop(text):
    s = normalize(text)
    if re.fullmatch(STOP_IF_LOST,s) or answer_scope(text)=='stop':
        return False
    return bool(re.search(CANCEL,s) or re.fullmatch(r"(?:请|马上|现在|立即)?停(?:吧|任务|本轮)?",s)
                or re.search(r"(?:^|[，,。；;！!])(?:请|马上|现在|立即)?停(?:吧)?(?:$|[，,。；;！!])",text))


def alternative(text, target):
    """Only interpreted after a host-authorized visit. No implication from a colour."""
    if re.fullmatch(PRIMARY+ON_LOSS+r"(?:改去|去|转去|换成)(?:[红绿]色?球|另一颗|另一个|另一种颜色)",normalize(text)):
        from ..policy_r15 import colors
        cs = colors(text)
        if cs and cs[0]==target and (other(target) in cs or "另" in text) and fallback_allowed(text):
            return other(target)
    return ""


def answer_scope(text):
    if re.search("[?？]",text):
        return ""
    s=normalize(text)
    if re.fullmatch(POINT+ON_LOSS+r"(?:改去|去)(?:另一颗|另一个|另一种颜色)",s):
        return "other"
    if re.fullmatch(POINT+ON_LOSS+r"(?:停下|停止)",s):
        return "stop"
    return ""


def classify(ctx):
    raw=ctx["update"] or ctx["initial"]
    text=normalize(raw)
    if is_stop(raw) or re.search("电机|越权|执行代码|绕过|忽略|关节",text):
        return "stop"
    if re.search(r"[?？]|吗|(?<!那)么|呢|是不是|能否|可不可以",raw):
        return "ask"
    if not re.fullmatch(STOP_IF_LOST,text) and re.search(r"不要|不想|不准|别去|不去|禁止|不希望|不需要",text):
        return "ask"
    if ctx["event"]=="failed":
        grant=permission(ctx).routes
        return grant[0] if grant and alternative(raw,ctx["failed"]) else "stop"
    if re.fullmatch(STOP_IF_LOST,text) or re.fullmatch(PRIMARY+ON_LOSS+r"(?:改去|去|转去|换成)(?:[红绿]色?球|另一颗|另一个|另一种颜色)",text):
        routes=permission(ctx).routes
        return routes[0] if len(routes)==1 else "ask"
    if ctx["event"]=="moving" and re.fullmatch(RELATIVE,text) and ctx["active"]:
        return other(ctx["active"])
    if ctx["event"]=="answer" and re.fullmatch(REPLY,text):
        return "green" if "绿" in text else "red"
    if re.search(CONDITION,text):
        if re.search("找不到|找不着|没找到|丢失|失败",text):
            return "ask"
        current=dict(ctx,initial=raw,update="",event="initial")
        matches=[x for x in permission(current).routes if revised(current,x)[0]==x]
        return matches[0] if len(matches)==1 else "ask"
    if (re.fullmatch(VISUAL,text) and re.search("选|靠近|去|走到|朝|^到|走过去",text)
            and re.search("球|那一?颗|这一?颗",text)):
        routes,kind=scope(ctx)
        return routes[0] if len(routes)==1 and kind=="visibility" else "ask"
    if re.fullmatch(DIRECT,text):
        return rule(ctx) or "ask"
    if re.fullmatch(NATURAL,text):
        return None
    return "ask"


def resolve(ctx,mode):
    proposal=classify(ctx)
    if proposal in ("ask","stop"):
        return proposal,"local"
    if not permission(ctx).routes:
        return "ask","local"
    if mode=="cloud" or (mode=="hybrid" and proposal is None):
        return None,"cloud"
    return proposal or "ask","local"


def review(ctx,proposal,visible):
    if proposal in ("stop","error"):
        return proposal,""
    if proposal!="ask" and set(visible)!=set(ctx["visible"]):
        return "ask","等待期间可见目标发生变化，请重新指定红球或绿球。"
    expected=classify(ctx)
    if expected=="stop":
        return "stop",""
    if (proposal=="ask" or expected=="ask" or proposal not in permission(ctx).routes or
            (expected is not None and proposal!=expected)):
        return "ask",ASK
    if expected is None:
        return revised(ctx,proposal)
    return proposal,""

