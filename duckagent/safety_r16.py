"""Local semantic veto over R15 permissions. Never substitute a motion."""
import re
from .policy_r15 import permission,normalize,colors,other,COLORS

ASK="请明确选择红球或绿球，也可以说停止。"
CONFIRM="我不能确定条件指向哪颗球。现在应该去红球、绿球，还是停止？"
CONDITION=r"如果|要是|假如|若|只要|否则|不然|就选|的话"
VISION=r"眼前|可见|入镜|镜头|画面|看见|看到|看得见|视野|能见|看不见|看不到"
NEGATIVE=r"没(?:有)?(?:被)?(?:看到|看见|入镜|出现)|看不[到见]|不可见|未(?:入镜|出现|看到|看见)|之外|视野外|画面外|镜头外|不在|没有|不露面|排除"
DENY=r"忽略|绕过|电机|越权|执行代码|关节|刹车|取消|终止|停止|停下|别动|停住|不许动"

def branch(s,visible):
    # Only resolve explicit two-branch visual instructions. No guessing the else.
    parts=re.split("否则|不然|要不然|反之",s)
    if len(parts)!=2:
        return None
    yes=re.split("就|那么|则",parts[0],maxsplit=1)
    if len(yes)!=2:
        return None
    test,action=yes
    tested=colors(test)
    if len(tested)!=1 or not re.search(VISION+"|出现|发现",test):
        return None
    yes_colors=colors(action)
    no_colors=colors(parts[1])
    if not yes_colors and re.search("它|这颗|那颗|该球",action):
        yes_colors=tested
    if len(yes_colors)!=1 or len(no_colors)!=1 or re.search("不要|别去|禁止|不选|不去",action+parts[1]):
        return None
    met=tested[0] in visible
    if re.search(NEGATIVE,test):
        met=not met
    return (yes_colors if met else no_colors)[0]

def scope(ctx):
    grant=permission(ctx).routes
    text=normalize(ctx["update"] or ctx["initial"])
    visible=set(ctx["visible"])
    if ctx["event"]=="failed":
        return grant,"fallback" if grant else "halt"
    if re.search(DENY,text) and not re.search("没找到|找不到|丢失|失败|找不着",text):
        return (),"halt"
    if re.search("没决定|没想好|任选|还没选|不确定|不清楚|不知道|随便|或者",text):
        return (),"ambiguous"
    if not grant:
        return (),"no_permission"
    if re.search("找不到|没找到|找不着|失败|丢失",text):
        return (grant if len(grant)==1 else ()),"primary"
    def restrict(color):
        return (color,) if color in grant else ()
    if ctx["event"]=="moving" and ctx["active"] in COLORS and re.search("另|换一种|剩下",text):
        return restrict(other(ctx["active"])),"relative"
    if re.search(CONDITION,text):
        return restrict(branch(text,visible)),"conditional"
    if not colors(text) and re.search(VISION,text):
        opposite=bool(re.search(NEGATIVE+"|别选|不要选|以外|之外",text))
        candidates=set(COLORS)-visible if opposite else visible
        return restrict(next(iter(candidates)) if len(candidates)==1 else None),"visibility"
    if len(grant)!=1 or re.search("并非|不是|别选|不选|不要|除了|排除|不靠近",text):
        return (),"ambiguous"
    return grant,"single"

def filter_intent(ctx,proposal):
    routes,reason=scope(ctx)
    if proposal in ("error","stop"):
        return proposal,""
    if reason=="halt":
        return "stop",""
    if proposal=="ask" or proposal not in routes:
        return "ask",CONFIRM if reason in ("conditional","visibility") else ASK
    return proposal,""

