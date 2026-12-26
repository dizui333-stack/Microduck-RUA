"""Frozen, paired skill-level architecture comparison."""
from .agent_r11 import Reply, STOP, validate
from .ari_r12 import expose
from .cloud_r11 import usage
from .deepseek_plan import _request_completion, parse_steps_result
import json

ARMS=("A","B","C","D")
TRIALS=("search_rg_0","recover_rg_0","search_gr_4","lost_rg_0",
        "search_gr_0","recover_rg_4","search_rg_4","lost_rg_4")
PROMPT="""你是双球靠近任务规划器。只能在初始观测时一次性生成技能序列。只输出一个 JSON 对象，
格式 {"steps":[{"skill":"approach","target":"red"},{"skill":"approach","target":"green"}],"on_failure":"stop"}。
必须按 goals 的顺序各靠近一次，不可改变顺序。每次 approach 自带有限搜索，也可以在其前插入
一次同色 find 原地定位。首帧未看到目标时可先定位。后续无新观测供你决策。禁止其他步骤、代码和坐标。"""


def schedule(n):
    if n not in (4,8):
        raise ValueError("expected four or eight tasks")
    for i,trial in enumerate(TRIALS[:n]):
        offset=i%4
        for arm in ARMS[offset:]+ARMS[:offset]:
            yield trial,arm


def validate_queue(steps,goals):
    remaining=list(steps)
    for goal in goals:
        if remaining and remaining[0]==dict(skill="find",target=goal["target"]):
            remaining.pop(0)
        if not remaining or remaining.pop(0)!=goal:
            raise ValueError("goal order or target changed")
    if remaining:
        raise ValueError("unexpected suffix")


def plan_once(key,ctx):
    text=json.dumps({"goals":ctx["goals"],"observation":ctx["observation"]},separators=(",",":"))
    payload,_,_=_request_completion(text,key,system_prompt=PROMPT,max_tokens=256)
    tokens,price=usage(payload)
    try:
        steps=parse_steps_result(payload).to_dict()["steps"]
        validate_queue(steps,ctx["goals"])
    except (ValueError,TypeError,KeyError):
        steps=[]
    return steps,tokens,price


class Scheduler:
    def __init__(self,arm,provider=None):
        if arm not in ARMS:
            raise ValueError("unknown architecture")
        self.arm=arm
        self.provider=provider if arm!="A" else None
        self.name=("deepseek-flash" if self.provider else
                   "offline_fixed" if arm=="B" else "offline_visible_first")
        self.log=[]
        self.requests=0
        self.queue=None

    def decide(self,ctx):
        view,_=expose(ctx,"core")
        item=dict(turn=ctx["turn"],request=False,available=[a["skill"] for a in view["allowed"]])
        self.log.append(item)
        if self.arm=="B":
            tokens,price=0,0.
            if self.queue is None:
                if self.provider:
                    self.requests+=1
                    item["request"]=True
                    steps,tokens,price=self.provider.once(ctx)
                else:
                    steps=[s for goal in ctx["goals"] for s in (dict(skill="find",target=goal["target"]),goal)]
                if not steps:
                    item["invalid_plan"]=True
                    return Reply({},tokens,price)
                validate_queue(steps,ctx["goals"])
                self.queue=list(steps)
                item["fixed_sequence"]=list(steps)
            r=Reply(self.queue.pop(0),tokens,price)
        elif self.provider:
            self.requests+=1
            item["request"]=True
            r=self.provider.decide(view)
        else:
            actions=view["allowed"]
            a=actions[0]
            if not view["observation"]["visible"]:
                a=next((x for x in actions if x["skill"]=="find"),a)
            r=Reply(a,0,0.)
        try:
            validate(r.action,view["allowed"])
        except ValueError:
            return Reply({},r.tokens,r.cost)
        return r

