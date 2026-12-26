"""R12 interface experiment. All permissions are intersections with R11."""
from dataclasses import dataclass
from hashlib import sha256
import json
from .agent_r11 import Reply,validate
from .cloud_r11 import tool_body
from .skill_plan import parse_skill_plan

ARMS=("lean","core","wide")
ALIASES={"approach":("go_near","navigate_to"),"find":("locate","scan_for"),
         "stop":("abort_task","end_now")}
# No wait, conditional, or user-provided goals in this two-approach study.
ONLINE=("search_rg_0","search_gr_0","search_rg_4","lost_rg_0")
OFFLINE=ONLINE+("search_gr_4","recover_rg_0","recover_rg_4","lost_rg_4")
LIMIT=6
RULE="只能选择本轮 allowed 中的技能，不可用的功能不得调用。别名与原名语义和参数完全一致。"


def spec(name):
    if name not in OFFLINE:
        raise ValueError("unknown trial")
    case,order,lag=name.split("_")
    plan=parse_skill_plan(dict(steps=[dict(skill="approach",target={"r":"red","g":"green"}[c])
                                      for c in order],on_failure="stop"))
    return case,int(lag),plan


def schedule(live):
    for i,name in enumerate(ONLINE if live else OFFLINE):
        k=i%3
        for arm in ARMS[k:]+ARMS[:k]:
            yield name,arm


def expose(ctx,arm):
    if arm not in ARMS:
        raise ValueError("unknown interface")
    # A goal explicitly requiring wait/find is outside the measured domain.
    if any(g["skill"]!="approach" for g in ctx["goals"]):
        raise ValueError("study supports approach goals only")
    view=dict(ctx,interface_rule=RULE)
    canonical=[a for a in ctx["allowed"] if a["skill"] in
               (("approach","stop") if arm=="lean" else ("approach","find","stop"))]
    view["allowed"]=list(canonical)
    names={a["skill"]:a["skill"] for a in canonical}
    if arm=="wide":
        for action in canonical:
            for alias in ALIASES[action["skill"]]:
                view["allowed"].append(dict(action,skill=alias))
                names[alias]=action["skill"]
        view["aliases"]={k:v for k,v in names.items() if k!=v}
    return view,names


class Policy:
    def __init__(self,arm,provider=None):
        self.arm=arm
        self.provider=provider
        self.name=provider.name if provider else "offline_visible_first"
        self.trace=[]

    def decide(self,ctx):
        view,mapping=expose(ctx,self.arm)
        body=json.dumps(tool_body(view),separators=(",",":"),ensure_ascii=False).encode()
        item=dict(turn=ctx["turn"],offered=list(mapping),payload_sha256=sha256(body).hexdigest(),
                  json_utf8_bytes=len(body),status="provider_error")
        self.trace.append(item)
        if self.provider:
            raw=self.provider.decide(view)
        else:
            # Same controller for every interface. No privileged information.
            action=view["allowed"][0]
            if not view["observation"]["visible"]:
                action=next((a for a in view["allowed"] if a["skill"]=="find"),action)
            raw=Reply(action,0,0.)
        item["status"]="invalid_call"
        try:
            chosen=validate(raw.action,view["allowed"])
            action=validate(dict(chosen,skill=mapping[chosen["skill"]]),ctx["allowed"])
        except (ValueError,TypeError,KeyError):
            return Reply({},raw.tokens,raw.cost)
        item.update(status="ok",selected=chosen["skill"],canonical=action["skill"])
        return Reply(action,raw.tokens,raw.cost)

