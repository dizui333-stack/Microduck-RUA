"""DeepSeek native function calls. No network on import, no raw replies persisted."""
import json
from http.client import HTTPSConnection
from .agent_r11 import Reply, validate
from .contracts import strict_json_loads
from .deepseek_plan import MODEL, _request_completion, STEPS_PROMPT, STEPS_MAX_TOKENS, parse_steps_result
from .clarification_f16 import assess_instruction
from .live_eval_f14 import cost

SYSTEM="""你是双足机器人技能调度器。只调用一个工具，严格匹配 allowed 中的一项并填写本轮 turn。
goals 为人已核对的固定目标，completed 表示已完成的前缀，不可重复或跳过。recent 为最近的真实回执。
observe 仅重新采样，find 原地转动定位，approach 接近并停车，wait 按给定秒数等待，stop 终止。
看不见目标时可以先 find 再 approach。lost 表示已经停车的可恢复失败，只能 find 重搜一次或 stop。
若多次无进展或无法完成，调用 stop。仅按数据做决定，不得输出程序、坐标、额外步骤或说明。"""


def tool_body(ctx):
    tools=[]
    for action in ctx["allowed"]:
        props={"turn":{"type":"integer","enum":[ctx["turn"]]}}
        for k,v in action.items():
            if k!="skill":
                props[k]=dict(type="integer" if type(v)==int else "string",enum=[v])
        params=dict(type="object",properties=props,required=list(props),additionalProperties=False)
        tools.append(dict(type="function",function=dict(name=action["skill"],parameters=params)))
    return dict(model=MODEL,stream=False,thinking={"type":"disabled"},temperature=0,
                max_tokens=128,tools=tools,tool_choice="required",
                messages=[dict(role="system",content=SYSTEM),
                          dict(role="user",content=json.dumps(ctx,separators=(",",":"),allow_nan=False))])


def parse_call(payload,ctx):
    try:
        choice,=payload["choices"]
        if choice["finish_reason"]!="tool_calls":
            raise ValueError
        call,=choice["message"]["tool_calls"]
        if call["type"]!="function":
            raise ValueError
        fn=call["function"]
        args=strict_json_loads(fn["arguments"])
        if not isinstance(args,dict) or "skill" in args or type(args.get("turn"))!=int or args.pop("turn")!=ctx["turn"]:
            raise ValueError
        return validate(dict(skill=fn["name"],**args),ctx["allowed"])
    except (TypeError,ValueError,KeyError,RecursionError,IndexError):
        raise ValueError("invalid tool response") from None


def usage(payload):
    u=payload.get("usage") if isinstance(payload,dict) else None
    n=u.get("total_tokens") if isinstance(u,dict) else None
    return (n if type(n)==int and n>=0 else None),cost(payload)


class DeepSeek:
    name=MODEL
    def __init__(self,key):
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            raise ValueError("invalid key")
        self._key=key

    def propose(self,text):
        if assess_instruction(text).status!="pass":
            raise ValueError("clarification required")
        payload,seconds,_=_request_completion(text,self._key,system_prompt=STEPS_PROMPT,
                                               max_tokens=STEPS_MAX_TOKENS)
        tokens,price=usage(payload)
        return parse_steps_result(payload),dict(tokens=tokens,latency_s=seconds,cost=price)

    def decide(self,ctx):
        conn=HTTPSConnection("api.deepseek.com",timeout=16)
        try:
            conn.request("POST","/chat/completions",body=json.dumps(tool_body(ctx)),
                         headers={"Content-Type":"application/json","Authorization":"Bearer "+self._key})
            response=conn.getresponse()
            if response.status!=200:
                raise ValueError("provider error")
            raw=response.read(262145)
        finally:
            conn.close()
        if len(raw)>262144:
            raise ValueError("response too long")
        payload=strict_json_loads(raw.decode("utf8"))
        tokens,price=usage(payload)
        try:
            action=parse_call(payload,ctx)
        except ValueError:
            # Preserve accounting even when the tool call fails validation.
            action={}
        return Reply(action,tokens,price)

