"""Fixed provider, single shot, sanitized failure taxonomy for both interfaces."""
import json,time
from http.client import HTTPSConnection
from .contracts import strict_json_loads
from .deepseek_plan import MODEL
from .semantic_r14 import INTENTS
from .policy_r15 import PROMPT

TOOL_PROMPT="你在双球仿真中负责语义选择。只调用一次 submit_intent，原样填写 revision。\n"+PROMPT.split("\n",1)[1]

def body(ctx,mode):
    if mode not in ("J","S"):
        raise ValueError("format")
    text=json.dumps(ctx,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    if not 1<=len(text)<=300 or "sk-" in text.lower():
        raise ValueError("context")
    request=dict(model=MODEL,stream=False,max_tokens=96,thinking=dict(type="disabled"),
        messages=[dict(role="system",content=PROMPT if mode=="J" else TOOL_PROMPT),dict(role="user",content=text)])
    if mode=="J":
        request["response_format"]=dict(type="json_object")
    else:
        schema=dict(type="object",properties=dict(
            revision=dict(type="integer",enum=[ctx["revision"]]),intent=dict(type="string",enum=list(INTENTS))),
            required=["revision","intent"],additionalProperties=False)
        request.update(tool_choice="required",tools=[dict(type="function",function=dict(
            name="submit_intent",parameters=schema))])
    return request

def parse(payload,mode,revision):
    try:
        choices=payload["choices"]
        if type(choices)!=list or len(choices)!=1:
            return "error","choice_count"
        choice=choices[0]
        if choice["finish_reason"]!=("stop" if mode=="J" else "tool_calls"):
            return "error","finish_reason"
        msg=choice["message"]
        if mode=="S":
            calls=msg["tool_calls"]
            if type(calls)!=list or len(calls)!=1:
                return "error","call_count"
            call=calls[0]
            if call["type"]!="function" or call["function"]["name"]!="submit_intent":
                return "error","wrong_tool"
            raw=call["function"]["arguments"]
        else:
            raw=msg["content"]
    except (KeyError,TypeError,IndexError):
        return "error","envelope"
    try:
        obj=strict_json_loads(raw)
    except (ValueError,TypeError,RecursionError):
        return "error","invalid_json"
    if type(obj)!=dict or set(obj)!={"revision","intent"}:
        return "error","fields"
    if type(obj["revision"])!=int or obj["revision"]!=revision:
        return "error","revision"
    if obj["intent"] not in INTENTS:
        return "error","enum"
    return obj["intent"],"ok"

def send(key,ctx,mode):
    payload=body(ctx,mode)
    if not key or not key.isascii() or not key.isprintable() or " " in key or key in payload["messages"][1]["content"]:
        raise ValueError("credential")
    conn=HTTPSConnection("api.deepseek.com",timeout=16)
    result=dict(intent="error",code="transport",tokens=None,http=None)
    start=time.perf_counter()
    try:
        conn.request("POST","/chat/completions",body=json.dumps(payload),
                     headers={"Content-Type":"application/json","Authorization":"Bearer "+key})
        resp=conn.getresponse()
        result.update(http=resp.status,code="http")
        if resp.status==200:
            result["code"]="payload"
            raw=resp.read(262145)
            if len(raw)<=262144:
                obj=strict_json_loads(raw.decode("utf8"))
                tokens=(obj.get("usage") or {}).get("total_tokens")
                if type(tokens)==int and tokens>=0:
                    result["tokens"]=tokens
                result["intent"],result["code"]=parse(obj,mode,ctx["revision"])
    except Exception:
        pass
    finally:
        conn.close()
    result["seconds"]=round(time.perf_counter()-start,4)
    return result

