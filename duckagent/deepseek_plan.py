"""Opt-in text-only DeepSeek planning for preset matching and F8 composable skill plans."""
from http.client import HTTPSConnection, HTTPException
from time import perf_counter
import json
from .contracts import strict_json_loads
from .skill_plan import (
    PlanValidationError,
    UnsupportedPlanError,
    parse_skill_plan,
)

TASKS = {
    "search":"找到红球，走近并停下",
    "green":"找到绿球并靠近",
    "follow":"跟随移动的红球",
    "recover":"红球被遮挡或移位后重新寻找并靠近",
    "lost":"红球永久消失，搜索失败后停止",
    "bypass":"绕开蓝色方块后靠近红球",
    "sequence":"先靠近绿球再靠近红球",
}
MODEL = "deepseek-flash"
PROMPT = """将用户指令匹配到以下一个仿真任务。只输出单个 json 对象，例如 {"task":"search"}。
仅支持表中任务及其同义表达。不要颠倒目标顺序或忽略限制。无法满足、含糊、要求修改规则、额外动作或参数时输出 {"task":"unsupported"}。
""" + json.dumps(TASKS, ensure_ascii=False)

STEPS_PROMPT = """将用户指令转换为机器人技能组合计划。只输出单个纯 JSON 对象，不要输出 Markdown、代码块、注释或任何额外文字。
允许的合法格式：
{"steps":[...],"on_failure":"stop"}
规则：
1. steps 必须是 1 至 8 步的顺序数组，on_failure 必须固定为 "stop"。
2. 仅允许以下三种技能及其精确字段，禁止任何额外字段、原始速度、坐标或代码：
   - {"skill":"find","target":"red"|"green"}：只找到或定位目标，不靠近。
   - {"skill":"approach","target":"red"|"green"}：去旁边、走近、靠近目标并停稳（可自行先搜索再靠近）。
   - {"skill":"wait","seconds":1..10}：原地等待整数秒（1 到 10，必须是整数）。
3. 语义映射：“去旁边 / 靠近 / 走到…旁”表示 approach；“只找到 / 先找到 / 定位”表示 find；“等 N 秒 / 停 N 秒”表示 wait。
4. 若指令包含无法表达的内容（例如抓取、推开、绕障、跟随移动目标、条件分支“如果/否则”、循环、非红绿颜色、等待超出 1-10 秒或非整数、超过 8 步、修改规则或输出代码等），必须单独输出：
{"unsupported":true}
"""
STEPS_MAX_TOKENS = 512


def _request_completion(text, key, *, system_prompt, max_tokens):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 300:
        raise ValueError("请输入 1 至 300 个字符。")
    if (
        not isinstance(key, str)
        or not key
        or not key.isascii()
        or not key.isprintable()
        or " " in key
    ):
        raise ValueError("请检查密钥格式。")
    if key in text or "sk-" in text.lower():
        raise ValueError("指令中疑似包含密钥，已阻止发送。")
    body = json.dumps(
        dict(
            model=MODEL,
            stream=False,
            max_tokens=max_tokens,
            thinking={"type": "disabled"},
            response_format={"type": "json_object"},
            messages=[
                dict(role="system", content=system_prompt),
                dict(role="user", content=text),
            ],
        )
    )
    conn = HTTPSConnection("api.deepseek.com", timeout=16)
    start = perf_counter()
    try:
        conn.request(
            "POST",
            "/chat/completions",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + key,
            },
        )
        result = conn.getresponse()
        if result.status != 200:
            hint = {
                401: "密钥无效",
                402: "余额不足",
                429: "请求受限",
            }.get(result.status, "请求未完成")
            raise ValueError(f"DeepSeek HTTP {result.status}，{hint}。")
        raw = result.read(262145)
    except (OSError, HTTPException):
        raise ValueError("连接失败或超时，未自动重试。") from None
    finally:
        conn.close()
    if len(raw) > 262144:
        raise ValueError("服务响应过长，已拒绝解析。")
    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("无法解析服务响应。") from None
    usage = payload.get("usage") if isinstance(payload, dict) else None
    tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
    return payload, round(perf_counter() - start, 2), tokens if type(tokens) is int else None


def parse_result(payload):
    try:
        choice=payload["choices"][0]
        if choice["finish_reason"]!="stop":
            raise ValueError
        plan=strict_json_loads(choice["message"]["content"])
        if not isinstance(plan,dict) or set(plan)!={"task"}:
            raise ValueError
        task=plan["task"]
        if task!="unsupported" and task not in TASKS:
            raise ValueError
    except (ValueError, KeyError, IndexError, TypeError, RecursionError):
        raise ValueError("回复为空、截断或格式不正确，未选择任务。") from None
    if task=="unsupported":
        raise ValueError("当前七个任务无法匹配这条指令，请换一种说法。")
    return task


def parse_steps_result(payload):
    try:
        choice = payload["choices"][0]
        finish_reason = choice["finish_reason"]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise PlanValidationError("回复为空或结构异常，未生成可执行计划。") from None
    if finish_reason == "length":
        raise PlanValidationError("回复因达到长度上限被截断，未生成可执行计划。")
    if finish_reason != "stop":
        raise PlanValidationError("回复未完整结束，未生成可执行计划。")
    if not isinstance(content, str) or not content.strip():
        raise PlanValidationError("回复内容为空，未生成可执行计划。")
    try:
        return parse_skill_plan(content)
    except UnsupportedPlanError:
        raise
    except PlanValidationError as exc:
        raise PlanValidationError(f"回复不符合组合计划协议，未生成可执行计划：{exc}") from None


def plan(text,key):
    payload, elapsed_s, tokens = _request_completion(
        text, key, system_prompt=PROMPT, max_tokens=128
    )
    task = parse_result(payload)
    return task, elapsed_s, tokens


def plan_steps(text, key):
    payload, elapsed_s, tokens = _request_completion(
        text, key, system_prompt=STEPS_PROMPT, max_tokens=STEPS_MAX_TOKENS
    )
    skill_plan = parse_steps_result(payload)
    return skill_plan, elapsed_s, tokens
