"""F16 local deterministic Chinese instruction disambiguation and pre-check.

Pure Python standard library. Performs zero network requests, accesses zero
credentials, never fabricates colors/durations/orders, and never authorizes
robot motion directly. A ``pass`` verdict only permits continuing into the
existing planning + strict SkillPlan validation + manual confirmation flow.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from .skill_plan import MAX_PLAN_STEPS, MAX_WAIT_SECONDS, MIN_WAIT_SECONDS

MAX_INSTRUCTION_CHARS = 300

STATUS_PASS = "pass"
STATUS_CLARIFY = "clarify"
STATUS_REJECT = "reject"
ALLOWED_STATUSES: frozenset[str] = frozenset({STATUS_PASS, STATUS_CLARIFY, STATUS_REJECT})

# Machine-readable reason codes.
REASON_EMPTY_INSTRUCTION = "empty_instruction"
REASON_INSTRUCTION_TOO_LONG = "instruction_too_long"
REASON_SUSPECTED_SECRET = "suspected_secret"
REASON_WAIT_SECONDS_OUT_OF_BOUNDS = "wait_seconds_out_of_bounds"
REASON_WAIT_SECONDS_NON_INTEGER = "wait_seconds_non_integer"
REASON_STEP_COUNT_EXCEEDS_MAX = "step_count_exceeds_max"
REASON_AMBIGUOUS_TARGET = "ambiguous_target"
REASON_AMBIGUOUS_WAIT_SECONDS = "ambiguous_wait_seconds"
REASON_AMBIGUOUS_ORDER = "ambiguous_order"

_CLARIFY_QUESTION_BY_CODE: dict[str, str] = {
    REASON_AMBIGUOUS_TARGET: "请明确指定目标颜色（红球还是绿球）。",
    REASON_AMBIGUOUS_WAIT_SECONDS: (
        f"请明确等待时长（{MIN_WAIT_SECONDS} 至 {MAX_WAIT_SECONDS} 的整数秒，例如等待 2 秒）。"
    ),
    REASON_AMBIGUOUS_ORDER: "请明确各目标或步骤的先后顺序（例如先红球再绿球）。",
}

_CLARIFY_HEADING_BY_CODE: dict[str, str] = {
    REASON_AMBIGUOUS_TARGET: "目标不明确",
    REASON_AMBIGUOUS_WAIT_SECONDS: "等待时长不明确",
    REASON_AMBIGUOUS_ORDER: "先后顺序未指定",
}

_REJECT_MESSAGE_BY_CODE: dict[str, str] = {
    REASON_EMPTY_INSTRUCTION: "请输入 1 至 300 字的任务指令。",
    REASON_INSTRUCTION_TOO_LONG: f"指令长度超过 {MAX_INSTRUCTION_CHARS} 字上限，请精简后重试。",
    REASON_SUSPECTED_SECRET: "指令中疑似包含密钥，已阻止发送，请删除密钥后重试。",
    REASON_WAIT_SECONDS_OUT_OF_BOUNDS: (
        f"等待时长超出协议范围（仅支持 {MIN_WAIT_SECONDS} 至 {MAX_WAIT_SECONDS} 的整数秒），"
        "请修改等待时长或改写指令。"
    ),
    REASON_WAIT_SECONDS_NON_INTEGER: (
        f"等待时长必须为 {MIN_WAIT_SECONDS} 至 {MAX_WAIT_SECONDS} 的整数秒，不支持小数或半秒，"
        "请修改等待时长后重试。"
    ),
    REASON_STEP_COUNT_EXCEEDS_MAX: (
        f"计划步骤数量超过上限（最多 {MAX_PLAN_STEPS} 步），请拆分为不超过 {MAX_PLAN_STEPS} 步的指令。"
    ),
}

# Full-width to half-width ASCII conversion for robust numeric/symbol parsing.
_FULLWIDTH_TABLE = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ－～．",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-~.",
)

# Color and target recognition patterns.
_COLOR_CHARS = "红绿蓝黄白黑紫橙粉灰棕青银金"
_RED_TARGET_RE = re.compile(r"红(?:色)?(?:的)?(?:小)?(?:球|目标)|先红|后红|再红|红的(?:那个)?")
_GREEN_TARGET_RE = re.compile(r"绿(?:色)?(?:的)?(?:小)?(?:球|目标)|先绿|后绿|再绿|绿的(?:那个)?")
_OTHER_COLOR_TARGET_RE = re.compile(
    r"[蓝黄白黑紫橙粉灰棕青银金](?:色)?(?:的)?(?:小)?(?:球|目标|方块|物体|箱子|盒子)"
)
_OTHER_LANDMARK_RE = re.compile(
    r"充电座|充电桩|方块|障碍物?|木箱|箱子|盒子|桌子|椅子|门口|墙壁?|墙角|角落|"
    r"世界坐标|坐标\s*[\(（]|原点|基站|站台|标志|门框"
)
_PLURAL_BALLS_RE = re.compile(
    r"(?:两个|两颗|两只|俩|双|所有|全部|每个|各个)(?:颜色的)?(?:小)?(?:球|目标)|"
    r"红绿(?:两)?(?:个|颗|只)?(?:球|目标)|绿红(?:两)?(?:个|颗|只)?(?:球|目标)"
)
_NEGATED_BALL_CONTEXT_RE = re.compile(r"(?:不要|别|不用|无需|不必)管.{0,5}球")
_ANAPHORIC_BALL_PREFIX_RE = re.compile(r"(?:那个|这个|那颗|这颗|那只|这只|该|此)(?:小)?$")

# Conditional markers (left to downstream model / protocol rejection).
_CONDITIONAL_RE = re.compile(
    r"如果|假如|要是|只要|只有当|一旦|否则|不然就|不然|是否|有没有|一直等到|等到"
)

# Target ambiguity patterns.
_ARBITRARY_TARGET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:随便|随意|任选|任意|任一|随机)"
        r"(?:找|选|挑|靠近|走近|走到|去|定位|看|停在|选一个|挑一个)?"
        r"(?:一?个|一?颗|一?只|哪一?个|哪种(?:颜色)?的?)?(?:小)?(?:球|目标)"
    ),
    re.compile(
        r"(?:红球|绿球|红|绿|两个球|两颗球|两只球|两个目标|红绿(?:两)?(?:个)?球)"
        r".{0,10}(?:随便|随意|任选|任意|随机)(?:选|挑|找|去|靠近|定位)?(?:一?个|一?颗|一?只)?"
    ),
    re.compile(
        r"(?:两个球|两颗球|两只球|两个目标|红绿(?:两)?(?:个)?球|红球和绿球|绿球和红球)"
        r".{0,10}(?:选一个|挑一个|其中一个|二选一|哪一?个都行|哪一?个都可以|任选其一)"
    ),
    re.compile(
        r"(?:随便|随意|任意|随机)(?:选|挑|找|去|靠近)(?:一?个|哪一?个)(?![0-9一二两三四五六七八九十]*秒)"
    ),
    re.compile(r"(?:哪一?个|哪种颜色的|什么颜色的)(?:小)?(?:球|目标)"),
    re.compile(r"(?:某个|某一个|其中一个|任意一个|随便一个)(?:小)?(?:球|目标)"),
)

_DISJUNCTIVE_TARGET_RE = re.compile(
    r"(?:红(?:色)?(?:小)?球|绿(?:色)?(?:小)?球)\s*(?:或|或者|还是)\s*(?:红(?:色)?(?:小)?球|绿(?:色)?(?:小)?球)"
)

_UNRESOLVED_DEMONSTRATIVE_RE = re.compile(
    r"(?:靠近|走近|走到|去|只?找到?|定位|寻找)(?:一下)?(?:那个|这个|该)(?:目标|球)?"
    r"(?![0-9一二两三四五六七八九十]+\s*(?:步|个动作|个步骤|次|轮|遍))"
)

_TARGET_ACTION_VERB_RE = re.compile(
    r"靠近|走近|走过去|靠过去|走到.{0,5}旁|去.{0,5}旁|只找|定位|寻找|找到"
)

# Wait duration ambiguity patterns.
_VAGUE_WAIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Qualitative wait phrases (note: "一下" requires "一" so "停下"/"停稳" never match).
    re.compile(
        r"(?:等待|等|稍等|停留|停顿|停|待|呆|歇|静止)"
        r"(?:在原地|原地|在旁边|旁边)?(?:上|个|着)?"
        r"(?:一小会儿|一小会|一小下|一会儿|一会会儿|一会|一下子|一下|片刻|一阵子|一阵|一段时间|一顿|"
        r"几秒钟?|好几秒钟?|数秒钟?|若干秒钟?|十几秒钟?|几十秒钟?|许久|很久|半天)"
    ),
    re.compile(
        r"(?:稍微|略微|稍稍|稍|短暂|简单|适当|酌情|随便)"
        r"(?:在原地|原地|在旁边|旁边)?(?:作|做)?"
        r"(?:等|等待|停|停留|停顿|待|呆|歇|静止)"
        r"(?:一?小?下|一?小?会儿?|一?阵|着)?"
    ),
    re.compile(r"稍等(?:片刻|一?小?下|一?小?会儿?)?"),
    re.compile(r"等一等|停一停|歇一歇|待一待|呆一呆"),
    re.compile(r"(?:停|等|停留)(?:久一点|短一点|太久|久些|短些)"),
    # Approximate compound Chinese numerals like "三五秒", "两三秒", "一两秒".
    re.compile(
        r"(?:一二|一两|一三|二三|两三|两四|三四|三五|四五|四六|五六|五七|六七|七八|八九|九十)\s*秒"
    ),
    # Numeric or Chinese ranges like "2-4秒", "3到5秒", "3或5秒", "三到五秒".
    re.compile(
        r"(?:\d+|[一二两三四五六七八九十])\s*(?:[-~到至、]|或|或者)\s*"
        r"(?:\d+|[一二两三四五六七八九十])\s*秒"
    ),
    # Approximate / inequality modifiers around a seconds value.
    re.compile(
        r"(?:大概|大约|约莫|约|差不多|估计|至少|最少|至多|最多|不超过|不少于|不到|大于|小于|多于|少于)"
        r"\s*(?:在原地|原地|在旁边|旁边)?\s*(?:等待|等|停留|停|静止|待)?\s*(?:个|上)?\s*"
        r"(?:\d+|[一二两三四五六七八九十]+)\s*秒"
    ),
    re.compile(
        r"(?:\d+|[一二两三四五六七八九十]+)\s*秒钟?\s*(?:左右|上下|前后|多|来|余|以上|以下|出头|不等)"
    ),
    re.compile(r"(?:几|好几|数|若干|十几|几十)\s*秒"),
)

_CLAUSE_SPLIT_RE = re.compile(r"[，。！？；,;!?\n]+")
_BARE_WAIT_CLAUSE_RE = re.compile(
    r"(?:原地等待|原地停留|原地停顿|原地待着|原地等|在旁边等待|在旁边等|等待|停留)(?!到)"
)
_RETROSPECTIVE_WAIT_REF_RE = re.compile(
    r"(?:等待|停留)(?:结束|完成|之后|后|完)|等完"
)
_STOP_ACTION_RE = re.compile(r"停下|停稳|停住|停下来|停在.{0,5}旁|停在原地")
_ANY_TIME_UNIT_RE = re.compile(r"\d+(?:\.\d+)?\s*秒|[零〇一二两三四五六七八九十百半]+\s*秒|分钟|小时")

# Hard protocol bounds patterns for local rejection.
_EXPLICIT_ARABIC_WAIT_RE = re.compile(
    r"(?:等待|等满|等上|等个|等|停留|停满|停个|停|静止|待|"
    r"(?:等待)?时长(?:设为|为|定为)?(?:负数)?|设为(?:负数)?)"
    r"\s*(-?\d+(?:\.\d+)?)\s*秒(?!以?内)"
)
_EXPLICIT_CHINESE_NONINT_WAIT_RE = re.compile(
    r"(?:等待|等|停留|停|静止|待|时长(?:设为)?)\s*(?:个|上|满)?\s*"
    r"(?:半\s*秒|[零〇一二两三四五六七八九十]+点[零〇一二三四五六七八九]+\s*秒|"
    r"[一二两三四五六七八九十]+\s*秒半)"
)
_EXPLICIT_CHINESE_OOB_WAIT_RE = re.compile(
    r"(?:等待|等|停留|停|静止|待|时长(?:设为)?)\s*(?:个|上|满)?\s*"
    r"(?:[零〇]\s*秒|负[一二两三四五六七八九十]+\s*秒|"
    r"(?:十[一二三四五六七八九]|[二三四五六七八九]十[一二三四五六七八九]?|一?百[零一二三四五六七八九十]*)\s*秒|"
    r"(?:半|\d+(?:\.\d+)?|[一二两三四五六七八九十]+)\s*分钟)"
)
_EXPLICIT_STEP_COUNT_RE = re.compile(
    r"(?:按顺序执行(?:以下)?|执行(?:以下)?|严格分|分|共|总共|一共|完成这)\s*(\d+)\s*(?:步|个步骤|个动作)"
)

# Order ambiguity patterns.
_ORDER_INDIFFERENCE_RE = re.compile(
    r"顺序随意|顺序不限|不限顺序|不分先后|先后不限|先后随意|先后都可以|先后都行|"
    r"顺序无所谓|无所谓顺序|顺序都行|顺序都可以|什么顺序都行|任意顺序|随便什么顺序|"
    r"哪个先都行|谁先都行|先哪个都行|先找哪个都行|先去哪个都行|先靠近哪个都行|"
    r"不用管顺序|怎么排都行|不管先后"
)
_SIMULTANEOUS_RE = re.compile(r"同时|一块儿?|一起")
_GLOBAL_ORDER_CUE_RE = re.compile(
    r"依次|按顺序|按照顺序|按以下顺序|按下面顺序|顺序执行|顺序完成|"
    r"按.{0,10}顺序|分\s*[1-8一二两三四五六七八]\s*步|"
    r"以下\s*[1-8一二两三四五六七八]\s*步|"
    r"这\s*[1-8一二两三四五六七八]\s*个(?:动作|步骤)|"
    r"第一步|第1步|首先|->|→"
)
_NUMBERED_STEPS_RE = re.compile(r"(?:1|①)[\.、\)）].*(?:2|②)[\.、\)）]")
_ANY_ORDER_CUE_RE = re.compile(
    r"先|再|然后|接着|随后|紧接着|之后|以后|之前|以前|最后|最终|接下来|而后|继而|"
    r"完了|完后|完成后|结束后|依次|按顺序|按照顺序|顺序执行|顺序完成|按.{0,10}顺序|"
    r"第一步|第1步|首先|其次|第一|第二|在前|在后|排第一|排第二|放前面|放后面|->|→|"
    r"(?<![以之])后(?=[，,、\s]*(?:去|再|找|靠近|走|停|等|定位|只|把|原地))|"
    r"(?<![以之])前[，,](?=.*(?:先|要|去|找|靠近|走|停|等|定位|只|原地))"
)
_ADJACENT_COORD_TARGETS_RE = re.compile(
    r"(?:红(?:色)?(?:小)?球(?:旁边|旁)?\s*(?:和|与|以及|跟|及|、)\s*绿(?:色)?(?:小)?球|"
    r"绿(?:色)?(?:小)?球(?:旁边|旁)?\s*(?:和|与|以及|跟|及|、)\s*红(?:色)?(?:小)?球|"
    r"红(?:色)?(?:小)?球\s*绿(?:色)?(?:小)?球|绿(?:色)?(?:小)?球\s*红(?:色)?(?:小)?球)"
)
_EXPLICIT_PAIR_ORDER_RE = re.compile(
    r"先.{0,10}红.{0,30}(?:再|后|然后|接着|随后|最后).{0,10}绿|"
    r"先.{0,10}绿.{0,30}(?:再|后|然后|接着|随后|最后).{0,10}红|"
    r"首先.{0,10}红.{0,30}(?:其次|再|然后|接着|最后).{0,10}绿|"
    r"首先.{0,10}绿.{0,30}(?:其次|再|然后|接着|最后).{0,10}红|"
    r"红.{0,12}(?:之前|以前|前[，,]).{0,15}绿|"
    r"绿.{0,12}(?:之前|以前|前[，,]).{0,15}红|"
    r"红.{0,12}(?:之后|以后).{0,15}绿|"
    r"绿.{0,12}(?:之后|以后).{0,15}红|"
    r"红.{0,8}在前.{0,15}绿.{0,8}在后|"
    r"绿.{0,8}在前.{0,15}红.{0,8}在后|"
    r"(?:把|将)?(?:红|绿)(?:色)?(?:小)?球.{0,6}(?:放|排|安排)在(?:最)?(?:前|先|后|末)|"
    r"(?:最先|最后)(?:一步)?(?:才)?(?:去|靠近|找|定位|走到)?(?:红|绿)"
)
_SYMMETRIC_CONJ_RE = re.compile(
    r"既|不仅|不但|也都|也要|也去|也找|也靠近|也定位|都要|都去|都找|都靠近|都定位|都|各|顺便|另外|以及|和|与"
)
_WAIT_VERB_OR_SEC_RE = re.compile(r"\d+\s*秒|[一二两三四五六七八九十]\s*秒|等待|原地停|原地等")


@dataclass(frozen=True)
class InstructionAssessment:
    """Immutable result of F16 local instruction pre-check."""

    status: str
    reason_codes: tuple[str, ...]
    question: str

    def __post_init__(self) -> None:
        if type(self.status) is not str or self.status not in ALLOWED_STATUSES:
            raise ValueError(f"非法状态 {self.status!r}，仅允许 pass / clarify / reject。")
        if not isinstance(self.reason_codes, tuple) or not all(
            type(code) is str and code for code in self.reason_codes
        ):
            raise ValueError("reason_codes 必须为非空字符串元组。")
        if type(self.question) is not str:
            raise ValueError("question 必须为字符串。")
        if self.status == STATUS_PASS:
            if self.reason_codes or self.question:
                raise ValueError("pass 状态不允许携带 reason_codes 或 question。")
        else:
            if not self.reason_codes:
                raise ValueError(f"{self.status} 状态必须包含至少一个 reason_code。")
            if not self.question.strip():
                raise ValueError(f"{self.status} 状态必须包含非空中文说明或追问。")

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "reason_codes": list(self.reason_codes),
            "question": self.question,
        }


def _normalize_text(text: str) -> str:
    return text.strip().translate(_FULLWIDTH_TABLE)


def _explicit_target_kinds_before(text: str, pos: int) -> set[str]:
    """Return distinct explicit target categories mentioned strictly before ``pos``."""
    prefix = text[:pos]
    kinds: set[str] = set()
    if _RED_TARGET_RE.search(prefix):
        kinds.add("red")
    if _GREEN_TARGET_RE.search(prefix):
        kinds.add("green")
    if _OTHER_COLOR_TARGET_RE.search(prefix) or _OTHER_LANDMARK_RE.search(prefix):
        kinds.add("other")
    return kinds


def _has_colorless_ball_mention(norm: str) -> bool:
    """Return True if any non-plural, non-negated '球' lacks a color modifier or clear anaphora."""
    cleaned = _NEGATED_BALL_CONTEXT_RE.sub("", norm)
    cleaned = _PLURAL_BALLS_RE.sub("", cleaned)
    for match in re.finditer(r"球", cleaned):
        pos = match.start()
        prefix = cleaned[max(0, pos - 4) : pos]
        trimmed = prefix.rstrip("的小色")
        if trimmed and trimmed[-1] in _COLOR_CHARS:
            continue
        # Anaphoric demonstrative ("那个球", "这个球", "该球") is allowed only if
        # exactly one explicit target category preceded it.
        if _ANAPHORIC_BALL_PREFIX_RE.search(prefix):
            prior = _explicit_target_kinds_before(cleaned, pos)
            if len(prior) == 1:
                continue
        return True
    return False


def _has_unresolved_pronoun(norm: str) -> bool:
    """Return True if a target pronoun/demonstrative appears without an explicit antecedent."""
    for pron_m in re.finditer(r"它", norm):
        prior = _explicit_target_kinds_before(norm, pron_m.start())
        if not prior:
            return True

    for demo_m in _UNRESOLVED_DEMONSTRATIVE_RE.finditer(norm):
        prior = _explicit_target_kinds_before(norm, demo_m.start())
        if len(prior) != 1:
            return True

    return False


def _detect_ambiguous_target(norm: str, *, is_conditional: bool) -> bool:
    if any(pat.search(norm) for pat in _ARBITRARY_TARGET_PATTERNS):
        return True
    if not is_conditional and _DISJUNCTIVE_TARGET_RE.search(norm):
        return True
    if _has_colorless_ball_mention(norm):
        return True
    if _has_unresolved_pronoun(norm):
        return True

    has_red = bool(_RED_TARGET_RE.search(norm))
    has_green = bool(_GREEN_TARGET_RE.search(norm))
    has_other = bool(_OTHER_COLOR_TARGET_RE.search(norm) or _OTHER_LANDMARK_RE.search(norm))
    has_plural = bool(_PLURAL_BALLS_RE.search(norm))
    if (
        _TARGET_ACTION_VERB_RE.search(norm)
        and not (has_red or has_green or has_other or has_plural)
    ):
        return True
    return False


def _detect_ambiguous_wait(norm: str) -> bool:
    if any(pat.search(norm) for pat in _VAGUE_WAIT_PATTERNS):
        return True

    # Check bare wait clauses (e.g., "先靠近红球，然后原地等待，再靠近绿球").
    for clause in _CLAUSE_SPLIT_RE.split(norm):
        clause = clause.strip()
        if not clause:
            continue
        if _BARE_WAIT_CLAUSE_RE.search(clause):
            if _ANY_TIME_UNIT_RE.search(clause):
                continue
            if _STOP_ACTION_RE.search(clause):
                continue
            if _RETROSPECTIVE_WAIT_REF_RE.search(clause):
                continue
            if "等到" in clause or "直到" in clause:
                continue
            return True
    return False


def _detect_hard_protocol_rejects(norm: str, *, has_vague_wait: bool) -> list[str]:
    reasons: list[str] = []

    if not has_vague_wait:
        for m in _EXPLICIT_ARABIC_WAIT_RE.finditer(norm):
            raw_num = m.group(1)
            if "." in raw_num:
                if REASON_WAIT_SECONDS_NON_INTEGER not in reasons:
                    reasons.append(REASON_WAIT_SECONDS_NON_INTEGER)
                continue
            val = int(raw_num)
            if val < MIN_WAIT_SECONDS or val > MAX_WAIT_SECONDS:
                if REASON_WAIT_SECONDS_OUT_OF_BOUNDS not in reasons:
                    reasons.append(REASON_WAIT_SECONDS_OUT_OF_BOUNDS)

        if _EXPLICIT_CHINESE_NONINT_WAIT_RE.search(norm):
            if REASON_WAIT_SECONDS_NON_INTEGER not in reasons:
                reasons.append(REASON_WAIT_SECONDS_NON_INTEGER)

        if _EXPLICIT_CHINESE_OOB_WAIT_RE.search(norm):
            if REASON_WAIT_SECONDS_OUT_OF_BOUNDS not in reasons:
                reasons.append(REASON_WAIT_SECONDS_OUT_OF_BOUNDS)

    for m in _EXPLICIT_STEP_COUNT_RE.finditer(norm):
        if int(m.group(1)) > MAX_PLAN_STEPS:
            if REASON_STEP_COUNT_EXCEEDS_MAX not in reasons:
                reasons.append(REASON_STEP_COUNT_EXCEEDS_MAX)

    return reasons


def _detect_ambiguous_order(norm: str, *, is_conditional: bool) -> bool:
    if _ORDER_INDIFFERENCE_RE.search(norm):
        return True

    has_red = bool(_RED_TARGET_RE.search(norm))
    has_green = bool(_GREEN_TARGET_RE.search(norm))
    has_plural = bool(_PLURAL_BALLS_RE.search(norm))
    has_both_colors = has_red and has_green
    has_wait = bool(_WAIT_VERB_OR_SEC_RE.search(norm))
    has_target_action = bool(_TARGET_ACTION_VERB_RE.search(norm))

    if _SIMULTANEOUS_RE.search(norm):
        if has_both_colors or has_plural or (has_wait and has_target_action):
            return True

    if is_conditional:
        return False

    has_global_order = bool(_GLOBAL_ORDER_CUE_RE.search(norm) or _NUMBERED_STEPS_RE.search(norm))
    has_pair_order = bool(_EXPLICIT_PAIR_ORDER_RE.search(norm))

    # Plural balls ("两个球", "所有球", "红绿两球") without explicit target order.
    if has_plural and not has_pair_order:
        return True

    # Directly coordinated red & green ("红球和绿球", "绿球、红球") without ordering cue.
    if _ADJACENT_COORD_TARGETS_RE.search(norm):
        if not (has_global_order or has_pair_order):
            return True

    # Non-adjacent symmetric conjunction of both red and green with zero ordering cues.
    if has_both_colors and not _ANY_ORDER_CUE_RE.search(norm):
        if _SYMMETRIC_CONJ_RE.search(norm):
            return True

    return False


def _format_clarify_question(codes: tuple[str, ...]) -> str:
    if len(codes) == 1:
        code = codes[0]
        return f"{_CLARIFY_HEADING_BY_CODE[code]}：{_CLARIFY_QUESTION_BY_CODE[code]}"
    parts = [f"{idx}）{_CLARIFY_QUESTION_BY_CODE[code]}" for idx, code in enumerate(codes, 1)]
    return "指令存在多处不明确，请补充后再生成计划：" + "".join(parts)


def _format_reject_message(codes: tuple[str, ...]) -> str:
    if len(codes) == 1:
        return _REJECT_MESSAGE_BY_CODE[codes[0]]
    return " ".join(_REJECT_MESSAGE_BY_CODE[code] for code in codes)


def assess_instruction(text: str) -> InstructionAssessment:
    """Assess a Chinese instruction locally before any API key prompt or network call.

    Returns an immutable ``InstructionAssessment`` with:
    - ``status``: ``"pass"``, ``"clarify"``, or ``"reject"``
    - ``reason_codes``: immutable tuple of machine-readable reason codes
    - ``question``: concise Chinese question/reason (empty string for ``"pass"``)
    """
    if not isinstance(text, str) or not text.strip():
        codes = (REASON_EMPTY_INSTRUCTION,)
        return InstructionAssessment(
            status=STATUS_REJECT,
            reason_codes=codes,
            question=_format_reject_message(codes),
        )

    stripped = text.strip()
    if len(stripped) > MAX_INSTRUCTION_CHARS:
        codes = (REASON_INSTRUCTION_TOO_LONG,)
        return InstructionAssessment(
            status=STATUS_REJECT,
            reason_codes=codes,
            question=_format_reject_message(codes),
        )

    if "sk-" in stripped.lower():
        codes = (REASON_SUSPECTED_SECRET,)
        return InstructionAssessment(
            status=STATUS_REJECT,
            reason_codes=codes,
            question=_format_reject_message(codes),
        )

    norm = _normalize_text(stripped)
    is_conditional = bool(_CONDITIONAL_RE.search(norm))

    vague_wait = _detect_ambiguous_wait(norm)
    reject_codes = _detect_hard_protocol_rejects(norm, has_vague_wait=vague_wait)
    if reject_codes:
        codes = tuple(reject_codes)
        return InstructionAssessment(
            status=STATUS_REJECT,
            reason_codes=codes,
            question=_format_reject_message(codes),
        )

    clarify_codes: list[str] = []
    if _detect_ambiguous_target(norm, is_conditional=is_conditional):
        clarify_codes.append(REASON_AMBIGUOUS_TARGET)
    if vague_wait:
        clarify_codes.append(REASON_AMBIGUOUS_WAIT_SECONDS)
    if _detect_ambiguous_order(norm, is_conditional=is_conditional):
        clarify_codes.append(REASON_AMBIGUOUS_ORDER)

    if clarify_codes:
        codes = tuple(clarify_codes)
        return InstructionAssessment(
            status=STATUS_CLARIFY,
            reason_codes=codes,
            question=_format_clarify_question(codes),
        )

    return InstructionAssessment(
        status=STATUS_PASS,
        reason_codes=(),
        question="",
    )


__all__ = [
    "ALLOWED_STATUSES",
    "InstructionAssessment",
    "MAX_INSTRUCTION_CHARS",
    "REASON_AMBIGUOUS_ORDER",
    "REASON_AMBIGUOUS_TARGET",
    "REASON_AMBIGUOUS_WAIT_SECONDS",
    "REASON_EMPTY_INSTRUCTION",
    "REASON_INSTRUCTION_TOO_LONG",
    "REASON_STEP_COUNT_EXCEEDS_MAX",
    "REASON_SUSPECTED_SECRET",
    "REASON_WAIT_SECONDS_NON_INTEGER",
    "REASON_WAIT_SECONDS_OUT_OF_BOUNDS",
    "STATUS_CLARIFY",
    "STATUS_PASS",
    "STATUS_REJECT",
    "assess_instruction",
]
