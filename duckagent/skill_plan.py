"""F8.1 composable skill plan protocol (pure Python standard library).

Parses and validates a strict JSON plan into immutable objects before any
execution is allowed. Rejects duplicate keys, unknown fields, non-finite
numbers, booleans masquerading as integers, nested instructions, Markdown,
raw velocities, and arbitrary code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .contracts import ContractValidationError, strict_json_dumps, strict_json_loads

ALLOWED_SKILLS: frozenset[str] = frozenset({"find", "approach", "wait"})
ALLOWED_TARGETS: frozenset[str] = frozenset({"red", "green"})
ALLOWED_ON_FAILURE: frozenset[str] = frozenset({"stop"})

MIN_PLAN_STEPS = 1
MAX_PLAN_STEPS = 8
MIN_WAIT_SECONDS = 1
MAX_WAIT_SECONDS = 10
MAX_PLAN_JSON_CHARS = 4096

_TOP_LEVEL_KEYS: frozenset[str] = frozenset({"steps", "on_failure"})
_UNSUPPORTED_KEYS: frozenset[str] = frozenset({"unsupported"})
_STEP_KEYS_BY_SKILL: dict[str, frozenset[str]] = {
    "find": frozenset({"skill", "target"}),
    "approach": frozenset({"skill", "target"}),
    "wait": frozenset({"skill", "seconds"}),
}

TARGET_LABELS_ZH: dict[str, str] = {
    "red": "红球",
    "green": "绿球",
}


class PlanValidationError(ValueError):
    """Raised when a composable skill plan violates the F8.1 schema or bounds."""


class UnsupportedPlanError(PlanValidationError):
    """Raised when a model explicitly returns {"unsupported": true}."""


@dataclass(frozen=True)
class PlanStep:
    """One immutable validated skill step."""

    skill: str
    target: str | None = None
    seconds: int | None = None

    def __post_init__(self) -> None:
        if type(self.skill) is not str or self.skill not in ALLOWED_SKILLS:
            raise PlanValidationError(
                f"不支持的技能 {self.skill!r}，仅允许 find、approach、wait。"
            )
        if self.skill in ("find", "approach"):
            if type(self.target) is not str or self.target not in ALLOWED_TARGETS:
                raise PlanValidationError(
                    f"技能 {self.skill} 的目标必须是 red 或 green。"
                )
            if self.seconds is not None:
                raise PlanValidationError(
                    f"技能 {self.skill} 不允许设置 seconds 字段。"
                )
        elif self.skill == "wait":
            if self.target is not None:
                raise PlanValidationError("技能 wait 不允许设置 target 字段。")
            if type(self.seconds) is not int:
                raise PlanValidationError("wait 的 seconds 必须是 1 至 10 的整数，不允许布尔值或小数。")
            if not (MIN_WAIT_SECONDS <= self.seconds <= MAX_WAIT_SECONDS):
                raise PlanValidationError(
                    f"wait 的 seconds 必须在 {MIN_WAIT_SECONDS} 至 {MAX_WAIT_SECONDS} 之间。"
                )

    def to_dict(self) -> dict[str, Any]:
        if self.skill in ("find", "approach"):
            return {"skill": self.skill, "target": self.target}
        return {"skill": "wait", "seconds": self.seconds}

    def describe_zh(self) -> str:
        if self.skill == "find":
            return f"找到{TARGET_LABELS_ZH[self.target]}（仅原地定位）"
        if self.skill == "approach":
            return f"靠近{TARGET_LABELS_ZH[self.target]}并停稳"
        return f"原地等待 {self.seconds} 秒"


@dataclass(frozen=True)
class SkillPlan:
    """Immutable validated composable skill plan."""

    steps: tuple[PlanStep, ...]
    on_failure: str = "stop"

    def __post_init__(self) -> None:
        if not isinstance(self.steps, tuple):
            raise PlanValidationError("steps 必须是不可变步骤元组。")
        if not (MIN_PLAN_STEPS <= len(self.steps) <= MAX_PLAN_STEPS):
            raise PlanValidationError(
                f"计划步骤数量必须为 {MIN_PLAN_STEPS} 至 {MAX_PLAN_STEPS} 步。"
            )
        for idx, step in enumerate(self.steps, 1):
            if not isinstance(step, PlanStep):
                raise PlanValidationError(f"第 {idx} 步不是有效的 PlanStep。")
        if type(self.on_failure) is not str or self.on_failure not in ALLOWED_ON_FAILURE:
            raise PlanValidationError("on_failure 必须为 stop。")

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [step.to_dict() for step in self.steps],
            "on_failure": self.on_failure,
        }

    def to_json(self) -> str:
        return strict_json_dumps(self.to_dict())

    def describe_steps_zh(self) -> list[str]:
        return [f"{i}. {step.describe_zh()}" for i, step in enumerate(self.steps, 1)]

    def summary_zh(self) -> str:
        return " -> ".join(step.describe_zh() for step in self.steps)


def _validate_step_mapping(raw_step: Any, index: int) -> PlanStep:
    if not isinstance(raw_step, Mapping):
        raise PlanValidationError(f"第 {index} 步必须是 JSON 对象。")
    if "skill" not in raw_step:
        raise PlanValidationError(f"第 {index} 步缺少 skill 字段。")
    skill = raw_step["skill"]
    if type(skill) is not str or skill not in ALLOWED_SKILLS:
        raise PlanValidationError(
            f"第 {index} 步技能非法：{skill!r}，仅允许 find、approach、wait。"
        )
    expected_keys = _STEP_KEYS_BY_SKILL[skill]
    actual_keys = set(raw_step.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise PlanValidationError(
            f"第 {index} 步字段不合法（缺失：{missing}，多余：{extra}）。"
        )
    if skill in ("find", "approach"):
        target = raw_step["target"]
        if type(target) is not str or target not in ALLOWED_TARGETS:
            raise PlanValidationError(
                f"第 {index} 步 target 必须是 red 或 green。"
            )
        return PlanStep(skill=skill, target=target)
    seconds = raw_step["seconds"]
    if type(seconds) is not int:
        raise PlanValidationError(
            f"第 {index} 步 wait.seconds 必须是整数（拒绝布尔值或浮点数）。"
        )
    if not (MIN_WAIT_SECONDS <= seconds <= MAX_WAIT_SECONDS):
        raise PlanValidationError(
            f"第 {index} 步 wait.seconds 超出范围（允许 {MIN_WAIT_SECONDS}-{MAX_WAIT_SECONDS}）。"
        )
    return PlanStep(skill="wait", seconds=seconds)


def validate_skill_plan_dict(data: Any) -> SkillPlan:
    """Validate a decoded JSON mapping into an immutable SkillPlan."""
    if not isinstance(data, Mapping):
        raise PlanValidationError("计划顶层必须是单个 JSON 对象。")
    keys = set(data.keys())
    if keys == _UNSUPPORTED_KEYS:
        if data["unsupported"] is True:
            raise UnsupportedPlanError(
                "当前技能组合无法表达该指令（如抓取、条件分支、未知目标或超出范围），未生成可执行计划。"
            )
        raise PlanValidationError("unsupported 字段仅允许单独为 true。")
    if keys != _TOP_LEVEL_KEYS:
        missing = sorted(_TOP_LEVEL_KEYS - keys)
        extra = sorted(keys - _TOP_LEVEL_KEYS)
        raise PlanValidationError(
            f"计划顶层字段不合法（缺失：{missing}，多余：{extra}）。"
        )

    on_failure = data["on_failure"]
    if type(on_failure) is not str or on_failure not in ALLOWED_ON_FAILURE:
        raise PlanValidationError("on_failure 必须为 stop。")

    raw_steps = data["steps"]
    if not isinstance(raw_steps, (list, tuple)):
        raise PlanValidationError("steps 必须是非空数组。")
    if len(raw_steps) < MIN_PLAN_STEPS:
        raise PlanValidationError("计划至少需要 1 个步骤。")
    if len(raw_steps) > MAX_PLAN_STEPS:
        raise PlanValidationError(
            f"计划步骤数 {len(raw_steps)} 超过上限 {MAX_PLAN_STEPS}，已拒绝执行。"
        )

    validated = tuple(
        _validate_step_mapping(raw_step, idx)
        for idx, raw_step in enumerate(raw_steps, 1)
    )
    return SkillPlan(steps=validated, on_failure=on_failure)


def parse_skill_plan(raw: str | Mapping[str, Any]) -> SkillPlan:
    """Parse and strictly validate a JSON string or mapping into an immutable SkillPlan."""
    if isinstance(raw, Mapping):
        return validate_skill_plan_dict(raw)
    if not isinstance(raw, str):
        raise PlanValidationError("计划输入必须是 JSON 字符串或对象。")
    if len(raw) > MAX_PLAN_JSON_CHARS:
        raise PlanValidationError(
            f"计划输入长度 {len(raw)} 超过上限 {MAX_PLAN_JSON_CHARS} 字符。"
        )
    stripped = raw.strip()
    if not stripped:
        raise PlanValidationError("计划内容为空。")
    if "```" in stripped or not (stripped.startswith("{") and stripped.endswith("}")):
        raise PlanValidationError("仅接受单个纯 JSON 对象，拒绝 Markdown 或附带文本。")
    try:
        parsed = strict_json_loads(stripped)
    except (ContractValidationError, ValueError, RecursionError) as exc:
        raise PlanValidationError(f"计划 JSON 解析失败：{exc}") from None
    return validate_skill_plan_dict(parsed)


def load_skill_plan(path: str | Path) -> SkillPlan:
    """Load and validate a skill plan JSON file from disk."""
    plan_path = Path(path)
    with plan_path.open("r", encoding="utf-8") as fh:
        raw = fh.read(MAX_PLAN_JSON_CHARS + 1)
    return parse_skill_plan(raw)


__all__ = [
    "ALLOWED_ON_FAILURE",
    "ALLOWED_SKILLS",
    "ALLOWED_TARGETS",
    "MAX_PLAN_JSON_CHARS",
    "MAX_PLAN_STEPS",
    "MAX_WAIT_SECONDS",
    "MIN_PLAN_STEPS",
    "MIN_WAIT_SECONDS",
    "PlanStep",
    "PlanValidationError",
    "SkillPlan",
    "TARGET_LABELS_ZH",
    "UnsupportedPlanError",
    "load_skill_plan",
    "parse_skill_plan",
    "validate_skill_plan_dict",
]
