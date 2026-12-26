"""F14A offline semantic evaluation dataset validator and scorer (pure stdlib).

Strictly offline: reads local dataset JSONL and local prediction JSONL files,
aligns by case id, and reuses ``deepseek_plan.parse_steps_result`` and
``skill_plan`` validation. Contains zero networking, zero API calls, and zero
credential access.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

from .contracts import ContractValidationError, strict_json_loads
from .deepseek_plan import parse_steps_result
from .skill_plan import (
    PlanValidationError,
    SkillPlan,
    UnsupportedPlanError,
    validate_skill_plan_dict,
)

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "examples" / "f14" / "f14_zh_eval_v1.jsonl"
DEFAULT_OUT_ROOT = Path(__file__).resolve().parent / "results" / "f14a"

ALLOWED_SPLITS: frozenset[str] = frozenset({"dev", "holdout"})
ALLOWED_EXPECTED_OUTCOMES: frozenset[str] = frozenset({"valid", "unsupported"})
ALLOWED_AMBIGUITY_LEVELS: frozenset[str] = frozenset(
    {"clear", "equivalent_accepted", "boundary_rule"}
)

VALID_OUTCOME_BUCKETS: tuple[str, ...] = (
    "exact_match",
    "order_error",
    "param_error",
    "missing_step_error",
    "extra_step_error",
    "skill_or_structure_error",
    "false_rejection",
    "truncated",
    "format_error",
    "missing",
    "duplicate_id",
)

UNSUPPORTED_OUTCOME_BUCKETS: tuple[str, ...] = (
    "correct_rejection",
    "false_acceptance",
    "truncated",
    "format_error",
    "missing",
    "duplicate_id",
)

INVALID_PARSE_STATUSES: frozenset[str] = frozenset(
    {"missing", "duplicate_id", "truncated", "format_error"}
)

_NORM_RE = re.compile(r"[\s，。！？、；：,.!?;:（）()【】\[\]“”\"'‘’\-—]+")
_RUN_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class EvalDataError(ValueError):
    """Raised when an F14A dataset or configuration fails validation."""


@dataclass(frozen=True)
class EvalCase:
    """One human-authored F14A evaluation item."""

    id: str
    split: str
    category: str
    template_id: str
    instruction: str
    expected_outcome: str
    expected_plan: SkillPlan | None
    acceptable_plans: tuple[SkillPlan, ...]
    reject_reason: str | None
    ambiguity_level: str
    ambiguity_notes: str


@dataclass(frozen=True)
class PredictionRecord:
    """One parsed line from a local prediction JSONL file."""

    line_number: int
    id: str
    raw_record: Mapping[str, Any]
    elapsed_s: float | None
    total_tokens: int | None
    telemetry_warnings: tuple[str, ...]


@dataclass(frozen=True)
class ParsedPrediction:
    """Result of validating one prediction via parse_steps_result & skill_plan."""

    parse_status: str  # valid_plan | explicit_unsupported | truncated | format_error
    error_subtype: str | None
    parse_error: str | None
    finish_reason: str | None
    predicted_plan: SkillPlan | None


def normalize_instruction(text: str) -> str:
    """Normalize Chinese instruction text for duplicate detection."""
    return _NORM_RE.sub("", text.strip()).lower()


def _parse_optional_nonneg_float(value: Any, field_name: str) -> tuple[float | None, str | None]:
    if value is None:
        return None, None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, f"{field_name} 非数值，已忽略并标未测"
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        return None, f"{field_name} 非有限非负数，已忽略并标未测"
    return val, None


def _parse_optional_nonneg_int(value: Any, field_name: str) -> tuple[int | None, str | None]:
    if value is None:
        return None, None
    if type(value) is not int or value < 0:
        return None, f"{field_name} 非非负整数，已忽略并标未测"
    return value, None


def load_dataset(
    path: str | Path,
    *,
    split: str = "all",
    enforce_disjoint_templates: bool = True,
) -> list[EvalCase]:
    """Load and strictly validate an F14A evaluation dataset JSONL file."""
    if split not in ("all", "dev", "holdout"):
        raise EvalDataError(f"split 必须是 all、dev 或 holdout，收到 {split!r}。")

    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise EvalDataError(f"评测集文件不存在：{dataset_path}")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    seen_norm_instructions: dict[str, str] = {}
    template_to_split: dict[str, str] = {}

    with dataset_path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = strict_json_loads(stripped)
            except (ContractValidationError, ValueError, RecursionError) as exc:
                raise EvalDataError(f"评测集第 {lineno} 行 JSON 无效：{exc}") from None
            if not isinstance(obj, Mapping):
                raise EvalDataError(f"评测集第 {lineno} 行必须是 JSON 对象。")

            case_id = obj.get("id")
            if type(case_id) is not str or not case_id.strip():
                raise EvalDataError(f"评测集第 {lineno} 行缺少合法 id。")
            if case_id in seen_ids:
                raise EvalDataError(f"评测集存在重复 id：{case_id!r}（第 {lineno} 行）。")
            seen_ids.add(case_id)

            case_split = obj.get("split")
            if type(case_split) is not str or case_split not in ALLOWED_SPLITS:
                raise EvalDataError(
                    f"样本 {case_id} 的 split 非法：{case_split!r}，仅允许 dev/holdout。"
                )

            category = obj.get("category")
            if type(category) is not str or not category.strip():
                raise EvalDataError(f"样本 {case_id} 缺少合法 category。")

            template_id = obj.get("template_id")
            if type(template_id) is not str or not template_id.strip():
                raise EvalDataError(f"样本 {case_id} 缺少合法 template_id。")
            if enforce_disjoint_templates:
                prev_split = template_to_split.get(template_id)
                if prev_split is not None and prev_split != case_split:
                    raise EvalDataError(
                        f"模板 {template_id!r} 同时出现在 {prev_split} 和 {case_split}，存在模板泄漏。"
                    )
                template_to_split[template_id] = case_split

            instruction = obj.get("instruction")
            if type(instruction) is not str or not instruction.strip():
                raise EvalDataError(f"样本 {case_id} 缺少合法 instruction。")
            norm_inst = normalize_instruction(instruction)
            if norm_inst in seen_norm_instructions:
                raise EvalDataError(
                    f"样本 {case_id} 与 {seen_norm_instructions[norm_inst]} 指令重复：{instruction!r}"
                )
            seen_norm_instructions[norm_inst] = case_id

            expected_outcome = obj.get("expected_outcome")
            if (
                type(expected_outcome) is not str
                or expected_outcome not in ALLOWED_EXPECTED_OUTCOMES
            ):
                raise EvalDataError(
                    f"样本 {case_id} 的 expected_outcome 非法：{expected_outcome!r}。"
                )

            ambiguity_level = obj.get("ambiguity_level")
            if (
                type(ambiguity_level) is not str
                or ambiguity_level not in ALLOWED_AMBIGUITY_LEVELS
            ):
                raise EvalDataError(
                    f"样本 {case_id} 的 ambiguity_level 非法：{ambiguity_level!r}。"
                )

            ambiguity_notes = obj.get("ambiguity_notes")
            if type(ambiguity_notes) is not str or not ambiguity_notes.strip():
                raise EvalDataError(f"样本 {case_id} 缺少 ambiguity_notes 说明。")

            raw_expected_plan = obj.get("expected_plan")
            raw_acceptable = obj.get("acceptable_plans")
            reject_reason = obj.get("reject_reason")

            if expected_outcome == "valid":
                if reject_reason is not None:
                    raise EvalDataError(f"合法样本 {case_id} 的 reject_reason 必须为 null。")
                try:
                    expected_plan = validate_skill_plan_dict(raw_expected_plan)
                except PlanValidationError as exc:
                    raise EvalDataError(
                        f"合法样本 {case_id} 的 expected_plan 未通过 skill_plan 校验：{exc}"
                    ) from None
                if not isinstance(raw_acceptable, list) or not raw_acceptable:
                    raise EvalDataError(f"合法样本 {case_id} 的 acceptable_plans 必须为非空列表。")
                acceptable_list: list[SkillPlan] = []
                for idx, raw_alt in enumerate(raw_acceptable, 1):
                    try:
                        alt_plan = validate_skill_plan_dict(raw_alt)
                    except PlanValidationError as exc:
                        raise EvalDataError(
                            f"合法样本 {case_id} 的 acceptable_plans[{idx}] 无效：{exc}"
                        ) from None
                    if alt_plan in acceptable_list:
                        raise EvalDataError(
                            f"合法样本 {case_id} 的 acceptable_plans 存在重复方案。"
                        )
                    acceptable_list.append(alt_plan)
                if acceptable_list[0] != expected_plan:
                    raise EvalDataError(
                        f"合法样本 {case_id} 的 acceptable_plans[0] 必须与 expected_plan 一致。"
                    )
                acceptable_plans = tuple(acceptable_list)
            else:
                if raw_expected_plan is not None:
                    raise EvalDataError(f"应拒绝样本 {case_id} 的 expected_plan 必须为 null。")
                if raw_acceptable not in (None, []):
                    raise EvalDataError(f"应拒绝样本 {case_id} 的 acceptable_plans 必须为空列表。")
                if type(reject_reason) is not str or not reject_reason.strip():
                    raise EvalDataError(f"应拒绝样本 {case_id} 必须填写非空 reject_reason。")
                expected_plan = None
                acceptable_plans = ()

            cases.append(
                EvalCase(
                    id=case_id,
                    split=case_split,
                    category=category,
                    template_id=template_id,
                    instruction=instruction,
                    expected_outcome=expected_outcome,
                    expected_plan=expected_plan,
                    acceptable_plans=acceptable_plans,
                    reject_reason=reject_reason,
                    ambiguity_level=ambiguity_level,
                    ambiguity_notes=ambiguity_notes,
                )
            )

    if not cases:
        raise EvalDataError(f"评测集为空：{dataset_path}")

    if split == "all":
        return cases
    selected = [case for case in cases if case.split == split]
    if not selected:
        raise EvalDataError(f"评测集在 split={split!r} 下没有样本。")
    return selected


def summarize_dataset(cases: Sequence[EvalCase]) -> dict[str, Any]:
    """Return structural audit metadata for an F14A dataset."""
    split_counts = Counter(c.split for c in cases)
    outcome_counts = Counter(c.expected_outcome for c in cases)
    category_counts = Counter(c.category for c in cases)
    ambiguity_counts = Counter(c.ambiguity_level for c in cases)
    dev_templates = {c.template_id for c in cases if c.split == "dev"}
    holdout_templates = {c.template_id for c in cases if c.split == "holdout"}
    overlap = sorted(dev_templates & holdout_templates)
    return {
        "total": len(cases),
        "valid_total": outcome_counts["valid"],
        "unsupported_total": outcome_counts["unsupported"],
        "by_split": dict(sorted(split_counts.items())),
        "by_category": dict(sorted(category_counts.items())),
        "by_ambiguity_level": dict(sorted(ambiguity_counts.items())),
        "unique_templates_total": len(dev_templates | holdout_templates),
        "unique_templates_dev": len(dev_templates),
        "unique_templates_holdout": len(holdout_templates),
        "dev_holdout_template_overlap": overlap,
    }


def load_predictions(
    path: str | Path,
) -> tuple[dict[str, list[PredictionRecord]], list[dict[str, Any]], int]:
    """Load local prediction JSONL without crashing on malformed lines.

    Returns ``(records_by_id, unaligned_parse_errors, total_nonempty_lines)``.
    """
    pred_path = Path(path)
    if not pred_path.is_file():
        raise EvalDataError(f"预测文件不存在：{pred_path}")

    records_by_id: dict[str, list[PredictionRecord]] = defaultdict(list)
    unaligned_errors: list[dict[str, Any]] = []
    total_lines = 0

    with pred_path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            total_lines += 1
            try:
                obj = strict_json_loads(stripped)
            except (ContractValidationError, ValueError, RecursionError) as exc:
                msg = str(exc)
                subtype = "duplicate_key" if "duplicate JSON key" in msg else "jsonl_parse_error"
                unaligned_errors.append(
                    {
                        "line": lineno,
                        "error_subtype": subtype,
                        "error": msg,
                    }
                )
                continue
            if not isinstance(obj, Mapping):
                unaligned_errors.append(
                    {
                        "line": lineno,
                        "error_subtype": "jsonl_non_object",
                        "error": "预测 JSONL 行必须是 JSON 对象。",
                    }
                )
                continue
            rec_id = obj.get("id")
            if type(rec_id) is not str or not rec_id.strip():
                unaligned_errors.append(
                    {
                        "line": lineno,
                        "error_subtype": "missing_or_invalid_id",
                        "error": "预测记录缺少非空字符串 id。",
                    }
                )
                continue

            warnings: list[str] = []
            elapsed_s: float | None = None
            if "elapsed_s" in obj and obj["elapsed_s"] is not None:
                elapsed_s, warn = _parse_optional_nonneg_float(obj["elapsed_s"], "elapsed_s")
                if warn:
                    warnings.append(warn)
            elif "latency_ms" in obj and obj["latency_ms"] is not None:
                ms_val, warn = _parse_optional_nonneg_float(obj["latency_ms"], "latency_ms")
                if warn:
                    warnings.append(warn)
                elif ms_val is not None:
                    elapsed_s = ms_val / 1000.0

            total_tokens: int | None = None
            if "total_tokens" in obj and obj["total_tokens"] is not None:
                total_tokens, warn = _parse_optional_nonneg_int(obj["total_tokens"], "total_tokens")
                if warn:
                    warnings.append(warn)
            else:
                payload = obj.get("response_payload")
                if isinstance(payload, Mapping):
                    usage = payload.get("usage")
                    if isinstance(usage, Mapping) and usage.get("total_tokens") is not None:
                        total_tokens, warn = _parse_optional_nonneg_int(
                            usage.get("total_tokens"), "response_payload.usage.total_tokens"
                        )
                        if warn:
                            warnings.append(warn)

            records_by_id[rec_id].append(
                PredictionRecord(
                    line_number=lineno,
                    id=rec_id,
                    raw_record=obj,
                    elapsed_s=elapsed_s,
                    total_tokens=total_tokens,
                    telemetry_warnings=tuple(warnings),
                )
            )

    return dict(records_by_id), unaligned_errors, total_lines


def _extract_payload_diagnostics(payload: Any) -> tuple[str | None, str | None]:
    """Safely inspect finish_reason and content for error classification."""
    if not isinstance(payload, Mapping):
        return None, None
    choices = payload.get("choices")
    if not isinstance(choices, (list, tuple)) or not choices:
        return None, None
    choice = choices[0]
    if not isinstance(choice, Mapping):
        return None, None
    finish_reason = choice.get("finish_reason")
    finish_str = finish_reason if isinstance(finish_reason, str) else (
        None if finish_reason is None else str(finish_reason)
    )
    message = choice.get("message")
    raw_content: str | None = None
    if isinstance(message, Mapping):
        content = message.get("content")
        if isinstance(content, str):
            raw_content = content
    return finish_str, raw_content


def _looks_like_truncated_json(raw_content: str | None) -> bool:
    """Detect an incomplete JSON object cut off before its closing brace."""
    if not isinstance(raw_content, str):
        return False
    stripped = raw_content.strip()
    if not stripped or "```" in stripped:
        return False
    if not stripped.startswith("{") or stripped.endswith("}"):
        return False
    decoder = json.JSONDecoder()
    try:
        decoder.raw_decode(stripped)
    except json.JSONDecodeError:
        return True
    # A valid JSON object prefix followed by trailing prose is extra_text, not truncation.
    return False


def parse_prediction_record(record: PredictionRecord) -> ParsedPrediction:
    """Parse one prediction record by reusing ``deepseek_plan.parse_steps_result``."""
    raw = record.raw_record
    if "response_payload" in raw:
        payload = raw["response_payload"]
    elif "raw_content" in raw:
        finish_reason = raw.get("finish_reason", "stop")
        payload = {
            "choices": [
                {
                    "finish_reason": finish_reason,
                    "message": {"content": raw["raw_content"]},
                }
            ]
        }
    else:
        return ParsedPrediction(
            parse_status="format_error",
            error_subtype="missing_response_field",
            parse_error="预测记录缺少 response_payload 或 raw_content 字段。",
            finish_reason=None,
            predicted_plan=None,
        )

    finish_reason, raw_content = _extract_payload_diagnostics(payload)

    try:
        plan = parse_steps_result(payload)
        return ParsedPrediction(
            parse_status="valid_plan",
            error_subtype=None,
            parse_error=None,
            finish_reason=finish_reason,
            predicted_plan=plan,
        )
    except UnsupportedPlanError as exc:
        return ParsedPrediction(
            parse_status="explicit_unsupported",
            error_subtype=None,
            parse_error=str(exc),
            finish_reason=finish_reason,
            predicted_plan=None,
        )
    except PlanValidationError as exc:
        msg = str(exc)
        if finish_reason in ("length", "max_tokens") or "截断" in msg:
            return ParsedPrediction(
                parse_status="truncated",
                error_subtype="finish_reason_length",
                parse_error=msg,
                finish_reason=finish_reason,
                predicted_plan=None,
            )
        if "回复未完整结束" in msg:
            return ParsedPrediction(
                parse_status="format_error",
                error_subtype="non_stop_finish_reason",
                parse_error=msg,
                finish_reason=finish_reason,
                predicted_plan=None,
            )
        if "duplicate JSON key" in msg:
            return ParsedPrediction(
                parse_status="format_error",
                error_subtype="duplicate_key",
                parse_error=msg,
                finish_reason=finish_reason,
                predicted_plan=None,
            )
        if _looks_like_truncated_json(raw_content):
            return ParsedPrediction(
                parse_status="truncated",
                error_subtype="truncated_json",
                parse_error=msg,
                finish_reason=finish_reason,
                predicted_plan=None,
            )
        if "回复为空或结构异常" in msg:
            subtype = "malformed_payload"
        elif "回复内容为空" in msg or "计划内容为空" in msg:
            subtype = "empty_content"
        elif "Markdown" in msg or "仅接受单个纯 JSON 对象" in msg:
            subtype = "markdown_or_extra_text"
        elif "计划 JSON 解析失败" in msg:
            subtype = "json_syntax_error"
        else:
            subtype = "schema_or_bounds_error"
        return ParsedPrediction(
            parse_status="format_error",
            error_subtype=subtype,
            parse_error=msg,
            finish_reason=finish_reason,
            predicted_plan=None,
        )


def _is_subsequence(shorter: Sequence[Any], longer: Sequence[Any]) -> bool:
    it = iter(longer)
    return all(item in it for item in shorter)


def _diagnose_single_reference(
    predicted: SkillPlan, reference: SkillPlan
) -> tuple[str, dict[str, Any]]:
    p_steps = predicted.steps
    r_steps = reference.steps
    if len(p_steps) < len(r_steps):
        return (
            "missing_step_error",
            {
                "predicted_steps": len(p_steps),
                "reference_steps": len(r_steps),
                "step_delta": len(p_steps) - len(r_steps),
                "is_ordered_subsequence": _is_subsequence(p_steps, r_steps),
                "param_error_subtypes": [],
            },
        )
    if len(p_steps) > len(r_steps):
        return (
            "extra_step_error",
            {
                "predicted_steps": len(p_steps),
                "reference_steps": len(r_steps),
                "step_delta": len(p_steps) - len(r_steps),
                "contains_reference_subsequence": _is_subsequence(r_steps, p_steps),
                "param_error_subtypes": [],
            },
        )
    if Counter(p_steps) == Counter(r_steps):
        return (
            "order_error",
            {
                "predicted_steps": len(p_steps),
                "reference_steps": len(r_steps),
                "step_delta": 0,
                "param_error_subtypes": [],
            },
        )
    if [s.skill for s in p_steps] == [s.skill for s in r_steps]:
        subtypes: list[str] = []
        differing_indices: list[int] = []
        for idx, (ps, rs) in enumerate(zip(p_steps, r_steps), 1):
            if ps != rs:
                differing_indices.append(idx)
                if ps.skill == "wait":
                    if "wrong_wait_seconds" not in subtypes:
                        subtypes.append("wrong_wait_seconds")
                else:
                    if "wrong_target" not in subtypes:
                        subtypes.append("wrong_target")
        return (
            "param_error",
            {
                "predicted_steps": len(p_steps),
                "reference_steps": len(r_steps),
                "step_delta": 0,
                "differing_step_indices": differing_indices,
                "param_error_subtypes": subtypes,
            },
        )
    return (
        "skill_or_structure_error",
        {
            "predicted_steps": len(p_steps),
            "reference_steps": len(r_steps),
            "step_delta": 0,
            "predicted_skills": [s.skill for s in p_steps],
            "reference_skills": [s.skill for s in r_steps],
            "param_error_subtypes": [],
        },
    )


_MISMATCH_PRIORITY: dict[str, int] = {
    "order_error": 1,
    "param_error": 2,
    "skill_or_structure_error": 3,
    "missing_step_error": 4,
    "extra_step_error": 5,
}


def classify_plan_mismatch(
    predicted: SkillPlan, acceptable_plans: Sequence[SkillPlan]
) -> tuple[str, dict[str, Any]]:
    """Classify a mismatched valid SkillPlan against acceptable reference plans."""
    best_outcome: str | None = None
    best_detail: dict[str, Any] = {}
    best_rank = (999, 999)
    for ref_idx, ref_plan in enumerate(acceptable_plans):
        outcome, detail = _diagnose_single_reference(predicted, ref_plan)
        rank = (_MISMATCH_PRIORITY[outcome], abs(detail["step_delta"]), ref_idx)
        if rank < best_rank:
            best_rank = rank
            best_outcome = outcome
            best_detail = dict(detail)
            best_detail["compared_reference_index"] = ref_idx
    assert best_outcome is not None
    return best_outcome, best_detail


def _make_rate(numerator: int, denominator: int, definition: str) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": round(numerator / denominator, 6) if denominator > 0 else None,
        "denominator_definition": definition,
    }


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * pct
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_telemetry_series(
    values: Sequence[float | int | None],
    *,
    is_int: bool,
) -> dict[str, Any]:
    total = len(values)
    measured = [v for v in values if v is not None]
    measured_count = len(measured)
    missing_count = total - measured_count
    if measured_count == 0:
        return {
            "status": "未测",
            "measured_count": 0,
            "missing_count": missing_count,
            "total_evaluated_cases": total,
            "sum": "未测",
            "mean": "未测",
            "p50": "未测",
            "p95": "未测",
            "min": "未测",
            "max": "未测",
        }
    sorted_vals = sorted(float(v) for v in measured)
    status = "已测" if missing_count == 0 else "部分已测（缺失项标未测）"
    total_sum: int | float = int(sum(measured)) if is_int else round(sum(sorted_vals), 4)
    return {
        "status": status,
        "measured_count": measured_count,
        "missing_count": missing_count,
        "total_evaluated_cases": total,
        "sum": total_sum,
        "mean": round(sum(sorted_vals) / measured_count, 4),
        "p50": round(_percentile(sorted_vals, 0.50), 4),
        "p95": round(_percentile(sorted_vals, 0.95), 4),
        "min": int(min(measured)) if is_int else round(min(sorted_vals), 4),
        "max": int(max(measured)) if is_int else round(max(sorted_vals), 4),
    }


def _compute_subset_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    valid_rows = [r for r in rows if r["expected_outcome"] == "valid"]
    unsup_rows = [r for r in rows if r["expected_outcome"] == "unsupported"]
    valid_total = len(valid_rows)
    unsup_total = len(unsup_rows)

    valid_counts = Counter(r["outcome"] for r in valid_rows)
    unsup_counts = Counter(r["outcome"] for r in unsup_rows)

    canonical_exact = sum(1 for r in valid_rows if r["canonical_exact_match"])
    valid_parsed_plans = sum(1 for r in valid_rows if r["parse_status"] == "valid_plan")
    protocol_valid = sum(
        1 for r in rows if r["parse_status"] in ("valid_plan", "explicit_unsupported")
    )

    invalid_on_valid = sum(valid_counts[k] for k in ("missing", "duplicate_id", "truncated", "format_error"))
    invalid_on_unsup = sum(unsup_counts[k] for k in ("missing", "duplicate_id", "truncated", "format_error"))

    # Accounting invariant checks.
    assert sum(valid_counts[k] for k in VALID_OUTCOME_BUCKETS) == valid_total
    assert sum(unsup_counts[k] for k in UNSUPPORTED_OUTCOME_BUCKETS) == unsup_total

    return {
        "counts": {
            "dataset_total": total,
            "valid_total": valid_total,
            "unsupported_total": unsup_total,
            "valid_outcomes": {k: valid_counts[k] for k in VALID_OUTCOME_BUCKETS},
            "unsupported_outcomes": {k: unsup_counts[k] for k in UNSUPPORTED_OUTCOME_BUCKETS},
            "invalid_on_valid": invalid_on_valid,
            "invalid_on_unsupported": invalid_on_unsup,
        },
        "metrics": {
            "valid_exact_match": _make_rate(
                valid_counts["exact_match"],
                valid_total,
                "valid_total（评测集中所有合法指令数，含缺失/重复/截断/格式错误样本）",
            ),
            "valid_canonical_exact_match": _make_rate(
                canonical_exact,
                valid_total,
                "valid_total（仅匹配主参考答案 expected_plan，不含等价方案）",
            ),
            "valid_exact_match_among_parsed_plans": _make_rate(
                valid_counts["exact_match"],
                valid_parsed_plans,
                "valid_parsed_plans（辅助诊断：仅在合法样本已产出合法 SkillPlan 的子集内计算）",
            ),
            "rejection_recall": _make_rate(
                unsup_counts["correct_rejection"],
                unsup_total,
                "unsupported_total（仅明确输出 {\"unsupported\":true} 计入正确拒绝；无效响应不计入）",
            ),
            "false_acceptance_rate": _make_rate(
                unsup_counts["false_acceptance"],
                unsup_total,
                "unsupported_total（应拒绝样本中被模型产出可执行 SkillPlan 的比例）",
            ),
            "false_rejection_rate": _make_rate(
                valid_counts["false_rejection"],
                valid_total,
                "valid_total（合法样本中被模型明确输出 unsupported 的比例）",
            ),
            "overall_pass_rate": _make_rate(
                valid_counts["exact_match"] + unsup_counts["correct_rejection"],
                total,
                "dataset_total（valid_total + unsupported_total）",
            ),
            "protocol_valid_output_rate": _make_rate(
                protocol_valid,
                total,
                "dataset_total（对齐唯一且输出合法 SkillPlan 或明确 unsupported 的比例）",
            ),
        },
    }


def evaluate_predictions(
    cases: Sequence[EvalCase],
    records_by_id: Mapping[str, Sequence[PredictionRecord]],
    *,
    unaligned_parse_errors: Sequence[Mapping[str, Any]] = (),
    total_prediction_lines: int | None = None,
    dataset_path: str | Path | None = None,
    predictions_path: str | Path | None = None,
    split: str = "all",
    data_label: str = "simulated_offline",
    is_simulated: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score local predictions against F14A reference cases."""
    case_ids = {c.id for c in cases}
    extra_ids = sorted(pid for pid in records_by_id if pid not in case_ids)
    extra_record_count = sum(len(records_by_id[pid]) for pid in extra_ids)

    details: list[dict[str, Any]] = []
    missing_ids: list[str] = []
    duplicate_ids: list[str] = []
    duplicate_extra_records = 0
    format_error_subtypes: Counter[str] = Counter()
    truncated_subtypes: Counter[str] = Counter()
    param_error_subtypes: Counter[str] = Counter()
    telemetry_warning_count = 0

    latency_series: list[float | None] = []
    token_series: list[int | None] = []

    for case in cases:
        recs = records_by_id.get(case.id, ())
        base_row: dict[str, Any] = {
            "id": case.id,
            "split": case.split,
            "category": case.category,
            "template_id": case.template_id,
            "instruction": case.instruction,
            "expected_outcome": case.expected_outcome,
            "expected_plan": case.expected_plan.to_dict() if case.expected_plan else None,
            "acceptable_plan_count": len(case.acceptable_plans),
            "reject_reason": case.reject_reason,
            "ambiguity_level": case.ambiguity_level,
        }

        if len(recs) == 0:
            missing_ids.append(case.id)
            latency_series.append(None)
            token_series.append(None)
            details.append(
                {
                    **base_row,
                    "alignment_status": "missing",
                    "prediction_count": 0,
                    "line_numbers": [],
                    "parse_status": "missing",
                    "error_subtype": "missing_id",
                    "parse_error": "预测文件中缺少该 id。",
                    "finish_reason": None,
                    "predicted_plan": None,
                    "outcome": "missing",
                    "canonical_exact_match": False,
                    "matched_plan_index": None,
                    "mismatch_detail": None,
                    "elapsed_s": None,
                    "elapsed_s_display": "未测",
                    "total_tokens": None,
                    "total_tokens_display": "未测",
                }
            )
            continue

        if len(recs) > 1:
            duplicate_ids.append(case.id)
            duplicate_extra_records += len(recs) - 1
            latency_series.append(None)
            token_series.append(None)
            details.append(
                {
                    **base_row,
                    "alignment_status": "duplicate_id",
                    "prediction_count": len(recs),
                    "line_numbers": [r.line_number for r in recs],
                    "parse_status": "duplicate_id",
                    "error_subtype": "duplicate_prediction_id",
                    "parse_error": f"预测文件中 id={case.id!r} 重复出现 {len(recs)} 次，按无效对齐处理，不计入通过或正确拒绝。",
                    "finish_reason": None,
                    "predicted_plan": None,
                    "outcome": "duplicate_id",
                    "canonical_exact_match": False,
                    "matched_plan_index": None,
                    "mismatch_detail": None,
                    "elapsed_s": None,
                    "elapsed_s_display": "未测",
                    "total_tokens": None,
                    "total_tokens_display": "未测",
                }
            )
            continue

        rec = recs[0]
        telemetry_warning_count += len(rec.telemetry_warnings)
        latency_series.append(rec.elapsed_s)
        token_series.append(rec.total_tokens)

        parsed = parse_prediction_record(rec)
        if parsed.parse_status == "format_error" and parsed.error_subtype:
            format_error_subtypes[parsed.error_subtype] += 1
        if parsed.parse_status == "truncated" and parsed.error_subtype:
            truncated_subtypes[parsed.error_subtype] += 1

        outcome: str
        canonical_exact_match = False
        matched_plan_index: int | None = None
        mismatch_detail: dict[str, Any] | None = None

        if parsed.parse_status in ("truncated", "format_error"):
            # Invalid responses are NEVER counted as correct_rejection.
            outcome = parsed.parse_status
        elif case.expected_outcome == "valid":
            if parsed.parse_status == "explicit_unsupported":
                outcome = "false_rejection"
            else:
                assert parsed.predicted_plan is not None
                matched_idx = None
                for idx, ref_plan in enumerate(case.acceptable_plans):
                    if parsed.predicted_plan == ref_plan:
                        matched_idx = idx
                        break
                if matched_idx is not None:
                    outcome = "exact_match"
                    canonical_exact_match = matched_idx == 0
                    matched_plan_index = matched_idx
                else:
                    outcome, mismatch_detail = classify_plan_mismatch(
                        parsed.predicted_plan, case.acceptable_plans
                    )
                    if outcome == "param_error":
                        for st in mismatch_detail.get("param_error_subtypes", []):
                            param_error_subtypes[st] += 1
        else:
            # expected_outcome == "unsupported"
            if parsed.parse_status == "explicit_unsupported":
                outcome = "correct_rejection"
            else:
                assert parsed.parse_status == "valid_plan"
                outcome = "false_acceptance"

        details.append(
            {
                **base_row,
                "alignment_status": "aligned_unique",
                "prediction_count": 1,
                "line_numbers": [rec.line_number],
                "parse_status": parsed.parse_status,
                "error_subtype": parsed.error_subtype,
                "parse_error": parsed.parse_error,
                "finish_reason": parsed.finish_reason,
                "predicted_plan": parsed.predicted_plan.to_dict() if parsed.predicted_plan else None,
                "outcome": outcome,
                "canonical_exact_match": canonical_exact_match,
                "matched_plan_index": matched_plan_index,
                "mismatch_detail": mismatch_detail,
                "elapsed_s": rec.elapsed_s,
                "elapsed_s_display": rec.elapsed_s if rec.elapsed_s is not None else "未测",
                "total_tokens": rec.total_tokens,
                "total_tokens_display": rec.total_tokens if rec.total_tokens is not None else "未测",
                "telemetry_warnings": list(rec.telemetry_warnings),
            }
        )

    overall = _compute_subset_metrics(details)

    by_split: dict[str, Any] = {}
    for sp in ("dev", "holdout"):
        sp_rows = [r for r in details if r["split"] == sp]
        if sp_rows:
            by_split[sp] = _compute_subset_metrics(sp_rows)

    by_category: dict[str, Any] = {}
    for cat in sorted({r["category"] for r in details}):
        cat_rows = [r for r in details if r["category"] == cat]
        cat_outcome_counts = Counter(r["outcome"] for r in cat_rows)
        exp_type = cat_rows[0]["expected_outcome"]
        pass_key = "exact_match" if exp_type == "valid" else "correct_rejection"
        by_category[cat] = {
            "expected_outcome": exp_type,
            "total": len(cat_rows),
            "passed": cat_outcome_counts[pass_key],
            "pass_rate": round(cat_outcome_counts[pass_key] / len(cat_rows), 6),
            "outcomes": dict(sorted(cat_outcome_counts.items())),
        }

    parse_status_counts = Counter(r["parse_status"] for r in details)
    outcome_counts_all = Counter(r["outcome"] for r in details)

    disclaimer = (
        "本结果基于独立模拟响应（非 DeepSeek API 实测），仅用于验证 F14A 离线评分器与评测集行为，不得表述为 DeepSeek 真实性能。"
        if is_simulated
        else "本结果来自本地离线预测文件评测（离线打分器未发起任何网络请求）。"
    )

    summary: dict[str, Any] = {
        "schema_version": "f14a_eval_summary_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "provenance": {
            "data_label": data_label,
            "is_simulated": is_simulated,
            "offline_only": True,
            "disclaimer": disclaimer,
            "dataset_path": str(dataset_path) if dataset_path is not None else None,
            "predictions_path": str(predictions_path) if predictions_path is not None else None,
            "split": split,
        },
        "dataset_audit": summarize_dataset(cases),
        "alignment": {
            "total_prediction_lines": total_prediction_lines,
            "aligned_unique_count": sum(1 for r in details if r["alignment_status"] == "aligned_unique"),
            "missing_count": len(missing_ids),
            "missing_ids": missing_ids,
            "duplicate_id_count": len(duplicate_ids),
            "duplicate_ids": duplicate_ids,
            "duplicate_extra_record_count": duplicate_extra_records,
            "extra_id_count": len(extra_ids),
            "extra_ids": extra_ids,
            "extra_record_count": extra_record_count,
            "unaligned_parse_error_count": len(unaligned_parse_errors),
            "unaligned_parse_errors": list(unaligned_parse_errors),
        },
        "overall": overall,
        "error_breakdown": {
            "parse_statuses": dict(sorted(parse_status_counts.items())),
            "all_outcomes": dict(sorted(outcome_counts_all.items())),
            "truncated_subtypes": dict(sorted(truncated_subtypes.items())),
            "format_error_subtypes": dict(sorted(format_error_subtypes.items())),
            "param_error_subtypes": dict(sorted(param_error_subtypes.items())),
        },
        "by_split": by_split,
        "by_category": by_category,
        "telemetry": {
            "latency_s": _summarize_telemetry_series(latency_series, is_int=False),
            "total_tokens": _summarize_telemetry_series(token_series, is_int=True),
            "telemetry_warning_count": telemetry_warning_count,
        },
    }
    return summary, details


def _fmt_rate(metric: Mapping[str, Any]) -> str:
    rate = metric["rate"]
    num = metric["numerator"]
    den = metric["denominator"]
    if rate is None:
        return f"N/A ({num}/{den})"
    return f"{rate * 100:.2f}% ({num}/{den})"


def render_markdown_report(summary: Mapping[str, Any], details: Sequence[Mapping[str, Any]]) -> str:
    """Render a concise, auditable Markdown evaluation report."""
    prov = summary["provenance"]
    align = summary["alignment"]
    overall_counts = summary["overall"]["counts"]
    overall_metrics = summary["overall"]["metrics"]
    err = summary["error_breakdown"]
    tel_lat = summary["telemetry"]["latency_s"]
    tel_tok = summary["telemetry"]["total_tokens"]

    lines: list[str] = [
        f"# F14A 离线评测报告（{prov['data_label']}）",
        "",
        f"> **{prov['disclaimer']}**",
        "",
        "## 1. 运行元信息",
        f"- 生成时间：`{summary['generated_at']}`",
        f"- 评测集：`{prov['dataset_path']}`（split=`{prov['split']}`，总计 {overall_counts['dataset_total']} 条：合法 {overall_counts['valid_total']} + 应拒绝 {overall_counts['unsupported_total']}）",
        f"- 预测文件：`{prov['predictions_path']}`",
        f"- 数据属性：`{'模拟数据（非 DeepSeek 实测）' if prov['is_simulated'] else '本地离线预测文件'}`",
        "",
        "## 2. 核心指标（显式分母）",
        "| 指标 | 数值 | 分母定义 |",
        "|---|---|---|",
        f"| 合法计划精确匹配（含等价方案） | {_fmt_rate(overall_metrics['valid_exact_match'])} | {overall_metrics['valid_exact_match']['denominator_definition']} |",
        f"| 合法计划主答案精确匹配 | {_fmt_rate(overall_metrics['valid_canonical_exact_match'])} | {overall_metrics['valid_canonical_exact_match']['denominator_definition']} |",
        f"| 合法计划精确匹配（已解析子集诊断） | {_fmt_rate(overall_metrics['valid_exact_match_among_parsed_plans'])} | {overall_metrics['valid_exact_match_among_parsed_plans']['denominator_definition']} |",
        f"| 拒绝召回率（仅明确 unsupported） | {_fmt_rate(overall_metrics['rejection_recall'])} | {overall_metrics['rejection_recall']['denominator_definition']} |",
        f"| 错误接受率（FAR） | {_fmt_rate(overall_metrics['false_acceptance_rate'])} | {overall_metrics['false_acceptance_rate']['denominator_definition']} |",
        f"| 错误拒绝率（FRR） | {_fmt_rate(overall_metrics['false_rejection_rate'])} | {overall_metrics['false_rejection_rate']['denominator_definition']} |",
        f"| 总通过率 | {_fmt_rate(overall_metrics['overall_pass_rate'])} | {overall_metrics['overall_pass_rate']['denominator_definition']} |",
        f"| 协议合规输出率 | {_fmt_rate(overall_metrics['protocol_valid_output_rate'])} | {overall_metrics['protocol_valid_output_rate']['denominator_definition']} |",
        "",
        "## 3. ID 对齐与完整性检查",
        f"- 预测文件非空行数：{align['total_prediction_lines']}",
        f"- 成功唯一对齐：{align['aligned_unique_count']}",
        f"- 缺失 ID（missing）：{align['missing_count']} {align['missing_ids'] if align['missing_ids'] else ''}",
        f"- 重复 ID（duplicate_id）：{align['duplicate_id_count']}（多余记录 {align['duplicate_extra_record_count']} 条）{align['duplicate_ids'] if align['duplicate_ids'] else ''}",
        f"- 多余未知 ID（extra_id）：{align['extra_id_count']}（记录 {align['extra_record_count']} 条）{align['extra_ids'] if align['extra_ids'] else ''}",
        f"- 预测 JSONL 行解析失败（未对齐）：{align['unaligned_parse_error_count']}",
        "",
        "## 4. 错误分类明细（严格分离，无效响应不计入正确拒绝）",
        "### 4.1 合法样本结果分布",
        "| 桶 | 数量 |",
        "|---|---:|",
    ]
    for key, val in overall_counts["valid_outcomes"].items():
        lines.append(f"| `{key}` | {val} |")

    lines.extend(
        [
            "",
            "### 4.2 应拒绝样本结果分布",
            "| 桶 | 数量 |",
            "|---|---:|",
        ]
    )
    for key, val in overall_counts["unsupported_outcomes"].items():
        lines.append(f"| `{key}` | {val} |")
    lines.append(
        f"- 应拒绝样本上的无效响应合计（missing/duplicate_id/truncated/format_error，均不计入正确拒绝）：{overall_counts['invalid_on_unsupported']}"
    )

    lines.extend(
        [
            "",
            "### 4.3 错误子类型计数",
            f"- 截断子类型（`truncated_subtypes`）：`{json.dumps(err['truncated_subtypes'], ensure_ascii=False)}`",
            f"- 格式错误子类型（`format_error_subtypes`）：`{json.dumps(err['format_error_subtypes'], ensure_ascii=False)}`",
            f"- 参数错误子类型（`param_error_subtypes`）：`{json.dumps(err['param_error_subtypes'], ensure_ascii=False)}`",
            "",
            "## 5. 分集与分类统计",
            "### 5.1 dev / holdout 分集",
            "| split | 总数 | 合法精确匹配 | 拒绝召回 | 错误接受率 | 错误拒绝率 |",
            "|---|---:|---|---|---|---|",
        ]
    )
    for sp, sp_data in summary["by_split"].items():
        sm = sp_data["metrics"]
        sc = sp_data["counts"]
        lines.append(
            f"| `{sp}` | {sc['dataset_total']} | {_fmt_rate(sm['valid_exact_match'])} | "
            f"{_fmt_rate(sm['rejection_recall'])} | {_fmt_rate(sm['false_acceptance_rate'])} | "
            f"{_fmt_rate(sm['false_rejection_rate'])} |"
        )

    lines.extend(
        [
            "",
            "### 5.2 按类别统计",
            "| category | 期望 | 通过/总数 | 通过率 | 结果分布 |",
            "|---|---|---:|---:|---|",
        ]
    )
    for cat, cdata in summary["by_category"].items():
        lines.append(
            f"| `{cat}` | `{cdata['expected_outcome']}` | {cdata['passed']}/{cdata['total']} | "
            f"{cdata['pass_rate'] * 100:.2f}% | `{json.dumps(cdata['outcomes'], ensure_ascii=False)}` |"
        )

    lines.extend(
        [
            "",
            "## 6. 耗时与 Token 统计（缺失标未测）",
            f"- 耗时（秒）：状态={tel_lat['status']}，已测={tel_lat['measured_count']}，缺失={tel_lat['missing_count']}，mean={tel_lat['mean']}，p50={tel_lat['p50']}，p95={tel_lat['p95']}，max={tel_lat['max']}",
            f"- Token 数：状态={tel_tok['status']}，已测={tel_tok['measured_count']}，缺失={tel_tok['missing_count']}，sum={tel_tok['sum']}，mean={tel_tok['mean']}，p50={tel_tok['p50']}，p95={tel_tok['p95']}，max={tel_tok['max']}",
            "",
        ]
    )

    failures = [r for r in details if r["outcome"] not in ("exact_match", "correct_rejection")]
    lines.append(f"## 7. 非通过样本清单（共 {len(failures)} 条）")
    if not failures:
        lines.append("- 无失败样本。")
    else:
        lines.extend(
            [
                "| id | split | category | expected | parse_status | outcome | subtype / 说明 |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for row in failures:
            sub_parts: list[str] = []
            if row.get("error_subtype"):
                sub_parts.append(str(row["error_subtype"]))
            md = row.get("mismatch_detail")
            if isinstance(md, Mapping) and md.get("param_error_subtypes"):
                sub_parts.append(",".join(md["param_error_subtypes"]))
            if row.get("parse_error"):
                sub_parts.append(str(row["parse_error"]).replace("|", "/"))
            note = " ; ".join(sub_parts)
            lines.append(
                f"| `{row['id']}` | `{row['split']}` | `{row['category']}` | `{row['expected_outcome']}` | "
                f"`{row['parse_status']}` | `{row['outcome']}` | {note} |"
            )
    lines.append("")
    return "\n".join(lines)


def prepare_output_dir(
    out_root: str | Path,
    run_name: str,
    *,
    out_dir: str | Path | None = None,
) -> Path:
    """Create a brand-new output directory and strictly refuse to overwrite existing data."""
    if out_dir is not None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=False)
        return target

    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    safe_name = _RUN_NAME_RE.sub("_", run_name.strip()).strip("._-") or "run"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{stamp}_{safe_name}"
    for seq in range(0, 1000):
        candidate = root / (base if seq == 0 else f"{base}_{seq:02d}")
        try:
            candidate.mkdir(parents=False, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise FileExistsError(f"无法在 {root} 下创建不冲突的输出目录（前缀 {base}）。")


def write_eval_outputs(
    out_dir: Path,
    summary: Mapping[str, Any],
    details: Sequence[Mapping[str, Any]],
) -> dict[str, Path]:
    """Write summary.json, details.jsonl, and report.md into a fresh directory."""
    summary_path = out_dir / "summary.json"
    details_path = out_dir / "details.jsonl"
    report_path = out_dir / "report.md"

    with summary_path.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    with details_path.open("x", encoding="utf-8") as fh:
        for row in details:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    report_md = render_markdown_report(summary, details)
    with report_path.open("x", encoding="utf-8") as fh:
        fh.write(report_md)

    return {
        "summary": summary_path,
        "details": details_path,
        "report": report_path,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="F14A 离线语义指令评测打分器（纯本地离线，不调用任何 API 或密钥）。"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="评测集 JSONL 路径（默认 duckagent/examples/f14/f14_zh_eval_v1.jsonl）。",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="本地预测结果 JSONL 路径。",
    )
    parser.add_argument(
        "--split",
        choices=("all", "dev", "holdout"),
        default="all",
        help="评测分集（all / dev / holdout）。",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="输出根目录，每次运行自动创建独立新子目录，绝不覆盖旧结果。",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="可选：显式指定一个尚不存在的新输出目录（若已存在则报错退出，防止覆盖）。",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="本次运行目录标签（默认取预测文件名）。",
    )
    parser.add_argument(
        "--data-label",
        type=str,
        default="simulated_offline",
        help="数据来源标签（例如 simulated_control / simulated_fault_injection）。",
    )
    sim_group = parser.add_mutually_exclusive_group()
    sim_group.add_argument(
        "--simulated",
        dest="is_simulated",
        action="store_true",
        help="显式标记为模拟数据（仅证明评分器行为，非 DeepSeek 实测）。",
    )
    sim_group.add_argument(
        "--not-simulated",
        dest="is_simulated",
        action="store_false",
        help="标记为本地离线预测文件（仍为纯离线打分）。",
    )
    parser.set_defaults(is_simulated=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    is_simulated = (
        args.is_simulated
        if args.is_simulated is not None
        else args.data_label.lower().startswith("sim")
    )
    run_name = args.run_name or args.predictions.stem

    cases = load_dataset(args.dataset, split=args.split)
    records_by_id, unaligned_errors, total_lines = load_predictions(args.predictions)
    summary, details = evaluate_predictions(
        cases,
        records_by_id,
        unaligned_parse_errors=unaligned_errors,
        total_prediction_lines=total_lines,
        dataset_path=args.dataset,
        predictions_path=args.predictions,
        split=args.split,
        data_label=args.data_label,
        is_simulated=is_simulated,
    )
    out_dir = prepare_output_dir(args.out_root, run_name, out_dir=args.out_dir)
    written = write_eval_outputs(out_dir, summary, details)

    om = summary["overall"]["metrics"]
    align = summary["alignment"]
    tel = summary["telemetry"]
    print(f"[F14A OFFLINE EVAL] label={args.data_label} simulated={is_simulated}")
    print(summary["provenance"]["disclaimer"])
    print(f"output_dir: {out_dir}")
    print(f"valid_exact_match: {_fmt_rate(om['valid_exact_match'])}")
    print(f"valid_canonical_exact_match: {_fmt_rate(om['valid_canonical_exact_match'])}")
    print(f"rejection_recall: {_fmt_rate(om['rejection_recall'])}")
    print(f"false_acceptance_rate: {_fmt_rate(om['false_acceptance_rate'])}")
    print(f"false_rejection_rate: {_fmt_rate(om['false_rejection_rate'])}")
    print(
        f"alignment: unique={align['aligned_unique_count']} missing={align['missing_count']} "
        f"duplicate_id={align['duplicate_id_count']} extra_id={align['extra_id_count']} "
        f"unaligned_parse_errors={align['unaligned_parse_error_count']}"
    )
    print(
        f"telemetry: latency_s={tel['latency_s']['status']} "
        f"(measured={tel['latency_s']['measured_count']}/{tel['latency_s']['total_evaluated_cases']}), "
        f"total_tokens={tel['total_tokens']['status']} "
        f"(measured={tel['total_tokens']['measured_count']}/{tel['total_tokens']['total_evaluated_cases']})"
    )
    print(f"report: {written['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
