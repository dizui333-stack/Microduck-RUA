"""Versioned protocol contracts, strict argument validation, and simulated clock.

All structures use Python 3.11 standard library only and enforce strict JSON
round-trip semantics (no NaN/Inf, no duplicate keys, no bool-as-number coercion,
no unknown extra keys, and explicit null for unknown observation values).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from typing import Any, Mapping, Protocol

PROTOCOL_VERSION = "duckagent.v1"

ALLOWED_TOOLS: frozenset[str] = frozenset(
    {"observe", "ground", "move", "stop", "finish"}
)
RECEIPT_STATUSES: frozenset[str] = frozenset(
    {"completed", "rejected", "interrupted", "timeout", "unknown"}
)
MOTION_STATES: frozenset[str] = frozenset(
    {"idle", "moving", "stopping", "stopped", "unknown"}
)
FINISH_OUTCOMES: frozenset[str] = frozenset(
    {"success", "lost", "stuck", "abort"}
)

TOOL_ARG_WHITELIST: dict[str, frozenset[str]] = {
    "observe": frozenset(),
    "ground": frozenset({"query", "observation_id"}),
    "move": frozenset({"vx", "wz", "duration_ms", "observation_id"}),
    "stop": frozenset(),
    "finish": frozenset({"outcome"}),
}

MAX_QUERY_LENGTH = 200
MAX_ID_LENGTH = 128


class ContractValidationError(ValueError):
    """Raised when a protocol payload violates schema, type, or bound rules."""


# ---------------------------------------------------------------------------
# Strict JSON and primitive validators
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> Any:
    raise ContractValidationError(f"non-finite JSON constant not allowed: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ContractValidationError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def strict_json_dumps(payload: Any) -> str:
    """Serialize payload to strict RFC 8259 JSON (rejecting NaN/Inf)."""
    _validate_json_value(payload, path="$")
    try:
        return json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise ContractValidationError(f"JSON serialization failed: {exc}") from exc


def strict_json_loads(raw: str) -> Any:
    """Parse strict JSON, rejecting NaN, Infinity, -Infinity, and duplicate keys."""
    if not isinstance(raw, str):
        raise ContractValidationError("JSON input must be a string")
    try:
        return json.loads(
            raw,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except ContractValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise ContractValidationError(f"invalid JSON: {exc}") from exc


def _validate_json_value(value: Any, *, path: str) -> None:
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractValidationError(f"{path} must be a finite number")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _validate_json_value(item, path=f"{path}[{idx}]")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ContractValidationError(f"{path} dict keys must be strings")
            _validate_json_value(v, path=f"{path}.{k}")
        return
    raise ContractValidationError(
        f"{path} contains unsupported JSON type {type(value).__name__}"
    )


def _require_mapping(data: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ContractValidationError(f"{name} must be a mapping/object")
    return data


def _require_exact_keys(
    data: Mapping[str, Any], expected: frozenset[str], *, name: str
) -> None:
    actual = set(data.keys())
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append(f"missing keys {missing}")
        if extra:
            parts.append(f"unknown keys {extra}")
        raise ContractValidationError(f"{name} schema mismatch: {'; '.join(parts)}")


def _require_bool(value: Any, *, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ContractValidationError(
            f"{field_name} must be bool, got {type(value).__name__}"
        )
    return value


def _require_int(
    value: Any, *, field_name: str, min_value: int | None = None, max_value: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(
            f"{field_name} must be int (not bool), got {type(value).__name__}"
        )
    if min_value is not None and value < min_value:
        raise ContractValidationError(
            f"{field_name} must be >= {min_value}, got {value}"
        )
    if max_value is not None and value > max_value:
        raise ContractValidationError(
            f"{field_name} must be <= {max_value}, got {value}"
        )
    return value


def _require_finite_float(
    value: Any,
    *,
    field_name: str,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError(
            f"{field_name} must be a finite number (not bool), got {type(value).__name__}"
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ContractValidationError(f"{field_name} must be finite, got {value!r}")
    if min_value is not None and fval < min_value:
        raise ContractValidationError(
            f"{field_name} must be >= {min_value}, got {fval}"
        )
    if max_value is not None and fval > max_value:
        raise ContractValidationError(
            f"{field_name} must be <= {max_value}, got {fval}"
        )
    return fval


def _require_optional_finite_float(
    value: Any,
    *,
    field_name: str,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | None:
    if value is None:
        return None
    return _require_finite_float(
        value, field_name=field_name, min_value=min_value, max_value=max_value
    )


def _require_non_empty_str(
    value: Any, *, field_name: str, max_len: int = MAX_ID_LENGTH
) -> str:
    if not isinstance(value, str):
        raise ContractValidationError(
            f"{field_name} must be str, got {type(value).__name__}"
        )
    if not value.strip():
        raise ContractValidationError(f"{field_name} must be a non-empty string")
    if len(value) > max_len:
        raise ContractValidationError(
            f"{field_name} exceeds max length {max_len}"
        )
    return value


def _require_optional_non_empty_str(
    value: Any, *, field_name: str, max_len: int = MAX_ID_LENGTH
) -> str | None:
    if value is None:
        return None
    return _require_non_empty_str(value, field_name=field_name, max_len=max_len)


def _require_schema_version(value: Any) -> str:
    ver = _require_non_empty_str(value, field_name="schema_version")
    if ver != PROTOCOL_VERSION:
        raise ContractValidationError(
            f"unsupported schema_version {ver!r}; expected {PROTOCOL_VERSION!r}"
        )
    return ver


# ---------------------------------------------------------------------------
# Simulated monotonic clock
# ---------------------------------------------------------------------------


class MonotonicClock(Protocol):
    """Receiver-side monotonic clock interface (seconds)."""

    def now(self) -> float: ...


class SimClock:
    """Deterministic simulated monotonic clock. Never calls time.sleep."""

    def __init__(self, start_s: float = 0.0) -> None:
        self._now = _require_finite_float(
            start_s, field_name="start_s", min_value=0.0
        )

    def now(self) -> float:
        return self._now

    def advance(self, dt_s: float) -> float:
        step = _require_finite_float(dt_s, field_name="dt_s", min_value=0.0)
        self._now += step
        return self._now

    def set_time(self, t_s: float) -> float:
        target = _require_finite_float(t_s, field_name="t_s", min_value=0.0)
        if target < self._now:
            raise ContractValidationError(
                f"SimClock is monotonic: cannot set {target} < {self._now}"
            )
        self._now = target
        return self._now


# ---------------------------------------------------------------------------
# Motion limits configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MotionLimits:
    """Configured velocity and duration limits; hardware defaults to disabled."""

    min_vx_mps: float = -0.15
    max_vx_mps: float = 0.25
    max_wz_radps: float = 0.80
    min_duration_ms: int = 50
    max_duration_ms: int = 1000
    hardware_enabled: bool = False
    schema_version: str = PROTOCOL_VERSION

    _KEYS = frozenset(
        {
            "schema_version",
            "min_vx_mps",
            "max_vx_mps",
            "max_wz_radps",
            "min_duration_ms",
            "max_duration_ms",
            "hardware_enabled",
        }
    )

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        min_vx = _require_finite_float(self.min_vx_mps, field_name="min_vx_mps")
        max_vx = _require_finite_float(self.max_vx_mps, field_name="max_vx_mps")
        if min_vx > 0.0 or max_vx < 0.0 or min_vx > max_vx:
            raise ContractValidationError(
                f"invalid vx bounds: [{min_vx}, {max_vx}] must span 0.0"
            )
        max_wz = _require_finite_float(
            self.max_wz_radps, field_name="max_wz_radps", min_value=0.0
        )
        if max_wz <= 0.0:
            raise ContractValidationError("max_wz_radps must be > 0")
        min_d = _require_int(
            self.min_duration_ms, field_name="min_duration_ms", min_value=1
        )
        max_d = _require_int(
            self.max_duration_ms, field_name="max_duration_ms", min_value=min_d
        )
        _require_bool(self.hardware_enabled, field_name="hardware_enabled")
        object.__setattr__(self, "min_vx_mps", min_vx)
        object.__setattr__(self, "max_vx_mps", max_vx)
        object.__setattr__(self, "max_wz_radps", max_wz)
        object.__setattr__(self, "min_duration_ms", min_d)
        object.__setattr__(self, "max_duration_ms", max_d)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "min_vx_mps": self.min_vx_mps,
            "max_vx_mps": self.max_vx_mps,
            "max_wz_radps": self.max_wz_radps,
            "min_duration_ms": self.min_duration_ms,
            "max_duration_ms": self.max_duration_ms,
            "hardware_enabled": self.hardware_enabled,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionLimits:
        mapping = _require_mapping(data, name="MotionLimits")
        _require_exact_keys(mapping, cls._KEYS, name="MotionLimits")
        return cls(
            schema_version=mapping["schema_version"],
            min_vx_mps=mapping["min_vx_mps"],
            max_vx_mps=mapping["max_vx_mps"],
            max_wz_radps=mapping["max_wz_radps"],
            min_duration_ms=mapping["min_duration_ms"],
            max_duration_ms=mapping["max_duration_ms"],
            hardware_enabled=mapping["hardware_enabled"],
        )

    def to_json(self) -> str:
        return strict_json_dumps(self.to_dict())

    @classmethod
    def from_json(cls, raw: str) -> MotionLimits:
        return cls.from_dict(strict_json_loads(raw))


# ---------------------------------------------------------------------------
# Strict tool argument validation
# ---------------------------------------------------------------------------


def validate_tool_args(
    tool: str,
    args: Mapping[str, Any],
    *,
    limits: MotionLimits | None = None,
) -> dict[str, Any]:
    """Validate and canonicalize arguments for one of the 5 allowed tools."""
    if not isinstance(tool, str) or tool not in ALLOWED_TOOLS:
        raise ContractValidationError(
            f"unknown or forbidden tool {tool!r}; allowed: {sorted(ALLOWED_TOOLS)}"
        )
    mapping = _require_mapping(args, name=f"{tool}.args")
    _require_exact_keys(mapping, TOOL_ARG_WHITELIST[tool], name=f"{tool}.args")

    if tool in ("observe", "stop"):
        return {}

    if tool == "ground":
        return {
            "query": _require_non_empty_str(
                mapping["query"], field_name="query", max_len=MAX_QUERY_LENGTH
            ),
            "observation_id": _require_non_empty_str(
                mapping["observation_id"], field_name="observation_id"
            ),
        }

    if tool == "move":
        vx = _require_finite_float(mapping["vx"], field_name="vx")
        wz = _require_finite_float(mapping["wz"], field_name="wz")
        duration_ms = _require_int(
            mapping["duration_ms"], field_name="duration_ms", min_value=1
        )
        observation_id = _require_non_empty_str(
            mapping["observation_id"], field_name="observation_id"
        )
        if limits is not None:
            if not (limits.min_vx_mps <= vx <= limits.max_vx_mps):
                raise ContractValidationError(
                    f"vx={vx} out of bounds [{limits.min_vx_mps}, {limits.max_vx_mps}]"
                )
            if not (-limits.max_wz_radps <= wz <= limits.max_wz_radps):
                raise ContractValidationError(
                    f"wz={wz} out of bounds [{-limits.max_wz_radps}, {limits.max_wz_radps}]"
                )
            if not (limits.min_duration_ms <= duration_ms <= limits.max_duration_ms):
                raise ContractValidationError(
                    f"duration_ms={duration_ms} out of bounds "
                    f"[{limits.min_duration_ms}, {limits.max_duration_ms}]"
                )
        return {
            "vx": vx,
            "wz": wz,
            "duration_ms": duration_ms,
            "observation_id": observation_id,
        }

    if tool == "finish":
        outcome = _require_non_empty_str(mapping["outcome"], field_name="outcome")
        if outcome not in FINISH_OUTCOMES:
            raise ContractValidationError(
                f"invalid finish outcome {outcome!r}; allowed: {sorted(FINISH_OUTCOMES)}"
            )
        return {"outcome": outcome}

    raise ContractValidationError(f"unhandled tool: {tool!r}")


# ---------------------------------------------------------------------------
# Observation, ToolRequest, ReceiptResult, ToolReceipt
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """Planner-facing observation. Unknown values must be None, never 0.0."""

    episode_id: str
    observation_id: str
    capture_seq: int
    received_mono_s: float
    visible: bool
    bearing_x: float | None
    area_ratio: float | None
    confidence: float | None
    motion_state: str
    estimated_vx_mps: float | None = None
    estimated_wz_radps: float | None = None
    schema_version: str = PROTOCOL_VERSION

    _KEYS = frozenset(
        {
            "schema_version",
            "episode_id",
            "observation_id",
            "capture_seq",
            "received_mono_s",
            "visible",
            "bearing_x",
            "area_ratio",
            "confidence",
            "motion_state",
            "estimated_vx_mps",
            "estimated_wz_radps",
        }
    )

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_non_empty_str(self.episode_id, field_name="episode_id")
        _require_non_empty_str(self.observation_id, field_name="observation_id")
        _require_int(self.capture_seq, field_name="capture_seq", min_value=0)
        recv = _require_finite_float(
            self.received_mono_s, field_name="received_mono_s", min_value=0.0
        )
        vis = _require_bool(self.visible, field_name="visible")
        bearing = _require_optional_finite_float(
            self.bearing_x, field_name="bearing_x", min_value=-1.0, max_value=1.0
        )
        area = _require_optional_finite_float(
            self.area_ratio, field_name="area_ratio", min_value=0.0, max_value=1.0
        )
        conf = _require_optional_finite_float(
            self.confidence, field_name="confidence", min_value=0.0, max_value=1.0
        )
        if not vis:
            if bearing is not None or area is not None:
                raise ContractValidationError(
                    "when visible is False, bearing_x and area_ratio must be null "
                    "(never substitute 0.0 for unknown target state)"
                )
        else:
            if bearing is None or area is None:
                raise ContractValidationError(
                    "when visible is True, bearing_x and area_ratio must be provided"
                )
        mstate = _require_non_empty_str(self.motion_state, field_name="motion_state")
        if mstate not in MOTION_STATES:
            raise ContractValidationError(
                f"invalid motion_state {mstate!r}; allowed: {sorted(MOTION_STATES)}"
            )
        est_vx = _require_optional_finite_float(
            self.estimated_vx_mps, field_name="estimated_vx_mps"
        )
        est_wz = _require_optional_finite_float(
            self.estimated_wz_radps, field_name="estimated_wz_radps"
        )
        object.__setattr__(self, "received_mono_s", recv)
        object.__setattr__(self, "bearing_x", bearing)
        object.__setattr__(self, "area_ratio", area)
        object.__setattr__(self, "confidence", conf)
        object.__setattr__(self, "estimated_vx_mps", est_vx)
        object.__setattr__(self, "estimated_wz_radps", est_wz)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "observation_id": self.observation_id,
            "capture_seq": self.capture_seq,
            "received_mono_s": self.received_mono_s,
            "visible": self.visible,
            "bearing_x": self.bearing_x,
            "area_ratio": self.area_ratio,
            "confidence": self.confidence,
            "motion_state": self.motion_state,
            "estimated_vx_mps": self.estimated_vx_mps,
            "estimated_wz_radps": self.estimated_wz_radps,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Observation:
        mapping = _require_mapping(data, name="Observation")
        _require_exact_keys(mapping, cls._KEYS, name="Observation")
        return cls(
            schema_version=mapping["schema_version"],
            episode_id=mapping["episode_id"],
            observation_id=mapping["observation_id"],
            capture_seq=mapping["capture_seq"],
            received_mono_s=mapping["received_mono_s"],
            visible=mapping["visible"],
            bearing_x=mapping["bearing_x"],
            area_ratio=mapping["area_ratio"],
            confidence=mapping["confidence"],
            motion_state=mapping["motion_state"],
            estimated_vx_mps=mapping["estimated_vx_mps"],
            estimated_wz_radps=mapping["estimated_wz_radps"],
        )

    def to_json(self) -> str:
        return strict_json_dumps(self.to_dict())

    @classmethod
    def from_json(cls, raw: str) -> Observation:
        return cls.from_dict(strict_json_loads(raw))


@dataclass(frozen=True)
class ToolRequest:
    """Versioned external tool invocation request."""

    episode_id: str
    action_id: str
    seq: int
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    schema_version: str = PROTOCOL_VERSION

    _KEYS = frozenset(
        {"schema_version", "episode_id", "action_id", "seq", "tool", "args"}
    )

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_non_empty_str(self.episode_id, field_name="episode_id")
        _require_non_empty_str(self.action_id, field_name="action_id")
        _require_int(self.seq, field_name="seq", min_value=1)
        canonical_args = validate_tool_args(self.tool, self.args)
        object.__setattr__(self, "args", canonical_args)

    def fingerprint(self) -> str:
        """Canonical JSON fingerprint for idempotency / conflict detection."""
        return strict_json_dumps(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "action_id": self.action_id,
            "seq": self.seq,
            "tool": self.tool,
            "args": deepcopy(self.args),
        }

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, limits: MotionLimits | None = None
    ) -> ToolRequest:
        mapping = _require_mapping(data, name="ToolRequest")
        _require_exact_keys(mapping, cls._KEYS, name="ToolRequest")
        req = cls(
            schema_version=mapping["schema_version"],
            episode_id=mapping["episode_id"],
            action_id=mapping["action_id"],
            seq=mapping["seq"],
            tool=mapping["tool"],
            args=mapping["args"],
        )
        if limits is not None:
            validate_tool_args(req.tool, req.args, limits=limits)
        return req

    def to_json(self) -> str:
        return strict_json_dumps(self.to_dict())

    @classmethod
    def from_json(
        cls, raw: str, *, limits: MotionLimits | None = None
    ) -> ToolRequest:
        return cls.from_dict(strict_json_loads(raw), limits=limits)


@dataclass(frozen=True)
class ReceiptResult:
    """Authoritative result block inside a ToolReceipt."""

    status: str
    error: str | None
    motion_attempted: bool
    observation_id: str | None
    elapsed_s: float
    data: dict[str, Any] = field(default_factory=dict)

    _KEYS = frozenset(
        {
            "status",
            "error",
            "motion_attempted",
            "observation_id",
            "elapsed_s",
            "data",
        }
    )

    def __post_init__(self) -> None:
        st = _require_non_empty_str(self.status, field_name="result.status")
        if st not in RECEIPT_STATUSES:
            raise ContractValidationError(
                f"invalid result.status {st!r}; allowed: {sorted(RECEIPT_STATUSES)}"
            )
        err = _require_optional_non_empty_str(
            self.error, field_name="result.error", max_len=1000
        )
        if st == "completed" and err is not None:
            raise ContractValidationError(
                "completed receipt must have result.error=None"
            )
        if st == "rejected" and err is None:
            raise ContractValidationError(
                "rejected receipt must provide a non-empty result.error"
            )
        ma = _require_bool(self.motion_attempted, field_name="result.motion_attempted")
        if st == "rejected" and ma:
            raise ContractValidationError(
                "rejected receipt must have motion_attempted=False"
            )
        obs_id = _require_optional_non_empty_str(
            self.observation_id, field_name="result.observation_id"
        )
        elapsed = _require_finite_float(
            self.elapsed_s, field_name="result.elapsed_s", min_value=0.0
        )
        if not isinstance(self.data, Mapping):
            raise ContractValidationError("result.data must be a mapping")
        data_copy = deepcopy(dict(self.data))
        _validate_json_value(data_copy, path="result.data")
        object.__setattr__(self, "error", err)
        object.__setattr__(self, "observation_id", obs_id)
        object.__setattr__(self, "elapsed_s", elapsed)
        object.__setattr__(self, "data", data_copy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "error": self.error,
            "motion_attempted": self.motion_attempted,
            "observation_id": self.observation_id,
            "elapsed_s": self.elapsed_s,
            "data": deepcopy(self.data),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReceiptResult:
        mapping = _require_mapping(data, name="ReceiptResult")
        _require_exact_keys(mapping, cls._KEYS, name="ReceiptResult")
        return cls(
            status=mapping["status"],
            error=mapping["error"],
            motion_attempted=mapping["motion_attempted"],
            observation_id=mapping["observation_id"],
            elapsed_s=mapping["elapsed_s"],
            data=mapping["data"],
        )


@dataclass(frozen=True)
class ToolReceipt:
    """Versioned structured receipt returned for every tool request."""

    episode_id: str
    action_id: str
    seq: int
    tool: str
    result: ReceiptResult
    state: dict[str, Any]
    execution_uncertain: bool
    replayed: bool = False
    schema_version: str = PROTOCOL_VERSION

    _KEYS = frozenset(
        {
            "schema_version",
            "episode_id",
            "action_id",
            "seq",
            "tool",
            "result",
            "state",
            "execution_uncertain",
            "replayed",
        }
    )

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        _require_non_empty_str(self.episode_id, field_name="episode_id")
        _require_non_empty_str(self.action_id, field_name="action_id")
        _require_int(self.seq, field_name="seq", min_value=0)
        _require_non_empty_str(self.tool, field_name="tool")
        if not isinstance(self.result, ReceiptResult):
            raise ContractValidationError("result must be a ReceiptResult")
        if not isinstance(self.state, Mapping):
            raise ContractValidationError("state must be a mapping")
        state_copy = deepcopy(dict(self.state))
        _validate_json_value(state_copy, path="state")
        uncertain = _require_bool(
            self.execution_uncertain, field_name="execution_uncertain"
        )
        if self.result.status == "unknown" and not uncertain:
            raise ContractValidationError(
                "unknown receipt status requires execution_uncertain=True"
            )
        _require_bool(self.replayed, field_name="replayed")
        object.__setattr__(self, "state", state_copy)

    @property
    def status(self) -> str:
        return self.result.status

    @property
    def error(self) -> str | None:
        return self.result.error

    @property
    def motion_attempted(self) -> bool:
        return self.result.motion_attempted

    @property
    def observation_id(self) -> str | None:
        return self.result.observation_id

    @property
    def elapsed_s(self) -> float:
        return self.result.elapsed_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "action_id": self.action_id,
            "seq": self.seq,
            "tool": self.tool,
            "result": self.result.to_dict(),
            "state": deepcopy(self.state),
            "execution_uncertain": self.execution_uncertain,
            "replayed": self.replayed,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolReceipt:
        mapping = _require_mapping(data, name="ToolReceipt")
        _require_exact_keys(mapping, cls._KEYS, name="ToolReceipt")
        return cls(
            schema_version=mapping["schema_version"],
            episode_id=mapping["episode_id"],
            action_id=mapping["action_id"],
            seq=mapping["seq"],
            tool=mapping["tool"],
            result=ReceiptResult.from_dict(mapping["result"]),
            state=mapping["state"],
            execution_uncertain=mapping["execution_uncertain"],
            replayed=mapping["replayed"],
        )

    def to_json(self) -> str:
        return strict_json_dumps(self.to_dict())

    @classmethod
    def from_json(cls, raw: str) -> ToolReceipt:
        return cls.from_dict(strict_json_loads(raw))


@dataclass(frozen=True)
class JudgeVerdict:
    """Independent judge evaluation record. Never injected into planner state."""

    satisfied: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_bool(self.satisfied, field_name="satisfied")
        _require_non_empty_str(self.reason, field_name="reason", max_len=500)
        if not isinstance(self.details, Mapping):
            raise ContractValidationError("details must be a mapping")
        copy_details = deepcopy(dict(self.details))
        _validate_json_value(copy_details, path="JudgeVerdict.details")
        object.__setattr__(self, "details", copy_details)


# ---------------------------------------------------------------------------
# Canonical 1 valid + 3 invalid protocol examples
# ---------------------------------------------------------------------------


def build_protocol_examples() -> dict[str, Any]:
    """Return 1 valid and 3 invalid ToolRequest examples for contract auditing."""
    valid_move = ToolRequest(
        episode_id="ep-demo-001",
        action_id="act-002",
        seq=2,
        tool="move",
        args={
            "vx": 0.12,
            "wz": -0.20,
            "duration_ms": 300,
            "observation_id": "obs-001",
        },
    ).to_dict()

    invalid_bool_as_number = {
        "schema_version": PROTOCOL_VERSION,
        "episode_id": "ep-demo-001",
        "action_id": "act-bad-1",
        "seq": 3,
        "tool": "move",
        "args": {
            "vx": True,
            "wz": 0.0,
            "duration_ms": 200,
            "observation_id": "obs-001",
        },
    }

    invalid_extra_forbidden_key = {
        "schema_version": PROTOCOL_VERSION,
        "episode_id": "ep-demo-001",
        "action_id": "act-bad-2",
        "seq": 4,
        "tool": "move",
        "args": {
            "vx": 0.10,
            "vy": 0.05,
            "wz": 0.0,
            "duration_ms": 200,
            "observation_id": "obs-001",
        },
    }

    invalid_non_finite_raw_json = (
        '{"action_id":"act-bad-3","args":{"duration_ms":200,'
        '"observation_id":"obs-001","vx":0.1,"wz":NaN},'
        '"episode_id":"ep-demo-001","schema_version":"duckagent.v1",'
        '"seq":5,"tool":"move"}'
    )

    return {
        "schema_version": PROTOCOL_VERSION,
        "valid": [
            {
                "name": "valid_move_request",
                "description": "In-bounds move request bound to an active observation_id.",
                "payload": valid_move,
            }
        ],
        "invalid": [
            {
                "name": "invalid_bool_as_number",
                "description": "Rejects bool (True) masquerading as numeric vx.",
                "expected_error_substring": "not bool",
                "payload": invalid_bool_as_number,
            },
            {
                "name": "invalid_extra_key_vy",
                "description": "Rejects undeclared extra key vy in move args.",
                "expected_error_substring": "unknown keys",
                "payload": invalid_extra_forbidden_key,
            },
            {
                "name": "invalid_non_finite_nan_json",
                "description": "Rejects non-finite NaN constant during strict JSON load.",
                "expected_error_substring": "non-finite",
                "raw_json": invalid_non_finite_raw_json,
            },
        ],
    }
