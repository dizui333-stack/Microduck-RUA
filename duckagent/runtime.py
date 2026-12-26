"""Tool execution runtime with idempotency, monotonic seq, budget, and safety guards."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Protocol

from duckagent.contracts import (
    ALLOWED_TOOLS,
    PROTOCOL_VERSION,
    RECEIPT_STATUSES,
    ContractValidationError,
    JudgeVerdict,
    MonotonicClock,
    MotionLimits,
    Observation,
    ReceiptResult,
    SimClock,
    ToolReceipt,
    ToolRequest,
    strict_json_loads,
    validate_tool_args,
)


@dataclass(frozen=True)
class RuntimeConfig:
    """Configuration for ToolRuntime."""

    motion_limits: MotionLimits = field(default_factory=MotionLimits)
    max_obs_age_s: float = 0.5
    tool_budget: int | None = 50

    def __post_init__(self) -> None:
        if not isinstance(self.motion_limits, MotionLimits):
            raise ContractValidationError("motion_limits must be a MotionLimits instance")
        if (
            isinstance(self.max_obs_age_s, bool)
            or not isinstance(self.max_obs_age_s, (int, float))
            or not math.isfinite(self.max_obs_age_s)
            or self.max_obs_age_s <= 0.0
        ):
            raise ContractValidationError("max_obs_age_s must be a finite float > 0")
        object.__setattr__(self, "max_obs_age_s", float(self.max_obs_age_s))
        if self.tool_budget is not None:
            if isinstance(self.tool_budget, bool) or not isinstance(self.tool_budget, int):
                raise ContractValidationError("tool_budget must be int (not bool) or None")
            if self.tool_budget < 0:
                raise ContractValidationError("tool_budget must be >= 0")


@dataclass(frozen=True)
class BackendOutcome:
    """Structured result returned by an injectable RobotBackend."""

    status: str
    observation: Observation | None = None
    error: str | None = None
    motion_attempted: bool = False
    execution_uncertain: bool = False
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in RECEIPT_STATUSES:
            raise ContractValidationError(
                f"invalid backend status {self.status!r}; allowed: {sorted(RECEIPT_STATUSES)}"
            )
        if self.observation is not None and not isinstance(self.observation, Observation):
            raise ContractValidationError("observation must be Observation or None")
        if not isinstance(self.motion_attempted, bool):
            raise ContractValidationError("motion_attempted must be bool")
        if not isinstance(self.execution_uncertain, bool):
            raise ContractValidationError("execution_uncertain must be bool")
        if self.status == "unknown" and not self.execution_uncertain:
            object.__setattr__(self, "execution_uncertain", True)
        object.__setattr__(self, "data", deepcopy(dict(self.data)))


class RobotBackend(Protocol):
    """Injectable backend interface (fake, synthetic, MuJoCo, or future hardware)."""

    @property
    def is_hardware(self) -> bool: ...

    def observe(self, episode_id: str) -> BackendOutcome: ...

    def ground(
        self, episode_id: str, query: str, observation_id: str
    ) -> BackendOutcome: ...

    def move(
        self,
        episode_id: str,
        vx: float,
        wz: float,
        duration_ms: int,
        observation_id: str,
    ) -> BackendOutcome: ...

    def stop(self, episode_id: str) -> BackendOutcome: ...

    def reset_uncertain(self, episode_id: str) -> BackendOutcome: ...


class JudgeProtocol(Protocol):
    """Independent read-only task judge. Planner/finish cannot mutate it."""

    def evaluate(self, episode_id: str) -> JudgeVerdict: ...


class FailClosedJudge:
    """Default judge when none is attached: rejects success claims."""

    def evaluate(self, episode_id: str) -> JudgeVerdict:
        del episode_id
        return JudgeVerdict(
            satisfied=False,
            reason="no_independent_judge_configured",
        )


def _safe_meta_str(mapping: Mapping[str, Any], key: str, default: str) -> str:
    val = mapping.get(key)
    if isinstance(val, str) and val.strip() and len(val) <= 128:
        return val
    return default


def _safe_meta_seq(mapping: Mapping[str, Any]) -> int:
    val = mapping.get("seq")
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return 0


def _clone_receipt(receipt: ToolReceipt, *, replayed: bool) -> ToolReceipt:
    """Return a deeply isolated ToolReceipt copy so callers cannot pollute caches."""
    return ToolReceipt(
        schema_version=receipt.schema_version,
        episode_id=receipt.episode_id,
        action_id=receipt.action_id,
        seq=receipt.seq,
        tool=receipt.tool,
        result=ReceiptResult(
            status=receipt.result.status,
            error=receipt.result.error,
            motion_attempted=receipt.result.motion_attempted,
            observation_id=receipt.result.observation_id,
            elapsed_s=receipt.result.elapsed_s,
            data=deepcopy(receipt.result.data),
        ),
        state=deepcopy(receipt.state),
        execution_uncertain=receipt.execution_uncertain,
        replayed=replayed,
    )


class ToolRuntime:
    """Narrow-protocol executor enforcing validation, idempotency, seq, and safety."""

    def __init__(
        self,
        backend: RobotBackend,
        *,
        clock: MonotonicClock | None = None,
        judge: JudgeProtocol | None = None,
        config: RuntimeConfig | None = None,
    ) -> None:
        self.backend = backend
        self.clock: MonotonicClock = clock if clock is not None else SimClock(0.0)
        self.judge: JudgeProtocol = judge if judge is not None else FailClosedJudge()
        self.config: RuntimeConfig = config if config is not None else RuntimeConfig()

        self._episode_id: str | None = None
        self._last_seq: int = 0
        self._budget_used: int = 0
        self._latest_observation: Observation | None = None
        self._last_capture_seq: int = -1
        self._last_obs_mono_s: float = -1.0
        self._capture_seq_origin_mono_s: dict[int, float] = {}
        self._obs_id_origin_mono_s: dict[str, float] = {}
        self._obs_id_capture_seq: dict[str, int] = {}
        self._execution_uncertain: bool = False
        self._obs_acquired_after_uncertain: bool = False
        self._uncertain_since_capture_seq: int = -1
        self._uncertain_since_mono_s: float = -1.0
        self._pre_uncertain_obs_ids: set[str] = set()
        self._terminated: bool = False
        self._stop_reason: str | None = None
        self._preemption_count: int = 0
        self._idempotency: dict[str, tuple[str, ToolReceipt]] = {}
        self._last_internal_judge_error: str | None = None

    # ------------------------------------------------------------------
    # Public read-only properties
    # ------------------------------------------------------------------

    @property
    def episode_id(self) -> str | None:
        return self._episode_id

    @property
    def last_seq(self) -> int:
        return self._last_seq

    @property
    def budget_used(self) -> int:
        return self._budget_used

    @property
    def execution_uncertain(self) -> bool:
        return self._execution_uncertain

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    @property
    def latest_observation(self) -> Observation | None:
        return self._latest_observation

    @property
    def preemption_count(self) -> int:
        return self._preemption_count

    @property
    def last_internal_judge_error(self) -> str | None:
        """Host-only diagnostic for judge failures; never exposed to planner."""
        return self._last_internal_judge_error

    # ------------------------------------------------------------------
    # Episode lifecycle & explicit uncertainty reset
    # ------------------------------------------------------------------

    def start_episode(self, episode_id: str) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ContractValidationError("episode_id must be a non-empty string")
        self._episode_id = episode_id
        self._last_seq = 0
        self._budget_used = 0
        self._latest_observation = None
        self._last_capture_seq = -1
        self._last_obs_mono_s = -1.0
        self._capture_seq_origin_mono_s.clear()
        self._obs_id_origin_mono_s.clear()
        self._obs_id_capture_seq.clear()
        self._execution_uncertain = False
        self._obs_acquired_after_uncertain = False
        self._uncertain_since_capture_seq = -1
        self._uncertain_since_mono_s = -1.0
        self._pre_uncertain_obs_ids.clear()
        self._terminated = False
        self._stop_reason = None
        self._preemption_count = 0
        self._idempotency.clear()
        self._last_internal_judge_error = None

    def explicit_reset(self, episode_id: str) -> Observation:
        """Explicitly clear execution uncertainty after acquiring fresh state."""
        if self._episode_id is None or episode_id != self._episode_id:
            raise ContractValidationError(
                f"episode_mismatch: active={self._episode_id!r}, got={episode_id!r}"
            )
        if not self._execution_uncertain:
            if self._latest_observation is None:
                raise RuntimeError("no active observation available")
            return self._latest_observation

        obs = self._latest_observation
        if not self._obs_acquired_after_uncertain or obs is None:
            raise RuntimeError(
                "must acquire a strictly newer observation via observe() before explicit_reset"
            )
        if not self._is_recovery_observation(obs):
            raise RuntimeError(
                "recovery observation does not strictly advance past uncertainty watermark"
            )
        age_err = self._check_observation_freshness(obs)
        if age_err is not None:
            raise RuntimeError(f"recovery observation is not fresh: {age_err}")

        outcome = self.backend.reset_uncertain(episode_id)
        if not isinstance(outcome, BackendOutcome):
            raise RuntimeError("backend reset_uncertain must return BackendOutcome")
        if outcome.status != "completed" or outcome.execution_uncertain:
            raise RuntimeError(
                f"backend reset_uncertain failed: {outcome.error or outcome.status}"
            )
        if outcome.observation is not None:
            self._validate_backend_observation(outcome.observation, episode_id)
            if not self._is_recovery_observation(outcome.observation):
                raise RuntimeError(
                    "backend reset_uncertain returned stale observation"
                )
            reset_age_err = self._check_observation_freshness(outcome.observation)
            if reset_age_err is not None:
                raise RuntimeError(
                    f"backend reset_uncertain returned expired observation: {reset_age_err}"
                )
            self._accept_observation(outcome.observation)

        self._execution_uncertain = False
        self._obs_acquired_after_uncertain = False
        self._uncertain_since_capture_seq = -1
        self._uncertain_since_mono_s = -1.0
        self._pre_uncertain_obs_ids.clear()
        assert self._latest_observation is not None
        return self._latest_observation

    # ------------------------------------------------------------------
    # Execution entry point
    # ------------------------------------------------------------------

    def execute(self, request: ToolRequest | Mapping[str, Any] | str) -> ToolReceipt:
        """Validate and execute one tool request, returning a structured ToolReceipt."""
        req, parse_rejection = self._coerce_request(request)
        if parse_rejection is not None:
            return parse_rejection
        assert req is not None

        if self._episode_id is None:
            self.start_episode(req.episode_id)
        elif req.episode_id != self._episode_id:
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool=req.tool,
                status="rejected",
                error=f"episode_mismatch: active episode is {self._episode_id!r}",
                motion_attempted=False,
                observation_id=self._current_obs_id(),
                elapsed_s=0.0,
            )

        # Idempotency & action_id conflict check on normalized snapshot
        fp = req.fingerprint()
        cached = self._idempotency.get(req.action_id)
        if cached is not None:
            stored_fp, stored_receipt = cached
            if stored_fp == fp:
                return _clone_receipt(stored_receipt, replayed=True)
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool=req.tool,
                status="rejected",
                error=(
                    f"action_id_conflict: action_id {req.action_id!r} already "
                    "recorded with different request content"
                ),
                motion_attempted=False,
                observation_id=self._current_obs_id(),
                elapsed_s=0.0,
            )

        # Monotonic seq check (stale sequence numbers never take effect)
        if req.seq <= self._last_seq:
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool=req.tool,
                status="rejected",
                error=f"stale_seq: seq {req.seq} <= last_seq {self._last_seq}",
                motion_attempted=False,
                observation_id=self._current_obs_id(),
                elapsed_s=0.0,
            )

        # Preconditions that apply to fresh, well-formed, in-order requests
        pre_err = self._check_preconditions(req)
        if pre_err is not None:
            self._last_seq = req.seq
            receipt = self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool=req.tool,
                status="rejected",
                error=pre_err,
                motion_attempted=False,
                observation_id=self._current_obs_id(),
                elapsed_s=0.0,
            )
            self._store_idempotency(req.action_id, fp, receipt)
            return _clone_receipt(receipt, replayed=False)

        # Admit request: advance sequence, charge budget for non-stop tools
        self._last_seq = req.seq
        if req.tool != "stop":
            self._budget_used += 1

        t0 = self.clock.now()
        receipt = self._dispatch(req, t0)
        self._store_idempotency(req.action_id, fp, receipt)
        return _clone_receipt(receipt, replayed=False)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _store_idempotency(
        self, action_id: str, fingerprint: str, receipt: ToolReceipt
    ) -> None:
        self._idempotency[action_id] = (
            fingerprint,
            _clone_receipt(receipt, replayed=False),
        )

    def _coerce_request(
        self, request: ToolRequest | Mapping[str, Any] | str
    ) -> tuple[ToolRequest | None, ToolReceipt | None]:
        raw_mapping: Mapping[str, Any] | None = None
        try:
            if isinstance(request, ToolRequest):
                # Re-validate ToolRequest instances completely in case internal
                # mutable args dict was modified after construction.
                raw_mapping = {
                    "schema_version": request.schema_version,
                    "episode_id": request.episode_id,
                    "action_id": request.action_id,
                    "seq": request.seq,
                    "tool": request.tool,
                    "args": deepcopy(request.args),
                }
            elif isinstance(request, str):
                parsed = strict_json_loads(request)
                if not isinstance(parsed, Mapping):
                    raise ContractValidationError("request JSON must decode to an object")
                raw_mapping = parsed
            elif isinstance(request, Mapping):
                raw_mapping = deepcopy(dict(request))
            else:
                raise ContractValidationError(
                    f"unsupported request type {type(request).__name__}"
                )
            req = ToolRequest.from_dict(raw_mapping)
            return req, None
        except (ContractValidationError, TypeError, ValueError) as exc:
            ep = (
                _safe_meta_str(raw_mapping, "episode_id", self._episode_id or "unknown")
                if raw_mapping is not None
                else (self._episode_id or "unknown")
            )
            aid = (
                _safe_meta_str(raw_mapping, "action_id", "invalid")
                if raw_mapping is not None
                else "invalid"
            )
            seq = _safe_meta_seq(raw_mapping) if raw_mapping is not None else 0
            tool_name = (
                _safe_meta_str(raw_mapping, "tool", "unknown")
                if raw_mapping is not None
                else "unknown"
            )
            rejection = self._build_receipt(
                episode_id=ep,
                action_id=aid,
                seq=seq,
                tool=tool_name,
                status="rejected",
                error=f"validation_error: {exc}",
                motion_attempted=False,
                observation_id=self._current_obs_id(),
                elapsed_s=0.0,
            )
            return None, rejection

    def _check_preconditions(self, req: ToolRequest) -> str | None:
        if req.tool == "stop":
            # stop() always preempts and is independent of budget and uncertainty.
            return None

        if self._terminated:
            return f"episode_already_terminated: stop_reason={self._stop_reason}"

        if (
            self.config.tool_budget is not None
            and self._budget_used >= self.config.tool_budget
        ):
            return (
                f"tool_budget_exhausted: used {self._budget_used}/"
                f"{self.config.tool_budget}"
            )

        if req.tool == "move":
            if self._execution_uncertain:
                return (
                    "execution_uncertain: acquire fresh observation and call "
                    "explicit_reset before issuing new motion"
                )
            try:
                validate_tool_args("move", req.args, limits=self.config.motion_limits)
            except ContractValidationError as exc:
                return f"motion_limit_violation: {exc}"
            if self.backend.is_hardware and not self.config.motion_limits.hardware_enabled:
                return "hardware_motion_disabled: hardware_enabled is False"
            frame_err = self._check_active_frame(req.args["observation_id"])
            if frame_err is not None:
                return frame_err

        elif req.tool == "ground":
            frame_err = self._check_active_frame(req.args["observation_id"])
            if frame_err is not None:
                return frame_err

        elif req.tool == "finish":
            if req.args["outcome"] == "success" and self._execution_uncertain:
                return (
                    "execution_uncertain: cannot confirm finish(success) while "
                    "execution state is unknown"
                )

        return None

    def _effective_obs_origin_mono_s(self, obs: Observation) -> float:
        """Return original capture reception time so cached frames cannot refresh TTL."""
        origin = obs.received_mono_s
        seq_origin = self._capture_seq_origin_mono_s.get(obs.capture_seq)
        if seq_origin is not None and seq_origin < origin:
            origin = seq_origin
        id_origin = self._obs_id_origin_mono_s.get(obs.observation_id)
        if id_origin is not None and id_origin < origin:
            origin = id_origin
        return origin

    def _check_observation_freshness(self, obs: Observation) -> str | None:
        origin_s = self._effective_obs_origin_mono_s(obs)
        age_s = self.clock.now() - origin_s
        if age_s < 0.0:
            return (
                f"invalid_observation_timestamp: received_mono_s "
                f"{origin_s} exceeds clock {self.clock.now()}"
            )
        if age_s > self.config.max_obs_age_s:
            return (
                f"observation_expired: age {age_s:.4f}s > "
                f"max_obs_age_s {self.config.max_obs_age_s:.4f}s"
            )
        return None

    def _check_active_frame(self, observation_id: str) -> str | None:
        obs = self._latest_observation
        if obs is None:
            return "no_active_observation: call observe() before frame-bound tool"
        if observation_id != obs.observation_id:
            return (
                f"wrong_or_stale_observation_id: got {observation_id!r}, "
                f"active is {obs.observation_id!r}"
            )
        return self._check_observation_freshness(obs)

    def _is_recovery_observation(self, obs: Observation) -> bool:
        """Return True iff obs strictly advances past the uncertainty watermark."""
        if obs.capture_seq <= self._uncertain_since_capture_seq:
            return False
        if obs.observation_id in self._pre_uncertain_obs_ids:
            return False
        origin_s = self._effective_obs_origin_mono_s(obs)
        if origin_s < self._uncertain_since_mono_s:
            return False
        return True

    def _dispatch(self, req: ToolRequest, t0: float) -> ToolReceipt:
        if req.tool == "finish":
            return self._execute_finish(req, t0)
        if req.tool == "observe":
            return self._execute_observe(req, t0)
        if req.tool == "ground":
            return self._execute_ground(req, t0)
        if req.tool == "move":
            return self._execute_move(req, t0)
        if req.tool == "stop":
            return self._execute_stop(req, t0)
        raise AssertionError(f"unexpected tool {req.tool!r}")  # pragma: no cover

    def _execute_finish(self, req: ToolRequest, t0: float) -> ToolReceipt:
        outcome = req.args["outcome"]
        elapsed_s = self._elapsed(t0)
        if outcome == "success":
            try:
                verdict = self.judge.evaluate(req.episode_id)
                if not isinstance(verdict, JudgeVerdict):
                    raise TypeError("judge.evaluate must return JudgeVerdict")
            except Exception as exc:
                # Isolate raw exception / ground-truth diagnostics from planner receipt.
                self._last_internal_judge_error = f"{type(exc).__name__}: {exc}"
                return self._build_receipt(
                    episode_id=req.episode_id,
                    action_id=req.action_id,
                    seq=req.seq,
                    tool="finish",
                    status="rejected",
                    error="judge_error: independent judge evaluation unavailable",
                    motion_attempted=False,
                    observation_id=self._current_obs_id(),
                    elapsed_s=self._elapsed(t0),
                    data={"finish_requested": "success", "accepted": False},
                )
            if not verdict.satisfied:
                # Never expose judge ground-truth details to planner state/receipt.
                return self._build_receipt(
                    episode_id=req.episode_id,
                    action_id=req.action_id,
                    seq=req.seq,
                    tool="finish",
                    status="rejected",
                    error="finish_rejected: independent judge criteria not satisfied",
                    motion_attempted=False,
                    observation_id=self._current_obs_id(),
                    elapsed_s=self._elapsed(t0),
                    data={"finish_requested": "success", "accepted": False},
                )
            self._terminated = True
            self._stop_reason = "finish_success"
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool="finish",
                status="completed",
                error=None,
                motion_attempted=False,
                observation_id=self._current_obs_id(),
                elapsed_s=self._elapsed(t0),
                data={
                    "finish_requested": "success",
                    "accepted": True,
                    "stop_reason": self._stop_reason,
                },
            )

        # Non-success termination (lost / stuck / abort): never mutates judge.
        self._terminated = True
        self._stop_reason = f"finish_{outcome}"
        return self._build_receipt(
            episode_id=req.episode_id,
            action_id=req.action_id,
            seq=req.seq,
            tool="finish",
            status="completed",
            error=None,
            motion_attempted=False,
            observation_id=self._current_obs_id(),
            elapsed_s=elapsed_s,
            data={
                "finish_requested": outcome,
                "accepted": True,
                "stop_reason": self._stop_reason,
            },
        )

    def _execute_observe(self, req: ToolRequest, t0: float) -> ToolReceipt:
        try:
            outcome = self.backend.observe(req.episode_id)
            if not isinstance(outcome, BackendOutcome):
                raise TypeError("backend.observe must return BackendOutcome")
            if outcome.status == "completed":
                if outcome.observation is None:
                    raise ContractValidationError(
                        "completed observe() must return an Observation"
                    )
                self._validate_backend_observation(outcome.observation, req.episode_id)
        except Exception as exc:
            self._enter_uncertain()
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool="observe",
                status="unknown",
                error=f"backend_observe_error: {type(exc).__name__}: {exc}",
                motion_attempted=False,
                observation_id=self._current_obs_id(),
                elapsed_s=self._elapsed(t0),
                execution_uncertain=True,
            )

        if outcome.status in ("unknown", "timeout") or outcome.execution_uncertain:
            self._enter_uncertain()
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool="observe",
                status=outcome.status,
                error=outcome.error or f"observe_{outcome.status}",
                motion_attempted=False,
                observation_id=self._current_obs_id(),
                elapsed_s=self._elapsed(t0),
                data=outcome.data,
                execution_uncertain=True,
            )

        if outcome.status == "completed":
            assert outcome.observation is not None
            if self._execution_uncertain:
                if self._is_recovery_observation(outcome.observation):
                    self._accept_observation(outcome.observation)
                    self._obs_acquired_after_uncertain = True
                else:
                    # Stale/duplicate observation during uncertainty cannot satisfy recovery.
                    self._record_obs_origin(outcome.observation)
            else:
                self._accept_observation(outcome.observation)

        return self._build_receipt(
            episode_id=req.episode_id,
            action_id=req.action_id,
            seq=req.seq,
            tool="observe",
            status=outcome.status,
            error=outcome.error,
            motion_attempted=False,
            observation_id=self._current_obs_id(),
            elapsed_s=self._elapsed(t0),
            data=outcome.data,
            execution_uncertain=self._execution_uncertain,
        )

    def _execute_ground(self, req: ToolRequest, t0: float) -> ToolReceipt:
        obs_id = req.args["observation_id"]
        try:
            outcome = self.backend.ground(req.episode_id, req.args["query"], obs_id)
            if not isinstance(outcome, BackendOutcome):
                raise TypeError("backend.ground must return BackendOutcome")
            if outcome.observation is not None:
                self._validate_backend_observation(outcome.observation, req.episode_id)
        except Exception as exc:
            self._enter_uncertain()
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool="ground",
                status="unknown",
                error=f"backend_ground_error: {type(exc).__name__}: {exc}",
                motion_attempted=False,
                observation_id=obs_id,
                elapsed_s=self._elapsed(t0),
                execution_uncertain=True,
            )

        if outcome.status in ("unknown", "timeout") or outcome.execution_uncertain:
            self._enter_uncertain()
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool="ground",
                status=outcome.status,
                error=outcome.error or f"ground_{outcome.status}",
                motion_attempted=False,
                observation_id=obs_id,
                elapsed_s=self._elapsed(t0),
                data=outcome.data,
                execution_uncertain=True,
            )

        return self._build_receipt(
            episode_id=req.episode_id,
            action_id=req.action_id,
            seq=req.seq,
            tool="ground",
            status=outcome.status,
            error=outcome.error,
            motion_attempted=False,
            observation_id=obs_id,
            elapsed_s=self._elapsed(t0),
            data=outcome.data,
            execution_uncertain=self._execution_uncertain,
        )

    def _execute_move(self, req: ToolRequest, t0: float) -> ToolReceipt:
        obs_id = req.args["observation_id"]
        try:
            outcome = self.backend.move(
                req.episode_id,
                req.args["vx"],
                req.args["wz"],
                req.args["duration_ms"],
                obs_id,
            )
            if not isinstance(outcome, BackendOutcome):
                raise TypeError("backend.move must return BackendOutcome")
            if outcome.observation is not None:
                self._validate_backend_observation(outcome.observation, req.episode_id)
        except Exception as exc:
            self._enter_uncertain()
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool="move",
                status="unknown",
                error=f"backend_move_error: {type(exc).__name__}: {exc}",
                motion_attempted=True,
                observation_id=obs_id,
                elapsed_s=self._elapsed(t0),
                execution_uncertain=True,
            )

        if outcome.status in ("unknown", "timeout") or outcome.execution_uncertain:
            # Timeout or unknown leaves physical state unconfirmed:
            # invalidate active observation and block further motion until reset.
            self._enter_uncertain()
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool="move",
                status=outcome.status,
                error=outcome.error or f"move_{outcome.status}",
                motion_attempted=outcome.motion_attempted or outcome.status != "rejected",
                observation_id=obs_id,
                elapsed_s=self._elapsed(t0),
                data=outcome.data,
                execution_uncertain=True,
            )

        if outcome.status == "rejected":
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool="move",
                status="rejected",
                error=outcome.error or "backend_rejected_move",
                motion_attempted=False,
                observation_id=self._current_obs_id(),
                elapsed_s=self._elapsed(t0),
                data=outcome.data,
                execution_uncertain=self._execution_uncertain,
            )

        # Completed or interrupted: advance observation if backend supplied a fresh one;
        # otherwise clear it so stale pre-motion observation cannot be reused.
        if outcome.observation is not None and outcome.observation.observation_id != obs_id:
            self._accept_observation(outcome.observation)
        else:
            self._latest_observation = None

        return self._build_receipt(
            episode_id=req.episode_id,
            action_id=req.action_id,
            seq=req.seq,
            tool="move",
            status=outcome.status,
            error=outcome.error,
            motion_attempted=outcome.motion_attempted,
            observation_id=self._current_obs_id() or obs_id,
            elapsed_s=self._elapsed(t0),
            data=outcome.data,
            execution_uncertain=self._execution_uncertain,
        )

    def _execute_stop(self, req: ToolRequest, t0: float) -> ToolReceipt:
        self._preemption_count += 1
        prev_obs_id = self._current_obs_id()
        try:
            outcome = self.backend.stop(req.episode_id)
            if not isinstance(outcome, BackendOutcome):
                raise TypeError("backend.stop must return BackendOutcome")
            if outcome.observation is not None:
                self._validate_backend_observation(outcome.observation, req.episode_id)
        except Exception as exc:
            self._enter_uncertain()
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool="stop",
                status="unknown",
                error=f"backend_stop_error: {type(exc).__name__}: {exc}",
                motion_attempted=True,
                observation_id=prev_obs_id,
                elapsed_s=self._elapsed(t0),
                execution_uncertain=True,
            )

        if outcome.status in ("unknown", "timeout") or outcome.execution_uncertain:
            self._enter_uncertain()
            return self._build_receipt(
                episode_id=req.episode_id,
                action_id=req.action_id,
                seq=req.seq,
                tool="stop",
                status=outcome.status,
                error=outcome.error or f"stop_{outcome.status}",
                motion_attempted=outcome.motion_attempted,
                observation_id=prev_obs_id,
                elapsed_s=self._elapsed(t0),
                data=outcome.data,
                execution_uncertain=True,
            )

        # Invalidate pre-stop observation unless backend produced a valid post-stop frame.
        if (
            outcome.observation is not None
            and outcome.observation.observation_id != prev_obs_id
        ):
            if self._execution_uncertain:
                if self._is_recovery_observation(outcome.observation):
                    self._accept_observation(outcome.observation)
                    self._obs_acquired_after_uncertain = True
                else:
                    self._record_obs_origin(outcome.observation)
                    self._latest_observation = None
            else:
                self._accept_observation(outcome.observation)
        else:
            self._latest_observation = None

        return self._build_receipt(
            episode_id=req.episode_id,
            action_id=req.action_id,
            seq=req.seq,
            tool="stop",
            status=outcome.status,
            error=outcome.error,
            motion_attempted=outcome.motion_attempted,
            observation_id=self._current_obs_id(),
            elapsed_s=self._elapsed(t0),
            data=outcome.data,
            execution_uncertain=self._execution_uncertain,
        )

    def _enter_uncertain(self) -> None:
        self._execution_uncertain = True
        self._obs_acquired_after_uncertain = False
        self._uncertain_since_capture_seq = max(
            self._uncertain_since_capture_seq, self._last_capture_seq
        )
        self._uncertain_since_mono_s = max(
            self._uncertain_since_mono_s, self.clock.now()
        )
        self._pre_uncertain_obs_ids.update(self._obs_id_origin_mono_s.keys())
        self._latest_observation = None

    def _record_obs_origin(self, obs: Observation) -> None:
        if obs.capture_seq not in self._capture_seq_origin_mono_s:
            self._capture_seq_origin_mono_s[obs.capture_seq] = obs.received_mono_s
        if obs.observation_id not in self._obs_id_origin_mono_s:
            self._obs_id_origin_mono_s[obs.observation_id] = obs.received_mono_s
        if obs.observation_id not in self._obs_id_capture_seq:
            self._obs_id_capture_seq[obs.observation_id] = obs.capture_seq

    def _accept_observation(self, obs: Observation) -> None:
        self._record_obs_origin(obs)
        self._latest_observation = obs
        self._last_capture_seq = obs.capture_seq
        self._last_obs_mono_s = max(self._last_obs_mono_s, obs.received_mono_s)

    def _validate_backend_observation(self, obs: Observation, episode_id: str) -> None:
        if obs.episode_id != episode_id:
            raise ContractValidationError(
                f"backend observation episode_id {obs.episode_id!r} != {episode_id!r}"
            )
        if obs.received_mono_s > self.clock.now():
            raise ContractValidationError(
                f"backend observation timestamp {obs.received_mono_s} > clock {self.clock.now()}"
            )
        if obs.capture_seq < self._last_capture_seq:
            raise ContractValidationError(
                f"backend observation capture_seq regressed: "
                f"{obs.capture_seq} < {self._last_capture_seq}"
            )
        if obs.received_mono_s < self._last_obs_mono_s:
            raise ContractValidationError(
                f"backend observation received_mono_s regressed: "
                f"{obs.received_mono_s} < {self._last_obs_mono_s}"
            )
        prev_seq = self._obs_id_capture_seq.get(obs.observation_id)
        if prev_seq is not None and prev_seq != obs.capture_seq:
            raise ContractValidationError(
                f"backend reused observation_id {obs.observation_id!r} "
                f"with different capture_seq {obs.capture_seq} != {prev_seq}"
            )

    def _current_obs_id(self) -> str | None:
        return (
            self._latest_observation.observation_id
            if self._latest_observation is not None
            else None
        )

    def _elapsed(self, t0: float) -> float:
        return max(0.0, self.clock.now() - t0)

    def _snapshot_state(self) -> dict[str, Any]:
        return {
            "episode_id": self._episode_id,
            "terminated": self._terminated,
            "stop_reason": self._stop_reason,
            "execution_uncertain": self._execution_uncertain,
            "needs_explicit_reset": self._execution_uncertain,
            "fresh_obs_since_uncertain": self._obs_acquired_after_uncertain,
            "budget_used": self._budget_used,
            "budget_limit": self.config.tool_budget,
            "last_seq": self._last_seq,
            "preemption_count": self._preemption_count,
            "observation": (
                self._latest_observation.to_dict()
                if self._latest_observation is not None
                else None
            ),
        }

    def _build_receipt(
        self,
        *,
        episode_id: str,
        action_id: str,
        seq: int,
        tool: str,
        status: str,
        error: str | None,
        motion_attempted: bool,
        observation_id: str | None,
        elapsed_s: float,
        data: Mapping[str, Any] | None = None,
        execution_uncertain: bool | None = None,
    ) -> ToolReceipt:
        uncertain = (
            self._execution_uncertain
            if execution_uncertain is None
            else execution_uncertain
        )
        if status == "unknown":
            uncertain = True
        return ToolReceipt(
            schema_version=PROTOCOL_VERSION,
            episode_id=episode_id,
            action_id=action_id,
            seq=seq,
            tool=tool,
            result=ReceiptResult(
                status=status,
                error=error,
                motion_attempted=motion_attempted,
                observation_id=observation_id,
                elapsed_s=elapsed_s,
                data=dict(data or {}),
            ),
            state=self._snapshot_state(),
            execution_uncertain=uncertain,
            replayed=False,
        )


__all__ = [
    "ALLOWED_TOOLS",
    "BackendOutcome",
    "FailClosedJudge",
    "JudgeProtocol",
    "RobotBackend",
    "RuntimeConfig",
    "ToolRuntime",
]
