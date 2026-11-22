"""Bounded backend governance with explicit degradation and auditable traces."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import threading
import time
from typing import Any, Callable

from .routing import ModelBackend, ModelStage


class ServiceProfile(str, Enum):
    CPU_DEFAULT = "cpu_default"
    GPU_OPTIONAL = "gpu_optional"
    API_ENHANCED = "api_enhanced"
    OFFLINE_DEGRADED = "offline_degraded"


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class BackendPolicy:
    concurrency: int
    queue_capacity: int
    queue_timeout_seconds: float
    failure_threshold: int
    cooldown_seconds: float

    def __post_init__(self):
        if min(self.concurrency, self.failure_threshold) < 1 or self.queue_capacity < 0:
            raise ValueError("capacity and failure threshold must be bounded")
        if self.queue_timeout_seconds <= 0 or self.cooldown_seconds <= 0:
            raise ValueError("timeouts must be positive")


@dataclass(frozen=True)
class GovernanceTrace:
    request_id: str
    profile: ServiceProfile
    stage: ModelStage
    backend: ModelBackend
    status: str
    reason: str
    queue_wait_seconds: float
    execution_seconds: float
    circuit_before: CircuitState
    circuit_after: CircuitState
    degradation_plan: tuple[str, ...]
    replayed: bool = False

    def to_dict(self) -> dict[str, Any]: return asdict(self)


class GovernedBackend:
    """One backend's queue, capacity and circuit. It never replays a call."""
    def __init__(self, backend: ModelBackend, policy: BackendPolicy, clock: Callable[[], float] = time.monotonic):
        self.backend, self.policy, self.clock = backend, policy, clock
        self._condition = threading.Condition(); self._active = self._waiting = self._failures = 0
        self._state = CircuitState.CLOSED; self._opened_at: float | None = None; self._half_open_active = False

    def health(self) -> dict[str, Any]:
        with self._condition:
            self._refresh_circuit()
            return {"backend": self.backend.value, "state": self._state.value, "active": self._active,
                    "waiting": self._waiting, "concurrency": self.policy.concurrency,
                    "queue_capacity": self.policy.queue_capacity, "consecutive_failures": self._failures}

    def execute(self, operation: Callable[[], Any], *, deadline_at: float) -> tuple[Any, float, float, CircuitState, CircuitState]:
        queued = self.clock()
        with self._condition:
            self._refresh_circuit(); before = self._state
            if self._state == CircuitState.OPEN: raise RuntimeError("circuit_open")
            if self._state == CircuitState.HALF_OPEN and self._half_open_active: raise RuntimeError("circuit_probe_in_flight")
            if self._active >= self.policy.concurrency:
                if self._waiting >= self.policy.queue_capacity: raise RuntimeError("queue_full")
                self._waiting += 1
                try:
                    limit = min(deadline_at, queued + self.policy.queue_timeout_seconds)
                    while self._active >= self.policy.concurrency:
                        remaining = limit - self.clock()
                        if remaining <= 0: raise TimeoutError("queue_deadline")
                        self._condition.wait(remaining)
                finally: self._waiting -= 1
            if self.clock() >= deadline_at: raise TimeoutError("request_deadline")
            self._active += 1
            if self._state == CircuitState.HALF_OPEN: self._half_open_active = True
        started = self.clock()
        try:
            value = operation()
        except Exception:
            with self._condition:
                self._active -= 1; self._half_open_active = False; self._failures += 1
                if self._failures >= self.policy.failure_threshold:
                    self._state = CircuitState.OPEN; self._opened_at = self.clock()
                after = self._state; self._condition.notify()
            raise
        with self._condition:
            self._active -= 1; self._half_open_active = False; self._failures = 0
            self._state = CircuitState.CLOSED; self._opened_at = None; after = self._state; self._condition.notify()
        return value, started - queued, self.clock() - started, before, after

    def _refresh_circuit(self) -> None:
        if self._state == CircuitState.OPEN and self._opened_at is not None and self.clock()-self._opened_at >= self.policy.cooldown_seconds:
            self._state = CircuitState.HALF_OPEN


class InferenceGateway:
    PROFILE_BACKENDS = {
        ServiceProfile.CPU_DEFAULT: {ModelBackend.LOCAL_QWEN_CPU},
        ServiceProfile.GPU_OPTIONAL: {ModelBackend.LOCAL_QWEN_CPU, ModelBackend.GPU_COMPAT},
        ServiceProfile.API_ENHANCED: {ModelBackend.LOCAL_QWEN_CPU, ModelBackend.EXTERNAL_API},
        ServiceProfile.OFFLINE_DEGRADED: {ModelBackend.LOCAL_QWEN_CPU},
    }
    DEGRADATION = {
        ModelStage.QUERY_PLAN: ("use_original_query", "keep_rrf"),
        ModelStage.EVIDENCE_SELECT: ("keep_rrf", "optional_cpu_minilm"),
        ModelStage.SHORT_ANSWER: ("return_evidence_packet", "mark_generation_unavailable"),
        ModelStage.RESEARCH_SYNTHESIS: ("persist_evidence_packet", "resume_when_backend_available"),
    }

    def __init__(self, profile: ServiceProfile, backends: dict[ModelBackend, GovernedBackend]):
        self.profile, self.backends = profile, backends

    def invoke(self, request_id: str, stage: ModelStage, backend: ModelBackend,
               operation: Callable[[], Any], *, timeout_seconds: float) -> tuple[Any | None, GovernanceTrace]:
        plan = self.DEGRADATION[stage]
        if backend not in self.PROFILE_BACKENDS[self.profile] or backend not in self.backends:
            return None, GovernanceTrace(request_id,self.profile,stage,backend,"degraded","backend_not_enabled",0,0,
                CircuitState.OPEN,CircuitState.OPEN,plan)
        governed=self.backends[backend]; before=CircuitState(governed.health()["state"]); started=time.monotonic()
        try:
            value,q,e,before,after=governed.execute(operation,deadline_at=time.monotonic()+timeout_seconds)
            return value,GovernanceTrace(request_id,self.profile,stage,backend,"success","completed",q,e,before,after,())
        except (RuntimeError,TimeoutError) as error:
            after=CircuitState(governed.health()["state"])
            return None,GovernanceTrace(request_id,self.profile,stage,backend,"degraded",str(error),0,time.monotonic()-started,before,after,plan)


class GovernedModelPort:
    """Apply gateway policy to an existing ModelPort without changing provider retry semantics."""
    def __init__(self, model: Any, gateway: InferenceGateway, *, request_id: str,
                 stage: ModelStage = ModelStage.RESEARCH_SYNTHESIS,
                 backend: ModelBackend = ModelBackend.EXTERNAL_API,
                 timeout_seconds: float = 240.0, trace_sink: Callable[[dict[str, Any]], None] | None = None):
        self._model, self._gateway, self._request_id = model, gateway, request_id
        self._stage, self._backend, self._timeout, self._trace_sink = stage, backend, timeout_seconds, trace_sink

    def __getattr__(self, name: str) -> Any: return getattr(self._model, name)

    def complete(self, messages, tools, max_tokens):
        return self._call(lambda: self._model.complete(messages, tools, max_tokens))

    def complete_bounded(self, messages, tools, max_tokens, *, timeout):
        bounded=getattr(self._model,"complete_bounded",None)
        operation=(lambda: bounded(messages,tools,max_tokens,timeout=timeout)) if bounded else (lambda:self._model.complete(messages,tools,max_tokens))
        return self._call(operation, min(float(timeout), self._timeout))

    def _call(self, operation: Callable[[], Any], timeout: float | None = None):
        value,trace=self._gateway.invoke(self._request_id,self._stage,self._backend,operation,timeout_seconds=timeout or self._timeout)
        if self._trace_sink: self._trace_sink(trace.to_dict())
        if trace.status!='success':
            raise RuntimeError(f"model backend degraded: {trace.reason}; plan={','.join(trace.degradation_plan)}")
        return value
