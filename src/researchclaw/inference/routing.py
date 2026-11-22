from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Protocol

from .local_generation import GenerationRequest, GenerationResult


class ModelStage(str, Enum):
    QUERY_PLAN = "query_plan"
    EVIDENCE_SELECT = "evidence_select"
    SHORT_ANSWER = "short_answer"
    RESEARCH_SYNTHESIS = "research_synthesis"


class ModelBackend(str, Enum):
    LOCAL_QWEN_CPU = "local_qwen_cpu"
    EXTERNAL_API = "external_api"
    GPU_COMPAT = "gpu_compat"


@dataclass(frozen=True)
class ModelRouteRequest:
    stage: ModelStage
    preferred_backend: ModelBackend | None = None
    requires_private_local: bool = False
    allow_fallback: bool = False
    shadow: bool = True


@dataclass(frozen=True)
class ModelRouteDecision:
    stage: ModelStage
    requested_backend: ModelBackend | None
    effective_backend: ModelBackend
    reason: str
    shadow: bool
    fallback_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UnifiedModelResult:
    decision: ModelRouteDecision
    model_id: str
    model_identity: str | None
    backend: ModelBackend
    text: str
    parsed: Any | None
    usage: dict[str, Any]
    latency: dict[str, float | None]
    status: str = "success"
    error_type: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StructuredModel(Protocol):
    def generate(self, request: GenerationRequest, *, timeout_seconds: float) -> GenerationResult: ...


class ModelRouter:
    """Explicit stage router. It decides but never performs an implicit fallback."""

    DEFAULTS = {
        ModelStage.QUERY_PLAN: ModelBackend.LOCAL_QWEN_CPU,
        ModelStage.EVIDENCE_SELECT: ModelBackend.LOCAL_QWEN_CPU,
        ModelStage.SHORT_ANSWER: ModelBackend.EXTERNAL_API,
        ModelStage.RESEARCH_SYNTHESIS: ModelBackend.EXTERNAL_API,
    }

    def __init__(self, enabled: set[ModelBackend] | None = None) -> None:
        self.enabled = enabled or {ModelBackend.EXTERNAL_API}

    def decide(self, request: ModelRouteRequest) -> ModelRouteDecision:
        selected = request.preferred_backend or self.DEFAULTS[request.stage]
        if request.requires_private_local:
            selected = ModelBackend.LOCAL_QWEN_CPU
        if selected not in self.enabled:
            raise RuntimeError(f"requested model backend is unavailable: {selected.value}")
        reason = ("privacy requires local execution" if request.requires_private_local else
                  "explicit backend requested" if request.preferred_backend else
                  f"stage default for {request.stage.value}")
        return ModelRouteDecision(request.stage, request.preferred_backend, selected, reason, request.shadow)


class RoutedLocalModel:
    def __init__(self, model: StructuredModel, router: ModelRouter) -> None:
        self.model, self.router = model, router

    def invoke(self, route: ModelRouteRequest, request: GenerationRequest, *, timeout_seconds: float) -> UnifiedModelResult:
        decision = self.router.decide(route)
        if decision.effective_backend != ModelBackend.LOCAL_QWEN_CPU:
            raise RuntimeError("RoutedLocalModel only executes local_qwen_cpu decisions")
        result = self.model.generate(request, timeout_seconds=timeout_seconds)
        metrics = asdict(result.metrics)
        return UnifiedModelResult(
            decision=decision, model_id=result.model_id, model_identity=result.model_sha256,
            backend=decision.effective_backend, text=result.text, parsed=result.parsed,
            usage={"prompt_tokens": result.metrics.prompt_tokens,
                   "completion_tokens": result.metrics.generated_tokens,
                   "total_tokens": result.metrics.prompt_tokens + result.metrics.generated_tokens},
            latency={key: metrics.get(key) for key in ("queue_wait_seconds", "prefill_seconds", "ttft_seconds",
                                                       "decode_seconds", "total_seconds")},
            metadata={"quantization": result.quantization, "runtime_backend": result.backend,
                      "schema_valid": result.schema_valid, "raw": result.raw_metadata},
        )


class RoutedExternalModel:
    """Metadata wrapper around the existing ModelPort; it does not alter retries or paid-call semantics."""

    def __init__(self, model: Any, router: ModelRouter, *, model_id: str, model_identity: str | None = None) -> None:
        self.model, self.router = model, router
        self.model_id, self.model_identity = model_id, model_identity

    def invoke(self, route: ModelRouteRequest, messages: list[dict], *, max_tokens: int, timeout_seconds: float) -> UnifiedModelResult:
        decision = self.router.decide(route)
        if decision.effective_backend != ModelBackend.EXTERNAL_API:
            raise RuntimeError("RoutedExternalModel only executes external_api decisions")
        started = time.perf_counter()
        bounded = getattr(self.model, "complete_bounded", None)
        turn = (bounded(messages, [], max_tokens, timeout=timeout_seconds) if bounded else
                self.model.complete(messages, [], max_tokens))
        elapsed = time.perf_counter() - started
        usage = dict(turn.usage or {})
        return UnifiedModelResult(
            decision=decision, model_id=self.model_id, model_identity=self.model_identity,
            backend=decision.effective_backend, text=turn.text, parsed=None, usage=usage,
            latency={"queue_wait_seconds": None, "prefill_seconds": None, "ttft_seconds": None,
                     "decode_seconds": None, "total_seconds": elapsed},
            metadata={"provider_timings_unavailable": True, "tool_calls": len(turn.tool_calls)},
        )
