from dataclasses import replace

import pytest

from researchclaw.harness.runtime import ModelTurn
from researchclaw.inference import (
    GenerationMetrics, GenerationRequest, GenerationResult, ModelBackend,
    ModelRouteRequest, ModelRouter, ModelStage, RoutedExternalModel, RoutedLocalModel,
)


class LocalFixture:
    def generate(self, request, *, timeout_seconds):
        return GenerationResult('{"ok":true}', {"ok": True}, True, "stop", "local", "sha", "Q4",
            "fixture", GenerationMetrics(None, 0.01, 10, 4, 0.1, None, 0.12, 0.05, 0.2, 80, 1000, "estimate"))


class ExternalFixture:
    def complete_bounded(self, messages, tools, max_tokens, *, timeout):
        return ModelTurn(text="external", usage={"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})


def test_router_requires_explicitly_enabled_backend():
    router = ModelRouter({ModelBackend.EXTERNAL_API})
    with pytest.raises(RuntimeError, match="unavailable"):
        router.decide(ModelRouteRequest(ModelStage.QUERY_PLAN))
    decision = router.decide(ModelRouteRequest(ModelStage.RESEARCH_SYNTHESIS))
    assert decision.effective_backend == ModelBackend.EXTERNAL_API
    assert decision.fallback_applied is False


def test_privacy_forces_local_but_never_silently_falls_back():
    router = ModelRouter({ModelBackend.LOCAL_QWEN_CPU, ModelBackend.EXTERNAL_API})
    decision = router.decide(ModelRouteRequest(ModelStage.RESEARCH_SYNTHESIS, requires_private_local=True))
    assert decision.effective_backend == ModelBackend.LOCAL_QWEN_CPU
    assert decision.reason == "privacy requires local execution"


def test_local_and_external_results_share_contract():
    router = ModelRouter({ModelBackend.LOCAL_QWEN_CPU, ModelBackend.EXTERNAL_API})
    local = RoutedLocalModel(LocalFixture(), router).invoke(
        ModelRouteRequest(ModelStage.QUERY_PLAN), GenerationRequest(messages=({"role": "user", "content": "x"},)),
        timeout_seconds=1)
    external = RoutedExternalModel(ExternalFixture(), router, model_id="provider-model").invoke(
        ModelRouteRequest(ModelStage.RESEARCH_SYNTHESIS), [{"role": "user", "content": "x"}],
        max_tokens=8, timeout_seconds=1)
    assert set(local.to_dict()) == set(external.to_dict())
    assert local.backend == ModelBackend.LOCAL_QWEN_CPU
    assert external.backend == ModelBackend.EXTERNAL_API
    assert local.decision.shadow and external.decision.shadow
    assert external.usage["total_tokens"] == 7
