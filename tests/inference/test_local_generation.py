import json
from pathlib import Path

import pytest

from researchclaw.inference import (
    GenerationRequest,
    LlamaCliGenerationModel,
    LlamaCppGenerationModel,
    LocalModelConfig,
    ModelUnavailableError,
    estimate_kv_cache_bytes,
    extract_json_object,
)


class FakeEngine:
    def __init__(self, text='{"intent":"compare","queries":["error bounded compression"]}'):
        self.text = text

    def tokenize(self, text, add_bos=True, special=True):
        return list(range(max(1, len(text) // 4)))

    def create_chat_completion(self, **kwargs):
        midpoint = len(self.text) // 2
        yield {"choices": [{"delta": {"content": self.text[:midpoint]}, "finish_reason": None}]}
        yield {"choices": [{"delta": {"content": self.text[midpoint:]}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 12, "completion_tokens": 8}}


def config(path: Path, **changes):
    values = dict(model_path=path, model_id="fixture-qwen", model_sha256=None, quantization="Q4_K_M",
                  context_size=512, threads=2, batch_size=32, max_output_tokens=64)
    values.update(changes)
    return LocalModelConfig(**values)


def schema():
    return {"type": "object", "properties": {"intent": {"type": "string"},
            "queries": {"type": "array", "items": {"type": "string"}}},
            "required": ["intent", "queries"], "additionalProperties": False}


def test_fixture_generation_reports_identity_metrics_and_valid_json(tmp_path: Path):
    model_file = tmp_path / "fixture.gguf"
    model_file.write_bytes(b"fixture")
    model = LlamaCppGenerationModel(config(model_file), engine_factory=lambda _: FakeEngine(),
                                    kv_geometry={"layers": 24, "kv_heads": 2, "head_dim": 64})
    result = model.generate(GenerationRequest(messages=({"role": "user", "content": "compare"},),
                                               json_schema=schema()), timeout_seconds=2)
    assert result.parsed["intent"] == "compare"
    assert result.schema_valid is True
    assert result.metrics.prompt_tokens == 12
    assert result.metrics.generated_tokens == 8
    assert result.metrics.kv_cache_estimated_bytes == 2 * 24 * 20 * 2 * 64 * 2
    assert result.metrics.prefill_seconds is None
    assert model.loaded


def test_missing_model_is_explicit_and_does_not_load_backend(tmp_path: Path):
    model = LlamaCppGenerationModel(config(tmp_path / "missing.gguf"), engine_factory=lambda _: FakeEngine())
    with pytest.raises(ModelUnavailableError, match="does not exist"):
        model.generate(GenerationRequest(messages=({"role": "user", "content": "x"},)), timeout_seconds=1)


def test_context_overflow_is_rejected_before_generation(tmp_path: Path):
    model_file = tmp_path / "fixture.gguf"
    model_file.write_bytes(b"fixture")
    model = LlamaCppGenerationModel(config(model_file, context_size=256, max_output_tokens=200),
                                    engine_factory=lambda _: FakeEngine())
    with pytest.raises(ValueError, match="exceeds context"):
        model.generate(GenerationRequest(messages=({"role": "user", "content": "x" * 400},), max_tokens=200), timeout_seconds=1)


def test_invalid_structured_output_is_not_silently_accepted(tmp_path: Path):
    model_file = tmp_path / "fixture.gguf"
    model_file.write_bytes(b"fixture")
    model = LlamaCppGenerationModel(config(model_file), engine_factory=lambda _: FakeEngine('{"intent":"compare"}'))
    with pytest.raises(ValueError, match="missing"):
        model.generate(GenerationRequest(messages=({"role": "user", "content": "x"},), json_schema=schema()), timeout_seconds=1)


def test_json_extraction_and_kv_validation():
    assert extract_json_object('answer: ```json\n{"ok": true}\n```')["ok"] is True
    assert estimate_kv_cache_bytes(layers=2, tokens=3, kv_heads=4, head_dim=5) == 2 * 2 * 3 * 4 * 5 * 2
    with pytest.raises(ValueError):
        estimate_kv_cache_bytes(layers=0, tokens=3, kv_heads=4, head_dim=5)


def test_llama_cli_timing_parser():
    stderr = """llama_perf_context_print: load time = 80.00 ms
llama_perf_context_print: prompt eval time = 120.50 ms / 42 tokens
llama_perf_context_print: eval time = 300.25 ms / 15 runs"""
    assert LlamaCliGenerationModel._parse_timings(stderr) == {
        "load_seconds": 0.08,
        "prefill_seconds": 0.1205, "prompt_tokens": 42,
        "decode_seconds": 0.30025, "generated_tokens": 15,
    }


def test_llama_cli_extracts_response_from_single_turn_ui():
    stdout = "banner\n<|im_start|>assistant\n{\"intent\":\"compare\",\"queries\":[]}\n\n[ Prompt: 250.9 t/s | Generation: 56.9 t/s ]\nExiting..."
    assert LlamaCliGenerationModel._extract_single_turn_text(stdout) == '{"intent":"compare","queries":[]}'
