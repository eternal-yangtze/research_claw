from pathlib import Path
from types import SimpleNamespace

import pytest

from researchclaw.inference import (
    GenerationRequest,
    LlamaServerConfig,
    LlamaServerGenerationModel,
    LlamaServerManager,
    LocalModelConfig,
    ModelUnavailableError,
)


def test_server_config_is_loopback_single_slot(tmp_path: Path):
    with pytest.raises(ValueError, match="loopback"):
        LlamaServerConfig(tmp_path / "server", host="0.0.0.0")
    with pytest.raises(ValueError, match="one P1 parallel slot"):
        LlamaServerConfig(tmp_path / "server", parallel_slots=2)


def test_server_generation_rejects_stopped_manager():
    class Manager:
        process = None
        model = LocalModelConfig(Path("missing.gguf"), "fixture")
        server = LlamaServerConfig(Path("missing.exe"))
        kv_geometry = {}

    with pytest.raises(ModelUnavailableError, match="not running"):
        LlamaServerGenerationModel(Manager()).generate(
            GenerationRequest(messages=({"role": "user", "content": "x"},)), timeout_seconds=1)


def test_server_generation_rejects_invalid_structured_output():
    class Manager:
        process = SimpleNamespace(pid=7, poll=lambda: None)
        model = LocalModelConfig(Path("missing.gguf"), "fixture")
        server = LlamaServerConfig(Path("missing.exe"))
        kv_geometry = {}
        start_count = 1

        @staticmethod
        def _json(*args, **kwargs):
            return {"choices": [{"message": {"content": "not json"}, "finish_reason": "stop"}]}

    with pytest.raises(ValueError, match="valid JSON"):
        LlamaServerGenerationModel(Manager()).generate(
            GenerationRequest(messages=({"role": "user", "content": "x"},),
                              json_schema={"type": "object"}), timeout_seconds=1)


def test_restart_limit_is_bounded(tmp_path: Path):
    manager = LlamaServerManager(
        LocalModelConfig(tmp_path / "missing.gguf", "fixture"),
        LlamaServerConfig(tmp_path / "missing.exe", max_restarts=0),
        tmp_path / "runtime",
    )
    with pytest.raises(RuntimeError, match="restart limit exhausted"):
        manager.restart()
