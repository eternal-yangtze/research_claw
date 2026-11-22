"""Exercise bounded failure paths against the real v0.6 local runtime."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchclaw.inference import GenerationRequest, LlamaCliGenerationModel, LocalModelConfig, ModelUnavailableError


def capture(name, operation):
    started = time.perf_counter()
    try:
        operation()
    except Exception as error:
        return {"case": name, "bounded": True, "elapsed_seconds": time.perf_counter() - started,
                "error_type": type(error).__name__, "error": str(error)[-2000:]}
    return {"case": name, "bounded": False, "elapsed_seconds": time.perf_counter() - started,
            "error_type": None, "error": "operation unexpectedly succeeded"}


def main():
    output = Path(sys.argv[1])
    config = LocalModelConfig.from_env()
    executable = Path(os.environ["RESEARCHCLAW_LLAMA_CLI_PATH"])
    geometry = {"layers": 24, "kv_heads": 2, "head_dim": 64, "bytes_per_element": 2}
    cases = []
    wrong = LocalModelConfig(**{**config.__dict__, "model_sha256": "0" * 64})
    cases.append(capture("wrong_model_sha256", lambda: wrong.validate_file(hash_file=True)))
    model = LlamaCliGenerationModel(config, executable, kv_geometry=geometry)
    cases.append(capture("deadline_during_startup", lambda: model.generate(
        GenerationRequest(messages=({"role": "user", "content": "return ok"},), max_tokens=8),
        timeout_seconds=0.01)))
    small = LocalModelConfig(**{**config.__dict__, "context_size": 256, "max_output_tokens": 64})
    small_model = LlamaCliGenerationModel(small, executable, kv_geometry=geometry)
    cases.append(capture("context_overflow", lambda: small_model.generate(
        GenerationRequest(messages=({"role": "user", "content": "evidence " * 600},), max_tokens=64),
        timeout_seconds=60)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"schema_version": 1, "cases": cases}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "all_bounded": all(case["bounded"] for case in cases)}))
    if not all(case["bounded"] for case in cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
