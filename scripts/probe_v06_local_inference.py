"""Run the opt-in v0.6 local GGUF inference probe and preserve JSON evidence."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchclaw.inference import GenerationRequest, LlamaCliGenerationModel, LlamaCppGenerationModel, LocalModelConfig


SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["compare_methods"]},
        "queries": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3},
    },
    "required": ["intent", "queries"],
    "additionalProperties": False,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    config = LocalModelConfig.from_env()
    identity = config.validate_file(hash_file=True)
    config = LocalModelConfig(**{**config.__dict__, "model_sha256": identity["sha256"]})
    cli_path = os.getenv("RESEARCHCLAW_LLAMA_CLI_PATH", "").strip()
    geometry = {"layers": 24, "kv_heads": 2, "head_dim": 64, "bytes_per_element": 2}
    model = (LlamaCliGenerationModel(config, Path(cli_path), kv_geometry=geometry)
             if cli_path else LlamaCppGenerationModel(config, kv_geometry=geometry))
    before = psutil.Process().memory_info().rss
    request = GenerationRequest(messages=(
        {"role": "system", "content": "Return JSON only. Intent must be compare_methods. Write 2 or 3 concise English retrieval queries, each under 12 words. Do not explain."},
        {"role": "user", "content": "比较时间序列有损压缩方法的最大绝对误差保证和运行时间。"},
    ), max_tokens=min(160, config.max_output_tokens), temperature=0, json_schema=SCHEMA)
    result = model.generate(request, timeout_seconds=args.timeout)
    after = psutil.Process().memory_info().rss
    payload = {
        "schema_version": 1,
        "environment": {
            "platform": platform.platform(), "python": platform.python_version(),
            "logical_cpu": psutil.cpu_count(), "physical_cpu": psutil.cpu_count(logical=False),
            "memory_total_bytes": psutil.virtual_memory().total,
            "memory_available_before_bytes": psutil.virtual_memory().available,
        },
        "model_file": identity,
        "config": {**config.__dict__, "model_path": str(config.model_path)},
        "request": {"messages": request.messages, "max_tokens": request.max_tokens, "temperature": request.temperature, "schema": SCHEMA},
        "result": result.to_dict(),
        "process_rss_before_bytes": before,
        "process_rss_after_bytes": after,
        "process_rss_delta_bytes": after - before,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "schema_valid": result.schema_valid,
                      "ttft_seconds": result.metrics.ttft_seconds,
                      "tokens_per_second": result.metrics.decode_tokens_per_second}))


if __name__ == "__main__":
    main()
