"""Run the P1 persistent local-model shadow stability protocol."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchclaw.inference import (
    GenerationRequest, LlamaServerConfig, LlamaServerGenerationModel, LlamaServerManager,
    LocalModelConfig, ModelBackend, ModelRouteRequest, ModelRouter, ModelStage, RoutedLocalModel,
)

SCHEMA = {"type": "object", "properties": {
    "intent": {"type": "string", "enum": ["compare_methods"]},
    "queries": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3}},
    "required": ["intent", "queries"], "additionalProperties": False}
QUESTIONS = [
    "比较时间序列有损压缩方法的最大绝对误差保证和运行时间。",
    "比较两种误差有界压缩方法的压缩率和解压速度。",
    "查找时间序列压缩中绝对误差与相对误差的适用条件。",
    "比较深度学习压缩与传统压缩的误差保证和计算开销。",
    "比较流式时间序列压缩方法的延迟和误差界。",
]


def percentile(values, probability):
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower, upper = int(index), min(int(index) + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18082)
    args = parser.parse_args()
    model_config = LocalModelConfig.from_env()
    server_config = LlamaServerConfig(Path(os.environ["RESEARCHCLAW_LLAMA_SERVER_PATH"]), port=args.port,
                                      startup_timeout_seconds=30, request_timeout_seconds=30,
                                      parallel_slots=1, max_restarts=1)
    manager = LlamaServerManager(model_config, server_config, args.runtime_root,
        kv_geometry={"layers": 24, "kv_heads": 2, "head_dim": 64, "bytes_per_element": 2})
    router = ModelRouter({ModelBackend.LOCAL_QWEN_CPU, ModelBackend.EXTERNAL_API})
    records, faults = [], []
    started = time.perf_counter()
    try:
        health = manager.start()
        startup_seconds = time.perf_counter() - started
        pid = manager.process.pid
        process = psutil.Process(pid)
        local = RoutedLocalModel(LlamaServerGenerationModel(manager), router)
        rss_before = process.memory_info().rss
        for index in range(20):
            request = GenerationRequest(messages=(
                {"role": "system", "content": "Return JSON only. Intent must be compare_methods. Write 2 or 3 concise English retrieval queries, each under 12 words. Do not explain."},
                {"role": "user", "content": QUESTIONS[index % len(QUESTIONS)]}),
                max_tokens=160, temperature=0, json_schema=SCHEMA)
            result = local.invoke(ModelRouteRequest(ModelStage.QUERY_PLAN, shadow=True), request, timeout_seconds=30)
            records.append({"ordinal": index + 1, "question_family": index % len(QUESTIONS),
                            "pid": manager.process.pid, "start_count": manager.start_count,
                            "rss_bytes": process.memory_info().rss, "result": result.to_dict()})
        rss_after = process.memory_info().rss
        slots = manager.slots()
        # A tiny client deadline must fail without an unbounded wait. The server is then polled until idle.
        timeout_started = time.perf_counter()
        try:
            LlamaServerGenerationModel(manager).generate(
                GenerationRequest(messages=({"role": "user", "content": "write a long comparison"},), max_tokens=160),
                timeout_seconds=0.001)
            faults.append({"case": "client_deadline", "bounded": False, "error": "unexpected success"})
        except Exception as error:
            idle = False
            for _ in range(100):
                try:
                    idle = all(not slot.get("is_processing") for slot in manager.slots())
                except Exception:
                    idle = False
                if idle:
                    break
                time.sleep(0.05)
            faults.append({"case": "client_deadline", "bounded": True,
                           "elapsed_seconds": time.perf_counter() - timeout_started,
                           "error_type": type(error).__name__, "slot_idle_after_disconnect": idle})
        pids = {row["pid"] for row in records}
        starts = {row["start_count"] for row in records}
        totals = [row["result"]["latency"]["total_seconds"] for row in records]
        ttfts = [row["result"]["latency"]["ttft_seconds"] for row in records]
        payload = {"schema_version": 1, "task_id": "p1-routing-server-r1",
            "created_at": datetime.now(timezone.utc).isoformat(), "health": health,
            "startup_seconds": startup_seconds, "server_pid": pid, "server_start_count": manager.start_count,
            "runtime_identity": manager.runtime_identity, "model_identity": manager.model_identity,
            "records": records, "slots_after_runs": slots, "faults": faults,
            "stability": {"single_pid": len(pids) == 1, "single_start": starts == {1},
                "schema_valid": sum(row["result"]["metadata"]["schema_valid"] is True for row in records),
                "successes": sum(row["result"]["status"] == "success" for row in records),
                "rss_before_bytes": rss_before, "rss_after_bytes": rss_after,
                "rss_delta_bytes": rss_after - rss_before,
                "total_seconds_p50": statistics.median(totals), "total_seconds_p95": percentile(totals, .95),
                "ttft_estimate_p50": statistics.median(ttfts), "ttft_estimate_p95": percentile(ttfts, .95)}}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"output": str(args.output), **payload["stability"], "faults": faults}))
    finally:
        manager.stop()


if __name__ == "__main__":
    main()
