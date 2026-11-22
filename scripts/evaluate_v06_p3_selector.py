"""Run the frozen P3 bounded evidence-selector evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchclaw.inference import (
    GenerationRequest, LlamaServerConfig, LlamaServerGenerationModel, LlamaServerManager, LocalModelConfig,
)
from researchclaw.knowledge.benchmark_metrics import retrieval_metrics
from researchclaw.knowledge.cpu_models import CPUReranker
from researchclaw.knowledge.evidence_selection import apply_evidence_selection, normalize_evidence_selection
from researchclaw.knowledge.gpu_client import MINILM_REVISION


SCHEMA = {
    "type": "object",
    "properties": {
        "direct": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 9},
                   "maxItems": 10, "uniqueItems": True},
        "partial": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 9},
                    "maxItems": 10, "uniqueItems": True},
    },
    "required": ["direct", "partial"],
    "additionalProperties": False,
}
SYSTEM = (
    "Select scientific evidence passages for the question. Candidates are in a shuffled order. Return JSON only. "
    "direct is an ordered list of candidate ordinals that directly answer the exact question. partial is an ordered "
    "list that supports only part of it. Be conservative: topic similarity alone is irrelevant. Do not answer the "
    "question and do not infer facts absent from a passage. Use each ordinal at most once."
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower, upper = int(index), min(int(index) + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def mean_metrics(rows: list[dict]) -> dict[str, float]:
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def bounded_view(document: dict) -> str:
    return f'{document["title"]}\n{document["section"]}\n{document["text"][:600]}'


def shuffled_indices(question_id: str, scope: str) -> list[int]:
    return sorted(range(10), key=lambda index: hashlib.sha256(f"{question_id}:{scope}:{index}".encode()).hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18084)
    args = parser.parse_args()
    protocol_path = ROOT / "self-revisev0.6/artifacts/p3-evidence-selector-r1/protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    source = ROOT / "self-revisev0.5/workspace/cpu-v051-test-r1"
    qpath, dpath = source / "questions.json", source / "documents.json"
    if sha256(qpath) != protocol["dataset"]["questions_sha256"] or sha256(dpath) != protocol["dataset"]["documents_sha256"]:
        raise RuntimeError("frozen P3 dataset identity mismatch")
    questions = {row["question_id"]: row for row in json.loads(qpath.read_text(encoding="utf-8"))}
    documents = {row["id"]: row for row in json.loads(dpath.read_text(encoding="utf-8"))}
    p2_path = ROOT / "self-revisev0.6/workspace/p2-query-planner-r1/results.json"
    p2 = json.loads(p2_path.read_text(encoding="utf-8"))
    baseline_rows = [row for row in p2["retrieval"]["records"] if row["arm"] == "baseline"]
    if len(baseline_rows) != 64:
        raise RuntimeError("P3 requires 64 frozen P2 baseline rankings")

    model_config = LocalModelConfig.from_env()
    manager = LlamaServerManager(model_config,
        LlamaServerConfig(Path(os.environ["RESEARCHCLAW_LLAMA_SERVER_PATH"]), port=args.port,
                          startup_timeout_seconds=30, request_timeout_seconds=30,
                          parallel_slots=1, max_restarts=0), args.runtime_root,
        kv_geometry={"layers": 24, "kv_heads": 2, "head_dim": 64, "bytes_per_element": 2})
    qwen_records, qwen_latencies = [], []
    try:
        manager.start()
        generator = LlamaServerGenerationModel(manager)
        for ordinal, row in enumerate(baseline_rows, 1):
            permutation = shuffled_indices(row["question_id"], row["scope"])
            top = row["ranking"][:10]
            candidates = [{"ordinal": local_index, "passage": bounded_view(documents[top[original_index]])}
                          for local_index, original_index in enumerate(permutation)]
            request = GenerationRequest(messages=(
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps({"question": row["question"], "candidates": candidates},
                                                           ensure_ascii=False)},
            ), max_tokens=120, temperature=0, json_schema=SCHEMA)
            result = generator.generate(request, timeout_seconds=30)
            normalized = normalize_evidence_selection(result.parsed, candidate_count=10)
            mapped = {label: [permutation[index] for index in normalized[label]] for label in ("direct", "partial")}
            ranking = apply_evidence_selection(row["ranking"], mapped, rerank_depth=10)
            qwen_records.append({"scope": row["scope"], "question_id": row["question_id"],
                                 "permutation": permutation, "selection": normalized,
                                 "mapped_selection": mapped, "ranking": ranking,
                                 "schema_valid": result.schema_valid,
                                 "latency_seconds": result.metrics.total_seconds})
            qwen_latencies.append(result.metrics.total_seconds)
            print("select", ordinal, row["scope"], flush=True)
    finally:
        manager.stop()

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RESEARCHCLAW_CPU_LOCAL_ONLY="true")
    minilm = CPUReranker("cross-encoder/ms-marco-MiniLM-L6-v2", MINILM_REVISION)
    minilm_records, minilm_latencies = [], []
    for ordinal, row in enumerate(baseline_rows, 1):
        top = row["ranking"][:10]
        views = [bounded_view(documents[item]) for item in top]
        started = time.perf_counter()
        scores = minilm.score(row["question"], views)
        elapsed = time.perf_counter() - started
        order = sorted(range(10), key=lambda index: (-scores[index], top[index]))
        ranking = [top[index] for index in order] + row["ranking"][10:]
        minilm_records.append({"scope": row["scope"], "question_id": row["question_id"],
                               "scores": scores, "ranking": ranking, "latency_seconds": elapsed})
        minilm_latencies.append(elapsed)
        print("minilm", ordinal, row["scope"], flush=True)

    qwen_map = {(row["scope"], row["question_id"]): row for row in qwen_records}
    minilm_map = {(row["scope"], row["question_id"]): row for row in minilm_records}
    records = []
    for baseline in baseline_rows:
        key = (baseline["scope"], baseline["question_id"])
        question = questions[baseline["question_id"]]
        gold = {item: 1 for item in question["gold"]}
        for arm, ranking in (("rrf", baseline["ranking"]),
                             ("cpu-minilm", minilm_map[key]["ranking"]),
                             ("local-qwen-selector", qwen_map[key]["ranking"])):
            metrics = {**retrieval_metrics(ranking, gold, k=5),
                       "Precision@1": retrieval_metrics(ranking, gold, k=1)["Precision@1"],
                       "CandidateRecall@10": retrieval_metrics(baseline["ranking"][:10], gold, k=10)["Recall@10"],
                       "CandidateRecall@40": retrieval_metrics(baseline["ranking"], gold, k=40)["Recall@40"]}
            records.append({"scope": baseline["scope"], "question_id": baseline["question_id"],
                            "arm": arm, "ranking": ranking, "metrics": metrics})
    summary = {}
    for scope in protocol["scopes"]:
        summary[scope] = {}
        for arm in protocol["arms"]:
            summary[scope][arm] = mean_metrics([row["metrics"] for row in records
                                                if row["scope"] == scope and row["arm"] == arm])
    deltas = {}
    for scope in protocol["scopes"]:
        deltas[scope] = {}
        for baseline_arm in ("rrf", "cpu-minilm"):
            deltas[scope][f"local-qwen-minus-{baseline_arm}"] = {
                metric: summary[scope]["local-qwen-selector"][metric] - summary[scope][baseline_arm][metric]
                for metric in protocol["acceptance"]["primary_metrics"]
            }
    payload = {
        "schema_version": 1, "task_id": protocol["task_id"],
        "created_at": datetime.now(timezone.utc).isoformat(), "iteration": 1,
        "source": {"p2_results_sha256": sha256(p2_path), "questions_sha256": sha256(qpath),
                   "documents_sha256": sha256(dpath)},
        "model_identity": manager.model_identity, "runtime_identity": manager.runtime_identity,
        "qwen": {"requests": len(qwen_records),
                 "schema_valid": sum(row["schema_valid"] is True for row in qwen_records),
                 "latency_p50_seconds": statistics.median(qwen_latencies),
                 "latency_p95_seconds": percentile(qwen_latencies, 0.95), "records": qwen_records},
        "minilm": {"model": "cross-encoder/ms-marco-MiniLM-L6-v2", "revision": MINILM_REVISION,
                   "requests": len(minilm_records), "latency_p50_seconds": statistics.median(minilm_latencies),
                   "latency_p95_seconds": percentile(minilm_latencies, 0.95), "records": minilm_records},
        "retrieval": {"summary": summary, "deltas": deltas, "records": records},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output),
                      "qwen": {key: value for key, value in payload["qwen"].items() if key != "records"},
                      "minilm": {key: value for key, value in payload["minilm"].items() if key != "records"},
                      "summary": summary, "deltas": deltas}, ensure_ascii=False))


if __name__ == "__main__":
    main()
