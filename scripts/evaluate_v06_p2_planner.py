"""Run the frozen P2 three-arm query-planner retrieval evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchclaw.inference import (
    GenerationRequest, LlamaServerConfig, LlamaServerGenerationModel, LlamaServerManager, LocalModelConfig,
)
from researchclaw.knowledge.benchmark_metrics import retrieval_metrics
from researchclaw.knowledge.cpu_models import CPUEmbedding
from researchclaw.knowledge.gpu_client import BGE_REVISION
from researchclaw.knowledge.query_planning import deterministic_query_plan, normalize_local_query_plan
from researchclaw.knowledge.token_safety import source_windows


SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string"},
        "queries": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
        "facets": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
    },
    "required": ["intent", "queries", "facets"],
    "additionalProperties": False,
}
SYSTEM = (
    "Plan scientific passage retrieval, not an answer. Return JSON only. Create one or two concise English "
    "search queries that preserve the exact method, comparison, metric, and scope in the question. Resolve vague "
    "wording only from the supplied paper title when present. Do not invent results, papers, authors, citations, "
    "or numerical values. Facets are short concepts. You see no evidence, answer, relevance label, or score."
)
ANAPHORA = re.compile(r"\b(introduced|both factors|this method|this model|proposed|it|they)\b", re.I)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower, upper = int(index), min(int(index) + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def is_vague(question: str) -> bool:
    return len(re.findall(r"\b\w+\b", question)) <= 8 or bool(ANAPHORA.search(question))


def mean_metrics(rows: list[dict]) -> dict[str, float]:
    keys = rows[0]
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18083)
    args = parser.parse_args()
    source = ROOT / "self-revisev0.5" / "workspace" / "cpu-v051-test-r1"
    protocol = json.loads((ROOT / "self-revisev0.6/artifacts/p2-query-planner-r1/protocol.json").read_text(encoding="utf-8"))
    qpath, dpath = source / "questions.json", source / "documents.json"
    if sha256(qpath) != protocol["dataset"]["questions_sha256"] or sha256(dpath) != protocol["dataset"]["documents_sha256"]:
        raise RuntimeError("frozen P2 dataset identity mismatch")
    questions = json.loads(qpath.read_text(encoding="utf-8"))
    documents = json.loads(dpath.read_text(encoding="utf-8"))
    title_by_paper = {doc["paper_id"]: doc["title"] for doc in documents}

    model_config = LocalModelConfig.from_env()
    server_config = LlamaServerConfig(Path(os.environ["RESEARCHCLAW_LLAMA_SERVER_PATH"]), port=args.port,
                                      startup_timeout_seconds=30, request_timeout_seconds=30,
                                      parallel_slots=1, max_restarts=0)
    manager = LlamaServerManager(model_config, server_config, args.runtime_root,
                                 kv_geometry={"layers": 24, "kv_heads": 2, "head_dim": 64, "bytes_per_element": 2})
    plans: dict[str, dict] = {}
    planner_latencies: list[float] = []
    try:
        manager.start()
        generator = LlamaServerGenerationModel(manager)
        for scope in ("given-paper", "global-diagnostic"):
            for ordinal, question in enumerate(questions, 1):
                title = title_by_paper[question["paper_id"]] if scope == "given-paper" else None
                payload = {"question": question["question"]}
                if title:
                    payload["known_paper_title"] = title
                request = GenerationRequest(messages=(
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ), max_tokens=160, temperature=0, json_schema=SCHEMA)
                result = generator.generate(request, timeout_seconds=30)
                plan = normalize_local_query_plan(question["question"], result.parsed)
                key = f'{scope}:{question["question_id"]}'
                plans[key] = {
                    "question_id": question["question_id"], "scope": scope, "input": payload,
                    "plan": plan, "raw": result.parsed, "schema_valid": result.schema_valid,
                    "latency_seconds": result.metrics.total_seconds,
                }
                planner_latencies.append(result.metrics.total_seconds)
                print("plan", scope, ordinal, flush=True)
    finally:
        manager.stop()

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RESEARCHCLAW_CPU_LOCAL_ONLY="true")
    embedder = CPUEmbedding("BAAI/bge-small-en-v1.5", BGE_REVISION)
    tokenizer = embedder._load().tokenizer
    windows, owners = [], []
    for index, document in enumerate(documents):
        for window in source_windows(document["text"], tokenizer, prefix=document["section"] + "\n", maximum=500):
            windows.append(document["section"] + "\n" + window["text"])
            owners.append(index)
    document_vectors = np.asarray(embedder.encode(windows), dtype=np.float32)
    all_queries = []
    for scope in ("given-paper", "global-diagnostic"):
        for question in questions:
            title = title_by_paper[question["paper_id"]] if scope == "given-paper" else None
            arms = {
                "baseline": {"queries": [question["question"]]},
                "rule": deterministic_query_plan(question["question"], paper_title=title),
                "local-qwen": plans[f'{scope}:{question["question_id"]}']["plan"],
            }
            for plan in arms.values():
                all_queries.extend(plan["queries"])
    unique_queries = list(dict.fromkeys(all_queries))
    query_vectors = np.asarray(embedder.encode([
        "Represent this sentence for searching relevant passages: " + query for query in unique_queries
    ]), dtype=np.float32)
    vector_by_query = dict(zip(unique_queries, query_vectors))
    token = lambda text: re.findall(r"\w+", text.lower())
    scope_indices = {"global-diagnostic": list(range(len(documents)))}
    for paper_id in title_by_paper:
        scope_indices[paper_id] = [index for index, doc in enumerate(documents) if doc["paper_id"] == paper_id]
    bm25 = {key: BM25Okapi([token(documents[index]["text"]) for index in indices])
            for key, indices in scope_indices.items()}

    existing = json.loads((ROOT / "self-revisev0.5/v0.5.1/test/retrieval.json").read_text(encoding="utf-8"))
    frozen_rrf = {row["question_id"]: [doc["id"] for doc in row["rankings"]["RRF"]]
                  for row in existing["rows"]}
    records = []
    for scope in ("given-paper", "global-diagnostic"):
        for question in questions:
            scope_key = question["paper_id"] if scope == "given-paper" else scope
            indices = scope_indices[scope_key]
            title = title_by_paper[question["paper_id"]] if scope == "given-paper" else None
            arms = {
                "baseline": {"intent": "original", "queries": [question["question"]], "facets": []},
                "rule": deterministic_query_plan(question["question"], paper_title=title),
                "local-qwen": plans[f'{scope}:{question["question_id"]}']["plan"],
            }
            for arm, plan in arms.items():
                fused = defaultdict(float)
                query_weight = 1.0 / len(plan["queries"])
                for query in plan["queries"]:
                    lexical = bm25[scope_key].get_scores(token(query))
                    lex_order = [indices[int(i)] for i in np.argsort(-lexical)[:80]]
                    window_scores = document_vectors @ vector_by_query[query]
                    dense_scores = {index: float("-inf") for index in indices}
                    for window_index, owner in enumerate(owners):
                        if owner in dense_scores:
                            dense_scores[owner] = max(dense_scores[owner], float(window_scores[window_index]))
                    dense_order = sorted(indices, key=lambda index: (-dense_scores[index], documents[index]["id"]))[:80]
                    for order in (lex_order, dense_order):
                        for rank, index in enumerate(order, 1):
                            fused[index] += query_weight / (60 + rank)
                ranking = sorted(indices, key=lambda index: (-fused[index], documents[index]["id"]))[:40]
                ranking_ids = [documents[index]["id"] for index in ranking]
                gold = {item: 1 for item in question["gold"]}
                metrics = {**retrieval_metrics(ranking_ids, gold, k=5),
                           "Precision@1": retrieval_metrics(ranking_ids, gold, k=1)["Precision@1"],
                           "CandidateRecall@40": retrieval_metrics(ranking_ids, gold, k=40)["Recall@40"]}
                records.append({"scope": scope, "question_id": question["question_id"],
                                "question": question["question"], "vague": is_vague(question["question"]),
                                "arm": arm, "plan": plan, "ranking": ranking_ids, "metrics": metrics})

    summary = {}
    for scope in ("given-paper", "global-diagnostic"):
        summary[scope] = {}
        for arm in ("baseline", "rule", "local-qwen"):
            rows = [record["metrics"] for record in records if record["scope"] == scope and record["arm"] == arm]
            vague = [record["metrics"] for record in records if record["scope"] == scope and record["arm"] == arm and record["vague"]]
            summary[scope][arm] = {"all": mean_metrics(rows), "vague": mean_metrics(vague), "vague_questions": len(vague)}
    deltas = {}
    for scope in summary:
        deltas[scope] = {
            metric: summary[scope]["local-qwen"]["all"][metric] - summary[scope]["baseline"]["all"][metric]
            for metric in protocol["acceptance"]["primary_metrics"]
        }
        deltas[scope]["vague_nDCG@5"] = (
            summary[scope]["local-qwen"]["vague"]["nDCG@5"] - summary[scope]["baseline"]["vague"]["nDCG@5"]
        )
    exact_baseline = all(
        record["ranking"] == frozen_rrf[record["question_id"]]
        for record in records if record["scope"] == "given-paper" and record["arm"] == "baseline"
    )
    payload = {
        "schema_version": 1, "task_id": protocol["task_id"],
        "created_at": datetime.now(timezone.utc).isoformat(), "iteration": 1,
        "dataset": {"questions": len(questions), "documents": len(documents), "papers": len(title_by_paper),
                    "questions_sha256": sha256(qpath), "documents_sha256": sha256(dpath)},
        "model_identity": manager.model_identity, "runtime_identity": manager.runtime_identity,
        "planner": {"requests": len(plans), "schema_valid": sum(item["schema_valid"] is True for item in plans.values()),
                    "latency_p50_seconds": statistics.median(planner_latencies),
                    "latency_p95_seconds": percentile(planner_latencies, 0.95), "plans": list(plans.values())},
        "retrieval": {"baseline_exactly_reproduces_v051_given_paper_rrf": exact_baseline,
                      "summary": summary, "local_qwen_minus_baseline": deltas, "records": records},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "planner": {key: value for key, value in payload["planner"].items() if key != "plans"},
                      "exact_baseline": exact_baseline, "deltas": deltas}, ensure_ascii=False))


if __name__ == "__main__":
    main()
