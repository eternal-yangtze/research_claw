"""Train and evaluate the frozen P4T CPU relevance fusion head."""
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

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchclaw.knowledge.benchmark_metrics import retrieval_metrics
from researchclaw.knowledge.cpu_models import CPUReranker
from researchclaw.knowledge.gpu_client import MINILM_REVISION
from researchclaw.knowledge.trained_relevance import relevance_features


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower, upper = int(index), min(int(index) + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def score_group(labels: list[int], scores: list[float]) -> dict[str, float]:
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    relevant = {index: int(label) for index, label in enumerate(labels)}
    return retrieval_metrics(order, relevant, k=5)


def mean(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    args = parser.parse_args()
    protocol_path = ROOT / "self-revisev0.6/artifacts/p4t-trained-relevance-r1/protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    data_path = ROOT / "self-revisev0.5/workspace/p3/training-r1/data.json"
    if sha256(data_path) != protocol["data"]["data_sha256"]:
        raise RuntimeError("P4T training data identity mismatch")
    groups = json.loads(data_path.read_text(encoding="utf-8"))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", RESEARCHCLAW_CPU_LOCAL_ONLY="true")
    minilm = CPUReranker("cross-encoder/ms-marco-MiniLM-L6-v2", MINILM_REVISION)
    prepared, inference_seconds = [], []
    for ordinal, group in enumerate(groups, 1):
        documents = [document[:600] for document in group["documents"]]
        started = time.perf_counter()
        neural = minilm.score(group["question"], documents)
        inference_seconds.append(time.perf_counter() - started)
        prepared.append({**group, "documents": documents, "minilm_scores": neural,
                         "features": relevance_features(group["question"], documents, neural)})
        print("features", ordinal, group["split"], flush=True)

    def matrix(splits: set[str]):
        rows = [row for row in prepared if row["split"] in splits]
        return np.vstack([row["features"] for row in rows]), np.asarray(
            [label for row in rows for label in row["labels"]], dtype=np.int64
        )

    train_x, train_y = matrix({"train"})
    selection = []
    for c_value in protocol["model"]["candidates_C"]:
        pipeline = Pipeline([("scale", StandardScaler()),
                             ("classifier", LogisticRegression(C=c_value, class_weight="balanced",
                                                               max_iter=1000, random_state=42))])
        pipeline.fit(train_x, train_y)
        values = []
        for row in prepared:
            if row["split"] != "validation":
                continue
            scores = pipeline.predict_proba(row["features"])[:, 1].tolist()
            values.append(score_group(row["labels"], scores))
        selection.append({"C": c_value, "metrics": mean(values)})
    selected = sorted(selection, key=lambda row: (-row["metrics"]["nDCG@5"], row["C"]))[0]
    fit_x, fit_y = matrix({"train", "validation"})
    final = Pipeline([("scale", StandardScaler()),
                      ("classifier", LogisticRegression(C=selected["C"], class_weight="balanced",
                                                        max_iter=1000, random_state=42))])
    final.fit(fit_x, fit_y)
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, args.model_output)
    loaded = joblib.load(args.model_output)

    split_metrics = {}
    for split in ("validation", "holdout"):
        base_rows, trained_rows = [], []
        for row in prepared:
            if row["split"] != split:
                continue
            base_rows.append(score_group(row["labels"], row["minilm_scores"]))
            if split == "holdout":
                trained_rows.append(score_group(row["labels"], loaded.predict_proba(row["features"])[:, 1].tolist()))
        # Validation reports the pre-refit selection score. The final model includes
        # validation in its fit and therefore must never be evaluated on it again.
        split_metrics[split] = {"minilm": mean(base_rows),
                                "trained": selected["metrics"] if split == "validation" else mean(trained_rows)}

    p3_path = ROOT / "self-revisev0.6/workspace/p3-evidence-selector-r1/results.json"
    p3 = json.loads(p3_path.read_text(encoding="utf-8"))
    source = ROOT / "self-revisev0.5/workspace/cpu-v051-test-r1"
    questions = {row["question_id"]: row for row in json.loads((source / "questions.json").read_text(encoding="utf-8"))}
    documents = {row["id"]: row for row in json.loads((source / "documents.json").read_text(encoding="utf-8"))}
    base_records = {(row["scope"], row["question_id"]): row for row in p3["retrieval"]["records"] if row["arm"] == "rrf"}
    minilm_records = {(row["scope"], row["question_id"]): row for row in p3["minilm"]["records"]}
    regression_rows, combined_seconds = [], []
    for key, base in base_records.items():
        top = base["ranking"][:10]
        views = [f'{documents[item]["title"]}\n{documents[item]["section"]}\n{documents[item]["text"][:600]}' for item in top]
        mini = minilm_records[key]
        head_started = time.perf_counter()
        probabilities = loaded.predict_proba(relevance_features(questions[key[1]]["question"], views, mini["scores"]))[:, 1]
        head_seconds = time.perf_counter() - head_started
        combined_seconds.append(mini["latency_seconds"] + head_seconds)
        order = sorted(range(10), key=lambda index: (-probabilities[index], top[index]))
        ranking = [top[index] for index in order] + base["ranking"][10:]
        gold = {item: 1 for item in questions[key[1]]["gold"]}
        regression_rows.append({"scope": key[0], "question_id": key[1], "ranking": ranking,
                                "metrics": retrieval_metrics(ranking, gold, k=5),
                                "head_seconds": head_seconds})
    p3_summary = {}
    for scope in protocol.get("p3_scopes", ["given-paper", "global-diagnostic"]):
        trained = mean([row["metrics"] for row in regression_rows if row["scope"] == scope])
        p3_summary[scope] = {"minilm": p3["retrieval"]["summary"][scope]["cpu-minilm"], "trained": trained}

    payload = {
        "schema_version": 1, "task_id": protocol["task_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data": {"sha256": sha256(data_path), "groups": len(groups), "examples": int(sum(len(row["labels"]) for row in groups)),
                 "positives": int(sum(sum(row["labels"]) for row in groups))},
        "training": {"selection": selection, "selected_C": selected["C"],
                     "train_examples": int(len(train_y)), "final_fit_examples": int(len(fit_y)),
                     "model_path": str(args.model_output), "model_sha256": sha256(args.model_output),
                     "loadable": loaded.predict_proba(fit_x[:2]).shape == (2, 2)},
        "frozen_minilm_feature_latency": {"p50_seconds": statistics.median(inference_seconds),
                                           "p95_seconds": percentile(inference_seconds, 0.95)},
        "split_metrics": split_metrics,
        "p3_regression": {"source_sha256": sha256(p3_path), "summary": p3_summary,
                          "combined_latency_p50_seconds": statistics.median(combined_seconds),
                          "combined_latency_p95_seconds": percentile(combined_seconds, 0.95),
                          "records": regression_rows},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "training": payload["training"],
                      "split_metrics": split_metrics, "p3_summary": p3_summary,
                      "p3_p95": payload["p3_regression"]["combined_latency_p95_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
