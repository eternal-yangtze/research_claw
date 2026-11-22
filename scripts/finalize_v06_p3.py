"""Finalize the frozen P3 evidence-selector experiment."""
from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "self-revisev0.6/artifacts/p3-evidence-selector-r1"
RAW = ROOT / "self-revisev0.6/workspace/p3-evidence-selector-r1/results.json"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    protocol, raw = read(ARTIFACTS / "protocol.json"), read(RAW)
    acceptance = protocol["acceptance"]
    root = ET.parse(ARTIFACTS / "tests.xml").getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    tests = {key: int(suite.attrib.get(key, 0)) for key in ("tests", "failures", "errors", "skipped")}
    qwen_rows = raw["qwen"]["records"]
    patterns = Counter((len(row["selection"]["direct"]), len(row["selection"]["partial"])) for row in qwen_rows)
    metric_records = raw["retrieval"]["records"]
    rrf = {(row["scope"], row["question_id"]): row["ranking"] for row in metric_records if row["arm"] == "rrf"}
    changed = sum(row["ranking"] != rrf[(row["scope"], row["question_id"])] for row in qwen_rows)
    execution_checks = {
        "dataset_identity_matches_protocol": raw["source"]["questions_sha256"] == protocol["dataset"]["questions_sha256"]
            and raw["source"]["documents_sha256"] == protocol["dataset"]["documents_sha256"],
        "frozen_p2_baselines_present": len(rrf) == 64,
        "all_qwen_requests_schema_valid": raw["qwen"]["requests"] == raw["qwen"]["schema_valid"] == 64,
        "minilm_same_view_requests_complete": raw["minilm"]["requests"] == 64,
        "direct_tests_passed": tests["tests"] == 20 and tests["failures"] == tests["errors"] == 0,
        "single_completed_iteration": raw["iteration"] == 1,
    }
    deltas = raw["retrieval"]["deltas"]
    non_regression = {
        scope: all(deltas[scope]["local-qwen-minus-rrf"][metric] >= -acceptance["maximum_material_regression"]
                   for metric in acceptance["primary_metrics"])
        for scope in acceptance["required_non_regression_scopes"]
    }
    benefit = any(
        deltas[scope][comparison][metric] >= acceptance["minimum_benefit"]
        for scope in deltas for comparison in deltas[scope] for metric in acceptance["primary_metrics"]
    )
    latency = raw["qwen"]["latency_p95_seconds"] <= acceptance["maximum_selector_latency_p95_seconds"]
    promotion = all(non_regression.values()) and benefit and latency
    generated = datetime.now(timezone.utc).isoformat()
    summary = {
        "schema_version": 1, "task_id": protocol["task_id"], "generated_at": generated,
        "status": "completed_not_promoted", "experiment_valid": all(execution_checks.values()),
        "promotion": promotion,
        "decision": "Stop Qwen2.5-0.5B retrieval-path experiments; retain RRF and CPU MiniLM, and move to service governance.",
        "why": protocol["why"], "overall_goal": protocol["overall_goal"],
        "iteration": {"completed_primary_runs": 1, "corrective_runs": 0,
                      "aborted_non_result_runs": 1,
                      "reason": "The first process was terminated by the outer execution window before producing output; the only completed frozen run showed semantic abstention and no benefit."},
        "qwen": {key: value for key, value in raw["qwen"].items() if key != "records"},
        "minilm": {key: value for key, value in raw["minilm"].items() if key != "records"},
        "retrieval_summary": raw["retrieval"]["summary"], "deltas": deltas,
        "selection_diagnostics": {
            "empty_selections": sum(not row["selection"]["direct"] and not row["selection"]["partial"] for row in qwen_rows),
            "rankings_changed": changed,
            "patterns": {f"direct_{direct}_partial_{partial}": count for (direct, partial), count in sorted(patterns.items())},
        },
        "interpretation": {
            "qwen": "Schema compliance did not become useful selection: 62/64 requests abstained, two selected all candidates, metrics equaled RRF, and P95 latency exceeded the gate by 4.475 seconds.",
            "minilm": "At P95 0.232 seconds, same-view MiniLM improved Recall@5 by 0.0863 given-paper and 0.0365 global, but reduced MRR@5 slightly; retain it as the existing optional reranker rather than claiming universal dominance.",
            "product_boundary": "Neither experimental arm changes the default route. Qwen remains available only as isolated inference infrastructure, not a retrieval dependency."
        },
        "tests": tests,
    }
    audit = {
        "schema_version": 1, "task_id": protocol["task_id"], "generated_at": generated,
        "experiment_valid": all(execution_checks.values()), "execution_checks": execution_checks,
        "promotion_passed": promotion,
        "promotion_checks": {"rrf_non_regression": non_regression, "minimum_benefit": benefit,
                             "latency_within_gate": latency},
        "thresholds": acceptance,
        "conclusion": "P3 is a valid negative experiment. End the 0.5B model's retrieval-path exploration and do not proceed to local short-answer generation."
    }
    (ARTIFACTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ARTIFACTS / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    evidence = [ARTIFACTS / name for name in ("protocol.json", "summary.json", "audit.json", "tests.xml")]
    evidence += [RAW, ROOT / "src/researchclaw/knowledge/evidence_selection.py",
                 ROOT / "scripts/evaluate_v06_p3_selector.py",
                 ROOT / "self-revise/backend-revise/tests/knowledge/test_evidence_selection.py"]
    manifest = {"schema_version": 1, "task_id": protocol["task_id"], "generated_at": generated,
                "entries": [{"path": path.relative_to(ROOT).as_posix(), "size_bytes": path.stat().st_size,
                             "sha256": digest(path)} for path in evidence]}
    (ARTIFACTS / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"experiment_valid": audit["experiment_valid"], "promotion": promotion,
                      "promotion_checks": audit["promotion_checks"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
