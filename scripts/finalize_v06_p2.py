"""Finalize the frozen P2 planner experiment without metric-driven iteration."""
from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "self-revisev0.6/artifacts/p2-query-planner-r1"
RAW = ROOT / "self-revisev0.6/workspace/p2-query-planner-r1/results.json"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    protocol, raw = read(ARTIFACTS / "protocol.json"), read(RAW)
    acceptance = protocol["acceptance"]
    records = raw["retrieval"]["records"]
    deltas = raw["retrieval"]["local_qwen_minus_baseline"]
    tests_root = ET.parse(ARTIFACTS / "tests.xml").getroot()
    suite = tests_root if tests_root.tag == "testsuite" else tests_root.find("testsuite")
    tests = {key: int(suite.attrib.get(key, 0)) for key in ("tests", "failures", "errors", "skipped")}
    paired = {}
    for scope in protocol["scopes"]:
        baseline = {row["question_id"]: row for row in records if row["scope"] == scope and row["arm"] == "baseline"}
        qwen = {row["question_id"]: row for row in records if row["scope"] == scope and row["arm"] == "local-qwen"}
        differences = [qwen[qid]["metrics"]["nDCG@5"] - row["metrics"]["nDCG@5"] for qid, row in baseline.items()]
        paired[scope] = {"wins": sum(value > 1e-12 for value in differences),
                         "losses": sum(value < -1e-12 for value in differences),
                         "ties": sum(abs(value) <= 1e-12 for value in differences)}
    plan_rows = raw["planner"]["plans"]
    expansion_counts = [len(row["plan"]["queries"]) - 1 for row in plan_rows]
    duplicate_after_normalization = sum(
        len(row["plan"]["queries"]) != len({query.casefold() for query in row["plan"]["queries"]})
        for row in plan_rows
    )
    execution_checks = {
        "dataset_identity_matches_protocol": raw["dataset"]["questions_sha256"] == protocol["dataset"]["questions_sha256"]
            and raw["dataset"]["documents_sha256"] == protocol["dataset"]["documents_sha256"],
        "v051_given_paper_baseline_exactly_reproduced": raw["retrieval"]["baseline_exactly_reproduces_v051_given_paper_rrf"],
        "all_plans_schema_valid": raw["planner"]["schema_valid"] == raw["planner"]["requests"] == 64,
        "duplicates_removed": duplicate_after_normalization == 0,
        "planner_latency_within_gate": raw["planner"]["latency_p95_seconds"] <= acceptance["maximum_planner_latency_p95_seconds"],
        "direct_tests_passed": tests["tests"] == 18 and tests["failures"] == tests["errors"] == 0,
        "single_frozen_iteration": raw["iteration"] == 1,
    }
    non_regression = {
        scope: all(deltas[scope][metric] >= -acceptance["maximum_material_regression"]
                   for metric in acceptance["primary_metrics"])
        for scope in acceptance["required_non_regression_scopes"]
    }
    benefit = any(
        deltas[scope][metric] >= acceptance["minimum_benefit"]
        for scope in deltas for metric in acceptance["primary_metrics"]
    ) or any(deltas[scope]["vague_nDCG@5"] >= acceptance["minimum_benefit"] for scope in deltas)
    promotion_checks = {"non_regression": non_regression, "minimum_benefit": benefit}
    promotion = all(non_regression.values()) and benefit
    generated = datetime.now(timezone.utc).isoformat()
    summary = {
        "schema_version": 1, "task_id": protocol["task_id"], "generated_at": generated,
        "status": "completed_not_promoted", "experiment_valid": all(execution_checks.values()),
        "promotion": promotion, "decision": "Keep original-query RRF as the default; stop the current local Qwen planner use case.",
        "why": protocol["why"], "overall_goal": protocol["overall_goal"],
        "iteration": {"primary_runs": 1, "corrective_runs": 0,
                      "reason": "Observed regression is semantic, not a mechanical evaluation defect; no metric-driven prompt tuning."},
        "planner": {key: value for key, value in raw["planner"].items() if key != "plans"},
        "retrieval_summary": raw["retrieval"]["summary"],
        "local_qwen_minus_baseline": deltas, "paired_ndcg": paired,
        "plan_diagnostics": {"mean_expansions": sum(expansion_counts) / len(expansion_counts),
                             "zero_expansion_plans": sum(value == 0 for value in expansion_counts),
                             "duplicate_after_normalization": duplicate_after_normalization},
        "interpretation": {
            "positive": "CPU planning met schema and latency gates; global candidate Recall@40 increased from 0.6000 to 0.6313.",
            "blocking": "Top-5 Recall, MRR, and nDCG materially regressed in both scopes; extra candidates were not ranked into useful top-5 evidence.",
            "failure_modes": ["near-duplicate paraphrases dilute fusion", "short expansions lose comparison constraints",
                              "metadata field name emitted as a query", "vague questions remain unresolved"],
            "quality_boundary": "This previously exposed 32-question set supports an engineering stop decision, not an independent generalization claim."
        },
        "test_limitations": {"direct": tests,
            "database_dependent_attempt": "20 passed, 5 failed before assertions because PostgreSQL was unavailable; excluded from direct P2 JUnit."},
    }
    audit = {
        "schema_version": 1, "task_id": protocol["task_id"], "generated_at": generated,
        "experiment_valid": all(execution_checks.values()), "execution_checks": execution_checks,
        "promotion_passed": promotion, "promotion_checks": promotion_checks,
        "thresholds": acceptance,
        "conclusion": "P2 is complete as a valid negative experiment. Do not connect this planner to the default or opt-in retrieval route."
    }
    (ARTIFACTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ARTIFACTS / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    evidence = [ARTIFACTS / name for name in ("protocol.json", "summary.json", "audit.json", "tests.xml")]
    evidence += [RAW, ROOT / "src/researchclaw/knowledge/query_planning.py",
                 ROOT / "scripts/evaluate_v06_p2_planner.py",
                 ROOT / "self-revise/backend-revise/tests/knowledge/test_query_planning.py"]
    manifest = {"schema_version": 1, "task_id": protocol["task_id"], "generated_at": generated,
                "entries": [{"path": path.relative_to(ROOT).as_posix(), "size_bytes": path.stat().st_size,
                             "sha256": digest(path)} for path in evidence]}
    (ARTIFACTS / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"experiment_valid": audit["experiment_valid"], "promotion": promotion,
                      "paired_ndcg": paired}, ensure_ascii=False))


if __name__ == "__main__":
    main()
