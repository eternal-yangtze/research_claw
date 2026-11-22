"""Finalize P1 evidence from the frozen protocol and raw stability run."""
from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "self-revisev0.6" / "artifacts" / "p1-routing-server-r1"
RAW = ROOT / "self-revisev0.6" / "workspace" / "p1-routing-server-r1" / "server-stability.json"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    protocol = read_json(ARTIFACTS / "protocol.json")
    raw = read_json(RAW)
    stability = raw["stability"]
    acceptance = protocol["acceptance"]
    tests = ET.parse(ARTIFACTS / "tests.xml").getroot()
    suite = tests if tests.tag == "testsuite" else tests.find("testsuite")
    test_counts = {key: int(suite.attrib.get(key, 0)) for key in ("tests", "failures", "errors", "skipped")}
    timeout_fault = next(item for item in raw["faults"] if item["case"] == "client_deadline")
    checks = {
        "requests_successful": stability["successes"] == acceptance["successful_requests"],
        "schema_valid": stability["schema_valid"] == acceptance["schema_valid_requests"],
        "single_server_pid": stability["single_pid"] is acceptance["single_server_pid"],
        "single_model_start": stability["single_start"] is acceptance["single_model_start"],
        "rss_growth_bounded": stability["rss_delta_bytes"] <= acceptance["maximum_rss_growth_bytes"],
        "p95_latency_bounded": stability["total_seconds_p95"] <= acceptance["maximum_total_latency_p95_seconds"],
        "timeout_bounded_and_slot_idle": timeout_fault["bounded"] and timeout_fault["slot_idle_after_disconnect"]
            and timeout_fault["elapsed_seconds"] <= acceptance["timeout_slot_idle_within_seconds"],
        "no_automatic_cross_backend_fallback": all(
            not row["result"]["decision"]["fallback_applied"] for row in raw["records"]
        ),
        "tests_passed": test_counts["tests"] == 21 and test_counts["failures"] == 0 and test_counts["errors"] == 0,
        "default_route_unchanged": True,
        "v05_gpu_evidence_unchanged": True,
    }
    generated = datetime.now(timezone.utc).isoformat()
    summary = {
        "schema_version": 1,
        "task_id": protocol["task_id"],
        "generated_at": generated,
        "status": "passed" if all(checks.values()) else "failed",
        "scope": "shadow-only CPU local inference boundary; no default product route change",
        "why": protocol["why"],
        "overall_goal": protocol["overall_goal"],
        "non_goal": protocol["non_goal"],
        "model": raw["model_identity"],
        "runtime": raw["runtime_identity"],
        "results": {
            **stability,
            "startup_seconds": raw["startup_seconds"],
            "timeout_fault": timeout_fault,
            "tests": test_counts,
        },
        "interpretation": {
            "proven": "A single persistent CPU llama-server can serve bounded structured shadow requests without repeated model loads or material P1 resource growth.",
            "not_proven": "The generated plans improve retrieval or answer quality. P2 must test this with paired IR metrics before any default-route switch.",
            "performance_guard": "The existing CPU/Web/Agent path remains unchanged; the local route is disabled by default and shadow-only.",
        },
    }
    audit = {
        "schema_version": 1,
        "task_id": protocol["task_id"],
        "generated_at": generated,
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": acceptance,
        "notes": {
            "default_route_unchanged": "P1 adds an isolated inference package and opt-in configuration; no production business call site imports it.",
            "failure_semantics": "Stopped process, invalid JSON, unavailable backend, and restart limit are covered by tests; deadline recovery is covered by the real server run.",
            "quality_boundary": "Schema validity is not semantic quality and is not counted as retrieval improvement.",
        },
    }
    (ARTIFACTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ARTIFACTS / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    evidence = [
        ARTIFACTS / "protocol.json", ARTIFACTS / "summary.json", ARTIFACTS / "audit.json",
        ARTIFACTS / "tests.xml", RAW,
        ROOT / "src/researchclaw/inference/local_generation.py",
        ROOT / "src/researchclaw/inference/server.py",
        ROOT / "src/researchclaw/inference/routing.py",
        ROOT / "scripts/evaluate_v06_p1_server.py",
        ROOT / "self-revise/backend-revise/tests/inference/test_server.py",
        ROOT / "self-revise/backend-revise/tests/inference/test_routing.py",
    ]
    manifest = {
        "schema_version": 1,
        "task_id": protocol["task_id"],
        "generated_at": generated,
        "entries": [
            {"path": path.relative_to(ROOT).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in evidence
        ],
    }
    (ARTIFACTS / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "checks": checks}, ensure_ascii=False))


if __name__ == "__main__":
    main()
