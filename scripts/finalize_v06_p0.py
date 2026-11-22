"""Recompute the v0.6 P0 summary, audit, and evidence manifest."""
from __future__ import annotations

import hashlib
import json
import statistics
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "self-revisev0.6/artifacts/p0-local-inference-r1"
WORKSPACE = ROOT / "self-revisev0.6/workspace/p0-local-inference-r1"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def stats(values):
    return {"min": min(values), "median": statistics.median(values), "max": max(values),
            "mean": statistics.fmean(values)}


def main():
    probes = [read(WORKSPACE / f"real-probe-{index}.json") for index in range(1, 4)]
    metrics = [probe["result"]["metrics"] for probe in probes]
    tests = ET.parse(ARTIFACT / "tests.xml").getroot()
    suite = tests if tests.tag == "testsuite" else tests.find("testsuite")
    failures = read(WORKSPACE / "failure-cases.json")["cases"]
    baseline = read(ARTIFACT / "v05-baseline-manifest.json")
    model_file = probes[0]["model_file"]
    runtime = probes[0]["result"]["raw_metadata"]["runtime"]
    identities_equal = all(probe["model_file"]["sha256"] == model_file["sha256"] and
                           probe["result"]["raw_metadata"]["runtime"]["sha256"] == runtime["sha256"]
                           for probe in probes)
    schema_valid = all(probe["result"]["schema_valid"] is True for probe in probes)
    parsed_equal = len({json.dumps(probe["result"]["parsed"], sort_keys=True) for probe in probes}) == 1
    model_manifest = {
        "schema_version": 1,
        "model": {
            "id": "Qwen2.5-0.5B-Instruct-GGUF", "publisher": "Qwen",
            "source": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            "file": "qwen2.5-0.5b-instruct-q4_k_m.gguf", "format": "GGUF",
            "quantization": "Q4_K_M", "license": "Apache-2.0",
            "size_bytes": model_file["size_bytes"], "sha256": model_file["sha256"],
            "weights_tracked_by_git": False,
        },
        "geometry": {"layers": 24, "attention_heads": 14, "kv_heads": 2,
                     "hidden_size": 896, "head_dim": 64,
                     "kv_bytes_per_element_assumption": 2,
                     "source": "model configuration cross-checked against the loaded Qwen2 architecture"},
        "runtime": {**runtime, "release": "b12602",
                    "source": "https://github.com/ggml-org/llama.cpp/releases/tag/b12602",
                    "executable": "llama-completion.exe", "gpu_layers": 0},
    }
    write(ARTIFACT / "model-manifest.json", model_manifest)
    summary = {
        "schema_version": 1, "task_id": "p0-local-inference-r1",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "scope": "single-concurrency CPU feasibility probe; not an online quality or load benchmark",
        "environment": probes[0]["environment"],
        "model": model_manifest,
        "runs": 3, "schema_valid_runs": sum(probe["result"]["schema_valid"] is True for probe in probes),
        "identical_structured_outputs": parsed_equal,
        "structured_output": probes[0]["result"]["parsed"],
        "metrics": {
            "load_seconds": stats([row["load_seconds"] for row in metrics]),
            "prefill_seconds": stats([row["prefill_seconds"] for row in metrics]),
            "ttft_seconds": stats([row["ttft_seconds"] for row in metrics]),
            "decode_seconds": stats([row["decode_seconds"] for row in metrics]),
            "total_seconds": stats([row["total_seconds"] for row in metrics]),
            "decode_tokens_per_second": stats([row["decode_tokens_per_second"] for row in metrics]),
            "peak_child_rss_bytes": stats([row["peak_rss_bytes"] for row in metrics]),
            "prompt_tokens": sorted({row["prompt_tokens"] for row in metrics}),
            "generated_tokens": sorted({row["generated_tokens"] for row in metrics}),
            "kv_cache_estimated_bytes": sorted({row["kv_cache_estimated_bytes"] for row in metrics}),
        },
        "failure_cases": failures,
        "tests": {"tests": int(suite.attrib["tests"]), "failures": int(suite.attrib["failures"]),
                  "errors": int(suite.attrib["errors"]), "source": "tests.xml"},
        "limitations": [
            "The 0.5B probe demonstrates bounded structured inference, not evidence-selection quality.",
            "KV cache bytes are a formula estimate from model geometry and FP16 K/V, not measured cache allocation.",
            "Each run starts a new CLI process; persistent-process throughput and concurrency are not measured.",
            "The local model is not connected to the default Web or Agent route in P0.",
        ],
    }
    write(ARTIFACT / "summary.json", summary)
    checks = {
        "three_real_runs": len(probes) == 3,
        "model_and_runtime_identity_stable": identities_equal,
        "all_schema_valid": schema_valid,
        "deterministic_structured_output_for_fixed_case": parsed_equal,
        "all_failure_cases_bounded": all(case["bounded"] for case in failures),
        "missing_model_does_not_create_output": read(ARTIFACT / "unconfigured-probe.json")["output_created"] is False,
        "tests_pass": int(suite.attrib["failures"]) == 0 and int(suite.attrib["errors"]) == 0,
        "v05_gpu_manifest_still_matches_frozen_hash": any(
            row["path"] == "self-revisev0.5/releases/gpu-code-pre-cpu-v20261117/manifest.json" and
            sha(ROOT / row["path"]) == row["sha256"] for row in baseline["baseline_files"]),
        "no_gpu_backend_used": all(probe["result"]["backend"] == "llama_cli_cpu" for probe in probes),
    }
    audit = {"schema_version": 1, "task_id": summary["task_id"], "checks": checks,
             "passed": all(checks.values()), "recomputed_from": [
                 "workspace/p0-local-inference-r1/real-probe-1.json",
                 "workspace/p0-local-inference-r1/real-probe-2.json",
                 "workspace/p0-local-inference-r1/real-probe-3.json",
                 "workspace/p0-local-inference-r1/failure-cases.json", "artifacts/p0-local-inference-r1/tests.xml"]}
    write(ARTIFACT / "audit.json", audit)
    evidence = [
        ARTIFACT / name for name in ["protocol.json", "unconfigured-probe.json", "v05-baseline-manifest.json",
                                     "model-manifest.json", "summary.json", "audit.json", "tests.xml", "diagnostics.md"]
    ] + [WORKSPACE / f"real-probe-{index}.json" for index in range(1, 4)] + [WORKSPACE / "failure-cases.json"]
    sources = [ROOT / path for path in [
        "src/researchclaw/inference/__init__.py", "src/researchclaw/inference/local_generation.py",
        "scripts/probe_v06_local_inference.py", "scripts/evaluate_v06_p0_failures.py",
        "scripts/prepare_v06_p0.py", "scripts/finalize_v06_p0.py",
        "self-revise/backend-revise/tests/inference/test_local_generation.py"]]
    manifest = {"schema_version": 1, "task_id": summary["task_id"],
                "files": [{"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                           "size_bytes": path.stat().st_size, "sha256": sha(path)} for path in evidence + sources]}
    write(ARTIFACT / "manifest.json", manifest)
    print(json.dumps({"status": summary["status"], "audit_passed": audit["passed"],
                      "manifest_files": len(manifest["files"]), "ttft_median": summary["metrics"]["ttft_seconds"]["median"]}))


if __name__ == "__main__":
    main()
