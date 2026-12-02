"""Freeze the v0.6 P0 baseline and local-inference probe protocol."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "self-revisev0.6" / "artifacts" / "p0-local-inference-r1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def identity(relative: str) -> dict:
    path = ROOT / relative
    return {"path": relative.replace("\\", "/"), "size_bytes": path.stat().st_size, "sha256": sha256(path)}


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def write(name: str, value: dict) -> None:
    path = OUT / name
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    baseline_files = [
        "self-revisev0.5/releases/gpu-code-pre-cpu-v20261117/manifest.json",
        "self-revisev0.5/v0.5.1/实验报告.md",
        "self-revisev0.5/v0.5.1/test/protocol.json",
        "self-revisev0.5/v0.5.1/test/summary.json",
        "scripts/serve_backend_cpu.py",
        "scripts/serve_gpu_models.py",
        "src/researchclaw/knowledge/neural_models.py",
        "src/researchclaw/knowledge/cpu_models.py",
    ]
    implementation_files = [
        "src/researchclaw/inference/__init__.py",
        "src/researchclaw/inference/local_generation.py",
        "scripts/probe_v06_local_inference.py",
        "scripts/evaluate_v06_p0_failures.py",
        "scripts/prepare_v06_p0.py",
        "self-revise/backend-revise/tests/inference/test_local_generation.py",
        "config/cpu.env.example",
        "pyproject.toml",
    ]
    status = git("status", "--short").splitlines()
    baseline = {
        "schema_version": 1,
        "created_at": now,
        "git": {"revision": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
                "dirty": bool(status), "status": status},
        "decision": {
            "default": "v0.5.1 CPU path remains unchanged during P0",
            "gpu": "v0.5 GPU interfaces are frozen, explicit, and disabled by default for v0.6",
            "local_generation": "new adapter is opt-in and not connected to Web or Agent defaults",
        },
        "baseline_files": [identity(path) for path in baseline_files],
        "implementation_files": [identity(path) for path in implementation_files],
    }
    write("v05-baseline-manifest.json", baseline)
    protocol = {
        "schema_version": 1,
        "created_at": now,
        "task_id": "p0-local-inference-r1",
        "objective": "Prove an explicit, CPU-only, quantized Qwen generation path without changing online routing",
        "candidate": {
            "family": "Qwen Instruct",
            "size_preference": "0.5B first; 1.5B only if quality requires it",
            "format": "GGUF", "quantization": "Q4_K_M", "backend": "llama-cpp-python CPU",
        },
        "cases": [
            "missing model path is a bounded diagnostic and does not download",
            "fixture JSON output is schema validated",
            "context overflow is rejected before generation",
            "invalid JSON/schema is not silently accepted",
            "real Chinese research query produces intent and English retrieval queries",
        ],
        "metrics": ["load_seconds", "prompt_tokens", "generated_tokens", "prefill_seconds",
                    "ttft_seconds", "decode_seconds", "decode_tokens_per_second",
                    "process_rss_delta_bytes", "kv_cache_estimated_bytes"],
        "constraints": {
            "temperature": 0, "single_concurrency": True, "no_gpu_layers": True,
            "no_implicit_download": True, "no_online_route_change": True,
            "prefill_policy": "null with reason when the Python streaming API cannot expose prompt-eval timing",
        },
        "environment": {
            "platform": platform.platform(), "python": platform.python_version(),
            "processor": platform.processor(), "logical_cpu": psutil.cpu_count(),
            "physical_cpu": psutil.cpu_count(logical=False),
            "memory_total_bytes": psutil.virtual_memory().total,
            "memory_available_bytes": psutil.virtual_memory().available,
        },
        "code_revision": baseline["git"]["revision"],
        "implementation_files": baseline["implementation_files"],
    }
    write("protocol.json", protocol)
    try:
        env = {key: value for key, value in os.environ.items() if not key.startswith("RESEARCHCLAW_LOCAL_")}
        attempt = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/probe_v06_local_inference.py"),
             "--output", str(ROOT / "self-revisev0.6/workspace/p0-local-inference-r1/unconfigured.json")],
            cwd=ROOT, env=env, text=True, capture_output=True, timeout=30,
        )
        missing = {"attempted_at": now, "exit_code": attempt.returncode,
                   "stdout": attempt.stdout[-2000:], "stderr": attempt.stderr[-4000:],
                   "expected_failure": attempt.returncode != 0 and "RESEARCHCLAW_LOCAL_MODEL_PATH" in attempt.stderr,
                   "output_created": (ROOT / "self-revisev0.6/workspace/p0-local-inference-r1/unconfigured.json").exists()}
    except subprocess.TimeoutExpired:
        missing = {"attempted_at": now, "expected_failure": False, "error": "unconfigured probe timed out"}
    write("unconfigured-probe.json", missing)
    print(json.dumps({"output": str(OUT), "baseline_files": len(baseline_files),
                      "implementation_files": len(implementation_files),
                      "unconfigured_expected_failure": missing.get("expected_failure")}))


if __name__ == "__main__":
    main()
