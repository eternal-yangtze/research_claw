from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .local_generation import (
    GenerationMetrics,
    GenerationRequest,
    GenerationResult,
    LocalModelConfig,
    ModelUnavailableError,
    _validate_json_schema,
    estimate_kv_cache_bytes,
    extract_json_object,
    sha256_file,
)


@dataclass(frozen=True)
class LlamaServerConfig:
    executable: Path
    host: str = "127.0.0.1"
    port: int = 18082
    startup_timeout_seconds: float = 30.0
    request_timeout_seconds: float = 60.0
    parallel_slots: int = 1
    max_restarts: int = 1

    def __post_init__(self):
        if self.host not in {"127.0.0.1", "localhost"}:
            raise ValueError("P1 local model server must bind to loopback")
        if not 1024 <= self.port <= 65535 or self.parallel_slots != 1:
            raise ValueError("valid port and exactly one P1 parallel slot are required")
        if self.startup_timeout_seconds <= 0 or self.request_timeout_seconds <= 0 or self.max_restarts < 0:
            raise ValueError("server timeouts must be positive and restart limit non-negative")


class LlamaServerManager:
    """Own one loopback-only llama-server process with bounded lifecycle operations."""

    def __init__(self, model: LocalModelConfig, server: LlamaServerConfig, runtime_root: Path,
                 *, kv_geometry: dict[str, int] | None = None) -> None:
        self.model, self.server = model, server
        self.runtime_root = runtime_root.resolve()
        self.kv_geometry = kv_geometry or {}
        self.process: subprocess.Popen | None = None
        self.start_count = 0
        self.restart_count = 0
        self._lock = threading.Lock()
        self._stdout = self._stderr = None
        self.runtime_identity: dict[str, Any] | None = None
        self.model_identity: dict[str, Any] | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.server.host}:{self.server.port}"

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self.process is not None and self.process.poll() is None:
                return self.health()
            if not self.server.executable.is_file():
                raise ModelUnavailableError(f"llama-server executable does not exist: {self.server.executable}")
            self.model_identity = self.model.validate_file(hash_file=True)
            self.runtime_identity = {"path": str(self.server.executable.resolve()),
                                     "sha256": sha256_file(self.server.executable)}
            self.runtime_root.mkdir(parents=True, exist_ok=True)
            self._stdout = (self.runtime_root / "server.stdout.log").open("ab")
            self._stderr = (self.runtime_root / "server.stderr.log").open("ab")
            command = [str(self.server.executable), "-m", str(self.model.model_path),
                       "--host", self.server.host, "--port", str(self.server.port),
                       "-c", str(self.model.context_size), "-t", str(self.model.threads),
                       "-tb", str(self.model.threads), "-b", str(self.model.batch_size),
                       "-np", "1", "-ngl", "0", "--no-webui", "--metrics", "--slots", "--no-warmup"]
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=self._stdout,
                                            stderr=self._stderr, creationflags=flags)
            self.start_count += 1
        deadline = time.monotonic() + self.server.startup_timeout_seconds
        last_error = None
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self._close_logs()
                raise RuntimeError(f"llama-server exited during startup with code {self.process.returncode}")
            try:
                return self.health(timeout=1.0)
            except Exception as error:
                last_error = error
                time.sleep(0.1)
        self.stop()
        raise TimeoutError(f"llama-server did not become ready: {type(last_error).__name__ if last_error else 'unknown'}")

    def health(self, timeout: float = 2.0) -> dict[str, Any]:
        return self._json("GET", "/health", timeout=timeout)

    def slots(self) -> list[dict[str, Any]]:
        value = self._json("GET", "/slots", timeout=2.0)
        return value if isinstance(value, list) else value.get("value", [])

    def stop(self) -> None:
        with self._lock:
            process, self.process = self.process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        self._close_logs()

    def restart(self) -> dict[str, Any]:
        if self.restart_count >= self.server.max_restarts:
            raise RuntimeError("llama-server restart limit exhausted")
        self.restart_count += 1
        self.stop()
        return self.start()

    def _close_logs(self) -> None:
        for stream in (self._stdout, self._stderr):
            if stream is not None and not stream.closed:
                stream.close()
        self._stdout = self._stderr = None

    def _json(self, method: str, path: str, payload: dict | None = None, *, timeout: float) -> Any:
        request = urllib.request.Request(self.base_url + path,
            data=None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"local model server returned HTTP {error.code}: {body[-1000:]}") from error


class LlamaServerGenerationModel:
    def __init__(self, manager: LlamaServerManager) -> None:
        self.manager = manager
        self._request_lock = threading.Lock()

    def generate(self, request: GenerationRequest, *, timeout_seconds: float) -> GenerationResult:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        queued = time.perf_counter()
        if not self._request_lock.acquire(timeout=timeout_seconds):
            raise TimeoutError("local model server slot was not available before the deadline")
        queue_wait = time.perf_counter() - queued
        try:
            if self.manager.process is None or self.manager.process.poll() is not None:
                raise ModelUnavailableError("local model server is not running")
            max_tokens = min(request.max_tokens or self.manager.model.max_output_tokens,
                             self.manager.model.max_output_tokens)
            payload: dict[str, Any] = {"model": self.manager.model.model_id,
                "messages": list(request.messages), "max_tokens": max_tokens,
                "temperature": request.temperature, "seed": self.manager.model.seed,
                "stream": False}
            if request.json_schema is not None:
                payload["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "researchclaw_structured_output", "strict": True, "schema": request.json_schema}}
            started = time.perf_counter()
            value = self.manager._json("POST", "/v1/chat/completions", payload,
                                       timeout=min(timeout_seconds - queue_wait,
                                                   self.manager.server.request_timeout_seconds))
            ended = time.perf_counter()
            choice = value["choices"][0]
            text = str(choice["message"].get("content") or "")
            parsed, valid = None, None
            if request.json_schema is not None:
                parsed = extract_json_object(text)
                _validate_json_schema(parsed, request.json_schema)
                valid = True
            usage, timings = value.get("usage") or {}, value.get("timings") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
            generated_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
            prefill = float(timings["prompt_ms"]) / 1000 if timings.get("prompt_ms") is not None else None
            decode = float(timings["predicted_ms"]) / 1000 if timings.get("predicted_ms") is not None else None
            ttft_estimate = prefill + (decode / generated_tokens if decode and generated_tokens else 0) if prefill is not None else None
            kv, kv_reason = self._kv(prompt_tokens + generated_tokens)
            return GenerationResult(text=text, parsed=parsed, schema_valid=valid,
                finish_reason=choice.get("finish_reason"), model_id=self.manager.model.model_id,
                model_sha256=self.manager.model.model_sha256, quantization=self.manager.model.quantization,
                backend="llama_server_cpu", metrics=GenerationMetrics(
                    load_seconds=None, queue_wait_seconds=queue_wait, prompt_tokens=prompt_tokens,
                    generated_tokens=generated_tokens, prefill_seconds=prefill,
                    prefill_unavailable_reason=None if prefill is not None else "server timings unavailable",
                    ttft_seconds=ttft_estimate, decode_seconds=decode, total_seconds=ended - started,
                    decode_tokens_per_second=timings.get("predicted_per_second"),
                    kv_cache_estimated_bytes=kv, kv_cache_estimate_reason=kv_reason),
                raw_metadata={"id": value.get("id"), "system_fingerprint": value.get("system_fingerprint"),
                              "usage": usage, "timings": timings, "ttft_is_estimate": True,
                              "server_pid": self.manager.process.pid, "server_start_count": self.manager.start_count})
        finally:
            self._request_lock.release()

    def _kv(self, tokens: int) -> tuple[int | None, str | None]:
        required = {"layers", "kv_heads", "head_dim"}
        if tokens < 1 or not required.issubset(self.manager.kv_geometry):
            return None, "model KV geometry or token count unavailable"
        return estimate_kv_cache_bytes(layers=self.manager.kv_geometry["layers"], tokens=tokens,
            kv_heads=self.manager.kv_geometry["kv_heads"], head_dim=self.manager.kv_geometry["head_dim"],
            bytes_per_element=self.manager.kv_geometry.get("bytes_per_element", 2)), \
            "formula estimate from verified model geometry; server allocation not measured"
