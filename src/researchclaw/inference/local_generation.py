from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol


class ModelUnavailableError(RuntimeError):
    """The explicitly configured local model cannot be used."""


@dataclass(frozen=True)
class LocalModelConfig:
    model_path: Path
    model_id: str
    model_sha256: str | None = None
    quantization: str = "unknown"
    context_size: int = 4096
    threads: int = 4
    batch_size: int = 128
    max_output_tokens: int = 256
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id is required")
        if self.context_size < 256 or self.threads < 1 or self.batch_size < 1 or self.max_output_tokens < 1:
            raise ValueError("context_size, threads, batch_size, and max_output_tokens must be positive")

    @classmethod
    def from_env(cls) -> "LocalModelConfig":
        raw_path = os.getenv("RESEARCHCLAW_LOCAL_MODEL_PATH", "").strip()
        if not raw_path:
            raise ModelUnavailableError("Set RESEARCHCLAW_LOCAL_MODEL_PATH to an existing GGUF file")
        path = Path(raw_path).expanduser().resolve()
        return cls(
            model_path=path,
            model_id=os.getenv("RESEARCHCLAW_LOCAL_MODEL_ID", path.stem),
            model_sha256=os.getenv("RESEARCHCLAW_LOCAL_MODEL_SHA256") or None,
            quantization=os.getenv("RESEARCHCLAW_LOCAL_MODEL_QUANTIZATION", "unknown"),
            context_size=int(os.getenv("RESEARCHCLAW_LOCAL_CONTEXT_SIZE", "4096")),
            threads=int(os.getenv("RESEARCHCLAW_LOCAL_THREADS", "4")),
            batch_size=int(os.getenv("RESEARCHCLAW_LOCAL_BATCH_SIZE", "128")),
            max_output_tokens=int(os.getenv("RESEARCHCLAW_LOCAL_MAX_OUTPUT_TOKENS", "256")),
            seed=int(os.getenv("RESEARCHCLAW_LOCAL_SEED", "0")),
        )

    def validate_file(self, *, hash_file: bool = True) -> dict[str, Any]:
        if not self.model_path.is_file():
            raise ModelUnavailableError(f"Local GGUF model does not exist: {self.model_path}")
        actual = sha256_file(self.model_path) if hash_file else None
        if self.model_sha256 and actual and actual.lower() != self.model_sha256.lower():
            raise ModelUnavailableError("Local GGUF SHA256 does not match RESEARCHCLAW_LOCAL_MODEL_SHA256")
        return {
            "path": str(self.model_path),
            "size_bytes": self.model_path.stat().st_size,
            "sha256": actual,
            "configured_sha256": self.model_sha256,
        }


@dataclass(frozen=True)
class GenerationRequest:
    messages: tuple[dict[str, str], ...]
    max_tokens: int | None = None
    temperature: float = 0.0
    json_schema: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("at least one message is required")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if self.temperature < 0:
            raise ValueError("temperature cannot be negative")


@dataclass(frozen=True)
class GenerationMetrics:
    load_seconds: float | None
    queue_wait_seconds: float
    prompt_tokens: int
    generated_tokens: int
    prefill_seconds: float | None
    prefill_unavailable_reason: str | None
    ttft_seconds: float | None
    decode_seconds: float | None
    total_seconds: float
    decode_tokens_per_second: float | None
    kv_cache_estimated_bytes: int | None
    kv_cache_estimate_reason: str | None
    peak_rss_bytes: int | None = None


@dataclass(frozen=True)
class GenerationResult:
    text: str
    parsed: Any | None
    schema_valid: bool | None
    finish_reason: str | None
    model_id: str
    model_sha256: str | None
    quantization: str
    backend: str
    metrics: GenerationMetrics
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ChatEngine(Protocol):
    def tokenize(self, text: bytes, add_bos: bool = True, special: bool = True) -> list[int]: ...
    def create_chat_completion(self, **kwargs: Any) -> Iterable[dict[str, Any]]: ...


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def extract_json_object(text: str) -> Any:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for index, char in enumerate(candidate):
            if char not in "[{":
                continue
            try:
                value, _ = decoder.raw_decode(candidate[index:])
                return value
            except json.JSONDecodeError:
                continue
        raise ValueError("model output does not contain valid JSON") from None


def estimate_kv_cache_bytes(
    *, layers: int, tokens: int, kv_heads: int, head_dim: int, bytes_per_element: int = 2, sequences: int = 1
) -> int:
    values = (layers, tokens, kv_heads, head_dim, bytes_per_element, sequences)
    if any(value < 1 for value in values):
        raise ValueError("KV cache dimensions must be positive")
    return 2 * layers * tokens * kv_heads * head_dim * bytes_per_element * sequences


def _validate_json_schema(value: Any, schema: dict[str, Any]) -> None:
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("structured output is not an allowed enum value")
    expected = schema.get("type")
    mapping = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float), "boolean": bool}
    if expected in mapping and (not isinstance(value, mapping[expected]) or expected == "integer" and isinstance(value, bool)):
        raise ValueError(f"structured output must be {expected}")
    if expected == "object":
        properties = schema.get("properties") or {}
        missing = [name for name in schema.get("required") or [] if name not in value]
        if missing:
            raise ValueError("structured output is missing: " + ", ".join(missing))
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                raise ValueError("structured output has unknown fields: " + ", ".join(unknown))
        for name, item in value.items():
            if name in properties:
                _validate_json_schema(item, properties[name])
    if expected == "array" and schema.get("items"):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", len(value)):
            raise ValueError("structured output array length is outside the allowed range")
        for item in value:
            _validate_json_schema(item, schema["items"])


class LlamaCppGenerationModel:
    """Explicit local GGUF adapter. It never downloads or changes backend."""

    def __init__(
        self,
        config: LocalModelConfig,
        *,
        engine_factory: Callable[[LocalModelConfig], ChatEngine] | None = None,
        kv_geometry: dict[str, int] | None = None,
    ) -> None:
        self.config = config
        self._engine_factory = engine_factory or self._load_llama_cpp
        self._engine: ChatEngine | None = None
        self._load_seconds: float | None = None
        self._lock = threading.Lock()
        self._kv_geometry = kv_geometry or {}

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    def _ensure_engine(self) -> ChatEngine:
        if self._engine is not None:
            return self._engine
        self.config.validate_file(hash_file=self._engine_factory == self._load_llama_cpp)
        started = time.perf_counter()
        self._engine = self._engine_factory(self.config)
        self._load_seconds = time.perf_counter() - started
        return self._engine

    @staticmethod
    def _load_llama_cpp(config: LocalModelConfig) -> ChatEngine:
        try:
            from llama_cpp import Llama
        except ImportError as error:
            raise ModelUnavailableError(
                "llama-cpp-python is not installed; install the optional local-inference dependency"
            ) from error
        return Llama(
            model_path=str(config.model_path),
            n_ctx=config.context_size,
            n_threads=config.threads,
            n_batch=config.batch_size,
            n_gpu_layers=0,
            seed=config.seed,
            verbose=False,
        )

    def generate(self, request: GenerationRequest, *, timeout_seconds: float = 120.0) -> GenerationResult:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        queue_started = time.perf_counter()
        if not self._lock.acquire(timeout=timeout_seconds):
            raise TimeoutError("local model concurrency slot was not available before the deadline")
        queue_wait = time.perf_counter() - queue_started
        try:
            deadline = queue_started + timeout_seconds
            engine = self._ensure_engine()
            if time.perf_counter() >= deadline:
                raise TimeoutError("local model deadline expired while loading")
            prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in request.messages)
            prompt_tokens = len(engine.tokenize(prompt_text.encode("utf-8"), add_bos=True, special=True))
            max_tokens = min(request.max_tokens or self.config.max_output_tokens, self.config.max_output_tokens)
            if prompt_tokens + max_tokens > self.config.context_size:
                raise ValueError(
                    f"prompt ({prompt_tokens}) + output budget ({max_tokens}) exceeds context ({self.config.context_size})"
                )
            started = time.perf_counter()
            first_token_at: float | None = None
            chunks: list[str] = []
            finish_reason: str | None = None
            usage: dict[str, Any] = {}
            stream = engine.create_chat_completion(
                messages=list(request.messages), max_tokens=max_tokens,
                temperature=request.temperature, stream=True,
            )
            for event in stream:
                now = time.perf_counter()
                if now >= deadline:
                    raise TimeoutError("local model generation exceeded its deadline")
                choice = (event.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                if content:
                    first_token_at = first_token_at or now
                    chunks.append(content)
                finish_reason = choice.get("finish_reason") or finish_reason
                usage = event.get("usage") or usage
            ended = time.perf_counter()
            text = "".join(chunks)
            generated_tokens = int(usage.get("completion_tokens") or len(engine.tokenize(text.encode("utf-8"), add_bos=False, special=True)))
            prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
            ttft = first_token_at - started if first_token_at is not None else None
            decode_seconds = ended - first_token_at if first_token_at is not None else None
            decode_rate = generated_tokens / decode_seconds if decode_seconds and decode_seconds > 0 else None
            parsed, schema_valid = None, None
            if request.json_schema is not None:
                parsed = extract_json_object(text)
                _validate_json_schema(parsed, request.json_schema)
                schema_valid = True
            kv_bytes, kv_reason = self._estimate_kv(prompt_tokens + generated_tokens)
            return GenerationResult(
                text=text, parsed=parsed, schema_valid=schema_valid, finish_reason=finish_reason,
                model_id=self.config.model_id, model_sha256=self.config.model_sha256,
                quantization=self.config.quantization, backend="llama_cpp_cpu",
                metrics=GenerationMetrics(
                    load_seconds=self._load_seconds, queue_wait_seconds=queue_wait,
                    prompt_tokens=prompt_tokens, generated_tokens=generated_tokens,
                    prefill_seconds=None,
                    prefill_unavailable_reason="llama-cpp-python streaming API does not expose prompt-eval timing portably; TTFT includes prefill",
                    ttft_seconds=ttft, decode_seconds=decode_seconds,
                    total_seconds=ended - started, decode_tokens_per_second=decode_rate,
                    kv_cache_estimated_bytes=kv_bytes, kv_cache_estimate_reason=kv_reason,
                ), raw_metadata={"usage": usage, "context_size": self.config.context_size},
            )
        finally:
            self._lock.release()

    def _estimate_kv(self, tokens: int) -> tuple[int | None, str | None]:
        required = {"layers", "kv_heads", "head_dim"}
        if not required.issubset(self._kv_geometry):
            return None, "model KV geometry was not supplied in the verified model manifest"
        size = estimate_kv_cache_bytes(
            layers=self._kv_geometry["layers"], tokens=tokens,
            kv_heads=self._kv_geometry["kv_heads"], head_dim=self._kv_geometry["head_dim"],
            bytes_per_element=self._kv_geometry.get("bytes_per_element", 2), sequences=1,
        )
        return size, "formula estimate from verified model geometry; not measured process memory"


class LlamaCliGenerationModel:
    """Pinned llama.cpp CLI adapter for hosts without a compatible Python wheel."""

    def __init__(self, config: LocalModelConfig, executable: Path, *, kv_geometry: dict[str, int] | None = None) -> None:
        self.config = config
        self.executable = executable.resolve()
        self._kv_geometry = kv_geometry or {}
        self._lock = threading.Lock()

    def validate_runtime(self) -> dict[str, Any]:
        if not self.executable.is_file():
            raise ModelUnavailableError(f"llama.cpp executable does not exist: {self.executable}")
        completed = subprocess.run(
            [str(self.executable), "--version"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=10,
        )
        if completed.returncode:
            raise ModelUnavailableError("llama.cpp executable failed its version check")
        return {"path": str(self.executable), "sha256": sha256_file(self.executable),
                "version": (completed.stdout + completed.stderr).strip()}

    def generate(self, request: GenerationRequest, *, timeout_seconds: float = 120.0) -> GenerationResult:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        queue_started = time.perf_counter()
        if not self._lock.acquire(timeout=timeout_seconds):
            raise TimeoutError("local model concurrency slot was not available before the deadline")
        queue_wait = time.perf_counter() - queue_started
        try:
            self.config.validate_file(hash_file=False)
            runtime = self.validate_runtime()
            prompt = self._qwen_prompt(request.messages)
            max_tokens = min(request.max_tokens or self.config.max_output_tokens, self.config.max_output_tokens)
            command = [
                str(self.executable), "-m", str(self.config.model_path),
                "-p", prompt, "-n", str(max_tokens), "-c", str(self.config.context_size),
                "-t", str(self.config.threads), "-tb", str(self.config.threads),
                "-b", str(self.config.batch_size), "--temp", str(request.temperature),
                "--seed", str(self.config.seed), "--simple-io", "--no-display-prompt",
                "--no-warmup", "-no-cnv", "--log-colors", "off",
            ]
            if request.json_schema is not None:
                command.extend(["--json-schema", json.dumps(request.json_schema, ensure_ascii=False, separators=(",", ":"))])
            started = time.perf_counter()
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL, bufsize=0,
            )
            events: queue.Queue[tuple[str, bytes | None]] = queue.Queue()

            def read_stream(name: str, stream: Any) -> None:
                try:
                    while block := stream.read(1 if name == "stdout" else 4096):
                        events.put((name, block))
                finally:
                    events.put((name, None))

            threads = [threading.Thread(target=read_stream, args=("stdout", process.stdout), daemon=True),
                       threading.Thread(target=read_stream, args=("stderr", process.stderr), daemon=True)]
            for thread in threads:
                thread.start()
            output, errors = bytearray(), bytearray()
            closed: set[str] = set()
            first_token_at: float | None = None
            peak_rss: int | None = None
            try:
                import psutil
                child = psutil.Process(process.pid)
            except ImportError:
                child = None
            except psutil.Error:
                child = None
            deadline = queue_started + timeout_seconds
            while len(closed) < 2:
                if child is not None:
                    try:
                        peak_rss = max(peak_rss or 0, child.memory_info().rss)
                    except psutil.Error:
                        child = None
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    process.kill()
                    process.wait(timeout=5)
                    raise TimeoutError("local llama.cpp generation exceeded its deadline")
                try:
                    name, block = events.get(timeout=min(0.1, remaining))
                except queue.Empty:
                    continue
                if block is None:
                    closed.add(name)
                elif name == "stdout":
                    first_token_at = first_token_at or time.perf_counter()
                    output.extend(block)
                else:
                    errors.extend(block)
            code = process.wait(timeout=5)
            ended = time.perf_counter()
            stderr = errors.decode("utf-8", errors="replace")
            if code:
                raise RuntimeError(f"llama.cpp exited with code {code}: {stderr[-2000:]}")
            if "Failed to initialize samplers" in stderr or "error initializing grammar sampler" in stderr:
                raise RuntimeError(f"llama.cpp sampler failed despite a zero exit code: {stderr[-2000:]}")
            stdout = output.decode("utf-8", errors="replace")
            text = self._extract_single_turn_text(stdout)
            parsed, schema_valid = None, None
            if request.json_schema is not None:
                parsed = extract_json_object(text)
                _validate_json_schema(parsed, request.json_schema)
                schema_valid = True
            timings = self._parse_timings(stderr + "\n" + stdout)
            prompt_tokens = timings.get("prompt_tokens")
            generated_tokens = timings.get("generated_tokens")
            prefill_seconds = timings.get("prefill_seconds")
            decode_seconds = timings.get("decode_seconds")
            ttft = first_token_at - started if first_token_at is not None else None
            rate = (generated_tokens / decode_seconds if generated_tokens and decode_seconds
                    else timings.get("decode_tokens_per_second"))
            kv_bytes, kv_reason = self._estimate_kv((prompt_tokens or 0) + (generated_tokens or 0))
            return GenerationResult(
                text=text, parsed=parsed, schema_valid=schema_valid, finish_reason="stop",
                model_id=self.config.model_id, model_sha256=self.config.model_sha256,
                quantization=self.config.quantization, backend="llama_cli_cpu",
                metrics=GenerationMetrics(
                    load_seconds=timings.get("load_seconds"), queue_wait_seconds=queue_wait,
                    prompt_tokens=prompt_tokens or 0, generated_tokens=generated_tokens or 0,
                    prefill_seconds=prefill_seconds,
                    prefill_unavailable_reason=None if prefill_seconds is not None else "llama.cpp timing line was unavailable",
                    ttft_seconds=ttft, decode_seconds=decode_seconds,
                    total_seconds=ended - started, decode_tokens_per_second=rate,
                    kv_cache_estimated_bytes=kv_bytes, kv_cache_estimate_reason=kv_reason,
                    peak_rss_bytes=peak_rss,
                ), raw_metadata={"runtime": runtime, "stderr_tail": stderr[-4000:],
                                 "stdout_tail": stdout[-4000:],
                                 "context_size": self.config.context_size,
                                 "command_flags": [item for item in command[1:] if str(self.config.model_path) not in item]},
            )
        finally:
            self._lock.release()

    @staticmethod
    def _qwen_prompt(messages: tuple[dict[str, str], ...]) -> str:
        parts = []
        for message in messages:
            role = message.get("role")
            if role not in {"system", "user", "assistant"}:
                raise ValueError(f"unsupported local chat role: {role}")
            parts.append(f"<|im_start|>{role}\n{message.get('content', '')}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    @staticmethod
    def _parse_timings(stderr: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        prompt = re.search(r"prompt eval time\s*=\s*([0-9.]+) ms\s*/\s*(\d+) tokens", stderr)
        decode = re.search(r"eval time\s*=\s*([0-9.]+) ms\s*/\s*(\d+) runs", stderr)
        load = re.search(r"load time\s*=\s*([0-9.]+) ms", stderr)
        if load:
            result["load_seconds"] = float(load.group(1)) / 1000
        if prompt:
            result.update(prefill_seconds=float(prompt.group(1)) / 1000, prompt_tokens=int(prompt.group(2)))
        if decode:
            result.update(decode_seconds=float(decode.group(1)) / 1000, generated_tokens=int(decode.group(2)))
        rates = re.search(r"\[\s*Prompt:\s*([0-9.]+) t/s\s*\|\s*Generation:\s*([0-9.]+) t/s\s*\]", stderr)
        if rates:
            result.update(prompt_tokens_per_second=float(rates.group(1)), decode_tokens_per_second=float(rates.group(2)))
        return result

    @staticmethod
    def _extract_single_turn_text(stdout: str) -> str:
        value = stdout.replace("\r\n", "\n")
        marker = "<|im_start|>assistant\n"
        if marker in value:
            value = value.rsplit(marker, 1)[1]
        value = re.split(r"\n\s*\[\s*Prompt:\s*[0-9.]", value, maxsplit=1)[0]
        value = re.split(r"\n\s*Exiting\.\.\.", value, maxsplit=1)[0]
        return value.strip()

    def _estimate_kv(self, tokens: int) -> tuple[int | None, str | None]:
        required = {"layers", "kv_heads", "head_dim"}
        if tokens < 1 or not required.issubset(self._kv_geometry):
            return None, "model KV geometry or measured token count was unavailable"
        return estimate_kv_cache_bytes(
            layers=self._kv_geometry["layers"], tokens=tokens,
            kv_heads=self._kv_geometry["kv_heads"], head_dim=self._kv_geometry["head_dim"],
            bytes_per_element=self._kv_geometry.get("bytes_per_element", 2), sequences=1,
        ), "formula estimate from verified model geometry; not measured process memory"
