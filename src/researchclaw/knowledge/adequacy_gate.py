"""Versioned retrieval-adequacy gate used for explicit expansion routing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import time

import joblib
import numpy as np


def adequacy_features(question: str, bm25: list[float], dense: list[float], rrf: list[float], prefix: int) -> np.ndarray:
    """Return group-level features without changing candidate order."""
    columns: list[float] = [float(prefix), float(len(question.split())), float(len(question))]
    for values in (bm25[:prefix], dense[:prefix], rrf[:prefix]):
        array = np.asarray(values, dtype=float)
        columns.extend((float(array.max()), float(array.min()), float(array.mean()), float(array.std()),
                        float(array[0] - array[-1]) if len(array) > 1 else 0.0))
    return np.asarray(columns, dtype=float).reshape(1, -1)


@dataclass(frozen=True)
class AdequacyDecision:
    route: str
    needs_expand_probability: float
    threshold: float
    model_sha256: str
    latency_seconds: float


class AdequacyGate:
    def __init__(self, model_path: Path, expected_sha256: str, threshold: float):
        actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if actual != expected_sha256:
            raise ValueError("adequacy model identity mismatch")
        self.model = joblib.load(model_path)
        self.model_sha256 = actual
        self.threshold = threshold

    def decide(self, question: str, bm25: list[float], dense: list[float], rrf: list[float], prefix: int = 5) -> AdequacyDecision:
        started = time.perf_counter()
        probability = float(self.model.predict_proba(adequacy_features(question, bm25, dense, rrf, prefix))[0, 1])
        return AdequacyDecision("expand_retrieval" if probability >= self.threshold else "keep_cpu",
                                probability, self.threshold, self.model_sha256, time.perf_counter() - started)
