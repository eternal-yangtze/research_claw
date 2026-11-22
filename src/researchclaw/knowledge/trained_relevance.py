"""Features and runtime adapter for the CPU-trained relevance fusion head."""
from __future__ import annotations

import math
import re

import numpy as np
from rank_bm25 import BM25Okapi


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def relevance_features(question: str, documents: list[str], minilm_scores: list[float]) -> np.ndarray:
    if len(documents) != len(minilm_scores):
        raise ValueError("documents and MiniLM scores must have equal length")
    qtokens = tokens(question)
    qset = set(qtokens)
    bm25 = BM25Okapi([tokens(document) for document in documents])
    lexical = bm25.get_scores(qtokens)
    q_bigrams = set(zip(qtokens, qtokens[1:]))
    rows = []
    for document, neural, bm25_score in zip(documents, minilm_scores, lexical):
        dtokens = tokens(document)
        dset = set(dtokens)
        overlap = qset & dset
        bigrams = set(zip(dtokens, dtokens[1:]))
        rows.append([float(neural), float(bm25_score), len(overlap) / max(1, len(qset)),
                     len(overlap) / max(1, len(qset | dset)),
                     len(q_bigrams & bigrams) / max(1, len(q_bigrams)), math.log1p(len(dtokens))])
    return np.asarray(rows, dtype=np.float64)


class TrainedRelevanceReranker:
    def __init__(self, pipeline, minilm) -> None:
        self.pipeline = pipeline
        self.minilm = minilm

    def score(self, question: str, documents: list[str]) -> list[float]:
        neural = self.minilm.score(question, documents)
        features = relevance_features(question, documents, neural)
        return [float(value) for value in self.pipeline.predict_proba(features)[:, 1]]
