"""Deterministic boundary for bounded local-model evidence selection."""
from __future__ import annotations


def normalize_evidence_selection(value: dict, *, candidate_count: int) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Evidence selection must be an object")
    normalized: dict[str, list[int]] = {}
    seen: set[int] = set()
    for label in ("direct", "partial"):
        items = value.get(label)
        if not isinstance(items, list):
            raise ValueError(f"Evidence selection requires {label} list")
        clean = []
        for item in items:
            if isinstance(item, bool) or not isinstance(item, int) or not 0 <= item < candidate_count:
                raise ValueError("Evidence selection contains an invalid candidate ordinal")
            if item not in seen:
                clean.append(item)
                seen.add(item)
        normalized[label] = clean
    return normalized


def apply_evidence_selection(ranking: list[str], selection: dict, *, rerank_depth: int = 10) -> list[str]:
    if rerank_depth < 1 or rerank_depth > len(ranking):
        raise ValueError("rerank depth must fit the ranking")
    selection = normalize_evidence_selection(selection, candidate_count=rerank_depth)
    selected = selection["direct"] + selection["partial"]
    order = selected + [index for index in range(rerank_depth) if index not in set(selected)]
    return [ranking[index] for index in order] + ranking[rerank_depth:]
