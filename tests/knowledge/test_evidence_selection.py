import pytest

from researchclaw.knowledge.evidence_selection import apply_evidence_selection, normalize_evidence_selection


def test_selection_is_disjoint_bounded_and_preserves_all_candidates():
    value = normalize_evidence_selection({"direct": [2, 0, 2], "partial": [1, 2]}, candidate_count=4)
    assert value == {"direct": [2, 0], "partial": [1]}
    assert apply_evidence_selection(["a", "b", "c", "d", "e"], value, rerank_depth=4) == [
        "c", "a", "b", "d", "e"
    ]


def test_selection_rejects_invalid_ordinals_and_depth():
    with pytest.raises(ValueError, match="invalid candidate"):
        normalize_evidence_selection({"direct": [10], "partial": []}, candidate_count=10)
    with pytest.raises(ValueError, match="rerank depth"):
        apply_evidence_selection(["a"], {"direct": [], "partial": []}, rerank_depth=2)
