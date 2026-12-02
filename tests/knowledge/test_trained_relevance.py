import numpy as np
import pytest

from researchclaw.knowledge.trained_relevance import relevance_features


def test_relevance_features_are_bounded_and_keep_neural_score():
    values = relevance_features("error bounded compression", ["compression with error bound", "unrelated"], [2.0, -1.0])
    assert values.shape == (2, 6)
    assert values[:, 0].tolist() == [2.0, -1.0]
    assert np.isfinite(values).all()
    assert values[0, 2] > values[1, 2]


def test_relevance_features_require_aligned_inputs():
    with pytest.raises(ValueError, match="equal length"):
        relevance_features("q", ["a"], [])
