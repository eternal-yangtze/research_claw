import numpy as np
from researchclaw.knowledge.adequacy_gate import adequacy_features

def test_adequacy_features_are_fixed_shape_and_finite():
    row=adequacy_features('compare two methods',[3,2,1],[.8,.7,.6],[.03,.02,.01],3)
    assert row.shape==(1,18)
    assert np.isfinite(row).all()
