import copy
import pytest
from researchclaw.core.artifacts import canonical_hash
from researchclaw.experiments.micro_revision import validate_micro_revision

def fixture():
    p={'evidence':[{'id':'measured'}]}
    r=dict(evidence_packet_hash=canonical_hash(p),diagnosis='Endpoint decode dominates observed latency',evidence_ids=['measured'],changed_axes=['endpoint_decode'],change='Inline fixed-width decode',expected_effect='Less Python dispatch',falsifier='No p95 improvement',keep_protocol=True,decision='iterate')
    return p,r

def test_result_driven_micro_revision_binds_evidence_and_keeps_protocol():
    p,r=fixture();assert validate_micro_revision(r,p)==r
    for field,value in [('evidence_packet_hash','0'*64),('evidence_ids',['invented']),('keep_protocol',False),('changed_axes',['packing','certificate','block_size']),('changed_axes',['packing','packing'])]:
        bad=copy.deepcopy(r);bad[field]=value
        with pytest.raises(ValueError):validate_micro_revision(bad,p)

def test_model_cannot_stop_invalid_experiment():
    p,r=fixture();r['decision']='stop_scoped'
    with pytest.raises(ValueError):validate_micro_revision(r,p)
