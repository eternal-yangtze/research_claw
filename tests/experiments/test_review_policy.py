import json
import math
import pytest
from researchclaw.core.artifacts import write_json, file_hash
from researchclaw.experiments.review_policy import ACTIONS, FEATURES, ReviewActionPolicy
from researchclaw.experiments.review_harness import ReviewHarness
from tests.experiments.test_scientific_review import make, review


def model(tmp_path, stage='sft_dpo'):
    path=tmp_path/'policy.json'
    write_json(path,dict(schema_version=1,stage=stage,features=list(FEATURES),actions=list(ACTIONS),
        weight=[[0.]*len(FEATURES) for _ in ACTIONS],bias=[0.,0.,3.,0.]))
    return path


def test_policy_hash_binding_and_nonfinite_rejection(tmp_path):
    path=model(tmp_path)
    with pytest.raises(ValueError,match='changed'):
        ReviewActionPolicy(path,expected_sha256='0'*64)
    weights=json.loads(path.read_text());weights['bias'][0]=float('nan');write_json(path,weights)
    with pytest.raises(ValueError,match='Nonfinite'):
        ReviewActionPolicy(path)


def test_real_review_receives_policy_inference_but_no_execution_authority(tmp_path):
    plan,state,packet=make(tmp_path/'task')
    path=model(tmp_path);policy=ReviewActionPolicy(path,expected_sha256=file_hash(path));seen=[]
    harness=ReviewHarness(plan,tmp_path/'operations',review_policy=policy)
    def teacher(request):
        seen.append(request)
        return review(packet)
    harness.review(teacher)
    assert seen[0]['trained_action_advice']['action']=='iterate'
    assert seen[0]['trained_action_advice']['advisory_only'] is True
    assert seen[0]['trained_action_advice']['model_sha256']==file_hash(path)
    assert plan.read()['status']=='review_awaiting_user'
    assert len(plan.read()['iterations'])==1
    assert (tmp_path/'operations/policy-i1.json').exists() or list((tmp_path/'operations').glob('policy-*.json'))


def test_policy_cannot_override_host_invalid_execution(tmp_path):
    from researchclaw.experiments.scientific_review import host_assessment,validate_review
    plan,state,packet=make(tmp_path/'task')
    packet['trials']=packet['trials'][1:]
    path=model(tmp_path)
    weights=json.loads(path.read_text());weights['bias']=[0.,0.,0.,20.];write_json(path,weights)
    advice=ReviewActionPolicy(path).predict(packet)
    assert advice['action']=='stop_scoped'
    assert host_assessment(packet)['level']=='invalid' and not host_assessment(packet)['can_stop']
    r=review(packet)
    with pytest.raises(ValueError,match='exceeds'):
        validate_review(r,packet)


def test_trained_preflight_saves_review_only_with_host_agreement(tmp_path):
    from tests.experiments.test_scientific_review import packet
    p=packet();p['trials']=p['trials'][1:]
    plan,state,p=make(tmp_path/'task',p)
    path=model(tmp_path)
    weights=json.loads(path.read_text());weights['bias']=[20.,0.,0.,0.];write_json(path,weights)
    harness=ReviewHarness(plan,tmp_path/'operations',review_policy=ReviewActionPolicy(path))
    result=harness.assess(lambda request:pytest.fail('Invalid execution should use agreed local repair route'))
    assert result['kind']=='repair_proposal' and result['paid_review_calls']==0
    assert not result['execution_authorized'] and not result['scientific_success']
    assert plan.read()['status']=='review_required' and len(plan.read()['iterations'])==1


def test_model_cannot_skip_full_review_of_host_valid_result(tmp_path):
    plan,state,p=make(tmp_path/'task');path=model(tmp_path)
    weights=json.loads(path.read_text());weights['bias']=[20.,0.,0.,0.];write_json(path,weights)
    seen=[]
    def teacher(request):seen.append(request);return review(p)
    result=ReviewHarness(plan,tmp_path/'operations',review_policy=ReviewActionPolicy(path)).assess(teacher)
    assert result['kind']=='scientific_review' and len(seen)==1


def test_default_quantized_release_and_explicit_off(tmp_path,monkeypatch):
    from researchclaw.experiments.review_policy import configured_policy
    monkeypatch.delenv('RESEARCHCLAW_REVIEW_POLICY',raising=False)
    policy=configured_policy()
    assert policy.quantization=='int8_per_row'
    assert policy.weights['stage']=='sft_dpo'
    plan,_,_=make(tmp_path/'task')
    assert ReviewHarness(plan,tmp_path/'on').review_policy.quantization=='int8_per_row'
    assert ReviewHarness(plan,tmp_path/'off',review_policy=None).review_policy is None
    monkeypatch.setenv('RESEARCHCLAW_REVIEW_POLICY','off')
    assert configured_policy() is None


@pytest.mark.parametrize('corruption',['range','scale','duplicate','dimension'])
def test_quantized_policy_rejects_corrupt_weights(tmp_path,corruption):
    from researchclaw.experiments.review_policy import configured_policy
    weights=json.loads(configured_policy().path.read_text(encoding='utf8'))
    if corruption=='range':weights['weight_int8'][0][0]=128
    elif corruption=='scale':weights['scales'][0]=float('nan')
    elif corruption=='duplicate':weights['weight']=[[0.]*12]*4
    else:weights['weight_int8'][0].pop()
    path=tmp_path/'bad.json';write_json(path,weights)
    with pytest.raises(ValueError,match='int8'):ReviewActionPolicy(path)


@pytest.mark.parametrize('name',['../candidate.py','*','a/b.py','a\\b.py','C:c.py'])
def test_coding_adapter_rejects_unbounded_files(tmp_path,name):
    from researchclaw.coding.opencode import environment
    with pytest.raises(ValueError,match='explicit local'):
        environment(tmp_path,allowed_files=(name,))
