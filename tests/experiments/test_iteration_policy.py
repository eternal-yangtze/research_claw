import pytest
from researchclaw.experiments.iteration_policy import assess_iteration,completion_rate,novelty_assessment

def result(outcome='supported',validity='verified'):
    return dict(delivery_status='completed',engineering={'passed':True},validity_status=validity,hypothesis_outcome=outcome)

def test_success_emits_bounded_stop_not_full_goal_completion():
    decision=assess_iteration(result(),requested_scope='full_experiment')
    assert decision['signal']=='stop_eligible' and decision['bounded_success']
    assert not decision['parent_goal_complete'] and not decision['automatic_redispatch']

def test_negative_experiment_requires_review_and_new_contract():
    decision=assess_iteration(result('not_supported'))
    assert decision['experiment_valid'] and decision['human_review_required']
    assert decision['bad_case']['category']=='scientific_negative'
    assert decision['new_contract_required'] and not decision['automatic_redispatch']

def test_model_success_without_protocol_or_engineering_is_not_a_stop():
    for item in [result(validity='invalid'),dict(result(),engineering={'passed':False})]:
        assert assess_iteration(item)['signal']=='reflection_required'

def test_untested_and_unknown_outcomes_are_not_scientific_negatives():
    for outcome in ('not_tested','inconclusive'):
        decision=assess_iteration(result(outcome))
        assert decision['bad_case']['category']=='inconclusive_or_untested'
        assert 'negative result' not in decision['bad_case']['explanation']
    assert assess_iteration(result('unexpected'))['bad_case']['category']=='engineering_or_protocol_failure'

def test_denominator_keeps_failed_cancelled_and_unknown_and_negative_can_complete():
    rows=[dict(admitted=True,delivery_status='completed',validity_status='verified',required_deliverables_met=True,hypothesis_outcome='not_supported')]
    rows += [dict(admitted=True,delivery_status=status) for status in ('failed','cancelled','unknown')]
    rows += [dict(admitted=False)]
    metrics=completion_rate(rows)
    assert metrics['accepted']==4 and metrics['v_ecr']==.25 and metrics['valid_negative']==1
    assert completion_rate([])['v_ecr'] is None

def test_novelty_requires_actual_evidence_and_retains_unknown():
    with pytest.raises(ValueError):novelty_assessment([dict(status='potential_distinction')],coverage='limited_coverage')
    review=novelty_assessment([dict(status='insufficient_evidence')],coverage='limited_coverage')
    assert review['counts']['insufficient_evidence']==1 and review['global_novelty_probability'] is None
