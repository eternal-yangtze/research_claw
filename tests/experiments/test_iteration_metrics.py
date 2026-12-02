import pytest
from researchclaw.experiments.iteration_metrics import evaluate_trajectory, summarize_plan_trajectories


def rows(*scores):
    return [dict(valid=s is not None, score=s, protocol_hash='fixed', candidate_hash=str(i))
            for i, s in enumerate(scores)]


def test_regression_does_not_replace_incumbent_or_disappear():
    result = evaluate_trajectory(rows(1.575, 1.139, 1.881), minimum_transitions=2)
    assert result['outcomes'] == ['improved', 'regressed']
    assert result['incumbent']['index'] == 1
    assert not result['iteration_gate_passed']


def test_failure_and_recovery_both_count_in_denominator():
    result = evaluate_trajectory(rows(2, None, 1, .8), minimum_transitions=3)
    assert result['improvement_fraction'] == 1/3
    assert result['outcomes'][1] == 'recovered_without_comparable_predecessor'
    assert not result['iteration_gate_passed']


def test_protocol_changes_cannot_manufacture_improvement():
    data = rows(2, 1)
    data[1]['protocol_hash'] = 'changed'
    with pytest.raises(ValueError, match='separate trajectory'):
        evaluate_trajectory(data)


def test_margin_and_minimum_sample_size():
    assert evaluate_trajectory(rows(1, .99))['outcomes'] == ['within_margin']
    assert not evaluate_trajectory(rows(2, 1))['iteration_gate_passed']
    result = evaluate_trajectory(rows(2, 1, .5), minimum_transitions=2)
    assert result['iteration_gate_passed']
    assert not result['learning_proven']


def test_plan_summary_retains_best_artifacts_and_separates_changed_gate():
    from tests.experiments.test_scientific_review import packet
    iterations = []
    for i, score in enumerate((120, 100, 140)):
        p = packet()
        p['comparisons'][0]['candidate_value'] = score
        iterations.append(dict(id=str(i), result={'valid':True}, review_packet=p,
            contract={'evaluation_protocol':{'evaluator_sha256':'fixed'}}, artifacts=[str(i)]))
    summary = summarize_plan_trajectories({'iterations':iterations})
    assert len(summary) == 1
    assert summary[0]['incumbent']['artifacts'] == ['1']
    assert summary[0]['outcomes'] == ['improved','regressed']
    iterations[-1]['review_packet']['frozen_gate']['primary_ratio'] = .99
    assert len(summarize_plan_trajectories({'iterations':iterations})) == 2
