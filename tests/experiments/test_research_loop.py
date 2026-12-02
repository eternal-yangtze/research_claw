"""Exercise post-review execution, interruptions and human boundaries."""
import copy
import pytest

from researchclaw.core.artifacts import canonical_hash
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.review_harness import ReviewHarness
from researchclaw.experiments.research_loop import ResearchLoop
from tests.experiments.test_scientific_review import packet, review


def setup(tmp_path, maximum=3, operations=12):
    plan = ResearchPlan(tmp_path / 'plan')
    plan.create('Improve idea against a strong baseline',
        [dict(id='experiment', kind='experiment', acceptance='Candidate and baseline independently evaluated')],
        owner='local', project='test', success_criteria={}, structured_reviews=True,
        limits=dict(max_iterations=maximum, max_operations=operations, max_consecutive_failures=2))
    return ResearchLoop(ReviewHarness(plan, tmp_path / 'operations'))


def execute(request):
    p = packet()
    return dict(result=dict(valid=True, target_met=False), review_packet=p, artifacts=['oracle'])


def reviewer(request):
    r = review(request['packet'])
    r['recommendation'] = 'iterate'
    return r


def revise(r, state):
    revision = r['next_revision']
    return dict(review_gate=packet()['frozen_gate'], approved_revision=copy.deepcopy(revision),
        evaluation_protocol=dict(baselines=revision['baselines'], metrics=revision['metrics'],
            mechanism_hash=canonical_hash(revision['mechanism']), evaluator_sha256='d'*64))


def run(loop, **kwargs):
    args = dict(initial_contract={'review_gate': packet()['frozen_gate']}, execute=execute,
        reviewer=reviewer, revise=revise, delegated_review=True)
    args.update(kwargs)
    return loop.run(**args)


def test_two_real_post_review_transitions_and_finite_stop(tmp_path):
    loop = setup(tmp_path)
    calls = []
    def actual(request):
        calls.append(request)
        return execute(request)
    result = run(loop, execute=actual)
    assert len(calls) == 3
    assert result['reason'] == 'iteration_budget_exhausted'
    assert not result['scientific_success']
    assert len(loop.harness.plan.read()['reviews']) == 3
    assert loop.harness.plan.verify_chain()
    assert run(loop, execute=lambda _: pytest.fail('Must not replay')) == result


def test_later_reviewer_receives_measured_history_without_private_decisions(tmp_path):
    loop = setup(tmp_path, maximum=2)
    seen = []
    def model(request):
        seen.append(request)
        return reviewer(request)
    run(loop, reviewer=model)
    assert 'trajectory_context' not in seen[0]
    context = seen[1]['trajectory_context']
    assert len(context['recent_measured_history']) == 1
    assert context['recent_measured_history'][0]['comparisons'][0]['candidate_value'] == 102
    assert 'review_decision' not in str(context)
    assert 'artifacts' not in str(context)


def test_human_accept_or_edit_required_without_delegation(tmp_path):
    loop = setup(tmp_path)
    assert run(loop, delegated_review=False)['reason'] == 'awaiting_user_review'
    assert len(loop.harness.plan.read()['iterations']) == 1
    assert run(loop)['iterations'] == 3


def test_human_edited_json_is_the_actual_next_execution_contract(tmp_path):
    loop = setup(tmp_path, maximum=2)
    assert run(loop, delegated_review=False)['reason'] == 'awaiting_user_review'
    row = loop.harness.plan.read()['iterations'][-1]
    edited = copy.deepcopy(row['structured_review']['content'])
    edited['next_revision']['idea'] = 'Human-selected block size experiment'
    edited['next_revision']['ablations'] = ['Human-added no-packing control']
    edited['uncertainty'] = ['Human retained one explicit timing limitation']
    loop.harness.action('review_decision', dict(action='edit', kind='human',
        review_hash=row['structured_review']['hash'], edited_review=edited))
    observed = []
    def actual(request):
        observed.append(request['contract']['approved_revision'])
        return execute(request)
    assert run(loop, execute=actual, delegated_review=False)['reason'] == 'awaiting_user_review'
    assert observed == [edited['next_revision']]
    assert loop.harness.plan.verify_chain()


def test_unknown_effect_is_never_automatically_repeated(tmp_path):
    loop = setup(tmp_path)
    def interrupted(_):
        raise ConnectionError('Unknown paid outcome')
    with pytest.raises(ConnectionError):
        run(loop, execute=interrupted)
    with pytest.raises(ValueError, match='Unknown paid/tool operation'):
        run(loop, execute=lambda _: pytest.fail('Duplicate paid effect'))


def test_receipted_execution_recovers_without_repeating_effect(tmp_path):
    loop = setup(tmp_path)
    action = loop.harness.action
    def crash_before_ingestion(kind, payload):
        if kind == 'result':
            raise RuntimeError('Power loss after receipt')
        return action(kind, payload)
    loop.harness.action = crash_before_ingestion
    with pytest.raises(RuntimeError):
        run(loop)
    loop.harness.action = action
    resumed = []
    def remaining(request):
        resumed.append(request)
        return execute(request)
    assert run(loop, execute=remaining)['iterations'] == 3
    assert len(resumed) == 2


def test_retrieval_request_does_not_skip_literature_or_spend_next_coding_call(tmp_path):
    loop = setup(tmp_path)
    assert run(loop, reviewer=lambda q: review(q['packet']))['reason'] == 'awaiting_literature_and_rereview'
    assert len(loop.harness.plan.read()['iterations']) == 1


def test_baseline_only_is_invalid_and_stops_at_failure_ceiling(tmp_path):
    loop = setup(tmp_path)
    def bad(request):
        output = execute(request)
        output['review_packet']['trials'] = output['review_packet']['trials'][1:]
        return output
    def repair(q):
        r = reviewer(q)
        r.update(result_assessment='invalid', recommendation='repair_execution')
        return r
    result = run(loop, execute=bad, reviewer=repair)
    assert result['reason'] == 'execution_failure_budget_exhausted'
    assert result['iterations'] == 2 and not result['scientific_success']


def test_pause_after_paid_execution_preserves_receipt_and_blocks_apply(tmp_path):
    loop = setup(tmp_path)
    def pausing(request):
        output = execute(request)
        loop.harness.action('pause', {})
        return output
    with pytest.raises(ValueError):
        run(loop, execute=pausing)
    assert loop.harness.plan.read()['status'] == 'paused'
    assert run(loop)['reason'] == 'paused'


def test_operation_budget_stops_before_next_review_call(tmp_path):
    loop = setup(tmp_path, operations=1)
    result = run(loop, reviewer=lambda _: pytest.fail('No review budget remains'))
    assert result['reason'] == 'operation_budget_exhausted'
    assert result['operations'] == 1 and not result['scientific_success']


def test_literature_followup_reads_passages_invalidates_review_then_continues(tmp_path):
    loop = setup(tmp_path)
    class Tools:
        def local(self, request):
            return dict(sufficient_evidence=True, papers=[], evidence=[dict(
                text='Synthetic regression passage about exact block summaries.', chunk_id='fixture-1')])
        def remote(self, request):
            pytest.fail('Local evidence was sufficient')
        def download(self, request):
            pytest.fail('No download required')
    def model(request):
        if any(e.get('kind') == 'literature' for e in request['packet']['evidence']):
            return reviewer(request)
        return review(request['packet'])
    result = run(loop, reviewer=model, literature_tools=Tools())
    assert result['iterations'] == 3
    first = loop.harness.plan.read()['iterations'][0]
    assert first['literature_followup_checked']
    assert first['review_packet']['literature_followup']['read_passage_hashes']
    assert first['review_history']
