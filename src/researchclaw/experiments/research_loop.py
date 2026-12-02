"""Resumable experiment -> review -> approved revision execution.

The host supplies real coding/evaluation adapters, never a model-written success
flag. ResearchPlan remains the authority for budgets, exact contracts and review
decisions. A receipt with an unknown outcome is deliberately not retried.
"""
from __future__ import annotations

from researchclaw.core.artifacts import canonical_hash, workspace_lock, write_json


class ResearchLoop:
    def __init__(self, harness):
        if not harness.plan.read().get('structured_reviews'):
            raise ValueError('Structured scientific review is required')
        self.harness = harness

    def run(self, *, initial_contract, execute, reviewer, revise,
            delegated_review=False, confirm=None, literature_tools=None, check=lambda: None):
        """Advance until a scientific stop, finite budget or human handoff.

        execute(request) returns result/review_packet/artifacts after BOTH idea
        and baseline run. revise(review, state) builds an executable contract;
        approve_execution independently checks its binding. confirm(request)
        must use genuinely unexposed data and unchanged candidate/protocol.
        No review is auto-accepted without explicit delegated_review.
        """
        h = self.harness
        with workspace_lock(h.root / 'loop-worker'):
            while True:
                check()
                state = h.plan.read()
                status = state['status']
                if status in ('paused', 'cancelled'):
                    return self._finish(status)
                if state.get('stop_signal', {}).get('can_stop'):
                    return self._finish('scientific_stop')
                if status == 'planned':
                    h.action('begin', {'contract': initial_contract})
                    continue
                if status == 'running':
                    row = state['iterations'][-1]
                    request = dict(iteration_id=row['id'], contract=row['contract'],
                                   contract_hash=row['contract_hash'])
                    if row['status'] == 'prepared':
                        h.action('dispatch', {'request_hash': canonical_hash(request)})
                    # operation() settles an existing receipt on recovery, but
                    # refuses to repeat a reserved call without a receipt.
                    output = h.operation('experiment-' + row['id'], 'coding', request, execute)
                    check()
                    h.action('result', dict(contract_hash=row['contract_hash'], **output))
                    continue
                if status == 'review_required':
                    identity = state['iterations'][-1]['id']
                    if (len(state['operations']) >= state['limits']['max_operations']
                            and not any(o['id'].startswith('review-' + identity + '-') for o in state['operations'])):
                        return self._finish('operation_budget_exhausted')
                    h.review(reviewer)
                    continue
                if status == 'review_awaiting_user':
                    if not delegated_review:
                        return self._finish('awaiting_user_review')
                    row = state['iterations'][-1]
                    h.action('review_decision', dict(action='accept', kind='llm_delegate',
                        delegation_authorized=True, review_hash=row['structured_review']['hash']))
                    continue
                if status == 'revision_approved':
                    row = state['iterations'][-1]
                    review = row['review_decision']['content']
                    if review['recommendation'] == 'stop_scoped':
                        if confirm is None:
                            return self._finish('awaiting_independent_confirmation')
                        output = h.operation('confirmation-' + row['id'], 'confirmation',
                            dict(contract=row['contract'], iteration_id=row['id']), confirm)
                        check()
                        h.action('confirmation', dict(contract_hash=row['contract_hash'], **output))
                        continue
                    if len(state['iterations']) >= state['limits']['max_iterations']:
                        return self._finish('iteration_budget_exhausted')
                    failures = 0
                    for previous in reversed(state['iterations']):
                        if previous.get('result', {}).get('valid') is True:
                            break
                        failures += 1
                    if failures >= state['limits']['max_consecutive_failures']:
                        return self._finish('execution_failure_budget_exhausted')
                    revision = review['next_revision']
                    if review['recommendation'] == 'retrieve_first' or revision['changes_protocol']:
                        from researchclaw.experiments.scientific_review import literature_basis
                        if row.get('literature_basis') != literature_basis(review):
                            if literature_tools is None:
                                return self._finish('awaiting_literature_and_rereview')
                            # Real local-first tools and actual inspected passages
                            # are required. Attachment invalidates approval and
                            # returns through review; no skipped scientific gate.
                            h.retrieve(literature_tools.local, literature_tools.remote, literature_tools.download)
                            h.attach_literature()
                            continue
                    # Persist the exact approved contract before begin. Recovery
                    # after approval must not regenerate a different proposal.
                    contract = row.get('approved_execution_contract')
                    if contract is None:
                        contract = revise(review, state)
                        h.action('approve_execution', {'contract': contract})
                    h.action('begin', dict(contract=contract,
                        approved_revision_hash=canonical_hash(revision)))
                    continue
                return self._finish('awaiting_' + status)

    def _finish(self, reason):
        from researchclaw.experiments.iteration_metrics import summarize_plan_trajectories
        state = self.harness.plan.read()
        result = dict(schema_version=1, reason=reason, status=state['status'],
            iterations=len(state['iterations']), operations=len(state['operations']),
            limits=state['limits'], scientific_success=bool(state.get('stop_signal', {}).get('can_stop')),
            parent_goal_complete=False, plan_version=state['version'],
            measured_trajectories=summarize_plan_trajectories(state))
        write_json(self.harness.root / 'loop-summary.json', result)
        return result
