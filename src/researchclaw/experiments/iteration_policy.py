"""Host-owned post-experiment signals; human review and science are distinct.

This policy does not start another paid call or declare a wider research goal done.
"""

def assess_iteration(result, *, requested_scope='bounded_iteration'):
    report=result.get('evaluation',{})
    validity=result.get('validity_status',report.get('validity_status','insufficient'))
    outcome=result.get('hypothesis_outcome',report.get('hypothesis_outcome','not_tested'))
    engineering=result.get('engineering',{}).get('passed') is True
    verified=validity=='verified' and engineering and result.get('delivery_status')=='completed'
    supported=verified and outcome=='supported'
    return dict(schema='researchclaw-iteration-decision-v1',
        signal='stop_eligible' if supported else 'reflection_required',
        bounded_success=supported,experiment_valid=verified,
        parent_goal_complete=False,requested_scope=requested_scope,
        human_review_required=not supported,
        automatic_redispatch=False,new_contract_required=not supported,
        bad_case=None if supported else dict(
            category=('scientific_negative' if outcome=='not_supported' else 'inconclusive_or_untested') if verified and outcome in ('not_supported','not_tested','inconclusive') else 'engineering_or_protocol_failure',
            observed_outcome=outcome,observed_validity=validity,
            explanation=('Valid experiment did not meet its frozen scientific target; retain the negative result.' if outcome=='not_supported' else 'No conclusive scientific outcome was established; inspect the frozen protocol and evidence.') if verified and outcome in ('not_supported','not_tested','inconclusive') else 'Engineering, evidence or protocol checks did not establish a valid experiment.',
            next_steps=['Inspect original artifacts and slice the failure mechanism',
                        'Record human verdict and evidence before adopting a revision',
                        'Use a new frozen contract and protected evaluation split; do not tune indefinitely on the same test set']),
        stopping_reason='Frozen bounded target met; emit a stop signal and await the user for any wider scope.' if supported else
            'One experiment has ended. Reflection and a reviewed revised plan are required before another iteration.')


def completion_rate(rows):
    """Accepted failures, cancellations and unknowns remain in the main denominator."""
    accepted=[r for r in rows if r.get('admitted') is True]
    verified=[r for r in accepted if r.get('delivery_status')=='completed' and r.get('validity_status')=='verified'
              and r.get('required_deliverables_met') is True]
    return dict(accepted=len(accepted),verified=len(verified),v_ecr=len(verified)/len(accepted) if accepted else None,
                rejected_before_admission=len(rows)-len(accepted),
                scientific_supported=sum(r.get('hypothesis_outcome')=='supported' for r in verified),
                valid_negative=sum(r.get('hypothesis_outcome')=='not_supported' for r in verified))


def novelty_assessment(claims, *, coverage):
    """Evidence status counts, never a probability of global originality."""
    states=('directly_covered','partially_covered','potential_distinction','insufficient_evidence')
    counts={state:0 for state in states}
    for claim in claims:
        state=claim['status']
        if state not in counts:raise ValueError('Unknown atomic claim assessment')
        if state!='insufficient_evidence' and not claim.get('evidence_ids'):
            raise ValueError('A supported coverage/distinction judgment requires observed evidence')
        counts[state]+=1
    return dict(counts=counts,coverage=coverage,global_novelty_probability=None,human_gold=False,
                note='Potential distinction is a corpus-relative hypothesis requiring expert review and experiments.')
