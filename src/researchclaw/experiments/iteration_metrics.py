"""Host-side trajectory accounting; never infer learning from accepted incumbents.

Rows must originate in an evaluator, not reviewer prose. Lower scores are better
(for example worst-workload candidate / frozen strong-baseline latency).
"""
from __future__ import annotations

import math
from researchclaw.core.artifacts import canonical_hash


def summarize_plan_trajectories(state):
    """Group actual host comparisons by frozen gate/data/evaluator identity.

    Mechanism edits may improve a candidate; metric/baseline/protocol changes
    never count as adjacent improvements. No new effect is dispatched here.
    The incumbent is an artifact reference, not a scientific stop signal.
    """
    groups = {}
    for iteration in state.get('iterations', []):
        packet = iteration.get('review_packet')
        if not packet:
            continue
        comparisons = packet.get('comparisons', [])
        protocol = iteration.get('contract', {}).get('evaluation_protocol', {})
        # Missing comparison rows are failures within a frozen contract, not a
        # new cohort that can disappear from the improvement denominator.
        frozen_gate = iteration.get('contract', {}).get('review_gate', packet.get('frozen_gate'))
        identity = canonical_hash(dict(gate=frozen_gate,
            evaluator=protocol.get('evaluator_sha256'),
            data=protocol.get('data_manifest_sha256', protocol.get('data_sha256'))))
        valid = (iteration.get('result', {}).get('valid') is True
                 and packet.get('correctness_passed') is True
                 and packet.get('fair_comparison') is True
                 and packet.get('tradeoff_gate_passed') is True and bool(comparisons))
        ratios = []
        for comparison in comparisons:
            a, b = comparison.get('candidate_value'), comparison.get('baseline_value')
            if (type(a) not in (int,float) or type(b) not in (int,float)
                    or not math.isfinite(a) or not math.isfinite(b) or min(a,b) <= 0):
                valid = False
                continue
            if type(comparison.get('lower_is_better')) is not bool:
                valid = False
                continue
            ratios.append(a/b if comparison['lower_is_better'] else b/a)
        group = groups.setdefault(identity, [])
        group.append(dict(protocol_hash=identity, score=max(ratios) if ratios else None,
            valid=valid, candidate_hash=next((t.get('source_sha256') for t in packet.get('trials', [])
                if t.get('role') == 'idea'), None), iteration_id=iteration['id'],
            artifacts=iteration.get('artifacts', [])))
    output = []
    for identity, rows in groups.items():
        summary = evaluate_trajectory(rows)
        if summary['incumbent'] is not None:
            chosen = rows[summary['incumbent']['index']]
            summary['incumbent'].update(iteration_id=chosen['iteration_id'], artifacts=chosen['artifacts'])
        output.append(dict(protocol_hash=identity, **summary))
    return output


def evaluate_trajectory(rows, *, minimum_transitions=10, improvement_fraction=.6,
                        relative_margin=.03):
    if minimum_transitions < 1 or not 0 < improvement_fraction <= 1 or not 0 <= relative_margin < 1:
        raise ValueError('Invalid acceptance thresholds')
    outcomes = []
    incumbent = None
    previous = None
    protocol = None
    for index, row in enumerate(rows):
        identity = row.get('protocol_hash')
        if not isinstance(identity, str) or not identity:
            raise ValueError('Frozen protocol identity is required')
        if protocol is None:
            protocol = identity
        if identity != protocol:
            raise ValueError('Protocol changes require a separate trajectory')
        score = row.get('score')
        valid = (row.get('valid') is True and type(score) in (int, float)
                 and math.isfinite(score) and score > 0)
        if index:
            if not valid:
                outcome = 'invalid'
            elif previous is None:
                outcome = 'recovered_without_comparable_predecessor'
            elif score < previous * (1-relative_margin):
                outcome = 'improved'
            elif score > previous * (1+relative_margin):
                outcome = 'regressed'
            else:
                outcome = 'within_margin'
            outcomes.append(outcome)
        if valid and (incumbent is None or score < incumbent['score']):
            incumbent = dict(index=index, score=score, candidate_hash=row.get('candidate_hash'))
        previous = score if valid else None
    transitions = len(outcomes)
    improvements = outcomes.count('improved')
    fraction = improvements / transitions if transitions else 0.
    return dict(transitions=transitions, outcomes=outcomes, improvements=improvements,
                improvement_fraction=fraction, incumbent=incumbent,
                iteration_gate_passed=(transitions >= minimum_transitions
                    and fraction >= improvement_fraction and 'invalid' not in outcomes),
                margin=relative_margin, learning_proven=False,
                note='Descriptive iteration gate only; requires matched-budget ablations and untouched confirmation')
