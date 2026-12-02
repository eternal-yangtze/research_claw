"""Versioned decision dependencies; confirmations never certify experiment results."""
from copy import deepcopy
import hashlib
import json

GATES = ('G1', 'G2', 'G3', 'G4')
FIELDS = {
    'G2': ('nearest_work', 'atomic_claims', 'candidate_differences', 'unknowns'),
    'G3': ('data_split', 'baselines', 'metrics', 'ablations', 'resources', 'authorization'),
    'G4': ('validity', 'conclusion', 'next_variables', 'next_budget'),
}


def gates(task):
    result = task.setdefault('gates', {})
    result['G1'] = dict(card=deepcopy(task['card']), version=task['card_version'],
                        confirmed_version=task['confirmed_card_version'])
    return result


def invalidate(task, root):
    """Retain historical content, fence dependent approvals and result annotations."""
    cards = gates(task)
    affected = list(GATES[GATES.index(root):])
    for name in affected:
        if name in cards:
            cards[name]['confirmed_version'] = None
            cards[name]['stale'] = True
    task['dependency_impact'] = dict(affected=affected,
        preserved=list(GATES[:GATES.index(root)]), historical_results_retained=True)
    # No manual card operation may leave an earlier scientific success on a new goal.
    if root != 'G4':
        task.update(delivery_status='partial', validity_status='insufficient', hypothesis_outcome='not_tested')
    return affected


def available(task, gate):
    cards = gates(task)
    return all(name in cards and cards[name].get('confirmed_version') == cards[name]['version']
               and not cards[name].get('stale') for name in GATES[:GATES.index(gate)])


def basis(task):
    """Fingerprint only execution inputs, independent of pause and receipt events."""
    cards = gates(task)
    snapshot = dict(inputs=task.get('inputs', {}), requested_scope=task['requested_scope'],
                    gates={name: cards.get(name) for name in GATES[:3]})
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
