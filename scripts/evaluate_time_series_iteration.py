"""Finite public-series adaptation: actual RC loop versus a frozen-seed control.

Not a continuation of the private A14 task. Existing public development series
are reused; no new heldout or matched-model-budget causal claim is made.
"""
import copy
import argparse
import json
from pathlib import Path
from researchclaw.core.artifacts import canonical_hash, file_hash, write_json
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.research_loop import ResearchLoop
from researchclaw.experiments.review_harness import ReviewHarness, OpenCodeRevision
from researchclaw.experiments.iteration_metrics import evaluate_trajectory
import run_packed_research as packed
import run_a14_reflection as provider

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.cpu-runtime/time-series-iteration-v1'
SEED = ROOT / '.cpu-runtime/packed-research-v7/iteration-1/candidate/compression.py'
DRIVER = ROOT / 'scripts/packed_idea_evaluator_v3.py'


def main(continue_best=False):
    global OUT, SEED
    prior = None
    if continue_best:
        prior = json.loads((OUT/'summary.json').read_text(encoding='utf8'))
        best = prior['trajectory']['incumbent']
        if best is None:
            raise ValueError('No valid incumbent to continue')
        SEED = OUT/f"round-{best['index']+1}/candidate/compression.py"
        if file_hash(SEED) != best['candidate_hash']:
            raise ValueError('Incumbent source changed')
        OUT = ROOT/'.cpu-runtime/time-series-iteration-v2'
    OUT.mkdir(parents=True, exist_ok=True)
    packed.DRIVER = DRIVER
    provider.OUT = OUT
    data = json.loads((ROOT/'.cpu-runtime/packed-research-v7/datasets.json').read_text(encoding='utf8'))
    # Previously exposed public development only. Confirmation remains unopened.
    data['datasets'] = [r for r in data['datasets'] if r['split'] == 'development']
    protocol = dict(domain='single-series static epsilon-bounded SUM/MEAN',
        seed_sha256=file_hash(SEED), evaluator_sha256=file_hash(DRIVER),
        data_sha256=canonical_hash(data), max_iterations=3, max_coding_calls=3,
        max_review_calls=3, max_operations=6, max_frozen_control_evaluations=3,
        per_generation_token_cap=None, minimum_transitions_for_acceptance=10,
        meaningful_improvement_margin=.03, majority_threshold=.6,
        limitations=['Known public development, not fresh confirmation',
            'Frozen-seed ablation removes review AND coding changes; not matched model-call budget',
            'One-process timings descriptive; no scientific speedup or self-learning certification'])
    path = OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8')) != protocol:
        raise ValueError('Frozen protocol changed')
    write_json(path, protocol)
    gate = packed.gate(data)
    plan = ResearchPlan(OUT/'plan')
    if not plan.path.exists():
        plan.create('Public time-series packed-endpoint implementation improvement',
            [dict(id='experiment', acceptance='Actual idea and strong controls, finite review/reexecution')],
            owner='local', project='time-series', structured_reviews=True,
            success_criteria=gate, limits=dict(max_iterations=3,max_operations=6,max_consecutive_failures=2))
    harness = ReviewHarness(plan, OUT/'operations', evidence_root=ROOT)
    initial = dict(review_gate=gate, evaluation_protocol=protocol)

    def execute(request):
        number = len(plan.read()['iterations'])
        folder = OUT/f'round-{number}'
        seed = SEED if number == 1 else OUT/f'round-{number-1}/candidate/compression.py'
        adapter = OpenCodeRevision(folder, seed_source=seed, timeout_seconds=600)
        code = adapter(dict(request, implementation_contract=packed.SPEC,
            instruction='Optimize existing actual packed candidate; preserve API and frozen error/memory constraints. At most two local changes.'))
        if code.get('returncode') != 0 or not code.get('source_exists'):
            raise RuntimeError('Coding failed; reserved operation fences replay; inspect original receipt/log')
        result = packed.evaluate(code, request['contract'], 'development', data, folder)
        return {k:result[k] for k in ('result','review_packet','artifacts')}

    def reviewer(request):
        safe = copy.deepcopy(request)
        # Allowlist deidentified measurements only. Local evaluator source and raw
        # errors are never exported. Packet hash remains the host original hash.
        packet = safe['packet']
        packet['datasets'] = [dict(id=d['id'], n=len(d['values'])) for d in packet.get('datasets', [])]
        packet['evidence'] = [dict(id=e['id'], sha256=e['sha256']) for e in packet['evidence']]
        safe['constraints'] = dict(specification=packed.SPEC, baselines=packed.BASELINES,
            metrics=packed.METRICS, instruction=(
                'Use packet_hash from the top-level original host identity. Return ScientificReview JSON. '
                'Propose at most two local implementation axes under unchanged protocol. '
                'Use exactly supplied baselines and metrics. Changes_protocol=false for local implementation edits. '
                'No independent confirmation, significance or novelty is established. State missing evidence honestly. '
                'Do not request evaluator source or raw private records.'))
        if prior:
            safe['prior_campaign_measured_trajectory'] = dict(
                rounds=prior['measured_rounds'], outcome=prior['trajectory'],
                note='Known development evidence; continued from best valid source, not the last source. No heldout claims.')
        return packed.parse(provider.review('review-'+plan.read()['iterations'][-1]['id'], safe))

    def revise(review, state):
        revision = review['next_revision']
        if revision['baselines'] != packed.BASELINES or revision['metrics'] != packed.METRICS:
            raise ValueError('Reviewer changed executable baseline/metric contract')
        return dict(review_gate=gate, approved_revision=revision,
            evaluation_protocol=dict(protocol, baselines=revision['baselines'],metrics=revision['metrics'],
                mechanism_hash=canonical_hash(revision['mechanism'])))

    result = ResearchLoop(harness).run(initial_contract=initial, execute=execute,
        reviewer=reviewer, revise=revise, delegated_review=True)
    rows = []
    for row in plan.read()['iterations']:
        packet = row.get('review_packet', {})
        comparisons = packet.get('comparisons', [])
        score = max((c['candidate_value']/c['baseline_value'] for c in comparisons), default=None)
        rows.append(dict(protocol_hash=canonical_hash(protocol), score=score,
            valid=bool(row.get('result', {}).get('valid')) and packet.get('tradeoff_gate_passed') is True,
            candidate_hash=packet.get('trials',[{}])[0].get('source_sha256')))
    control = []
    for number in range(1, 4):
        folder = OUT/f'frozen-control-{number}'
        folder.mkdir(exist_ok=True)
        receipt = folder/'control.json'
        if not receipt.exists():
            code = dict(source=str(SEED), source_sha256=file_hash(SEED))
            measured = packed.evaluate(code, initial, 'development', data, folder)
            write_json(receipt, dict(result=measured['result'],
                comparisons=measured['review_packet']['comparisons'],
                tradeoff_gate_passed=measured['review_packet']['tradeoff_gate_passed']))
        control.append(json.loads(receipt.read_text(encoding='utf8')))
    summary = dict(loop=result, trajectory=evaluate_trajectory(rows), measured_rounds=rows,
        frozen_seed_control=control, protocol=protocol, v07_complete=False,
        reason='A bounded development campaign cannot alone certify majority improvement or self-learning')
    write_json(OUT/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--continue-best', action='store_true', help='New finite campaign from the verified v1 incumbent; never expand v1 budget')
    main(parser.parse_args().continue_best)
