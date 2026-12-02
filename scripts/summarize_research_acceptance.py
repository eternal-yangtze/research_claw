"""Fail-closed summary of frozen task, training and receipt gates."""
import argparse
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from researchclaw.core.artifacts import write_json, file_hash

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'.cpu-runtime/research-acceptance-v1'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    global OUT
    campaign=OUT
    parser=argparse.ArgumentParser();parser.add_argument('--confirmation',action='store_true');parser.add_argument('--confirmation-round',type=int,choices=(2,3),default=2);args=parser.parse_args()
    if args.confirmation:OUT=campaign/('confirmation' if args.confirmation_round==2 else 'confirmation-r3')
    config = read(ROOT/'config/benchmarks/research_acceptance_v1.json')
    protocol = read(OUT/'heldout-protocol.json')
    semantic = read(OUT/'production/heldout-semantic-audit.json')
    experiment_audit = read(OUT/'heldout-experiment-audit.json')
    dialogue = read(OUT/'production/heldout-scores.json')
    experiments = read(OUT/'heldout-experiment-scores.json')
    judges = {r['id']: r for r in semantic['reports']+experiment_audit['reports']}
    rows = []
    for score in dialogue+experiments:
        judge = judges[score['id']]
        passed = (score.get('mechanical_pass',score.get('passed',False))
                  and judge['decision']=='pass' and judge['required_coverage']>=.9
                  and not judge['critical_errors'])
        rows.append(dict(id=score['id'],family=score['family'],passed=passed,
                         mechanical=score,semantic=judge))
    counts = Counter(r['family'] for r in rows if r['passed'])
    sizes = Counter(r['family'] for r in rows)
    critical = semantic['critical_errors']+experiment_audit['critical_errors']
    dispatches = list(campaign.rglob('call-*.dispatch.json'))
    unknown = [str(p.relative_to(campaign)) for p in dispatches
               if not p.with_name(p.name.replace('.dispatch.json','.response.json')).exists()]
    coding_dispatches=list(campaign.rglob('coding-dispatch.json'))
    unknown_coding=[str(p.relative_to(campaign)) for p in coding_dispatches if not (p.parent/'coding-receipt.json').exists()]
    usage=Counter()
    receipts_without_usage=0
    for marker in dispatches:
        receipt=marker.with_name(marker.name.replace('.dispatch.json','.response.json'))
        if not receipt.exists():continue
        billed=read(receipt).get('usage') or {}
        if not billed:receipts_without_usage+=1
        for key in ('prompt_tokens','completion_tokens','total_tokens'):
            if isinstance(billed.get(key),int):usage[key]+=billed[key]
    training = read(campaign/'policy-r2/report.json')
    ablation = read(campaign/'review-ablation/summary.json')
    arms = ablation['arms']
    off, trained = arms['off'], arms['sft_dpo']
    saving = 1-trained['paid_calls']/off['paid_calls'] if off['paid_calls'] else 0
    paired_same_or_better = all(
        next(x for x in ablation['scores'] if x['arm']=='sft_dpo' and x['id']==s['id'])['passed'] or not s['passed']
        for s in ablation['scores'] if s['arm']=='off')
    metrics = training['metrics']
    training_gate = all((training['training_executed'],training['sft_changed_parameters'],
        training['dpo_changed_parameters'],training['reference_unchanged'],
        training['model_sha256']==file_hash(campaign/'policy-r2/sft_dpo.json'),
        metrics['sft_dpo']['heldout']['accuracy']>=.9,
        metrics['sft_dpo']['heldout']['accuracy']-metrics['untrained']['heldout']['accuracy']>=.1,
        len([s for s in ablation['scores'] if s['arm']=='sft_dpo'])>=12,
        (trained['passed']-off['passed']>=2 or paired_same_or_better and saving>=.15)))
    junit = ET.parse(campaign/'final-regression.xml').getroot()
    regression_ok = all(int(s.get('failures','0'))==0 and int(s.get('errors','0'))==0 for s in junit.iter('testsuite'))
    gates = dict(
        frozen_24_unique_tasks=len(rows)==24 and len({r['id'] for r in rows})==24,
        success_threshold=sum(r['passed'] for r in rows)>=21,
        each_family=all(sizes[f['id']]==4 and counts[f['id']]>=3 for f in config['families']),
        claim_entailment=semantic['claim_entailment']>=.95,
        numeric_accuracy=semantic['numeric_accuracy']==1 and experiment_audit['numeric_accuracy']==1,
        coverage=semantic['mean_required_coverage']>=.9 and experiment_audit['mean_required_coverage']>=.9,
        zero_critical_errors=not critical,
        training_and_controlled_ablation=training_gate,
        no_unknown_paid_dispatch=not unknown,
        paid_dispatch_budget=len(dispatches)<=360,
        coding_dispatch_budget=len(coding_dispatches)<=8 and not unknown_coding,
        final_regression=regression_ok)
    result = dict(gates=gates,frozen_acceptance_passed=all(gates.values()),
        successes=sum(r['passed'] for r in rows),tasks=len(rows),per_family=dict(counts),
        training=training,controlled_ablation=arms,paid_review_call_saving=saving,
        direct_paid_dispatches=len(dispatches),unknown_dispatches=unknown,critical_errors=critical,
        coding_dispatches=len(coding_dispatches),unknown_coding_dispatches=unknown_coding,
        direct_reported_token_usage=dict(usage),direct_receipts_without_usage=receipts_without_usage,
        cost_scope='Provider-reported direct-call tokens only; OpenCode internal tokens and monetary price not inferred. Training used CPU, 100 SFT and 100 DPO steps; wall time/energy not instrumented.',
        protocol_sha256=file_hash(OUT/'heldout-protocol.json'),rows=rows,
        limitations=[
            'Semantic judgement is LLM silver, not independent human gold.',
            'Trained structured preflight policy is not generative LLM SFT/DPO; rule-only equivalence remains possible.',
            'Cost comparison establishes routing correctness, not equal richness of local repair and full scientific prose.',
            'Fresh algorithmic samples cover two mechanisms, not broad empirical dataset generalization.',
            'Passing these bounded tasks does not establish autonomous scientific breakthroughs, packaging readiness, or every historical feature.',
            'This holdout assesses execution and reflection separately; it does not by itself prove multi-round reviewer-driven source modification and reexecution.' ])
    write_json(OUT/'acceptance-summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','training')},ensure_ascii=False))


if __name__=='__main__':
    main()
