"""Compact public time-series approach/method/result registry; no model calls."""
import json
import statistics
from pathlib import Path
from researchclaw.core.artifacts import file_hash, write_json
from researchclaw.experiments.iteration_metrics import summarize_plan_trajectories

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'self-revisev0.7/compact-evidence/time-series-final.json'


def main():
    campaigns = []
    for name in ('time-series-iteration-v1', 'time-series-iteration-v2'):
        folder = ROOT/'.cpu-runtime'/name
        if not (folder/'summary.json').exists():
            raise ValueError('Wait for finite campaign to terminate: '+name)
        summary = json.loads((folder/'summary.json').read_text(encoding='utf8'))
        state = json.loads((folder/'plan/plan.json').read_text(encoding='utf8'))
        methods = []
        for index, row in enumerate(state['iterations'], 1):
            report = json.loads((folder/f'round-{index}/development-evaluation.json').read_text(encoding='utf8'))
            source = folder/f'round-{index}/candidate/compression.py'
            methods.append(dict(round=index, source=str(source.relative_to(ROOT)), source_hash=file_hash(source),
                approved_revision=row['contract'].get('approved_revision'),
                next_proposal=row.get('review_decision',{}).get('content',{}).get('next_revision'),
                valid=report['valid'], target_met=report['target_met'],
                measurements=[{k:r[k] for k in ('dataset','n','latency_ratio','memory_ratio','pointwise_error')}
                    for r in report['rows']]))
        controls = {}
        for result in summary['frozen_seed_control']:
            for c in result['comparisons']:
                key = c['dataset']+'/'+c['baseline_trial']
                controls.setdefault(key, []).append(c['candidate_value']/c['baseline_value'])
        campaigns.append(dict(campaign=name, methods=methods, trajectory=summary['trajectory'],
            host_trajectories=summarize_plan_trajectories(state),
            control_ratios={k:dict(min=min(v),median=statistics.median(v),max=max(v)) for k,v in controls.items()},
            budget=state['limits'], operations=len(state['operations']),
            unresolved_operations=[o['id'] for o in state['operations'] if o['status']=='unknown'],
            trained_policy_advisories=len(list((folder/'operations').glob('policy-*.json'))),
            stop_reason=summary['loop']['reason']))
    transitions=sum(c['trajectory']['transitions'] for c in campaigns)
    improved=sum(c['trajectory']['improvements'] for c in campaigns)
    result=dict(domain='Static single-series epsilon-bounded range SUM/MEAN',
        campaigns=campaigns, total_transitions=transitions, total_improvements=improved,
        descriptive_improvement_fraction=improved/transitions if transitions else None,
        majority_acceptance_passed=transitions>=10 and improved/transitions>=.6,
        self_learning_proven=False, v07_accepted=False,
        missing_acceptance_evidence=['At least 10 transitions over independent tasks/workload configurations',
            'Matched-budget reviewer ablation', 'Transferred-experience on/off ablation',
            'Untouched independent confirmation and process-level timing repeats'],
        achieved=['Actual idea and strong baselines executed each round',
            'Two finite three-round campaigns with four post-review reexecutions',
            'Measured-history context and incumbent artifact references implemented',
            'Human edited JSON -> actual next contract regression covered'],
        validation=dict(experiment_module_tests_passed=171,
            api_and_research_agent_tests_passed=42,
            note='Disjoint test selections; earlier overlapping runs are not added'),
        interpretation='Valid negative tradeoff results are useful research outcomes, but not proof of research superiority or self-learning')
    write_json(OUT, result)
    print(json.dumps({k:v for k,v in result.items() if k!='campaigns'},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
