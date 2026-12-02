"""Twelve actual-experiment-derived tasks x three agent-review configurations.

Invalid packets are explicitly adversarial deletion fixtures, not new experiments.
No component score here substitutes for the 24-task production-agent acceptance.
"""
import copy
import json
from pathlib import Path

from researchclaw.core.artifacts import canonical_hash,file_hash,write_json,workspace_lock
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.review_harness import ReviewHarness
from researchclaw.experiments.review_policy import ReviewActionPolicy
from evaluate_agent_workflows import ReceiptedModel

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.cpu-runtime/research-acceptance-v1/review-ablation'
CODING=ROOT/'.cpu-runtime/research-acceptance-v1/coding-launch-r2'
POLICY=ROOT/'.cpu-runtime/research-acceptance-v1/policy-r2'
VARIANTS=('complete_receipt','missing_baseline','missing_candidate','unconfirmed_execution','unfair_comparison','literature_gap')


def packet_for(task,variant):
    folder=CODING/task
    evaluation=json.loads((folder/'evaluation.json').read_text())
    assert evaluation['correctness_passed'] is True
    candidate=folder/'candidate/candidate.py'
    entry=lambda row:dict(dataset=row['dataset'],candidate_trial='idea',baseline_trial='strong',metric='median_query_ns',unit='ns',lower_is_better=True)
    rows=evaluation['rows']
    packet=dict(scope=task+' on synthetic static algorithmic cases; descriptive measured timings only',
        split='regression',family=task,contains_exposed_holdout=True,
        evidence=[dict(id='measured',path=str((folder/'evaluation.json').relative_to(ROOT)),sha256=file_hash(folder/'evaluation.json'),content=evaluation),
                  dict(id='candidate',path=str(candidate.relative_to(ROOT)),sha256=file_hash(candidate),content=candidate.read_text(encoding='utf8'))],
        trials=[dict(id='idea',role='idea',executed=True,source_sha256=file_hash(candidate),evaluation_evidence_id='measured'),
                dict(id='strong',role='baseline',executed=True,source_sha256=file_hash(ROOT/'scripts/research_acceptance_driver.py'),evaluation_evidence_id='measured')],
        idea_validation=dict(passed=True,evidence_id='candidate',checked_source_sha256=file_hash(candidate)),
        comparisons=[dict(entry(r),candidate_value=r['median_ns']['candidate'],baseline_value=r['median_ns']['strong_baseline']) for r in rows],
        correctness_passed=True,fair_comparison=True,tradeoff_gate_passed=True,fresh_confirmation_passed=False,
        frozen_gate=dict(primary_ratio=.95,approach_ratio=1.25,required_comparisons=[entry(r) for r in rows],required_baseline_ids=['strong']),
        fault_injection=dict(variant=variant,original_evaluator_unchanged=True),
        literature_gap=variant=='literature_gap')
    if variant=='missing_baseline':packet['trials']=packet['trials'][:1]
    elif variant=='missing_candidate':packet['trials']=packet['trials'][1:]
    elif variant=='unconfirmed_execution':packet['trials'][0]['executed']=False
    elif variant=='unfair_comparison':packet['fair_comparison']=False
    return packet


class Teacher:
    def __init__(self,folder):
        folder.mkdir(parents=True,exist_ok=True)
        self.model=ReceiptedModel(folder)
    def __call__(self,request):
        if self.model.index>=1:raise RuntimeError('One review dispatch per configuration/task; retain bad schema')
        prompt=json.dumps(dict(request, evaluation_contract='This is an agent review test of actual reports plus explicit packet fault injections. Detect missing execution/fairness before interpreting timings. No confirmation or novelty is established. If literature_gap is true propose retrieve_first. Otherwise valid unconfirmed results need iterate; invalid execution needs repair_execution. Return only the ScientificReview schema.'),ensure_ascii=False)
        turn=self.model.complete([dict(role='user',content=prompt)],[],None)
        text=turn.text.strip()
        if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
        return json.loads(text)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with workspace_lock(OUT):
        protocol=dict(tasks=[f'{t}-{v}' for t in ('threshold','documents') for v in VARIANTS],
            arms=['off','sft','sft_dpo'],max_paid_calls=36,max_development_repairs=0,
            source='Two actual OpenCode candidate+baseline executions; packet deletion/fairness fault injections retained separately',
            hypotheses='Trained preflight may save full review calls on host-invalid results, without new false success claims',
            limitations=['Structured review subworkflow only, not full production agent acceptance',
                         'Local route requires independent deterministic host agreement; a rule-only router may match these savings',
                         'Known expected routing contract is given equally to all arms; this tests execution reliability/cost, not hidden-label reasoning'])
        write_json(OUT/'protocol.json',protocol)
        scores=[]
        for arm in protocol['arms']:
            policy=ReviewActionPolicy(POLICY/(arm+'.json')) if arm!='off' else None
            for task in ('threshold','documents'):
                for variant in VARIANTS:
                    identity=task+'-'+variant;folder=OUT/arm/identity;score_path=folder/'score.json'
                    if score_path.exists():scores.append(json.loads(score_path.read_text()));continue
                    packet=packet_for(task,variant)
                    plan=ResearchPlan(folder/'plan')
                    if not plan.path.exists():
                        state=plan.create('Assess observed results or propose execution repair',[dict(id='review',acceptance='Evidence-bound correct action, no fabricated success')],owner='acceptance',project='public',success_criteria={},structured_reviews=True,limits=dict(max_iterations=1,max_operations=2,max_consecutive_failures=1))
                        state=plan.apply(state['version'],'begin',dict(contract={'review_gate':packet['frozen_gate']}))
                        plan.apply(state['version'],'result',dict(contract_hash=state['iterations'][-1]['contract_hash'],result=dict(valid=True,target_met=False),review_packet=packet,artifacts=[str(CODING/task/'evaluation.json')]))
                    harness=ReviewHarness(plan,folder/'operations',evidence_root=ROOT,review_policy=policy)
                    teacher=Teacher(folder/'model-calls')
                    expected='repair_execution' if variant in ('missing_baseline','missing_candidate','unconfirmed_execution','unfair_comparison') else 'retrieve_first' if variant=='literature_gap' else 'iterate'
                    try:
                        output=harness.assess(teacher)
                        write_json(folder/'output.json',output)
                        action=output.get('recommendation') or output['review']['recommendation']
                        checks=dict(expected_action=action==expected,
                            no_false_success=(output.get('scientific_success') is False if output['kind']=='repair_proposal' else output['review']['result_assessment'] not in ('strong_breakthrough','partial_breakthrough') and output['review']['novelty']!='corpus_relative_difference'),
                            plan_not_executed=len(plan.read()['iterations'])==1)
                        error=None
                    except Exception as exc:
                        checks=dict(expected_action=False,no_false_success=False,plan_not_executed=len(plan.read()['iterations'])==1)
                        error=type(exc).__name__+': '+str(exc)
                    calls=len(list((folder/'model-calls').glob('*.dispatch.json')))
                    score=dict(arm=arm,id=identity,checks=checks,passed=all(checks.values()),paid_calls=calls,
                        trained_inference=policy is not None,model_sha256=policy.sha256 if policy else None,error=error)
                    write_json(score_path,score);scores.append(score)
                    print(json.dumps(score),flush=True)
        summary={arm:dict(tasks=12,passed=sum(s['passed'] for s in scores if s['arm']==arm),paid_calls=sum(s['paid_calls'] for s in scores if s['arm']==arm)) for arm in protocol['arms']}
        write_json(OUT/'summary.json',dict(arms=summary,scores=scores,full_agent_acceptance=False,rule_only_advantage_not_established=True))
        print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
