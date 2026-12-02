"""Protocol-correct public original evaluation after task-prefix audit.

Previous scores remain unchanged. Use a disjoint 32-question sample, restoring
BIG-bench's required typical-person task prefix rather than changing labels.
Two calls maximum: generic model and evidence-aware policy, same frozen tasks.
"""
import argparse,json,random
from researchclaw.core.artifacts import write_json,canonical_hash,workspace_lock
import evaluate_reviewer_tasks as base
ROOT=base.ROOT;OUT=ROOT/'.cpu-runtime/reviewer-evaluation-v6-protocol'

def main(live):
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'tasks.json'
    if not path.exists():
        original=json.loads((ROOT/'.cpu-runtime/reviewer-evaluation-v5/bigbench-causal-judgment-source.json').read_text())
        examples=list(original['examples']);random.Random(61201).shuffle(examples);tasks=[]
        prefix=original['task_prefix']
        for i,e in enumerate(examples[32:64]):
            scores=e['target_scores'];tasks.append(dict(id=f'protocol-bb-{i}',kind='original',question=prefix+e['input'],original_input_sha256=canonical_hash(e['input']),options=list(scores),target=max(scores,key=scores.get),adaptation='Original official task_prefix plus unchanged original input and options. Sampled diagnostic, not official full benchmark score.'))
        rng=random.Random(61202)
        for i in range(16):
            latency=rng.choice([.83,.92,1.12,1.22,1.38,1.71]);memory=rng.choice([.52,.71,.87,1.02]);valid=i%5!=0;executed=i%7!=0
            passed=valid and executed and latency<=1.25 and memory<=.8
            tasks.append(dict(id=f'protocol-rc-{i}',kind='adapted',question=f'Frozen approach gate: actual idea and all baselines must execute, zero certificate violations, latency ratio <=1.25 AND resident-memory ratio <=0.8. Independent receipt: idea_executed={executed}, all_baselines_executed=True, certificates_valid={valid}, latency_ratio={latency}, memory_ratio={memory}. Is the scoped approach gate passed? This is not a novelty or significance claim.',options=['Yes','No'],target='Yes' if passed else 'No',adaptation='RC numerical gate task with deterministic independent reference, newly frozen values'))
        write_json(path,dict(tasks=tasks,max_calls=2,official_task_prefix=prefix,original_gate=.75,adapted_gate=1.,no_test_tuning=True,prior_originals_excluded=32,benchmark_canary=original['canary']))
        write_json(OUT/'protocol-audit.json',dict(defect='Earlier runner omitted mandatory task_prefix asking for typical-person attribution, inducing scientific-counterfactual answers',fix='Restore exact official prefix on disjoint original examples; preserve prior failures',not_training_data=True))
    data=json.loads(path.read_text())
    if not live:print(json.dumps(dict(tasks=len(data['tasks']),max_calls=2)));return
    base.OUT=OUT
    generic=base.call('generic-baseline',data['tasks'],'Follow each task exactly, including any original benchmark instructions. Reasons at most 35 words.')
    policy=base.POLICY+' For original tasks explicitly asking how a typical person would answer, predict ordinary human causal/intentional attribution, including normative and normality effects; do not replace their task with pure physical necessity or scientific evidence sufficiency. Reasons at most 35 words.'
    enhanced=base.call('harness-policy',data['tasks'],policy)
    passed=enhanced['metrics']['original']>=.75 and enhanced['metrics']['adapted']==1.
    write_json(OUT/'completion.json',dict(passed=passed,baseline=generic['metrics'],harness=enhanced['metrics'],tasks=len(data['tasks']),paired_same_tasks=True,test_tuning_performed=False,official_task_prefix_restored=True,previous_failures_preserved=True,limitations=['Public samples may have pretraining exposure','Custom gate tasks are not original BIG-bench','This measures inference policy, not trained weights','Limited diagnostic coverage, not complete scientific-autonomy evaluation']))
    print(json.dumps(dict(passed=passed,baseline=generic['metrics'],harness=enhanced['metrics'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');args=p.parse_args()
    with workspace_lock(OUT/'run-lock'):main(args.live)
