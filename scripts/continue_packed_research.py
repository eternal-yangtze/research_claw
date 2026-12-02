"""Repair an independently diagnosed evaluator defect, without recoding seed.

v5 and v1 evaluator remain immutable. New finite campaign shares the frozen
data split, reevaluates the actual existing OpenCode seed, permits at most TWO
further coding calls, then opens the reserved confirmation once.
"""
import argparse,json,shutil
from researchclaw.core.artifacts import write_json,file_hash,canonical_hash,workspace_lock
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.review_harness import ReviewHarness
import run_packed_research as run
ROOT=run.ROOT;OLD=ROOT/'.cpu-runtime/packed-research-v5';OUT=ROOT/'.cpu-runtime/packed-research-v7'

def main(live):
    OUT.mkdir(parents=True,exist_ok=True)
    run.OUT=OUT;run.DRIVER=ROOT/'scripts/packed_idea_evaluator_v3.py';run.INITIAL_SOURCE=OLD/'iteration-1/candidate/compression.py'
    data=json.loads((OLD/'datasets.json').read_text())
    if not (OUT/'datasets.json').exists():write_json(OUT/'datasets.json',data)
    plan=ResearchPlan(OUT/'plan');harness=ReviewHarness(plan,OUT/'operations',evidence_root=ROOT)
    if not plan.path.exists():
        # Initial mechanism is fixed before observing repaired evaluator results.
        revision=dict(idea='Existing actual OpenCode block-packed seed; evaluator repair only',mechanism='Block-local packed quantized cumulative endpoints, decode two endpoints',differs_from_baseline='Local anchors and offsets, unlike global signed-array quantization',experiment='Unchanged datasets/gates; correct host baseline closure; two subsequent local revisions maximum',baselines=run.BASELINES,metrics=run.METRICS,ablations=['Compare simple fixed quantized array'],falsification='Certificate violation or missed frozen memory/latency gate',changes_protocol=False,heldout_policy=data['confirmation_policy'])
        contract=dict(protocol='packed-v7-explicit-evaluator-repair',approved_revision=revision,review_gate=run.gate(data),approach=True,evaluation_protocol=dict(baselines=run.BASELINES,metrics=run.METRICS,mechanism_hash=canonical_hash(revision['mechanism']),evaluator_sha256=file_hash(run.DRIVER),data_manifest_sha256=file_hash(OUT/'datasets.json'),epsilon='.01*range',timing='12 randomized paired batch repeats, one process, no significance claim'))
        plan.create('Repair host evaluator, evaluate actual packed seed, then at most two evidence-driven local revisions',[dict(id='experiment',acceptance='Actual idea and strong controls, no host failures mistaken for idea failures')],owner='local-researcher',project='packed-v7',success_criteria=contract['review_gate'],structured_reviews=True,limits=dict(max_iterations=3,max_operations=24,max_consecutive_failures=2))
        s=harness.action('begin',dict(contract=contract));folder=OUT/'seed-evaluation';folder.mkdir(exist_ok=True)
        source=run.INITIAL_SOURCE;code=dict(source=str(source),source_sha256=file_hash(source))
        result=harness.operation('seed-repaired-evaluation','evaluation',dict(code=code,contract=contract),lambda req:run.evaluate(code,contract,'development',data,folder))
        harness.action('result',dict(contract_hash=s['iterations'][-1]['contract_hash'],result=result['result'],review_packet=result['review_packet'],artifacts=result['artifacts']))
        write_json(OUT/'evaluator-repair.json',dict(original_plan=str(OLD/'plan/plan.json'),old_evaluator_sha256=file_hash(ROOT/'scripts/packed_idea_evaluator.py'),intermediate_evaluator_sha256=file_hash(ROOT/'scripts/packed_idea_evaluator_v2.py'),new_evaluator_sha256=file_hash(run.DRIVER),cause='v1 late-bound raw-prefix closure; v2 fixed-grid baseline quantized despite zero epsilon',repair='Bind original array; zero-epsilon baseline uses certified binary64 representation. Candidate unchanged',seed_source_sha256=file_hash(source),additional_coding_limit=2,overall_new_candidates_limit=3,old_invalid_results_retained=True))
    run.run(argparse.Namespace(live=live))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');args=p.parse_args()
    with workspace_lock(OUT/'campaign-lock'):main(args.live)
