"""One bounded real structured LLM review of preserved A14; no experiment replay."""
import argparse,json
from pathlib import Path
from researchclaw.core.artifacts import canonical_hash,file_hash,write_json
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.review_harness import ReviewHarness,verified_evidence
from researchclaw.experiments.scientific_review import host_assessment
import run_a14_reflection as provider
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/harness-v4-a14'

def packet():
    base='.cpu-runtime/a14-float-idea-v3/'
    names=[('fair-audit',base+'same-kernel-prefix-audit.json'),('compression-baselines',base+'supplemental-compression-baselines.json'),
        ('candidate-source',base+'iteration-2/candidate/compression.py'),('evaluator-source','scripts/a14_float_idea_driver.py'),
        ('baseline-source','scripts/a14_same_kernel_driver.py'),('shared-source','scripts/a14_idea_revision_driver.py'),
        ('confirmation',base+'iteration-2/confirmation-evaluation.json'),('historical-protocol',base+'frozen-contract.json'),
        ('v2-failed-confirmation','.cpu-runtime/a14-idea-revision-v2/closest-confirmation-summary.json'),
        ('literature','.cpu-runtime/a14-query-research-v1/library-first-evidence.json')]
    evidence=verified_evidence(ROOT,names)
    for row in evidence:
        # Public code/metrics and previously authorized public paper excerpts.
        if row['id']=='literature':
            library=json.loads((ROOT/row['path']).read_text(encoding='utf8'))
            row['content']=dict(inventory_papers=library['inventory_papers'],sources=[dict(title=s['title'],sha256=s['sha256'],pages=s['pages']) for s in library['sources']])
        else:row['content']=(ROOT/row['path']).read_text(encoding='utf8')
    audit=json.loads((ROOT/base/'same-kernel-prefix-audit.json').read_text(encoding='utf8'))
    rows=[r for r in audit['rows'] if not r['dataset'].startswith('synthetic')]
    source=file_hash(ROOT/base/'iteration-2/candidate/compression.py');baseline=file_hash(ROOT/'scripts/a14_same_kernel_driver.py')
    return dict(schema=1,split='regression',family='a14',contains_exposed_holdout=True,
        scope='Supplementary retrospective same-kernel audit of static single-series SUM/MEAN; NOT new preregistered experiment or new confirmation',
        evidence=evidence,trials=[dict(id='candidate-v3-2',role='idea',executed=True,source_sha256=source,evaluation_evidence_id='fair-audit'),
            dict(id='same-kernel-prefix',role='baseline',executed=True,source_sha256=baseline,evaluation_evidence_id='fair-audit')],
        idea_validation=dict(passed=True,evidence_id='confirmation',checked_source_sha256=source),
        comparisons=[dict(dataset=r['dataset'],candidate_trial='candidate-v3-2',baseline_trial='same-kernel-prefix',
            candidate_value=r['performance']['lossy_candidate']['p95_ns'],baseline_value=r['performance']['exact_prefix_same_kernel']['p95_ns'],lower_is_better=True) for r in rows],
        frozen_gate=dict(primary_ratio=1/1.05,approach_ratio=1.25),correctness_passed=audit['valid'],fair_comparison=True,
        tradeoff_gate_passed=sum(r['sizes']['candidate_zlib_json'] for r in rows)<=.8*sum(r['sizes']['same_kernel_exact_prefix_zlib_json'] for r in rows),
        fresh_confirmation_passed=False,statistical_test_passed=False,replication_passed=False,
        historical_original_stop_signal_preserved=True,new_scientific_claim=False)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');parser.add_argument('--decision',type=Path);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);data=packet();write_json(OUT/'verified-evidence-packet.json',data)
    ledger=ResearchPlan(OUT/'plan')
    if not ledger.path.exists():
        s=ledger.create('Review preserved actual A14 idea and propose next falsifiable research direction',
            [dict(id='audit',acceptance='Actual idea and baseline independently evaluated')],owner='local-researcher',project='a14',
            success_criteria=data['frozen_gate'],structured_reviews=True,limits=dict(max_iterations=3,max_operations=12,max_consecutive_failures=2))
        s=ledger.apply(s['version'],'begin',dict(contract=dict(review_gate=data['frozen_gate'],protocol='retrospective-audit-v4-not-new-win')))
        s=ledger.apply(s['version'],'result',dict(contract_hash=s['iterations'][-1]['contract_hash'],result=dict(valid=True,target_met=False),review_packet=data,artifacts=[r['sha256'] for r in data['evidence']]))
    current=ledger.read()
    if canonical_hash(current['iterations'][-1]['review_packet'])!=canonical_hash(data):
        ledger.apply(current['version'],'host_packet_update',dict(packet=data))
    harness=ReviewHarness(ledger,OUT/'operations',evidence_root=ROOT)
    if args.live and ledger.read()['status']=='review_required':
        provider.OUT=OUT
        def model(request):
            text=provider.review('structured-review-'+canonical_hash(request)[:12],request).strip()
            if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
            return json.loads(text)
        harness.review(model)
    if args.decision:
        choice=json.loads(args.decision.read_text(encoding='utf8'))
        ledger.apply(choice['expected_version'],'review_decision',choice['payload'])
        harness.export_training('a14')
    s=ledger.read();write_json(OUT/'self-check.json',dict(host=host_assessment(data),status=s['status'],iteration_count=len(s['iterations']),operation_count=len(s['operations']),
        limits=s['limits'],historical_experiments_replayed=False,requires_user_decision=s['status']=='review_awaiting_user',training_excluded=True))
    print(json.dumps(dict(output=str(OUT),status=s['status'],host=host_assessment(data)),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
