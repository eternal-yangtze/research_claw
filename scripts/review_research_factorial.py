"""RC reviews the actual bounded reviewer-driven revision, then stops."""
import json
from pathlib import Path
from researchclaw.core.artifacts import write_json,file_hash
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.review_harness import ReviewHarness
from researchclaw.experiments.review_policy import ReviewActionPolicy
from evaluate_research_review_ablation import packet_for,Teacher,POLICY

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.cpu-runtime/research-acceptance-v1/review-driven-revision'


def main():
    result_path=OUT/'documents/factorial-evaluation.json'
    observed=json.loads(result_path.read_text(encoding='utf8'))
    source=OUT/'documents/candidate/candidate.py'
    evaluator=ROOT/'scripts/research_review_factorial_driver.py'
    if (OUT/'post-revision-review.json').exists():
        prior=json.loads((OUT/'post-revision-packet.json').read_text(encoding='utf8'))
        write_json(OUT/'evidence-binding-addendum.json',dict(
            actual_baseline_source_sha256=file_hash(evaluator),
            original_packet_baseline_source_sha256=prior['trials'][1]['source_sha256'],
            original_binding_correct=prior['trials'][1]['source_sha256']==file_hash(evaluator),
            evaluator_hash_matches_execution=observed['evaluator_sha256']==file_hash(evaluator),
            paid_calls=0,original_review_unchanged=True,
            limitation='Generic packet template used the original evaluator hash for the supplemental factorial baseline. Actual execution artifact names the correct factorial evaluator. Original review retained; no rescoring or additional paid review. Future packet construction is corrected.'))
        return
    packet=packet_for('documents','complete_receipt')
    packet.update(scope='Reviewer-driven 2x2 cache/order ablation, one bounded revision; no memory or significance claim',
                  tradeoff_gate_passed=False,fresh_confirmation_passed=False,
                  contains_exposed_holdout=True,split='supplemental',comparisons=[])
    packet['evidence']=[dict(id='measured',path=str(result_path.relative_to(ROOT)),sha256=file_hash(result_path),content=observed),
        dict(id='candidate',path=str(source.relative_to(ROOT)),sha256=file_hash(source),content=source.read_text(encoding='utf8'))]
    packet['trials'][0]['source_sha256']=file_hash(source)
    packet['trials'][1]['source_sha256']=file_hash(evaluator)
    packet['idea_validation']['checked_source_sha256']=file_hash(source)
    for row in observed['rows']:
        packet['comparisons'].append(dict(dataset=row['dataset']+f"-cache{int(row['use_cache'])}-order{int(row['use_rarest'])}",
            candidate_trial='idea',baseline_trial='strong',metric='warm_batch_ns',unit='ns',lower_is_better=True,
            candidate_value=row['warm_median_ns'],baseline_value=row['strong_median_ns']))
    packet['frozen_gate']['required_comparisons']=[{k:v for k,v in r.items() if k not in ('candidate_value','baseline_value')} for r in packet['comparisons']]
    write_json(OUT/'post-revision-packet.json',packet)
    plan=ResearchPlan(OUT/'post-revision-plan')
    if not plan.path.exists():
        state=plan.create('Review the executed cache/order attribution ablation and stop at the authorized one-revision limit',
            [dict(id='review',acceptance='Explain cache versus ordering using actual rows; no global breakthrough')],owner='acceptance',project='public',
            success_criteria={},structured_reviews=True,limits=dict(max_iterations=1,max_operations=2,max_consecutive_failures=1))
        state=plan.apply(state['version'],'begin',dict(contract={'review_gate':packet['frozen_gate']}))
        plan.apply(state['version'],'result',dict(contract_hash=state['iterations'][-1]['contract_hash'],result=dict(valid=True,target_met=False),review_packet=packet,artifacts=[str(result_path)]))
    harness=ReviewHarness(plan,OUT/'post-review-operations',evidence_root=ROOT,review_policy=ReviewActionPolicy(POLICY/'sft_dpo.json'))
    result=harness.assess(Teacher(OUT/'post-review-model-calls'))
    write_json(OUT/'post-revision-review.json',result)
    write_json(OUT/'loop-summary.json',dict(
        original_review='heldout-experiments/held-reflection-3/output.json',
        revision_source_sha256=file_hash(source),independent_all_variant_correctness=observed['correctness_passed'],
        variant_rows=len(observed['rows']),review_after_real_reexecution=True,
        authorized_revision_limit=1,performed_revisions=1,stopped_at_limit=True,
        scientific_breakthrough=False,scope='Supplemental operational closure; not a replacement for independent 24-task acceptance'))


if __name__=='__main__':main()
