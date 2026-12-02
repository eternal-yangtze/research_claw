"""Bind experimental ABC reviews to RC's production scientific schema."""
from pathlib import Path
from researchclaw.core.artifacts import canonical_hash,file_hash
from researchclaw.experiments.scientific_review import ScientificReview,REVIEW_SYSTEM,host_assessment,validate_review

BASELINES=['raw_prefix','fixed_quantized','float32_prefix','scan']
METRICS=['p95_batch_ns','resident_bytes','pointwise_error','certificate_violations','build_ns']


def scientific_packet(report,public_feedback,source,papers,protocol_hash,baseline_hash):
    source=Path(source);candidate_hash=file_hash(source)
    evidence=[dict(id='measurement',sha256=canonical_hash(public_feedback),content=public_feedback),dict(id='candidate-source',sha256=candidate_hash,content=source.read_text(encoding='utf8'))]
    evidence.extend(dict(p,id=p['id']) for p in papers)
    comparisons=[]
    for row in report.get('rows',[]):
        for baseline in BASELINES[:-1]:
            comparisons.append(dict(dataset=row['dataset'],candidate_trial='idea',baseline_trial=baseline,metric='p95_batch_ns',unit='ns',lower_is_better=True,candidate_value=row['performance']['idea']['p95_batch_ns'],baseline_value=row['performance'][baseline]['p95_batch_ns']))
    gate=dict(primary_ratio=1/1.05,approach_ratio=1.25,required_baseline_ids=BASELINES,required_comparisons=[{k:r[k] for k in ('dataset','candidate_trial','baseline_trial','metric','unit','lower_is_better')} for r in comparisons])
    valid=report.get('valid') is True
    return dict(scope='ETTh1 single-series static bounded-error compressed SUM/MEAN; public development only',split='development',family='ts-abc-v08',contains_exposed_holdout=False,evidence=evidence,datasets=[dict(id=r['dataset'],n=r['n']) for r in report.get('rows',[])],trials=[dict(id='idea',role='idea',executed=valid,source_sha256=candidate_hash,evaluation_evidence_id='measurement')]+[dict(id=b,role='baseline',executed=bool(report.get('rows')),source_sha256=baseline_hash,evaluation_evidence_id='measurement') for b in BASELINES],idea_validation=dict(passed=valid,evidence_id='measurement',checked_source_sha256=candidate_hash),comparisons=comparisons,frozen_gate=gate,correctness_passed=valid,fair_comparison=True,tradeoff_gate_passed=valid and all(r['memory_ratio']<=.8 for r in report.get('rows',[])),fresh_confirmation_passed=False,evaluation_protocol_hash=protocol_hash,replication_passed=False)


def review_request(packet,history,reviews):
    return dict(role='independent_scientific_reviewer',system=REVIEW_SYSTEM,schema=ScientificReview.model_json_schema(),packet=packet,packet_hash=canonical_hash(packet),host_claim_ceiling=host_assessment(packet),own_plan_history=history,prior_reviews=reviews,constraints=dict(baselines=BASELINES,metrics=METRICS,changes_protocol=False,max_local_axes=2,three_lenses='Experiment: evidence_summary/baseline_fairness/gaps; Method: causes/next_revision; Research: novelty/literature/uncertainty',instruction='Return ScientificReview JSON only. Exactly match baselines and metrics. No independent confirmation or significance exists. Frozen evidence only; literature is a future research direction, no external retrieval in this trial. Do not declare global novelty or self-score quality.'))


def checked_review(value,packet):
    result=validate_review(value,packet)
    revision=result['next_revision']
    if revision['baselines']!=BASELINES or revision['metrics']!=METRICS or revision['changes_protocol']:
        raise ValueError('Reviewer changed frozen baseline/metric/protocol')
    return result
