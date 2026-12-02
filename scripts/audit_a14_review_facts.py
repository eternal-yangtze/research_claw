"""Check LLM review claims against host facts, retaining original responses."""
import json,math,sys
import run_a14_idea_revision as campaign
from researchclaw.core.artifacts import write_json,file_hash
ROOT=campaign.ROOT;OUT=campaign.OUT
def main():
    old=ROOT/'.cpu-runtime/a14-idea-revision-v2'
    selection=json.loads((old/'closest-selection.json').read_text(encoding='utf8'))
    rows=json.loads((old/f"iteration-{selection['iteration']}/development-evaluation.json").read_text(encoding='utf8'))['rows']
    empirical=max(r['latency_ratio_to_strongest'] for r in rows if not r['dataset'].startswith('synthetic'))
    synthetic=max(r['latency_ratio_to_strongest'] for r in rows if r['dataset'].startswith('synthetic'))
    assert math.isclose(empirical,selection['worst_empirical_latency_ratio'])
    issues=[dict(source='v2 closest final LLM review',claim='Reported selection worst empirical latency 1.1258 conflicts with synthetic smooth 1.2321',verdict='incorrect review criticism',reason='Empirical excludes explicitly synthetic stress data; the actual empirical maximum equals selection exactly',computed_empirical_max=empirical,computed_synthetic_max=synthetic,original_review_preserved=True),dict(source='v2 primary wording',claim='Final review interprets the prose threshold as ratio<=0.95, while the executed driver uses ratio<=1/1.05',verdict='wording ambiguity; no overall gate outcome changed',reason='1.05x speedup and 5% latency reduction are not identical. Overall v2 failure unchanged; v3 froze the exact formula before dispatch',speedup_threshold_ratio=1/1.05,latency_reduction_threshold_ratio=.95)]
    facts=dict(host_fact_check=True,issues=issues,llm_review_is_not_ground_truth=True,new_gate_promotions_from_llm=False)
    if '--llm' in sys.argv:
        completion=json.loads((OUT/'completion.json').read_text(encoding='utf8'));index=completion['selected_iteration']
        folder=OUT/f'iteration-{index}';dev=json.loads((folder/'development-evaluation.json').read_text(encoding='utf8'));confirmation=json.loads((folder/'confirmation-evaluation.json').read_text(encoding='utf8'))
        prompt=dict(role='Skeptical LLM audit of RC reviews; explicitly silver, not human gold',question='Audit the provided actual public implementation and independent evaluator. Verify global residual-width plus arithmetic rounding certificate, pointwise decoded reconstruction, honest baseline/size/timing scope, novelty limits and exact threshold semantics. Correct factual review errors in host_facts; empirical excludes synthetic. Never equate a model opinion with host validation. Do not change source, tune on confirmation, replace negative v2 result or promote unproved full research completion.',host_facts=facts,contract=json.loads((OUT/'frozen-contract.json').read_text(encoding='utf8')),implementation_source=(folder/'candidate/compression.py').read_text(encoding='utf8'),implementation_sha256=file_hash(folder/'candidate/compression.py'),evaluator_source=(ROOT/('scripts/a14_float_idea_driver.py' if campaign.V3 else 'scripts/a14_idea_revision_driver.py')).read_text(encoding='utf8'),development=dev,confirmation=confirmation,supplemental_compression_baselines=json.loads((OUT/'supplemental-compression-baselines.json').read_text(encoding='utf8')) if (OUT/'supplemental-compression-baselines.json').exists() else None)
        if (OUT/'same-kernel-prefix-audit.json').exists():
            prompt['stronger_same_kernel_prefix_audit']=json.loads((OUT/'same-kernel-prefix-audit.json').read_text(encoding='utf8'))
            prompt['stronger_baseline_source']=(ROOT/'scripts/a14_same_kernel_driver.py').read_text(encoding='utf8')
            prompt['interpretation_requirement']='The exact prefix can ALSO use a fixed sum+mean rounding certificate and identical query kernel. Do not market the original GDP 17.6% advantage as a durable fastest-prefix advantage if this stronger audit shows parity. Distinguish frozen-gate success, supplemental proximity, storage tradeoffs vs PLA (including smooth/CO2 bad cases), and unestablished novelty.'
        facts['llm_source_audit']=campaign.rc.review('review-fact-audit',prompt)
    write_json(OUT/'review-fact-check.json',facts);print(json.dumps(dict(issues=len(issues),llm_audit='llm_source_audit' in facts)),flush=True)
if __name__=='__main__':main()
