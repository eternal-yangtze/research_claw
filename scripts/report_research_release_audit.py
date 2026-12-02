"""Local evidence summary; no model calls, no automatic scientific promotion."""
import html
import json
from pathlib import Path
from researchclaw.core.artifacts import file_hash, write_json
from researchclaw.experiments.review_policy import configured_policy, ReviewActionPolicy
from researchclaw.experiments.scientific_review import host_assessment
from evaluate_research_review_ablation import packet_for, VARIANTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.cpu-runtime/research-loop-v3'


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    policy = configured_policy()
    float_policy = ReviewActionPolicy(ROOT/'.cpu-runtime/research-acceptance-v1/policy-r2/sft_dpo.json')
    pairs = []
    for task in ('threshold','documents'):
        for variant in VARIANTS:
            packet = packet_for(task, variant)
            prediction = policy.predict(packet)
            repair = (prediction['action']=='repair_execution' and prediction['confidence']>=.85
                and host_assessment(packet)['level']=='invalid')
            pairs.append(dict(task=task, variant=variant, action=prediction['action'],
                matches_float=prediction['action']==float_policy.predict(packet)['action'],
                off_full_review_calls=1, default_full_review_calls=0 if repair else 1))
    campaigns = []
    sections = []
    for name in ('research-loop-v2','research-loop-v3','research-integrated-v4/experiments'):
        root = ROOT/'.cpu-runtime'/name
        if not (root/'summary.json').exists():
            continue
        campaign = dict(name=name, summary=load(root/'summary.json'), trajectories=[])
        for task in ('threshold','documents'):
            plan = root/task/'plan/plan.json'
            if not plan.exists():continue
            state=load(plan)
            trajectory=[]
            for number, iteration in enumerate(state['iterations'],1):
                packet=iteration['review_packet']
                ratios=[r['candidate_value']/r['baseline_value'] for r in packet['comparisons']]
                review=iteration.get('structured_review',{}).get('content',{})
                source=[r['source_sha256'] for r in packet['trials'] if r['role']=='idea']
                trajectory.append(dict(round=number, candidate_source_sha256=source,
                    valid=iteration['result']['valid'], candidate_baseline_ratios=ratios,
                    worst_ratio=max(ratios), scientific_success=False,
                    review_summary=review.get('summary'), recommendation=review.get('recommendation'),
                    next_revision=review.get('next_revision'), evidence_packet_hash=review.get('packet_hash')))
                sections.append('<article><h2>'+html.escape(name+' / '+task+' / round '+str(number))+'</h2><pre>'+
                    html.escape(json.dumps(dict(execution=iteration['result'],comparisons=packet['comparisons'],
                        review=review,decision=iteration.get('review_decision')),ensure_ascii=False,indent=2))+'</pre></article>')
            campaign['trajectories'].append(dict(task=task, iterations=trajectory,
                distinct_candidate_sources=len({s for row in trajectory for s in row['candidate_source_sha256']})))
        campaigns.append(campaign)
    receipts=[]
    for name in ('research-loop-v2','research-loop-v3','research-integrated-v4'):
        root=ROOT/'.cpu-runtime'/name
        dispatches=list(root.rglob('call-*.dispatch.json'))
        responses=[p.with_name(p.name.replace('.dispatch.json','.response.json')) for p in dispatches]
        usage={key:0 for key in ('prompt_tokens','completion_tokens','total_tokens')}
        for response in responses:
            if response.exists():
                for key in usage:usage[key]+=load(response).get('usage',{}).get(key,0)
        coding=list(root.rglob('coding-dispatch.json'))
        receipts.append(dict(campaign=name,direct_model_dispatches=len(dispatches),
            direct_responses=sum(p.exists() for p in responses),reported_direct_usage=usage,
            opencode_dispatches=len(coding),
            opencode_receipts=sum((p.parent/'coding-receipt.json').exists() for p in coding),
            limitation='OpenCode internal model calls/tokens are not included in direct usage'))
    integrated=ROOT/'.cpu-runtime/research-integrated-v4/summary.json'
    integrated_result=load(integrated) if integrated.exists() else None
    extended=OUT/'cleanup-scratch-extended.json'
    if integrated_result:
        planning_root=ROOT/'.cpu-runtime/research-integrated-v4/production/planning/nl-rank-query'
        planning=load(planning_root/'result.json')
        protocol=load(ROOT/'.cpu-runtime/research-integrated-v4/protocol.json')
        sections.insert(0,'<article><h2>自然语言输入 → 生产 RAG → idea/计划 → 独立审查</h2><pre>'+
            html.escape(json.dumps(dict(user=protocol['task']['prompt'],answer=planning['answer'],
                audit=integrated_result['planning_audit']),ensure_ascii=False,indent=2))+'</pre></article>')
    report=dict(schema_version=1,component_policy=dict(default_enabled=True,quantization=policy.quantization,
        sha256=policy.sha256,quantization_report=load(OUT/'../research-loop-v2/quantization/report.json'),
        paired_route_checks=pairs,off_calls=sum(r['off_full_review_calls'] for r in pairs),
        default_calls=sum(r['default_full_review_calls'] for r in pairs),
        limitation='Engineering preflight contribution; deterministic host agreement required; no rule-only superiority or generative fine-tuning claim'),
        campaigns=campaigns,receipts=receipts,
        cleanup=load(OUT/'cleanup-manifest.json'),
        integrated=integrated_result,
        extended_cleanup=load(extended) if extended.exists() else None,
        bounded_system_gate_passed=bool(integrated_result and integrated_result['integrated_gate_passed']
            and all(r['matches_float'] for r in pairs)),
        release_accepted=False,
        limitation='Integrated campaign is a scoped system test; synthetic repeated development workloads do not establish scientific novelty, statistical speedup, arbitrary-domain coverage or trained generative-review gains.')
    write_json(OUT/'release-audit.json',report)
    page='<!doctype html><meta charset="utf-8"><title>RC bounded research evidence</title><style>body{max-width:1100px;margin:2em auto;font:16px sans-serif}pre{white-space:pre-wrap;background:#f4f5f6;padding:1em}article{border-top:1px solid #ccc}</style><h1>RC 多轮科研执行与评审证据</h1><p>公开论文与合成实验；负面结果和预算停止均保留。局部速度不等于科学突破。</p>'+''.join(sections)
    # Standalone report is generated output, not application source.
    (OUT/'full-process.html').write_text(page,encoding='utf8')
    print(json.dumps(dict(campaigns=len(campaigns),default_preflight_calls=report['component_policy']['default_calls'],
        off_preflight_calls=report['component_policy']['off_calls'],integrated_complete=integrated.exists())),flush=True)


if __name__=='__main__':main()
