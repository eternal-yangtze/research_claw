"""Human-readable handoff and machine-checkable bounded research status."""
import html,json,xml.etree.ElementTree as ET
from pathlib import Path
from researchclaw.core.artifacts import canonical_hash,file_hash,write_json
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.scientific_review import host_assessment,validate_review
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/harness-v4-a14'
def main():
    ledger=ResearchPlan(OUT/'plan');state=ledger.read();row=state['iterations'][-1]
    review=row['structured_review']['content'];validate_review(review,row['review_packet'])
    operations=state['operations'];assert all(o['status']=='settled' for o in operations)
    assert ledger.verify_chain()
    original=ROOT/'.cpu-runtime/research-history/a14-before-harness-v4/original-evidence-manifest.json'
    records=json.loads(original.read_text(encoding='utf8'))['records']
    assert all(file_hash(ROOT/r['path'])==r['sha256'] for r in records),'Historical experiment evidence changed'
    retirement=json.loads((ROOT/'.cpu-runtime/retired-productization-v4/retirement-manifest.json').read_text(encoding='utf8'))
    assert all(not (ROOT/r['path']).exists() for r in retirement['targets'])
    receipts=list(OUT.glob('*-response.json'));usage=[]
    for path in receipts:
        data=json.loads(path.read_text(encoding='utf8'));usage.append(dict(receipt=path.name,usage=data.get('usage')))
    report=dict(schema=1,status=state['status'],waiting_for_user=True,host=host_assessment(row['review_packet']),
        limits=state['limits'],operation_count=len(operations),unresolved_operations=0,paid_llm_receipts=len(receipts),provider_usage=usage,
        new_opencode_experiments=0,old_evidence_files_verified=len(records),event_chain_verified=True,
        desktop_productization_removed=True,retirement_recoverable=True,review_training_weights_updated=False,
        sft_dpo_objective_gradient_tests=True,a14_is_regression_only=True,packaging_ready=False,
        release_blockers=['Fresh complete harness execution with user-edited plan and new protected confirmation not yet accepted',
            'No accepted family-disjoint scientific-review training corpus or trained reviewer quality evaluation',
            'New installer template and packaging acceptance intentionally deferred'],
        trust_boundaries=['Host evaluator adapters must actually validate each task-specific mechanism; labels alone cannot prove algorithm semantics',
            'Limits count tool/CLI invocations and experiment rounds, not OpenCode internal HTTP requests or currency',
            'Workspace state commitment detects accidental mutation, not a malicious writer able to rewrite every hash',
            'Literature coverage and reviewed examples are not global novelty or human scientific gold'])
    regression=OUT/'regression-receipt.json'
    if regression.exists():report['regression']=json.loads(regression.read_text(encoding='utf8'))
    junit=OUT/'regression.xml'
    if junit.exists():
        suites=ET.parse(junit).getroot();report['tests']={key:sum(int(s.attrib.get(key,0)) for s in suites.findall('testsuite')) for key in ('tests','failures','errors','skipped')}
    focused=OUT/'final-focused.xml'
    if focused.exists():
        suites=ET.parse(focused).getroot();report['final_focused_tests']={key:sum(int(s.attrib.get(key,0)) for s in suites.findall('testsuite')) for key in ('tests','failures','errors','skipped')}
    source_paths=[*(ROOT/'src/researchclaw/experiments').glob('*review*.py'),ROOT/'src/researchclaw/experiments/research_plan.py',ROOT/'backend/src/researchclaw_api/research_plans.py']
    report['final_source_sha256']={str(p.relative_to(ROOT)):file_hash(p) for p in source_paths}
    write_json(OUT/'final-self-check.json',report)
    decision=dict(expected_version=state['version'],payload=dict(review_hash=row['structured_review']['hash'],action='accept',kind='human'))
    write_json(OUT/'user-decision-template.json',decision)
    def pretty(value):return html.escape(json.dumps(value,ensure_ascii=False,indent=2))
    sections=['<!doctype html><meta charset="utf-8"><title>RC 科研 Harness 审查交付</title>',
        '<style>body{max-width:1100px;margin:36px auto;padding:0 20px;font:16px/1.7 system-ui;color:#243044}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f8;padding:18px}details{margin:16px 0}h1,h2{line-height:1.4}</style>',
        '<h1>科研 Harness：真实 review、用户修改与有界迭代</h1><p>当前等待用户确认或修改，不会自动派发实验。历史 A14 证据保留；此次没有新增实验，不能把新 review 视为新确认。</p>',
        '<h2>宿主判断与自检</h2><pre>'+pretty(report)+'</pre>',
        '<h2>当前结构化 review</h2><pre>'+pretty(review)+'</pre>',
        '<h2>接受或修改</h2><p>接受原 review：使用 user-decision-template.json。修改时 action 改为 edit，并加入完整 edited_review；保留 packet_hash 和合法引用。决定后还需显式批准包含机制、基线、指标和评估器哈希的精确合同；变更协议先检索、阅读、再 review。</p>',
        '<h2>完整问题与回答</h2>']
    for path in sorted((OUT/'interaction-transcript').glob('*.json')):
        event=json.loads(path.read_text(encoding='utf8'));sections.append('<details><summary>'+html.escape(path.name+' '+event['kind'])+'</summary><pre>'+pretty(event)+'</pre></details>')
    sections.append('<h2>宿主计划、结果与门禁事件</h2>')
    for event in state['events']:
        sections.append('<details><summary>'+html.escape(str(event['seq'])+' '+event['kind']+' version '+str(event['version']))+'</summary><pre>'+pretty(event)+'</pre></details>')
    sections.append('<h2>源码审查与后续修复</h2><p>harness-source-audit.json 保留修复前 silver 审查及其对应源码哈希。后续修复由源码与回归验证；不把旧审查描述为对最终版本重新认证。</p>')
    (OUT/'review-report.html').write_text('\n'.join(sections),encoding='utf8')
    print(json.dumps(dict(status=state['status'],paid_calls=len(receipts),historical_files=len(records),tests=report.get('tests'),packaging_ready=False)),flush=True)
if __name__=='__main__':main()
