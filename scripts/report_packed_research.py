"""Audit bounded actual experiments, failed diagnostics and complete Q/A history."""
import html,json,xml.etree.ElementTree as ET
from pathlib import Path
from researchclaw.core.artifacts import write_json,file_hash
from researchclaw.experiments.research_plan import ResearchPlan
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/packed-research-v7'
RUNS=['packed-research-v5','packed-research-v6','packed-research-v7','packed-v6-supplementary-audit','reviewer-evaluation-v5','reviewer-evaluation-v5-fresh','reviewer-evaluation-v6-protocol']

def read(path):return json.loads(path.read_text(encoding='utf8'))
def junit(path):
    if not path.exists():return None
    root=ET.parse(path).getroot()
    return {k:sum(int(s.attrib.get(k,0)) for s in root.findall('testsuite')) for k in ('tests','failures','errors','skipped')}

def main():
    plans=[];calls=[];unknown=[];transcripts=[];coding=[]
    for name in RUNS:
        directory=ROOT/'.cpu-runtime'/name
        if (directory/'plan/plan.json').exists():
            ledger=ResearchPlan(directory/'plan');s=ledger.read();assert ledger.verify_chain()
            missing=[o for o in s['operations'] if o['status']=='unknown'];unknown.extend([dict(run=name,operation=o['id']) for o in missing])
            plans.append(dict(run=name,status=s['status'],limits=s['limits'],operations=len(s['operations']),event_chain_verified=True))
            coding.extend([dict(run=name,**o) for o in s['operations'] if o['kind']=='coding'])
        for marker in directory.glob('*-dispatch.json'):
            response=directory/(marker.name.removesuffix('-dispatch.json')+'-response.json')
            if not response.exists():unknown.append(dict(run=name,dispatch=marker.name))
            else:calls.append(dict(run=name,receipt=response.name,usage=read(response).get('usage')))
        for path in (directory/'interaction-transcript').glob('*.json'):
            transcripts.append(dict(run=name,path=str(path.relative_to(ROOT)),event=read(path)))
    records=read(ROOT/'.cpu-runtime/research-history/a14-before-harness-v4/original-evidence-manifest.json')['records']
    assert all(file_hash(ROOT/r['path'])==r['sha256'] for r in records),'Historical evidence changed'
    state=ResearchPlan(OUT/'plan').read();last=state['iterations'][-1]
    evaluation=read(OUT/'iteration-1/development-evaluation.json');confirmation=read(OUT/'iteration-1/confirmation-evaluation.json')
    micro=read(OUT/'final-micro-review.json')
    benchmark=read(ROOT/'.cpu-runtime/reviewer-evaluation-v6-protocol/completion.json')
    regression=read(OUT/'regression-receipt.json') if (OUT/'regression-receipt.json').exists() else None
    tests=junit(OUT/'regression.xml');focused=junit(OUT/'final-focused.xml')
    report=dict(schema=1,scope='Prepackaging research workflow and diagnostic evaluation; no desktop packaging',
        actual_opencode_invocations=len(coding),opencode_limit_across_repairs=3,budget_respected=len(coding)<=3,
        provider_receipts=len(calls),provider_usage=calls,unknown_operations=unknown,plans=plans,
        actual_idea_development=evaluation,actual_idea_confirmation=confirmation,
        interrupted_candidate_development_audit=read(ROOT/'.cpu-runtime/packed-v6-supplementary-audit/development-evaluation.json') if (ROOT/'.cpu-runtime/packed-v6-supplementary-audit/development-evaluation.json').exists() else None,
        scientific_stop_signal=state.get('stop_signal'),final_micro_review=micro,
        reviewer_diagnostics=benchmark,previous_failed_diagnostics_preserved=True,
        historical_evidence_files_verified=len(records),training_weights_updated=False,
        regression=regression,tests=tests,final_focused_tests=focused,
        packaging_ready=False,overall_evaluation_passed=False,
        blockers=['Actual packed idea misses frozen joint memory/latency gate on development and independent confirmation',
          'Public original diagnostic accuracy 22/32 is below frozen 75% threshold; no demonstrated policy gain over generic baseline',
          'No trained scientific reviewer quality gain established; inference policy and host guard tests do not prove trained-weight improvement',
          'Replacement packaging template intentionally not selected'],
        trust_boundaries=['One-process timing is descriptive; no significance, process replication, cold-cache or large-dataset result',
          'sys.getsizeof recursively owned index memory is not process RSS or peak build memory',
          'Three OpenCode invocations do not bound internal HTTP calls or currency',
          'Custom adaptation tasks are not official BIG-bench scores; public original questions may have pretraining exposure',
          'Local prior-paper reuse is not exhaustive prior-art search or global novelty',
          'An LLM-proposed local change is not an independent proof of mechanism novelty'])
    assert not unknown,'Reconcile unknown operation before final handoff'
    assert report['budget_respected'] and micro['proposal']['decision']=='stop_budget'
    sources=[ROOT/'src/researchclaw/experiments'/name for name in ['micro_revision.py','review_harness.py','research_plan.py','scientific_review.py']]
    sources += [ROOT/'scripts'/name for name in ['packed_idea_evaluator.py','packed_idea_evaluator_v2.py','packed_idea_evaluator_v3.py','run_packed_research.py','continue_packed_research.py','evaluate_reviewer_tasks.py','evaluate_reviewer_fresh.py','evaluate_reviewer_protocol.py']]
    report['source_sha256']={str(p.relative_to(ROOT)):file_hash(p) for p in sources}
    write_json(OUT/'final-self-check.json',report)
    pretty=lambda value:html.escape(json.dumps(value,ensure_ascii=False,indent=2))
    sections=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>RC 打包前真实科研实验与评测</title>',
      '<style>body{max-width:1100px;margin:32px auto;padding:0 20px;font:16px/1.7 system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f6fa;padding:18px}summary{cursor:pointer}details{margin:14px 0}</style>',
      '<h1>RC 打包前真实科研实验与评测</h1><p>运行已按预算停止。真实 idea 未超过冻结基线；公开原题诊断未达到预设门槛。保留全部失败，未打包，未将 silver review 作为人工金标准。</p>',
      '<h2>最终自检与科学结果</h2><pre>'+pretty(report)+'</pre>',
      '<h2>完整 LLM 问题、答案与用量回执</h2>']
    for item in sorted(transcripts,key=lambda r:(r['run'],r['path'])):
        sections.append('<details><summary>'+html.escape(item['run']+' / '+Path(item['path']).name)+'</summary><pre>'+pretty(item['event'])+'</pre></details>')
    sections.append('<h2>OpenCode 实际对话、编辑与执行记录</h2>')
    for name in RUNS[:3]:
        for path in sorted((ROOT/'.cpu-runtime'/name).glob('iteration-*/opencode.jsonl')):
            sections.append('<details><summary>'+html.escape(str(path.relative_to(ROOT)))+'</summary><pre>'+html.escape(path.read_text(encoding='utf8'))+'</pre></details>')
    sections.append('<h2>计划、暂停、预算收紧、实验与确认事件</h2>')
    for name in RUNS[:3]:
        state=ResearchPlan(ROOT/'.cpu-runtime'/name/'plan').read()
        for event in state['events']:
            sections.append('<details><summary>'+html.escape(name+' / '+str(event['seq'])+' '+event['kind'])+'</summary><pre>'+pretty(event)+'</pre></details>')
    sections.append('</html>');(OUT/'full-process.html').write_text('\n'.join(sections),encoding='utf8')
    print(json.dumps(dict(opencode_invocations=len(coding),llm_receipts=len(calls),unknown=len(unknown),history_verified=len(records),tests=tests,focused=focused,overall_passed=False,packaging_ready=False)),flush=True)
if __name__=='__main__':main()
