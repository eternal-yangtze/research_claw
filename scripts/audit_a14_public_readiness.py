"""Deterministically audit persisted A14 outputs and public benchmark evidence."""
from __future__ import annotations
import json,re,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LIVE=ROOT/'self-revisev0.6/artifacts/a14-joint-live-r1/results.json'
SINGLE=ROOT/'self-revisev0.6/artifacts/a14-public-readiness-r1/single-paper.json'
PROFILE=ROOT/'self-revisev0.6/artifacts/a14-research-profile-r1/results.json'
OUT=ROOT/'self-revisev0.6/artifacts/a14-public-readiness-r1/audit.json'

def ids(text):return set(re.findall(r'(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])',text or ''))

def main():
    live=json.loads(LIVE.read_text(encoding='utf8'));single=json.loads(SINGLE.read_text(encoding='utf8'));profile=json.loads(PROFILE.read_text(encoding='utf8'))
    rows={row['id']:row for row in live['questions']}
    lit=rows['literature_evidence'];design=rows['experiment_design'];handoff=rows['coding_handoff'];single_answer=single['run']['answer']
    lit_sources={row['chunk_id'] for row in lit['sources']};single_sources={row['chunk_id'] for row in single['sources']}
    target_papers={row['paper_id'] for row in single['sources'] if row['chunk_id'] in ids(single_answer)}
    checks={
        'profile_and_versioning_9_of_9':profile['passed'] and len(profile['checks'])==9 and all(profile['checks'].values()),
        'single_paper_live_complete':single['passed'] and bool(ids(single_answer)) and ids(single_answer)<=single_sources,
        'single_paper_citations_target_only':len(target_papers)==1,
        'cross_paper_live_complete':live.get('status')=='passed' and len(lit['sources'])>=3 and bool(ids(lit['answer'])) and ids(lit['answer'])<=lit_sources,
        'experiment_design_labels_unexecuted':all(term in design['answer'] for term in ('尚未执行','完整解码','P50/P95','停止')),
        'coding_handoff_has_contract':all(term in handoff['answer'] for term in ('Compressor','QueryEngine','验收','禁止')),
        'public_retrieval_metrics_present':(ROOT/'self-revisev0.6/artifacts/p3-evidence-selector-r1/summary.json').is_file(),
        'public_ragas_metrics_present':(ROOT/'self-revisev0.5/CPU生成质量优化与诊断_v20261117.md').is_file(),
    }
    report={'schema_version':1,'created_at':time.time(),'passed':all(checks.values()),'checks':checks,
        'live_seconds':{key:rows[key]['seconds'] for key in rows},'live_sources':{key:rows[key]['source_count'] for key in rows},
        'single_paper_seconds':single['seconds'],'single_paper_sources':len(single['sources']),
        'limitations':['RAGAS generation scores use the frozen v0.5 eight-question protocol, not the A14 answers.',
            'Automatic citation-ID checks prove provenance presence, not semantic entailment; original excerpts remain reviewable.',
            'The observed tokenizer length warning requires a deployment regression check.']}
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    if not report['passed']:raise SystemExit(json.dumps(checks,ensure_ascii=False))
    print(json.dumps({'passed':True,'checks':checks},ensure_ascii=False))

if __name__=='__main__':main()
