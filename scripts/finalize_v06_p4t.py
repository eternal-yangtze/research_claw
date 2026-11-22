"""Finalize P4T trained relevance evidence."""
from __future__ import annotations
import hashlib, json, xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/'self-revisev0.6/artifacts/p4t-trained-relevance-r1'; RAW=ROOT/'self-revisev0.6/workspace/p4t-trained-relevance-r1/results.json'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    protocol,raw=read(ART/'protocol.json'),read(RAW); gate=protocol['acceptance']; metrics=('Recall@5','MRR@5','nDCG@5')
    root=ET.parse(ART/'tests.xml').getroot(); suite=root if root.tag=='testsuite' else root.find('testsuite')
    tests={k:int(suite.attrib.get(k,0)) for k in ('tests','failures','errors','skipped')}
    hold=raw['split_metrics']['holdout']; p3=raw['p3_regression']['summary']
    hold_delta={m:hold['trained'][m]-hold['minilm'][m] for m in metrics}
    p3_delta={scope:{m:p3[scope]['trained'][m]-p3[scope]['minilm'][m] for m in metrics} for scope in p3}
    execution={'data_identity':raw['data']['sha256']==protocol['data']['data_sha256'],
      'model_loadable':raw['training']['loadable'],'model_hash_matches':sha(ART/'trained-relevance.joblib')==raw['training']['model_sha256'],
      'family_splits_present':raw['data']['groups']==148,'tests_passed':tests['tests']==18 and tests['failures']==tests['errors']==0}
    promotion_checks={'holdout_non_regression':all(v>=-gate['holdout_non_regression'] for v in hold_delta.values()),
      'p3_non_regression':all(v>=-gate['p3_scope_non_regression'] for ds in p3_delta.values() for v in ds.values()),
      'minimum_benefit':any(v>=gate['minimum_benefit'] for v in hold_delta.values()),
      'latency':raw['p3_regression']['combined_latency_p95_seconds']<=gate['maximum_p95_seconds']}
    promotion=all(promotion_checks.values()); now=datetime.now(timezone.utc).isoformat()
    summary={'schema_version':1,'task_id':protocol['task_id'],'generated_at':now,'status':'completed_not_promoted',
      'experiment_valid':all(execution.values()),'promotion':promotion,
      'decision':'Retain the trained model as reproducible training evidence only; do not add it to P5 production routes.',
      'overall_goal':protocol['overall_goal'],'training_scope':protocol['training_scope'],'llm_inference_scope':protocol['llm_inference_scope'],
      'data':raw['data'],'training':raw['training'],'split_metrics':raw['split_metrics'],'holdout_delta':hold_delta,
      'p3_regression':{'summary':p3,'delta_vs_minilm':p3_delta,'combined_latency_p95_seconds':raw['p3_regression']['combined_latency_p95_seconds']},
      'interpretation':{'success':'Real supervised CPU training produced a hashed, loadable model and improved family-disjoint holdout metrics.',
        'blocking':'The learned fusion overfit the training candidate construction and materially regressed on the frozen P3 natural RRF candidates.',
        'next':'Freeze the artifact; keep MiniLM as the usable small model and Qwen llama.cpp as isolated LLM inference; proceed to P5 governance without this head.'},'tests':tests}
    audit={'schema_version':1,'task_id':protocol['task_id'],'generated_at':now,'experiment_valid':all(execution.values()),
      'execution_checks':execution,'promotion_passed':promotion,'promotion_checks':promotion_checks,'thresholds':gate}
    (ART/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (ART/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    files=[ART/x for x in ('protocol.json','summary.json','audit.json','tests.xml','trained-relevance.joblib')]+[RAW,ROOT/'src/researchclaw/knowledge/trained_relevance.py',ROOT/'scripts/train_v06_p4t_relevance.py']
    manifest={'schema_version':1,'task_id':protocol['task_id'],'generated_at':now,'entries':[{'path':str(p.relative_to(ROOT)).replace('\\','/'),'size_bytes':p.stat().st_size,'sha256':sha(p)} for p in files]}
    (ART/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'experiment_valid':audit['experiment_valid'],'promotion':promotion,'checks':promotion_checks}))
if __name__=='__main__': main()
