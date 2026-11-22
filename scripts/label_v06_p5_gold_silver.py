"""Populate the bounded P5 human-review packet with GPT silver labels."""
from __future__ import annotations
import concurrent.futures, copy, hashlib, json, time
from pathlib import Path
from urllib.parse import urlsplit
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from researchclaw.core.config import load_project_env
from researchclaw.harness.runtime import OpenAICompatibleModel
BASE=ROOT/'self-revisev0.6/annotations/p5-retrieval-gold-r1'; PACKET=BASE/'packet.json'

def parse(text):
    raw=text.strip()
    if raw.startswith('```'): raw=raw.split('\n',1)[1].rsplit('```',1)[0]
    value=json.loads(raw); required={'answerable_from_candidates','answer','evidence','route','confidence','reasoning_summary'}
    if set(value)!=required or value['route'] not in {'keep_cpu','expand_retrieval','escalate_generation'}: raise ValueError('invalid silver schema')
    ids=set()
    for item in value['evidence']:
        if set(item)!={'candidate_id','grade','quote','reason'} or item['grade'] not in (1,2,3): raise ValueError('invalid evidence item')
        ids.add(item['candidate_id'])
    if not 0<=value['confidence']<=1: raise ValueError('invalid confidence')
    return value
def main():
    load_project_env(); model=OpenAICompatibleModel(max_attempts=1,timeout=180,temperature=0,reasoning_effort='low')
    if 'gpt' not in model.model.lower(): raise RuntimeError('GPT teacher required')
    packet=json.loads(PACKET.read_text(encoding='utf8')); rawdir=BASE/'raw'; rawdir.mkdir(exist_ok=True)
    identity={'model':model.model,'provider':urlsplit(model.base_url).hostname,'packet_sha256':hashlib.sha256(PACKET.read_bytes()).hexdigest(),'temperature':0,'max_attempts':1,'scope':'bounded human-review silver prefill'}
    def one(record):
        path=rawdir/(record['annotation_id']+'.json')
        request={'paper_id':record['paper_id'],'question':record['question'],'candidates':[{'id':c['id'],'text':c['text']} for c in record['candidates']]}
        system='You prepare silver labels for a human scientific evidence reviewer. Use only supplied candidates. Return strict JSON with exactly: answerable_from_candidates (boolean), answer (string), evidence (list of {candidate_id:int, grade:1|2|3, quote:exact verbatim substring, reason:string}), route (keep_cpu|expand_retrieval|escalate_generation), confidence (0..1), reasoning_summary (string). If evidence is insufficient, say so, use expand_retrieval, and do not invent an answer. Do not output markdown.'
        pending={'status':'pending','identity':identity,'request':request}; path.write_text(json.dumps(pending,ensure_ascii=False,indent=2),encoding='utf8'); started=time.perf_counter()
        try:
            turn=model.complete([{'role':'system','content':system},{'role':'user','content':json.dumps(request,ensure_ascii=False)}],[],1800)
            silver=parse(turn.text)
            for e in silver['evidence']:
                candidate=next((c for c in request['candidates'] if c['id']==e['candidate_id']),None)
                if candidate is None or len(e['quote'].strip())<8 or e['quote'] not in candidate['text']: raise ValueError('evidence quote is not an exact candidate substring')
            result={**pending,'status':'ok','silver':silver,'usage':turn.usage,'seconds':time.perf_counter()-started}
        except Exception as error: result={**pending,'status':'failed','error':type(error).__name__+': '+str(error),'seconds':time.perf_counter()-started}
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8'); print(record['annotation_id'],result['status'],flush=True); return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(one,packet['records']))
    by_id={r['request']['question']:r for r in results if r['status']=='ok'}
    for record in packet['records']:
        result=by_id.get(record['question'])
        if result:
            record['silver']={**result['silver'],'teacher_identity':identity}
            record['gold_review']={**copy.deepcopy(result['silver']),'review_status':'pending','reviewer_notes':''}
    packet['status']='awaiting_human_review' if len(by_id)==len(packet['records']) else 'silver_incomplete'; packet['silver_identity']=identity; packet['silver_accepted']=len(by_id); packet['silver_failed']=len(results)-len(by_id)
    (BASE/'review.json').write_text(json.dumps(packet,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'status':packet['status'],'accepted':len(by_id),'failed':packet['silver_failed'],'review':str(BASE/'review.json'),'model':model.model}))
    if len(by_id)<.9*len(results): raise RuntimeError('insufficient silver completion')
if __name__=='__main__': main()
