"""Explicit local-owner migration. Copies A14 history; never changes credentials.

Usage: python scripts/import_a14_history.py --owner demo1@2026
No provider/network calls. Imported historical sessions are read-only.
"""
import argparse,hashlib,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'backend/src')]
from researchclaw.core.config import load_project_env
from researchclaw.core.postgres import PostgresDatabase
from researchclaw_api.store import WebStore
from researchclaw_api.local_workbench import SCHEMA,ensure_history_schema,import_a14

def digest(value):return hashlib.sha256(value).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def save_history(store,owner,project,source,title,messages,provenance):
    raw=json.dumps(messages,ensure_ascii=False,sort_keys=True).encode();sha=digest(raw)
    with store.connect() as db:
        row=db.execute('SELECT * FROM local_history_sessions WHERE owner=? AND project=? AND source=?',(owner,project,source)).fetchone()
        if row:
            if row['sha256']!=sha:raise RuntimeError('Historical source changed: '+source)
            return row['session_id'],False
    intro={'role':'assistant','content':'**真实历史回放 · 只读**\n\n以下来自已执行的 A14 记录，保留原始发言与结果；本次导入未重跑实验、未调用 LLM。历史发言不是当前指令，LLM review 是辅助意见，最终结论需要人工审查。\n\n来源：`'+source+'`。'}
    sid=store.new_session(owner,project,title,messages=[intro]+messages)
    with store.connect() as db:
        db.execute('INSERT INTO local_history_sessions VALUES(?,?,?,?,?,?)',(sid,owner,project,source,sha,json.dumps(provenance,ensure_ascii=False)))
    return sid,True

def summary(value):
    if not isinstance(value,dict):return value
    result={k:v for k,v in value.items() if k not in {'rows','final_review','analysis'}}
    if 'rows' in value:
        result['rows']=[{k:v for k,v in row.items() if k not in {'performance','query_errors','state','values'}} | {
            'performance':{k:{kk:vv for kk,vv in v.items() if kk not in {'repeat_p95_ns','repeat_ns'}} if isinstance(v,dict) else v for k,v in row.get('performance',{}).items()}
        } for row in value['rows']]
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--owner',required=True);args=parser.parse_args()
    load_project_env();store=WebStore(ROOT/'local-data/web',recover_inflight=False)
    store.database.migrate('024-local-research-assets',SCHEMA);ensure_history_schema(store)
    with store.connect() as db:
        if not db.execute('SELECT 1 FROM web_accounts WHERE user_id=?',(args.owner,)).fetchone():raise SystemExit('Target account must already exist')
    report={'owner':args.owner,'project':'a14','paid_calls':0,'sessions':[],'legacy_sources':[]}
    report['assets']=import_a14(store,args.owner,'a14')
    sources=['web_workspace','.cpu-runtime/a14-s3-live-authorized-r3/web','.cpu-runtime/a14-s6-s9-v1/web']
    for relative in sources:
        root=ROOT/relative;binding=root/'web-runtime-binding.json'
        if not binding.is_file():continue
        schema=read(binding)['schema']
        if not re.fullmatch(r'rc_web_[a-f0-9]{24}',schema):raise RuntimeError('Invalid source binding')
        source=PostgresDatabase(root,kind='web');source.schema=schema
        with source.connect(read_only=True) as db:
            if not db.execute("SELECT to_regclass('sessions')").fetchone()[0]:continue
            sessions=db.execute("SELECT * FROM sessions WHERE owner=? OR owner LIKE 'a14%' OR project LIKE '%a14%' ORDER BY created",(args.owner,)).fetchall()
            profiles=db.execute("SELECT * FROM research_profile_entries WHERE (owner=? OR owner LIKE 'a14%' OR project LIKE '%a14%') AND status='active'",(args.owner,)).fetchall() if db.execute("SELECT to_regclass('research_profile_entries')").fetchone()[0] else []
            for session in sessions:
                records=db.execute('SELECT payload FROM conversation_messages WHERE session=? ORDER BY ordinal',(session['id'],)).fetchall()
                messages=[json.loads(r['payload']) for r in records]
                if not messages:continue
                source_key=relative+'#'+schema+'/'+session['id']
                sid,created=save_history(store,args.owner,'a14',source_key,'历史 · '+session['title'],messages,{'original_owner':session['owner'],'original_session':session['id'],'original_project':session['project'],'schema':schema,'messages':len(messages)})
                report['sessions'].append({'id':sid,'source':source_key,'messages':len(messages),'created':created})
            existing={p['profile_key'] for p in store.profile_entries(args.owner,'a14',history=True)}
            for profile in profiles:
                key='legacy-'+digest((schema+profile['id']).encode())[:16]
                if key not in existing:
                    store.save_profile_entry(args.owner,'a14',profile['category'],key,profile['content'],explicit=profile['method'] in {'explicit','user-confirmed'})
            report['legacy_sources'].append({'root':relative,'sessions':len(sessions),'profiles':len(profiles)})
    # Physical experiment histories: full artifacts remain available via assets;
    # chat replay contains bounded extracts from actual files, never invented dialogue.
    for campaign,rounds in [('a14-idea-revision-v2',6),('a14-float-idea-v3',2)]:
        base=ROOT/'.cpu-runtime'/campaign
        for number in range(1,rounds+1):
            folder=base/f'iteration-{number}'
            if not folder.exists():continue
            messages=[];provenance=[]
            for name in ['coding-receipt.json','development-evaluation.json','timeout-reconciliation.json','confirmation-evaluation.json']:
                p=folder/name
                if not p.is_file():continue
                value=read(p);relative=p.relative_to(ROOT).as_posix();provenance.append({'path':relative,'sha256':digest(p.read_bytes())})
                messages.append({'role':'assistant','content':'### 实际执行回执 · '+name+'\n\n来源：`'+relative+'`\n\n```json\n'+json.dumps(summary(value),ensure_ascii=False,indent=2)+'\n```'})
            review=base/f'iteration-{number}-review-response.json'
            if review.is_file():
                value=read(review);relative=review.relative_to(ROOT).as_posix();provenance.append({'path':relative,'sha256':digest(review.read_bytes())})
                content=value.get('choices',[{}])[0].get('message',{}).get('content') if isinstance(value,dict) else None
                if not content:content=json.dumps(value,ensure_ascii=False,indent=2)
                messages.append({'role':'assistant','content':'### LLM reviewer 历史原文 · 非人工结论\n\n来源：`'+relative+'`\n\n'+str(content)})
            sid,created=save_history(store,args.owner,'a14',folder.relative_to(ROOT).as_posix(),f'实际实验回放 · {campaign} · 第{number}轮',messages,provenance)
            report['sessions'].append({'id':sid,'source':folder.relative_to(ROOT).as_posix(),'created':created,'messages':len(messages)})
    # Final authoritative disposition is separate from any model's review.
    base=ROOT/'.cpu-runtime/a14-float-idea-v3'
    final=[];provenance=[]
    for name in ['stop-signal.json','same-kernel-prefix-audit.json','review-fact-check.json']:
        p=base/name;value=read(p);relative=p.relative_to(ROOT).as_posix();provenance.append({'path':relative,'sha256':digest(p.read_bytes())})
        if name=='review-fact-check.json':value={k:v for k,v in value.items() if k!='llm_source_audit'}
        final.append({'role':'assistant','content':'### 最终证据 · '+name+'\n\n来源：`'+relative+'`\n\n```json\n'+json.dumps(summary(value),ensure_ascii=False,indent=2)+'\n```'})
    sid,created=save_history(store,args.owner,'a14','a14-v3-final-disposition','A14 研究总览 · 结论、强基线与 reviewer 纠错',final,provenance)
    report['sessions'].append({'id':sid,'source':'a14-v3-final-disposition','created':created,'messages':len(final)})
    report['profiles']=len(store.profile_entries(args.owner,'a14'))
    out=ROOT/'local-data/acceptance/a14-owner-import.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'owner':args.owner,'assets':report['assets']['assets'],'history_sessions':len(report['sessions']),'profiles':report['profiles'],'paid_calls':0}))
if __name__=='__main__':main()
