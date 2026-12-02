"""Final local integrity checks; no LLM calls, downloads or experiments."""
import hashlib,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'backend/src')]
from researchclaw.core.config import load_project_env
from researchclaw_api.store import WebStore

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    load_project_env();store=WebStore(ROOT/'local-data/web',recover_inflight=False)
    report={'version':'0.8','model_calls':0,'errors':[]}
    with store.connect() as db:
        assets=db.execute('SELECT path,sha256 FROM local_research_assets WHERE owner=? AND project=?',('demo1@2026','a14')).fetchall()
        report['assets_verified']=0
        for row in assets:
            p=ROOT/row['path']
            if not p.is_file() or sha(p)!=row['sha256']:report['errors'].append('asset:'+row['path'])
            else:report['assets_verified']+=1
        report['profiles']=len(store.profile_entries('demo1@2026','a14'))
        report['history_sessions']=db.execute('SELECT count(*) FROM local_history_sessions WHERE owner=? AND project=?',('demo1@2026','a14')).fetchone()[0]
        for row in db.execute('SELECT session_id,sha256 FROM local_history_sessions WHERE owner=? AND project=?',('demo1@2026','a14')):
            messages=store.session(row['session_id'],'demo1@2026','a14')[1:]
            actual=hashlib.sha256(json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            if actual!=row['sha256']:report['errors'].append('history:'+row['session_id'])
        report['active_model_runs']=db.execute("SELECT count(*) FROM runs WHERE status='running'").fetchone()[0]
    assert report['assets_verified']>=872 and report['history_sessions']>=18 and report['profiles']>=4
    candidate=ROOT/'.cpu-runtime/a14-float-idea-v3/iteration-2/candidate/compression.py'
    report['a14_candidate_hash']=sha(candidate)
    assert report['a14_candidate_hash']=='5dd291ccc67e7660548eee1f3403f4e9b6f206b002880ef0c762e52fecbf6717'
    bundle=ROOT/'self-revisev0.8/tool-abc-results/tool-abc-evidence.zip'
    report['abc_bundle_hash']=sha(bundle)
    assert report['abc_bundle_hash']=='28ef5051260f150e8b27e5a7220ed546b5cd0743398d89d68e6fe44a6d6c7d71'
    def entries(value):
        if isinstance(value,list):
            for item in value:yield from entries(item)
        elif isinstance(value,dict) and 'target' in value:yield value
        elif isinstance(value,dict) and isinstance(value.get('value'),list):yield from entries(value['value'])
        else:raise ValueError('Invalid organization receipt')
    moves=list(entries(json.loads((ROOT/'local-data/acceptance/v08-file-organization.json').read_text(encoding='utf-8-sig'))))
    for row in moves:
        if sha(ROOT/row['target']).lower()!=row['sha256'].lower():report['errors'].append('move:'+row['target'])
    report['relocated_files_verified']=len(moves)
    report['documentation_links']=0
    for relative in ['README.md','RUNNING.md','docs/V08_SYSTEM.md']:
        p=ROOT/relative
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if target.startswith(('http:','https:','#')):continue
            target=target.split('#')[0]
            if not (p.parent/target).exists():report['errors'].append('link:'+relative+':'+target)
            report['documentation_links']+=1
    cleanup=json.loads((ROOT/'local-data/acceptance/v08-scratch-cleanup.json').read_text(encoding='utf-8-sig'))
    assert cleanup['apply'] is True
    for row in cleanup['targets']:
        if (ROOT/row['path']).exists():report['errors'].append('cleanup:'+row['path'])
    report['cleanup_bytes']=cleanup['bytes'];report['cleanup_directories']=len(cleanup['targets'])
    report['status']='passed' if not report['errors'] else 'failed'
    (ROOT/'local-data/acceptance/v08-delivery.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False,indent=2));assert not report['errors']
if __name__=='__main__':main()
