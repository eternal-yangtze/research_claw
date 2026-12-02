"""Owned historical research assets, verified partial reads and published metadata.

Original evidence is indexed in place, never moved or reclassified as paper evidence.
Only the local administrator may import server-side A14 archives into their project.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

from fastapi import Depends, HTTPException, Query
from pydantic import BaseModel, Field
from researchclaw.core.config import PROJECT_ROOT, resolve_source_path

SCHEMA = '''CREATE TABLE local_research_assets (
 id TEXT PRIMARY KEY, owner TEXT NOT NULL, project TEXT NOT NULL,
 campaign TEXT NOT NULL, path TEXT NOT NULL, kind TEXT NOT NULL,
 sha256 TEXT NOT NULL, bytes BIGINT NOT NULL, metadata TEXT NOT NULL,
 search_text TEXT NOT NULL, imported_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 UNIQUE(owner,project,path));
 CREATE INDEX local_asset_scope ON local_research_assets(owner,project,kind);
 CREATE TABLE local_import_receipts (
 owner TEXT NOT NULL,project TEXT NOT NULL,session_id TEXT NOT NULL,
 result TEXT NOT NULL,PRIMARY KEY(owner,project));'''


class ImportA14(BaseModel):
    project_id: str = 'a14'


HISTORY_SCHEMA = '''CREATE TABLE local_history_sessions (
 session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
 owner TEXT NOT NULL, project TEXT NOT NULL, source TEXT NOT NULL,
 sha256 TEXT NOT NULL, provenance TEXT NOT NULL,
 UNIQUE(owner,project,source));'''


def ensure_history_schema(store):
    store.database.migrate('025-readonly-history-sessions',HISTORY_SCHEMA)


def historical_session(store, identity, owner, project):
    with store.connect() as db:
        row=db.execute('SELECT source,sha256,provenance FROM local_history_sessions WHERE session_id=? AND owner=? AND project=?',
                       (identity,owner,project)).fetchone()
        if not row:return None
        result=dict(row)
        result['provenance']=json.loads(result['provenance'])
        return result


class ModelSettings(BaseModel):
    base_url: str = Field(min_length=8,max_length=500)
    model: str = Field(min_length=1,max_length=200)
    api_key: str = Field(default='',max_length=2000)


def archive_roots(root=PROJECT_ROOT):
    paths = [root/'self-revisev0.6/inputs/A14_Joint', root/'self-revisev0.6/artifacts',
             root/'self-revisev0.7', root/'self-revisev0.7/compact-evidence']
    runtime = root/'.cpu-runtime'
    paths += [p for p in runtime.iterdir() if p.is_dir() and (
        'a14' in p.name.lower() or p.name.startswith(('research-loop-', 'research-integrated-',
        'packed-research-', 'time-series-iteration-')))] if runtime.exists() else []
    # Only A14-related v0.6 artifact directories; never include unrelated user data.
    expanded = []
    for p in paths:
        if p == root/'self-revisev0.6/artifacts':
            expanded += [d for d in p.glob('a14*') if d.is_dir()]
        elif p.is_dir():
            expanded.append(p)
    return list(dict.fromkeys(expanded))


def physical_files(path):
    """Never follow links into other users, runtime secrets or unrelated data."""
    pending = [path]
    while pending:
        current = pending.pop()
        for p in sorted(current.iterdir()):
            if p.is_symlink() or p.is_junction():
                continue
            if p.is_dir():
                if p.name not in {'opencode-runtime', 'node_modules', '__pycache__', '.git'}:
                    pending.append(p)
            elif p.is_file() and p.suffix.lower() in {
                '.json', '.jsonl', '.md', '.txt', '.csv', '.py', '.pdf', '.docx', '.png', '.html', '.zip'}:
                if not any(s in p.name.lower() for s in ('.env', 'credential', 'secret', 'token')):
                    yield p


def file_digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def classify(path):
    name = path.name.lower()
    if 'dataset' in name or path.suffix == '.csv': return 'dataset'
    if 'review' in name: return 'review'
    if any(w in name for w in ('result', 'report', 'summary', 'completion', 'selection', 'stop-signal', 'acceptance')): return 'result'
    if 'transcript' in str(path) or 'interaction' in str(path): return 'dialogue'
    if path.suffix == '.py': return 'code'
    if path.suffix in {'.pdf', '.docx', '.md'}: return 'document'
    return 'evidence'


def metadata_for(path):
    meta = {'schema': 'rc-history-asset-v1', 'filename': path.name, 'suffix': path.suffix}
    text = ''
    if path.stat().st_size <= 8*1024*1024 and path.suffix in {'.json','.jsonl','.md','.txt','.py','.csv'}:
        text = path.read_text(encoding='utf-8-sig', errors='replace')
        if path.suffix == '.json':
            try:
                value = json.loads(text)
                if isinstance(value, dict):
                    meta['keys'] = list(value)[:60]
                    for key in ('status','scope','valid','confirmation_valid','full_research_complete',
                                'frozen_joint_target_met','protocol','hypothesis_outcome'):
                        if key in value: meta[key] = value[key]
                    datasets = value.get('datasets', [])
                    if isinstance(datasets, list):
                        meta['datasets'] = []
                        for d in datasets:
                            if isinstance(d, dict):
                                item = {k:v for k,v in d.items() if k not in {'values','data','rows','timestamps'}}
                                values = d.get('values', [])
                                if isinstance(values, list):
                                    item.update(samples=len(values), preview=values[:8])
                                meta['datasets'].append(item)
            except ValueError:
                meta['parse_status'] = 'not_json'
    # Search is historical keyword retrieval, not scientific verification or RAG.
    return meta, text[:16000]


def import_a14(store, owner, project, project_root=PROJECT_ROOT):
    from .research_context import chunk_document, extract_document
    root = Path(project_root).resolve()
    rows, warnings, seen = [], [], set()
    for base in archive_roots(root):
        try:
            for path in physical_files(base):
                resolved = path.resolve()
                if not resolved.is_relative_to(root) or resolved in seen: continue
                seen.add(resolved)
                # General v0.7 notes are retained too: they explain experiment changes.
                relative = path.relative_to(root).as_posix()
                meta, text = metadata_for(path)
                digest = file_digest(path)
                campaign = base.name
                identity = hashlib.sha256((owner+'\0'+project+'\0'+relative).encode()).hexdigest()[:32]
                rows.append((identity, owner, project, campaign, relative, classify(path), digest,
                             path.stat().st_size, json.dumps(meta, ensure_ascii=False), text))
        except (OSError, ValueError) as error:
            warnings.append({'root':base.relative_to(root).as_posix(), 'error':type(error).__name__})
    with store.connect() as db:
        db.execute('SELECT pg_advisory_xact_lock(hashtext(?))',(owner+':'+project+':a14-import',))
        previous = db.execute('SELECT * FROM local_import_receipts WHERE owner=? AND project=?',(owner,project)).fetchone()
        session = previous['session_id'] if previous else None
        for row in rows:
            old = db.execute('SELECT sha256 FROM local_research_assets WHERE owner=? AND project=? AND path=?',
                             (owner,project,row[4])).fetchone()
            if old and old['sha256'] != row[6]:
                raise HTTPException(409, '历史文件已变化；拒绝覆盖已导入的证据版本：'+row[4])
            db.execute('''INSERT INTO local_research_assets
                (id,owner,project,campaign,path,kind,sha256,bytes,metadata,search_text)
                VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(owner,project,path) DO NOTHING''', row)
    if not session:
        session = store.new_session(owner,project,'A14 · 已导入的课题与历史实验',messages=[{
            'role':'assistant','content':'A14 历史材料已接入此项目。打开「科研资产与历史」查看原始结果、代码、评审和数据集元信息。历史结论不等于当前成功；实验已暂停，不会自动重新付费运行。论文证据仍从领域知识库检索，历史对话单独保存。'}])
    documents = []
    candidates = list((root/'self-revisev0.6/inputs/A14_Joint').glob('*'))
    candidates += [root/'self-revisev0.7'/name for name in (
        'A14-新版误差有界压缩查询研究与bad-case.md','A14-v3与单页安装最终验收.md')]
    for p in candidates:
        if p.is_file() and p.suffix in {'.md','.txt','.docx','.pdf'}:
            data = p.read_bytes()
            text, media = extract_document(data,p.suffix)
            identity, _ = store.save_research_document(owner,project,p.name,media,
                hashlib.sha256(data).hexdigest(),text,chunk_document(text),session)
            documents.append(identity)
    # User supplied research requirements, not fabricated personal demographics.
    profiles = [
        ('current_idea','a14-research-goal','单组时间序列：在指定逐点最大绝对误差 ε 内研究压缩与静态 SUM/MEAN 查询；比较 PLA、NeaTS 等文献方法，优化查询时间。当前候选已探索有误差证书的有损累积索引；不等同于已复现 Plato 定理或建立新颖性。'),
        ('constraint','human-review','人工审核 reviewer 的结构化结果后再迭代。有限实验轮次、禁止死循环；历史失败必须保留，不能只运行基线；A14 私有原文和聊天保持本地。'),
        ('research_decision','a14-paused','A14 后续迭代暂时停止。历史导入不授权启动新实验；继续前须重新确认计划、数据和预算轮次。'),
        ('constraint','evidence-preference','区分论文证据、用户观点、实际测量和推断；优先复用已有论文库，缺材料时明确说明；未经对照不能声称超过基线。')]
    existing = {(p['category'],p['profile_key']) for p in store.profile_entries(owner,project,history=True)}
    for category,key,content in profiles:
        if (category,key) not in existing:
            store.save_profile_entry(owner,project,category,key,content,source_session=session,explicit=True)
    result = dict(project_id=project,session_id=session,assets=len(rows),bytes=sum(r[7] for r in rows),
                  documents=len(documents),warnings=warnings,mode='verified_index_in_place',
                  note='历史检索不是论文证据；原文件不搬移，部分读取时再次核验 hash。')
    with store.connect() as db:
        db.execute('INSERT INTO local_import_receipts VALUES(?,?,?,?) ON CONFLICT(owner,project) DO UPDATE SET result=EXCLUDED.result',
                   (owner,project,session,json.dumps(result,ensure_ascii=False)))
    return result


def register_local_workbench(app, store, user, administrator, project):
    store.database.migrate('024-local-research-assets',SCHEMA)
    ensure_history_schema(store)
    import_lock = threading.Lock()
    model_check_lock=threading.Lock()

    @app.get('/api/v1/local/model')
    def model_status(owner=Depends(user)):
        import os
        return dict(base_url=os.getenv('RESEARCHCLAW_MODEL_BASE_URL',''),model=os.getenv('RESEARCHCLAW_MODEL_NAME',''),
                    key_configured=bool(os.getenv('RESEARCHCLAW_MODEL_API_KEY')),scope='local administrator managed provider; private projects remain isolated',
                    storage='PostgreSQL + Qdrant; local services required',experiment_rounds='bounded by confirmed research plan')

    @app.post('/api/v1/local/model')
    def save_model(body:ModelSettings,owner=Depends(administrator)):
        import os
        from urllib.parse import urlsplit
        parsed=urlsplit(body.base_url)
        if parsed.scheme not in {'http','https'} or not parsed.hostname or parsed.username or parsed.password:
            raise HTTPException(422,'Use an HTTP(S) provider URL without embedded credentials')
        if parsed.scheme=='http' and parsed.hostname not in {'localhost','127.0.0.1','::1'}:
            raise HTTPException(422,'Remote model providers require HTTPS')
        key=body.api_key or os.getenv('RESEARCHCLAW_MODEL_API_KEY','')
        if not key:raise HTTPException(422,'API Key required')
        settings=dict(RESEARCHCLAW_MODEL_BASE_URL=body.base_url.rstrip('/'),
                      RESEARCHCLAW_MODEL_NAME=body.model,RESEARCHCLAW_MODEL_API_KEY=key)
        # OS-protected credentials, never stored in browser/localStorage or API responses.
        from researchclaw_api.local_credentials import save_credentials
        save_credentials(store.root.parent/'model-credentials.bin',settings)
        os.environ.update(settings)
        return {'saved':True,'model':body.model,'key_configured':True}

    @app.post('/api/v1/local/model/check')
    def check_model(owner=Depends(administrator)):
        from researchclaw.harness.runtime import OpenAICompatibleModel
        from researchclaw.core.artifacts import write_json
        import time,uuid
        if not model_check_lock.acquire(blocking=False):raise HTTPException(409,'已有连接检查在执行')
        receipt=store.root.parent/'model-checks'/(uuid.uuid4().hex+'.json')
        record={'status':'prepared','owner':owner,'at':time.time(),'attempt_limit':1,'purpose':'generic connection check; no research data'}
        try:
            model=OpenAICompatibleModel(max_attempts=1,timeout=45)
            record.update(status='dispatched',model=model.model)
            write_json(receipt,record)
            turn=model.complete([{'role':'user','content':'Reply with OK. Connection test only.'}],[],max_tokens=None)
            record.update(status='completed',usage=turn.usage)
            write_json(receipt,record)
            return {'available':bool(turn.text),'model':model.model,'attempts':1}
        except Exception:
            record.update(status='unknown' if record['status']=='dispatched' else 'not_dispatched')
            write_json(receipt,record)
            # Provider errors can contain request headers or keys; never echo them.
            raise HTTPException(502,'模型连接检查未成功；请核对供应商地址、模型、Key 与网络。未自动重试。')
        finally:model_check_lock.release()

    @app.get('/api/v1/local/projects')
    def projects(owner=Depends(user)):
        with store.connect() as db:
            identities = [r['project'] for r in db.execute('SELECT DISTINCT project FROM sessions WHERE owner=? ORDER BY project',(owner,))]
            imports = {r['project']:json.loads(r['result']) for r in db.execute('SELECT project,result FROM local_import_receipts WHERE owner=?',(owner,))}
        return [{'id':p,'title':'A14 时间序列科研' if p=='a14' else p,'import':imports.get(p)} for p in dict.fromkeys(['default',*identities])]

    @app.post('/api/v1/local/import-a14')
    def importing(body: ImportA14, owner=Depends(administrator)):
        project(owner,body.project_id)
        if not import_lock.acquire(blocking=False): raise HTTPException(409,'已有历史导入正在运行')
        try: return import_a14(store,owner,body.project_id)
        finally: import_lock.release()

    @app.get('/api/v1/local/assets')
    def assets(project_id:str='default',q:str=Query(default='',max_length=200),kind:str='',
               offset:int=Query(default=0,ge=0),limit:int=Query(default=50,ge=1,le=100),owner=Depends(user)):
        where='owner=? AND project=?';params=[owner,project_id]
        if kind:where+=' AND kind=?';params.append(kind)
        if q:
            where+=' AND (path ILIKE ? OR search_text ILIKE ?)';params += ['%'+q+'%']*2
        with store.connect() as db:
            total=db.execute('SELECT count(*) FROM local_research_assets WHERE '+where,tuple(params)).fetchone()[0]
            rows=db.execute('SELECT id,campaign,path,kind,sha256,bytes,metadata FROM local_research_assets WHERE '+where+' ORDER BY campaign,path LIMIT ? OFFSET ?',(*params,limit,offset)).fetchall()
        return dict(total=total,offset=offset,items=[{**dict(r),'metadata':json.loads(r['metadata'])} for r in rows],
                    retrieval='owned historical keyword search; not scholarly RAG')

    @app.get('/api/v1/local/assets/{identity}')
    def asset(identity:str,project_id:str='default',offset:int=Query(default=0,ge=0),
              limit:int=Query(default=12000,ge=1,le=32000),owner=Depends(user)):
        with store.connect() as db:
            row=db.execute('SELECT * FROM local_research_assets WHERE id=? AND owner=? AND project=?',(identity,owner,project_id)).fetchone()
        if not row:raise HTTPException(404,'Unknown owned historical asset')
        path=(PROJECT_ROOT/row['path']).resolve()
        if not path.is_relative_to(PROJECT_ROOT.resolve()) or not path.is_file():raise HTTPException(409,'原文件缺失')
        if file_digest(path)!=row['sha256']:raise HTTPException(409,'原文件 hash 已变化，不能当作冻结证据读取')
        output={k:row[k] for k in ('id','campaign','path','kind','sha256','bytes')}
        output['metadata']=json.loads(row['metadata']);output['verified']=True
        if path.suffix in {'.json','.jsonl','.md','.txt','.py','.csv'}:
            with path.open(encoding='utf-8-sig',errors='replace') as source:
                # Bound both skipping and reads; huge files are metadata only.
                if row['bytes']>32*1024*1024 or offset>2*1024*1024:
                    raise HTTPException(422,'文件过大，使用数据集元信息或本地文件查看')
                source.read(offset);text=source.read(limit+1)
            text=re.sub(r'(?i)(bearer\s+)[\w.\-]+',r'\1[redacted]',text)
            text=re.sub(r'\bsk-[A-Za-z0-9_-]{12,}\b','[redacted]',text)
            output.update(text=text[:limit],offset=offset,next_offset=offset+limit if len(text)>limit else None)
        else:output.update(text='此二进制材料保持本地；此处提供元信息与完整性核验。',next_offset=None)
        return output

    @app.get('/api/v1/local/papers')
    def papers(project_id:str='default',q:str=Query(default='',max_length=200),owner=Depends(user)):
        from researchclaw.application.paper_library import library_paths
        from researchclaw.core.qdrant_store import build_research_store
        items=[];corpora=[]
        for path in library_paths(project(owner,project_id)):
            marker=path/'rag-search-index.json'
            if not marker.is_file():continue
            info=json.loads(marker.read_text(encoding='utf8'))
            corpus=build_research_store(path)
            with corpus.database.connect(read_only=True) as db:
                rows=[dict(r) for r in db.execute('SELECT * FROM papers')]
                chunks=db.execute('SELECT count(*) FROM chunks').fetchone()[0]
            corpora.append(dict(version=info['corpus_version'],papers=len(rows),children=info['document_count'],stored_chunks=chunks))
            for row in rows:
                if q and q.casefold() not in str(row.get('title','')).casefold():continue
                source=Path(resolve_source_path(row.get('file_path')) or '')
                items.append({k:v for k,v in row.items() if k not in {'file_path','text','abstract'}} |
                             dict(source_available=source.is_file(),corpus_version=info['corpus_version']))
        return dict(corpora=corpora,total=len(items),items=items)

    @app.get('/api/v1/local/papers/{identity}/excerpt')
    def excerpt(identity:str,project_id:str='default',owner=Depends(user)):
        from researchclaw.application.paper_library import library_paths
        from researchclaw.core.qdrant_store import build_research_store
        for path in library_paths(project(owner,project_id)):
            if not (path/'rag-search-index.json').is_file():continue
            corpus=build_research_store(path)
            with corpus.database.connect(read_only=True) as db:
                rows=[dict(r) for r in db.execute('SELECT * FROM chunks WHERE paper_id=? ORDER BY chunk_id LIMIT 3',(identity,))]
            if rows:return {'paper_id':identity,'chunks':[{k:r.get(k) for k in ('chunk_id','paper_id','section','page','text','source_hash')} for r in rows]}
        raise HTTPException(404,'Unknown published paper')
