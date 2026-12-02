"""Real corpus/source integrity and neural retrieval; no LLM/provider calls."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'backend/src')]
from researchclaw.core.config import load_project_env,resolve_source_path
load_project_env()
os.environ['RESEARCHCLAW_NEURAL_BACKEND']='local_cpu'
os.environ['RESEARCHCLAW_RETRIEVAL_BACKEND']='neural'
from researchclaw.core.qdrant_store import build_research_store
from researchclaw.application.paper_library import PaperLibrary


def main():
    corpus=ROOT/'knowledge_base/rag_corpora/time_series_domain_release_v3_1'
    info=json.loads((corpus/'rag-search-index.json').read_text(encoding='utf8'))
    store=build_research_store(corpus)
    with store.database.connect(read_only=True) as db:
        papers=[dict(r) for r in db.execute('SELECT paper_id,title,file_path,content_hash FROM papers')]
        chunks=db.execute('SELECT count(*) FROM chunks').fetchone()[0]
        embeddings=db.execute('SELECT count(*) FROM chunk_embeddings').fetchone()[0]
    verified=[];missing=[];mismatch=[]
    for p in papers:
        path=Path(resolve_source_path(p['file_path']) or '')
        if not path.is_file():missing.append(p['paper_id']);continue
        h=hashlib.sha256(path.read_bytes()).hexdigest()
        (verified if h==p['content_hash'] else mismatch).append(p['paper_id'])
    collections={}
    for key in ('dense_collection','sparse_collection'):
        collection=store.client.get_collection(info[key])
        collections[key]=dict(name=info[key],points=collection.points_count,status=str(collection.status))
    library=PaperLibrary(SimpleNamespace(store=store,workspace=corpus))
    hits=library.search('Plato time series compression aggregate query error guarantee',limit=4)
    report=dict(papers=len(papers),source_sha256_verified=len(verified),missing=missing,mismatch=mismatch,
                stored_chunks=chunks,embedding_records=embeddings,published_children=info['document_count'],
                corpus_version=info['corpus_version'],collections=collections,
                rag_hits=[{k:h.get(k) for k in ('paper_id','paper_title','chunk_id','page','section','retrieval','corpus_version')} for h in hits],
                model_provider_calls=0)
    report['passed']=len(papers)==204 and not missing and not mismatch and bool(hits) and all(
        c['points']==info['document_count'] for c in collections.values())
    out=ROOT/'local-data/acceptance';out.mkdir(parents=True,exist_ok=True)
    (out/'corpus-integrity.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=True,indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
