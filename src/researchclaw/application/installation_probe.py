"""Actual pre-workbench local neural knowledge construction and toolchain gate."""
import json,os,shutil,subprocess,time,uuid
from researchclaw.core.paths import data_root
from researchclaw.core.artifacts import write_json

def probe():
    checks={};root=data_root()/'installation-probe';root.mkdir(parents=True,exist_ok=True)
    identity_path=data_root().parent/'installation-id.json'
    if not identity_path.exists():write_json(identity_path,{'id':uuid.uuid4().hex})
    identity=json.loads(identity_path.read_text(encoding='utf8'))['id']
    try:
        from researchclaw.core.postgres import preflight
        preflight();checks['postgres']=True
        from qdrant_client import QdrantClient
        QdrantClient(url=os.environ['RESEARCHCLAW_QDRANT_URL']).get_collections();checks['qdrant']=True
        import pymupdf
        pdf=root/'probe.pdf';doc=pymupdf.open();page=doc.new_page();page.insert_text((50,50),'Compression preserves deterministic error bounds.');doc.save(pdf);doc.close()
        with pymupdf.open(pdf) as parsed:assert 'Compression' in parsed[0].get_text()
        checks['pdf_parser']=True
        if os.getenv('RESEARCHCLAW_RETRIEVAL_BACKEND')!='neural' or os.getenv('RESEARCHCLAW_NEURAL_BACKEND')!='local_cpu':raise ValueError('Real local CPU models required, no hashing substitute')
        from researchclaw.knowledge.cpu_models import cpu_models
        from researchclaw.knowledge.gpu_client import BGE_REVISION
        embedding,reranker=cpu_models('BAAI/bge-small-en-v1.5',BGE_REVISION)
        assert len(embedding.encode(['compression error bounds'])[0])==384
        assert len(reranker.score('compression',['Compression preserves error bounds.']))==1
        checks['embedding_model']=True;checks['reranker_model']=True
        from researchclaw.core.workspace import initialize
        from researchclaw.core.qdrant_store import QdrantResearchStore
        from researchclaw.papers.ingestion import DocumentIngestor
        from researchclaw.knowledge.retrieval import HybridRetriever
        workspace=root/'knowledge';initialize(workspace);store=QdrantResearchStore(workspace)
        source=workspace/'probe.md';source.write_text('# Installation test\n\nCompression preserves deterministic error bounds.',encoding='utf8')
        DocumentIngestor(store).ingest_file(source);assert HybridRetriever(store).search('compression error bounds')
        checks['knowledge_build_and_search']=True
        checks['opencode']=bool(os.getenv('RESEARCHCLAW_OPENCODE_EXECUTABLE') and os.path.isfile(os.environ['RESEARCHCLAW_OPENCODE_EXECUTABLE']))
        checks['docker_runner']=subprocess.run(['docker','image','inspect',os.getenv('RESEARCHCLAW_CPU_RUNNER_IMAGE','python:3.12-slim')],capture_output=True,timeout=30).returncode==0
        if not all(checks.values()):raise RuntimeError('Research execution toolchain incomplete')
        report=dict(ready=True,checks=checks,at=time.time(),profile='local_cpu',installation_id=identity,optional_gguf='separate opt-in model; no silent replacement')
    except Exception as error:report=dict(ready=False,checks=checks,error_type=type(error).__name__,error=str(error)[:1000],at=time.time())
    write_json(data_root()/'installation-ready.json',report);return report

if __name__=='__main__':
    result=probe();print(json.dumps(result));raise SystemExit(0 if result['ready'] else 1)
