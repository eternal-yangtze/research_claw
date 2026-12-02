"""Local idea revision + existing public-title search tools; no LLM calls.

Only the two public paper-name queries leave the machine. The new user idea,
private A14 sources and chats are not supplied to any external model.
"""
import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from researchclaw.core.artifacts import write_json
from researchclaw.application.workflow import ResearchClawApp,RESEARCH_LEAD
from researchclaw.application.agent_tools import build_agent_tools
from researchclaw.harness.runtime import Session,ToolCall
from researchclaw.harness.research_agent import WORKER
from researchclaw.papers.library_first import resolve_inventory_source

ROOT=Path(__file__).resolve().parents[1]
IDEA=dict(revision='single_series_epsilon_query_v1',supersedes='a14_static_certificate_v1',
    goal='Single time series: compress with PLA/NeaTS and related methods under a pointwise maximum error epsilon; query with bounds to verify from Plato; optimize query time.',
    series_count=1,cross_series_alignment=False,compression_objective=None,
    operating_modes=['streaming compress and query','static with updates and queries mutually exclusive'],
    provisional_pilot=dict(mode='static',epsilon_semantics='absolute in original value units',queries=['range SUM','range MEAN'],latency=['p50','p95']),
    unresolved=['epsilon values and normalization','query types and accuracy requirement','compression metric','Plato theorem assumptions','NeaTS implementation and license','dataset selection','streaming consistency'],
    previous_results_applicable=False,original_research_complete=False,
    external_model_status='authorized_by_user_for_public_research_coding_and_review',private_originals_included=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--download-targets',action='store_true',help='Download only the two exact observed public papers; parse locally, no LLM')
    parser.add_argument('--prepare-dataset',action='store_true',help='Use confirmed catalog data tool; original units, one series, no experiment')
    parser.add_argument('--bind-task',action='store_true',help='Create the revised full-scope goal in existing A14 workbench; do not freeze G2/G3')
    args=parser.parse_args();output=args.output.resolve()
    if not output.is_relative_to(ROOT/'.cpu-runtime'): raise ValueError('Use isolated .cpu-runtime')
    output.mkdir(parents=True,exist_ok=True);write_json(output/'idea-revision.json',IDEA)
    os.environ.update(RESEARCHCLAW_POSTGRES_DSN='postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',RESEARCHCLAW_QDRANT_URL='http://127.0.0.1:58333',RESEARCHCLAW_SHARED_CORPUS='off',RESEARCHCLAW_RETRIEVAL_BACKEND='hashing')
    app=ResearchClawApp(output/'research')
    if args.bind_task:
        from fastapi.testclient import TestClient
        from researchclaw_api.main import create_app
        def require(response):
            if response.status_code not in (200,201,202): raise RuntimeError(f'API {response.status_code}: {response.text[:300]}')
            return response.json()
        workbench=ROOT/'.cpu-runtime/a14-s3-live-authorized-r3/web'
        with TestClient(create_app(workspace=workbench,password='a14-public-only',secret='a'*40)) as client:
            require(client.post('/api/v1/auth/login',json=dict(user_id='a14_public_acceptance',password='A14Public!2026')))
            previous=require(client.get('/api/v1/research-tasks/54b8dd5329004e17a6151fbc93a93759'))
            card=dict(understanding=IDEA['goal'],evidence=['New explicit user goal; public Plato/NeaTS original papers downloaded locally. Previous bounded L2 result does not validate this goal.'],
                alternatives=IDEA['operating_modes'],uncertainty=IDEA['unresolved'],budget='Real research; third-party disclosure of revised idea pending specific approval; no experiment yet')
            task=require(client.post('/api/v1/research-tasks',json=dict(session_id=previous['session_id'],request_id='a14-new-epsilon-query-goal-v1',title='Single-series epsilon compression and bounded-query latency',requested_scope='full_experiment',parent_execution_id='abbdc9fc2b0a454c933ca6febaeef87b',card=card)))
            if task['confirmed_card_version'] is None:
                task=require(client.post('/api/v1/research-tasks/'+task['id'],json=dict(request_id='a14-new-goal-confirm-v1',expected_version=task['version'],action='confirm')))
            assert task['requested_scope']=='full_experiment' and task['delivery_status']=='partial' and task['hypothesis_outcome']=='not_tested'
            write_json(output/'workbench-task.json',dict(workspace=str(workbench),task=task,previous_task=previous['id'],model_calls=0,new_executions=0))
            print(json.dumps(dict(revised_task_id=task['id'],scope=task['requested_scope'],hypothesis_outcome=task['hypothesis_outcome'])),flush=True)
    if args.prepare_dataset:
        result=app.call('prepare_time_series_dataset',dict(dataset='statsmodels_sunspots_annual'),confirmed=True,run_id='a14-single-series-data')
        write_json(output/'dataset-preparation.json',result)
        print(json.dumps(dict(dataset_status=result['status'],model_calls=0)),flush=True)
    _,executor=build_agent_tools(app)
    agent=replace(RESEARCH_LEAD,name=WORKER,allowed_tools=('search_papers',))
    reports=[]
    titles=('Plato: Approximate Analytics over Compressed Time Series with Tight Deterministic Error Guarantees','Learned Compression of Nonlinear Time Series with Random Access')
    inventory=ROOT/'self-revisev0.5/baseline/p012-final/paper-inventory.local.json'
    local_sources=[resolve_inventory_source(inventory,title,[ROOT.parent/'论文库',ROOT.parent/'papers1']) for title in titles]
    write_json(output/'library-first-preparation.json',dict(sources=local_sources,policy='Verify local original bytes before external metadata search or acquisition'))
    for index,query in enumerate(('Plato approximate analytics time series','NeaTS time series compression')):
        path=output/f'public-search-{index}.json'
        local=local_sources[index]
        if local['status']=='verified_local':
            result=dict(status='success',output=dict(papers=[dict(paper_id=local['paper_id'],title=local['title'],pdf_url=None)],sources=['verified_original_library']))
        elif path.exists(): result=json.loads(path.read_text(encoding='utf8'))
        else:
            result=executor.execute('public-titles-only',Session('public-title-search','public-metadata'),agent,
                ToolCall(str(index),'search_papers',dict(query=query,run_id=f'a14-public-title-{index}',limit_per_source=3,sources=['arxiv','openalex','crossref']))).to_dict()
            write_json(path,result)
        reports.append(result)
        observed=result.get('output') or {}
        print(json.dumps(dict(query=query,status=result['status'],paper_count=len(observed.get('papers',[])),sources=observed.get('sources')),ensure_ascii=True),flush=True)
    write_json(output/'public-metadata-summary.json',dict(model_calls=0,idea_sent_to_model=False,reports=reports))
    if args.download_targets:
        import hashlib
        import pymupdf as fitz
        targets=('Plato: Approximate Analytics over Compressed Time Series with Tight Deterministic Error Guarantees','Learned Compression of Nonlinear Time Series with Random Access')
        sources=[]
        for index,title in enumerate(targets):
            papers=[p for result in reports for p in (result.get('output') or {}).get('papers',[]) if p['title']==title]
            if not papers: sources.append(dict(title=title,status='missing_exact_metadata'));continue
            paper=papers[0];record_path=output/f'public-download-{index}.json'
            local=local_sources[index]
            if local['status']=='verified_local':
                result=dict(status='success',output=dict(path=local['path'],sha256=local['sha256'],acquisition=local['acquisition']))
            elif record_path.exists(): result=json.loads(record_path.read_text(encoding='utf8'))
            else:
                result=app.call('download_pdf',dict(url=paper['pdf_url'],filename=f'a14-source-{index}.pdf'),confirmed=True,run_id=f'public-paper-{index}')
                write_json(record_path,result)
            source=dict(metadata=paper,download=result,formula_status='parser_text_only_not_verified')
            downloaded=result.get('output') or {}
            if result['status']=='success' and downloaded.get('path'):
                pdf=Path(downloaded['path']);source['sha256']=hashlib.sha256(pdf.read_bytes()).hexdigest()
                with fitz.open(pdf) as document:
                    pages=[dict(page=i+1,text=page.get_text()) for i,page in enumerate(document)]
                write_json(output/f'public-paper-{index}-pages.json',pages)
                terms=('error guarantee','error bound','l1','l 1','epsilon','github.com','neats','query','compression')
                excerpts=[]
                for page in pages:
                    for line in page['text'].split('\n\n'):
                        if any(term in line.lower() for term in terms): excerpts.append(dict(page=page['page'],text=line[:5000]))
                source.update(pages=len(pages),excerpts=excerpts[:20])
            sources.append(source)
        write_json(output/'public-source-excerpts.json',dict(model_calls=0,idea_sent_to_model=False,sources=sources))
        print(json.dumps(dict(public_sources=[dict(title=s.get('metadata',{}).get('title',s.get('title')),pages=s.get('pages'),status=s.get('download',{}).get('status',s.get('status'))) for s in sources],model_calls=0)),flush=True)
    write_json(output/'proposed-model-disclosure.json',dict(status='prepared_not_dispatched',endpoint_host='newapi.dragon3api.com',model='gpt-6.1-sol',
        revised_idea=IDEA,input_allowlist=['new user-described research goal and explicit unresolved choices','public Plato/NeaTS paper metadata and page excerpts','public dataset metadata and source code interfaces','future deidentified aggregate metrics and independent verdicts'],
        excluded=['private A14 originals','chat history','credentials in prompts','user/task IDs'],
        intended_actions=['paper-grounded research planning','coding new bounded-query runner','engineering repair iterations','LLM silver evaluation'],token_cap=None,model_calls=0))

if __name__=='__main__': main()
