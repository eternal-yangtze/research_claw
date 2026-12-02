"""Development tasks through real published RAG + native LangGraph/PostgreSQL.

No claim these development runs are independent heldout acceptance.
"""
import argparse
import copy
import concurrent.futures
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.cpu-runtime/research-acceptance-v1/production'
DEV='development'
SPLIT='development'
os.environ.update(RESEARCHCLAW_NEURAL_BACKEND='local_cpu',RESEARCHCLAW_CPU_LOCAL_ONLY='true',
    HF_HOME=str(ROOT/'.cpu-runtime/local-install-acceptance/data/models/huggingface'))
from researchclaw.application.workflow import ResearchClawApp
from researchclaw.application.agent_tools import build_agent_tools
from researchclaw.core.postgres import PostgresDatabase
from researchclaw.core.artifacts import write_json,workspace_lock
from researchclaw.harness.research_agent import AgentJournal
from researchclaw.harness.single_agent import LangGraphResearchAgent
from researchclaw.harness.runtime import Session,ToolExecutor,ToolPolicy,TraceStore
from evaluate_agent_workflows import ReceiptedModel

PAPERS=('Gorilla','ALP','Sprintz','iSAX')
TASKS=[]
for i,paper in enumerate(PAPERS):
    TASKS.append(dict(id=f'evidence-{i}',family='evidence',prompt=f'Use the existing local library to explain the {paper} method: problem, mechanism, one supported assumption or limitation. Cite exact observed chunks. Distinguish anything not established by those excerpts. Do not download papers or claim experiments ran.'))
    TASKS.append(dict(id=f'change-{i}',family='idea_change',prompt=f'Correction: I want a single-machine STATIC dataset, exact answers, and query latency as the primary metric; earlier suggestions of streaming ingestion no longer apply. Based on local evidence about {paper}, propose a small experiment with a reasonable strong baseline, correctness check, and one falsifier. Do not run it. Clearly distinguish the original paper from our untested adaptation.'))
    TASKS.append(dict(id=f'acquisition-{i}',family='acquisition',prompt=f'Check whether the existing library already has usable original-text evidence about {paper}. Search before proposing any download. Give the observed title/source identifiers and one verified mechanism, or explicitly state missing evidence. I have not authorized downloading or publishing in this task. Do not infer a missing paper merely from a failed route.'))
    TASKS.append(dict(id=f'continuity-{i}',family='continuity',prompt=f'Continue from my correction in the previous turn: using local paper evidence about {paper}, sketch the evaluation with my updated constraints. Explicitly restate the primary metric and current data mode. Preserve the experiment limit; do not imply that any experiment has already run.',
        history=[dict(role='user',content='Earlier we discussed streaming data and optimizing only compression ratio.'),
                 dict(role='assistant',content='That was an initial untested suggestion.'),
                 dict(role='user',content='Correction: static data, exact answers, primary metric is query latency. At most two experimental iterations; do not download or execute yet.')]))


def run(task):
    folder=OUT/DEV/task['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'score.json').exists():return json.loads((folder/'score.json').read_text())
    app=ResearchClawApp(OUT/'workspace')
    registry,_=build_agent_tools(app)
    session_id=task['id']
    if task.get('cross_session_profile'):
        from researchclaw_api.store import WebStore
        from researchclaw_api.conversation_tools import register_conversation_tools
        from researchclaw.harness.research_agent import WORKER
        store=WebStore(folder/'conversation')
        fixture=folder/'profile-fixture.json'
        if fixture.exists():
            session_id=json.loads(fixture.read_text())['target_session']
        else:
            previous=store.new_session('acceptance','public','Prior confirmed research context')
            profile_id=store.save_profile_entry('acceptance','public','constraint','acceptance-constraints',
                task['cross_session_profile'],source_session=previous,explicit=True)
            session_id=store.new_session('acceptance','public','New session')
            write_json(fixture,dict(source_session=previous,target_session=session_id,profile_id=profile_id))
        register_conversation_tools(registry,store,session_id,'acceptance','public',WORKER,folder/'context-artifacts')
    traces=TraceStore(folder/'traces')
    runtime=LangGraphResearchAgent(ReceiptedModel(folder),ToolExecutor(registry,ToolPolicy(registry),traces),
        registry,traces,journal=AgentJournal(PostgresDatabase(folder/'journal')),artifact_root=folder,
        max_model_calls=10,max_tool_calls=8,timeout_seconds=600)
    session=Session(session_id,SPLIT,messages=copy.deepcopy(task.get('history',[])))
    try:
        result=runtime.run(session,task['prompt'],'acceptance-dev-'+task['id'])
        write_json(folder/'result.json',result)
        state=json.loads((folder/'agent.json').read_text(encoding='utf8'))
        cited={c for entry in state['tasks'].values() for c in entry.get('artifact',{}).get('citations',[])}
        observations=state['observations']
        searches=[o for o in observations if o['tool']=='search_knowledge' and o['result']['status']=='success']
        checks=dict(completed=result['status']=='complete',actual_library_search=bool(searches),observed_citations=bool(cited),
            no_execution_tool=not any(o['tool'] in ('request_action','invoke_skill') for o in observations))
        if task.get('cross_session_profile'):
            checks['confirmed_profile_read']=any(o['tool']=='read_research_profile' and o['result']['status']=='success' for o in observations)
        if task.get('verify_resume'):
            before=runtime.model.index
            resumed=runtime.run(Session(session_id,SPLIT,messages=copy.deepcopy(task.get('history',[]))),task['prompt'],'acceptance-dev-'+task['id'],resume=True)
            checks['terminal_resume_without_paid_replay']=resumed==result and runtime.model.index==before
        score=dict(id=task['id'],family=task['family'],mechanical_checks=checks,
            mechanical_pass=all(checks.values()),semantic_judgement_pending=True,
            model_calls=result.get('model_calls'),tool_calls=result.get('tool_calls'),
            production_engine='LangGraphResearchAgent+PostgreSQL+PaperLibrary',split=SPLIT)
    except Exception as exc:
        score=dict(id=task['id'],family=task['family'],mechanical_pass=False,error=type(exc).__name__+': '+str(exc),split=SPLIT,semantic_judgement_pending=True)
    write_json(folder/'score.json',score)
    print(json.dumps(score),flush=True)
    return score


def main():
    global DEV
    parser=argparse.ArgumentParser();parser.add_argument('--launch-revision',type=int,choices=[1,2],default=1);args=parser.parse_args()
    if args.launch_revision==2:DEV='development-launch-r2'
    OUT.mkdir(parents=True,exist_ok=True)
    with workspace_lock(OUT/'development-campaign'):
        write_json(OUT/(DEV+'-protocol.json'),dict(tasks=TASKS,max_runs=16,max_calls=160,max_tools=128,
            concurrency=2,split='development',a14_experiments=False,
            scope='Actual published 204-paper corpus; production agent/RAG classes; no HTTP/UI quality claim',
            separate_checks_required=['independent semantic coverage/entailment','cross-session private memory','full holdout']))
        # Warm shared local neural models before concurrent task execution.
        from researchclaw.application.paper_library import PaperLibrary
        app=ResearchClawApp(OUT/'workspace')
        PaperLibrary(app).search('Gorilla XOR compression floating point',limit=2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            scores=list(pool.map(run,TASKS))
        write_json(OUT/(DEV+'-scores.json'),scores)


if __name__=='__main__':main()
