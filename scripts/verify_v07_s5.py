"""Frozen five-task live release cohort; all admitted failures stay in denominator.

Uses the real authenticated API, OpenCode, Docker and independent evaluator.
These are bounded supported protocols, not five completed original research ideas.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from dotenv import dotenv_values
from fastapi.testclient import TestClient
from researchclaw.core.artifacts import canonical_hash,file_hash,write_json
from researchclaw.experiments.cpu_contract import CPUContract,DatasetCPUContract,A14Contract
from researchclaw_api.main import create_app
from researchclaw_api.task_gates import FIELDS
from verify_v07_cpu_pipeline import require

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'.cpu-runtime/s5-live-v1');args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(ROOT/'.cpu-runtime'):raise ValueError('Isolated output required')
    output.mkdir(parents=True,exist_ok=True)
    os.environ.update(RESEARCHCLAW_POSTGRES_DSN='postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',RESEARCHCLAW_QDRANT_URL='http://127.0.0.1:58333',RESEARCHCLAW_REDIS_URL='',RESEARCHCLAW_SHARED_CORPUS='off')
    state_path=output/'cohort.json'
    state=json.loads(state_path.read_text(encoding='utf8')) if state_path.exists() else dict(version='s5-live-v1',tasks={},admitted_denominator=5,scope='five_bounded_supported_protocol_tasks',full_original_research_complete=False)
    with TestClient(create_app(workspace=output/'web',password='s5-isolated',secret='s'*40)) as client:
        account=dict(user_id='s5_acceptance',password='S5Personal!2026',invite_code='s5-isolated')
        response=client.post('/api/v1/auth/register',json=account)
        if response.status_code!=409:require(response)
        require(client.post('/api/v1/auth/login',json={k:account[k] for k in ('user_id','password')}))
        sessions=require(client.get('/api/v1/sessions'));sid=sessions[0]['id'] if sessions else require(client.post('/api/v1/sessions',json={}))['id']
        packet=json.loads((ROOT/'.cpu-runtime/a14-s3-prepared/dataset-packet.json').read_text(encoding='utf8'))
        data=require(client.post('/api/v1/execution-datasets',json=dict(name='S5 frozen public annual sunspots integer packet',packet=packet)))
        cases=[('iid-negative',CPUContract(population='iid',seed=931)),('runs-positive',CPUContract(population='runs',seed=932)),
            ('runs-replication',CPUContract(population='runs',seed=933)),
            ('public-data',DatasetCPUContract(dataset_id=data['id'],dataset_hash=data['manifest']['content_hash'])),
            ('a14-certificate-negative',A14Contract(dataset_id=data['id'],dataset_hash=data['manifest']['content_hash']))]
        frozen=[dict(name=name,spec=spec.model_dump()) for name,spec in cases]
        freeze=output/'frozen-cohort.json'
        if freeze.exists():assert json.loads(freeze.read_text(encoding='utf8'))==frozen,'Cohort drift'
        else:write_json(freeze,frozen)
        for name,spec in cases:
            if state['tasks'].get(name,{}).get('job_id'):continue
            card=dict(understanding='S5 bounded release regression: '+name,evidence=['Frozen public/synthetic dataset; independent runner evaluation'],alternatives=['Registered raw baseline'],uncertainty=['No original scientific task completion or global novelty claim'],budget='Authorized .env model, CPU Docker, no additional token cap')
            task=require(client.post('/api/v1/research-tasks',json=dict(session_id=sid,request_id='s5-create-'+name,title='S5 '+name,requested_scope='bounded_iteration',card=card)))
            url='/api/v1/research-tasks/'+task['id']
            if not task['confirmed_card_version']:task=require(client.post(url,json=dict(request_id='s5-g1-'+name,expected_version=task['version'],action='confirm')))
            for gate in ('G2','G3'):
                detail=require(client.get(url))
                existing=detail.get('gates',{}).get(gate,{})
                if existing.get('confirmed_version') and not existing.get('stale'):task=detail;continue
                extra=dict(experiment_spec=spec.model_dump()) if gate=='G3' else {}
                task=require(client.post(url+'/gates/'+gate,json=dict(request_id=name+'-'+gate+'-revise',expected_version=task['version'],action='revise',card=card,details={field:'Frozen bounded S5 protocol; no expanded claim' for field in FIELDS[gate]},**extra)))
                task=require(client.post(url+'/gates/'+gate,json=dict(request_id=name+'-'+gate+'-confirm',expected_version=task['version'],action='confirm')))
            detail=require(client.get(url));body=dict(request_id='s5-start-'+name,expected_version=detail['version'],basis_hash=detail['execution_basis_hash'])
            job=require(client.post(url+'/executions',json=body))
            assert require(client.post(url+'/executions',json=body))['id']==job['id']
            state['tasks'][name]=dict(task_id=task['id'],job_id=job['id'],status=job['status'],spec=spec.model_dump(),admitted_at=time.time(),duplicate_admission_idempotent=True)
            write_json(state_path,state);print(json.dumps(dict(stage='admitted',name=name,job_id=job['id'])),flush=True)
        deadline=time.monotonic()+7200
        while time.monotonic()<deadline:
            pending=False
            for name,row in state['tasks'].items():
                job=next(j for j in require(client.get('/api/v1/research-tasks/'+row['task_id']+'/executions')) if j['id']==row['job_id'])
                if row['status']!=job['status'] or row.get('stage')!=job['stage']:print(json.dumps(dict(name=name,status=job['status'],stage=job['stage'])),flush=True)
                row.update(status=job['status'],stage=job['stage'])
                if job['status'] in ('queued','running'):pending=True;continue
                row['job']=job
                row['verified']=job['status']=='completed' and job['result']['validity_status']=='verified'
                if row['verified'] and not row.get('artifacts_verified'):
                    for artifact in job['result']['manifest']:
                        response=client.get('/api/v1/research-executions/'+job['id']+'/artifact',params={'path':artifact['path']})
                        assert response.status_code==200 and hashlib.sha256(response.content).hexdigest()==artifact['sha256']
                    row['artifacts_verified']=True
                row['terminal_at']=row.get('terminal_at',time.time())
            write_json(state_path,state)
            if not pending:break
            time.sleep(2)
        verified=sum(bool(row.get('verified') and row.get('artifacts_verified')) for row in state['tasks'].values())
        negatives=sum(row.get('job',{}).get('result',{}).get('hypothesis_outcome')=='not_supported' and row.get('verified',False) for row in state['tasks'].values())
        report=dict(scope=state['scope'],accepted=5,verified=verified,v_ecr=verified/5,valid_negative_results=negatives,
            passed=verified>=4 and negatives>=1,full_original_research_complete=False,external_user_trial='not_run',
            comparable_polars_or_codex_runs='not_run; no fabricated superiority claim',
            admission_failures_and_unknowns=[name for name,row in state['tasks'].items() if not row.get('verified')],
            frozen_hash=file_hash(freeze),cohort_hash=file_hash(state_path))
        write_json(output/'acceptance.json',report)
        print(json.dumps(report),flush=True)
        if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
