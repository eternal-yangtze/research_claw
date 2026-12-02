"""Real paid OpenCode + no-network Docker + API acceptance in an isolated workspace."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
import uuid

from fastapi.testclient import TestClient
from researchclaw_api.main import create_app
from researchclaw_api.task_gates import FIELDS
from researchclaw.core.artifacts import write_json
from researchclaw.experiments.cpu_contract import CPUContract

ROOT=Path(__file__).resolve().parents[1]


def require(response):
    if response.status_code not in (200,201,202):
        raise RuntimeError(f'API {response.status_code}: {response.text[:500]}')
    return response.json()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--first-only',action='store_true')
    args=parser.parse_args()
    output=(args.output or ROOT/'.cpu-runtime'/('s3-live-'+str(time.time_ns()))).resolve()
    if not output.is_relative_to(ROOT/'.cpu-runtime'):
        raise ValueError('Acceptance output must stay inside project .cpu-runtime')
    output.mkdir(parents=True,exist_ok=True)
    os.environ.update(RESEARCHCLAW_POSTGRES_DSN='postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',
                      RESEARCHCLAW_QDRANT_URL='http://127.0.0.1:58333',RESEARCHCLAW_REDIS_URL='',RESEARCHCLAW_SHARED_CORPUS='off')
    results=dict(output=str(output),scope='synthetic_mechanism_only',checks={},external_model_calls=True)
    try:
        with TestClient(create_app(workspace=output/'web',password='s3-isolated-invite',secret='s'*40)) as client:
            username='s3_live_acceptance'
            registration=client.post('/api/v1/auth/register',json=dict(user_id=username,password='S3Personal!2026',invite_code='s3-isolated-invite'))
            if registration.status_code not in (201,409):
                require(registration)
            require(client.post('/api/v1/auth/login',json=dict(user_id=username,password='S3Personal!2026')))
            parent=None
            for population in (['iid'] if args.first_only else ['iid','runs']):
                spec=CPUContract(population=population,seed=731 if population=='iid' else 732).model_dump()
                sessions=require(client.get('/api/v1/sessions'))
                sid=sessions[0]['id'] if sessions else require(client.post('/api/v1/sessions',json={}))['id']
                card=dict(understanding='检验 RLE 在预注册合成整数分布上的无损字节节省率是否至少 20%；不推断真实数据或延迟',
                          evidence=['合成分布机制检验，无外部论文证据'],alternatives=['原始整数 JSON'],
                          uncertainty=['独立随机数据很可能不可压缩；允许有效负结果'],budget='CPU / Docker 无网络；调用 .env 模型，不设 token 上限')
                body=dict(session_id=sid,request_id='s3-create-'+population,title='S3 合成整数压缩 '+population,
                          requested_scope='bounded_iteration',card=card)
                if parent:
                    body['parent_execution_id']=parent
                task=require(client.post('/api/v1/research-tasks',json=body))
                url='/api/v1/research-tasks/'+task['id']
                task=require(client.post(url,json=dict(request_id='s3-g1-'+population,expected_version=task['version'],action='confirm')))
                for gate in ['G2','G3']:
                    details={name:'按冻结 CPUContract 运行；仅限合成整数压缩机制' for name in FIELDS[gate]}
                    payload=dict(request_id='s3-'+population+'-'+gate+'-revise',expected_version=task['version'],action='revise',card=card,details=details)
                    if gate=='G3':
                        payload['experiment_spec']=spec
                    task=require(client.post(url+'/gates/'+gate,json=payload))
                    task=require(client.post(url+'/gates/'+gate,json=dict(request_id='s3-'+population+'-'+gate+'-confirm',expected_version=task['version'],action='confirm')))
                jobs=require(client.get(url+'/executions'))
                if not jobs:
                    detail=require(client.get(url))
                    start=dict(request_id='s3-start-'+population,expected_version=detail['version'],basis_hash=detail['execution_basis_hash'])
                    job=require(client.post(url+'/executions',json=start))
                    assert require(client.post(url+'/executions',json=start))['id']==job['id']
                    results['checks'][population+'_duplicate_start_idempotent']=True
                else:
                    job=jobs[0]
                    if job['status'] not in ('completed','cancelled','stale'):
                        require(client.post('/api/v1/research-executions/'+job['id'],json=dict(action='recover')))
                print(json.dumps(dict(population=population,task_id=task['id'],job_id=job['id'],output=str(output))),flush=True)
                last=None
                for _ in range(1000):
                    job=next(item for item in require(client.get(url+'/executions')) if item['id']==job['id'])
                    if job['stage']!=last:
                        print(json.dumps(dict(population=population,stage=job['stage'],status=job['status'])),flush=True)
                        last=job['stage']
                    if job['status'] in ('completed','blocked','cancelled','stale'):
                        break
                    time.sleep(1)
                results[population]=job
                write_json(output/'acceptance.json',results)
                assert job['status']=='completed',job.get('error',job['status'])
                report=job['result']['evaluation']
                assert report['validity_status']=='verified'
                assert report['hypothesis_outcome']==('not_supported' if population=='iid' else 'supported')
                assert job['result']['engineering']['passed']
                for artifact in job['result']['manifest']:
                    response=client.get('/api/v1/research-executions/'+job['id']+'/artifact',params={'path':artifact['path']})
                    assert response.status_code==200,response.text
                    import hashlib
                    assert hashlib.sha256(response.content).hexdigest()==artifact['sha256']
                results['checks'][population+'_raw_artifacts_verified']=True
                latest=require(client.get(url))
                assert latest['delivery_status']=='partial' and latest['requested_scope']=='bounded_iteration'
                results['checks'][population+'_broader_task_not_claimed_complete']=True
                g4=dict(card,understanding='独立评估：'+report['hypothesis_outcome'])
                details=dict(validity='verified；仅限冻结合成契约',conclusion=report['hypothesis_outcome'],
                             next_variables=json.dumps(job['result']['next_iteration'],ensure_ascii=False),next_budget='继续前新建并确认下一轮契约')
                task=require(client.post(url+'/gates/G4',json=dict(request_id='s3-g4-'+population,expected_version=latest['version'],action='revise',card=g4,details=details)))
                require(client.post(url+'/gates/G4',json=dict(request_id='s3-g4-confirm-'+population,expected_version=task['version'],action='confirm')))
                final_task=require(client.get(url))
                assert final_task['validity_status']=='verified' and final_task['hypothesis_outcome']==report['hypothesis_outcome']
                results['checks'][population+'_g4_keeps_verified_result']=True
                from researchclaw.experiments.cpu_pipeline import CPUPipeline
                cached=CPUPipeline(output/'web'/'research-execution'/job['id'],spec).run()
                assert cached['manifest_hash']==job['result']['manifest_hash']
                assert cached.get('coding_invocations',cached.get('provider_calls'))==job['result'].get('coding_invocations',job['result'].get('provider_calls'))
                results['checks'][population+'_cache_without_redispatch']=True
                parent=job['id']
            results['status']='passed'
    except Exception as exc:
        results.update(status='failed',error=str(exc))
        raise
    finally:
        write_json(output/'acceptance.json',results)
        print(json.dumps(dict(output=str(output),status=results.get('status'),checks=results['checks']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
