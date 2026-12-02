"""One real paid OpenCode/Docker execution on frozen UCI integer image records."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from fastapi.testclient import TestClient
from researchclaw_api.main import create_app
from researchclaw_api.task_gates import FIELDS
from researchclaw.core.artifacts import write_json
from researchclaw.experiments.cpu_contract import DatasetCPUContract
from researchclaw.experiments.cpu_pipeline import CPUPipeline
from verify_v07_cpu_pipeline import require,ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(ROOT/'.cpu-runtime'):raise ValueError('Use isolated .cpu-runtime output')
    output.mkdir(parents=True,exist_ok=True)
    os.environ.update(RESEARCHCLAW_POSTGRES_DSN='postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',
        RESEARCHCLAW_QDRANT_URL='http://127.0.0.1:58333',RESEARCHCLAW_REDIS_URL='',RESEARCHCLAW_SHARED_CORPUS='off')
    evidence=dict(status='running',scope='versioned_integer_dataset_only',checks={},paid_model=True)
    try:
        with TestClient(create_app(workspace=output/'web',password='s32-isolated',secret='s'*40)) as client:
            response=client.post('/api/v1/auth/register',json=dict(user_id='s32_acceptance',password='S32Personal!2026',invite_code='s32-isolated'))
            if response.status_code!=409:require(response)
            require(client.post('/api/v1/auth/login',json=dict(user_id='s32_acceptance',password='S32Personal!2026')))
            data=require(client.post('/api/v1/execution-datasets/builtin-digits',json={}))
            evidence['dataset']={k:data[k] for k in ('id','name','manifest')}
            spec=DatasetCPUContract(dataset_id=data['id'],dataset_hash=data['manifest']['content_hash']).model_dump()
            sessions=require(client.get('/api/v1/sessions'))
            sid=sessions[0]['id'] if sessions else require(client.post('/api/v1/sessions',json={}))['id']
            card=dict(understanding='UCI digits 固定子集：RLE 是否无损且平均节省至少20% JSON字节；不推断分类或延迟',evidence=['UCI DOI:10.24432/C50P49'],alternatives=['原始整数JSON'],uncertainty=['真实图像像素未必适合RLE，允许负结果'],budget='本机CPU/Docker；.env模型；不设token上限')
            task=require(client.post('/api/v1/research-tasks',json=dict(session_id=sid,request_id='s32-create',title='S3.2a UCI digits compression',requested_scope='bounded_iteration',card=card)))
            url='/api/v1/research-tasks/'+task['id'];evidence['task_id']=task['id']
            task=require(client.post(url,json=dict(request_id='s32-g1',expected_version=task['version'],action='confirm')))
            for gate in ('G2','G3'):
                payload=dict(request_id='s32-'+gate,expected_version=task['version'],action='revise',card=card,details={name:'按冻结数据版本及清单运行，不外推分类、速度或新颖性' for name in FIELDS[gate]})
                if gate=='G3':payload['experiment_spec']=spec
                task=require(client.post(url+'/gates/'+gate,json=payload))
                task=require(client.post(url+'/gates/'+gate,json=dict(request_id='s32-confirm-'+gate,expected_version=task['version'],action='confirm')))
            task=require(client.get(url))
            body=dict(request_id='s32-start',expected_version=task['version'],basis_hash=task['execution_basis_hash'])
            job=require(client.post(url+'/executions',json=body))
            assert require(client.post(url+'/executions',json=body))['id']==job['id']
            evidence['checks']['duplicate_submit_same_job']=True
            print(json.dumps(dict(task_id=task['id'],job_id=job['id'])),flush=True)
            last=None
            for _ in range(1000):
                job=next(j for j in require(client.get(url+'/executions')) if j['id']==job['id'])
                if job['stage']!=last:print(json.dumps(dict(stage=job['stage'],status=job['status'])),flush=True);last=job['stage']
                if job['status'] not in ('queued','running'):break
                time.sleep(1)
            evidence['job']=job;write_json(output/'acceptance.json',evidence)
            assert job['status']=='completed',job.get('error')
            result=job['result'];report=result['evaluation']
            assert report['validity_status']=='verified' and report['hypothesis_outcome']=='not_supported'
            assert report['dataset_manifest']==data['manifest']
            evidence['checks']['independent_real_data_negative']=True
            for artifact in result['manifest']:
                response=client.get('/api/v1/research-executions/'+job['id']+'/artifact',params=dict(path=artifact['path']))
                assert response.status_code==200 and hashlib.sha256(response.content).hexdigest()==artifact['sha256']
            evidence['checks']['all_artifacts_download_and_hash']=True
            latest=require(client.get(url));assert latest['delivery_status']=='partial'
            evidence['checks']['no_broader_completion_claim']=True
            cached=CPUPipeline(output/'web'/'research-execution'/job['id'],spec).run()
            assert cached['manifest_hash']==result['manifest_hash'] and cached['coding_invocations']==result['coding_invocations']
            evidence['checks']['cache_no_extra_model_invocation']=True
            evidence['status']='passed'
    except Exception as exc:
        evidence.update(status='failed',error=str(exc));raise
    finally:
        write_json(output/'acceptance.json',evidence)
        print(json.dumps(dict(status=evidence['status'],checks=evidence['checks'])),flush=True)


if __name__=='__main__':main()
