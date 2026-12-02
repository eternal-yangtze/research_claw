"""Authorized public-only A14 live acceptance; restart reuses persisted task/job.

Private source files and chats are never opened. Reviewer receives an explicit
aggregate allowlist, never candidate code, raw logs, task objects or manifests.
"""
import argparse
import json
import os
import time
import hashlib
from pathlib import Path
from urllib.parse import urlparse

import httpx
from dotenv import dotenv_values
from fastapi.testclient import TestClient
from researchclaw_api.main import create_app
from researchclaw_api.task_gates import FIELDS
from researchclaw.core.artifacts import write_json, canonical_hash
from researchclaw.experiments.cpu_contract import A14Contract
from researchclaw.experiments.cpu_pipeline import CPUPipeline
from verify_v07_cpu_pipeline import ROOT, require


def review(output, report, spec, manifest, config):
    path = output / 'llm-review.json'
    protocol = json.loads((ROOT / '.cpu-runtime/a14-s3-prepared/public-evaluation-protocol.json').read_text(encoding='utf8'))
    payload = dict(protocol={k:v for k,v in spec.items() if k != 'dataset_id'}, public_dataset={k: manifest[k] for k in ('content_hash', 'counts')},
        independent_verdict={k: report[k] for k in ('validity_status', 'hypothesis_outcome', 'scientific_claim', 'measurement_scope', 'conclusion', 'uncovered')},
        aggregate_metrics=report['metrics'], rubric=protocol['rubric'], original_goal_status='partial',
        restrictions='Warm Python microbenchmark; logical access only. Joint equals ordinary difference certificate. LLM silver, same provider as coding; no hard-gate override or novelty probability.')
    digest = canonical_hash(payload)
    write_json(output / 'public-review-input.json', payload)
    if path.exists():
        cached = json.loads(path.read_text(encoding='utf8'))
        if cached['input_hash'] != digest: raise ValueError('Review input changed')
        return cached
    marker = output / 'review-dispatched.json'
    if marker.exists(): raise RuntimeError('Ambiguous paid review dispatch: inspect saved response before retry')
    write_json(marker, dict(input_hash=digest, endpoint_host='newapi.dragon3api.com', model='gpt-6.1-sol'))
    response = httpx.post(config['RESEARCHCLAW_MODEL_BASE_URL'].rstrip('/') + '/chat/completions',
        headers={'Authorization': 'Bearer ' + config['RESEARCHCLAW_MODEL_API_KEY']}, timeout=900,
        json=dict(model=config['RESEARCHCLAW_MODEL_NAME'], messages=[dict(role='system', content='Review the supplied public aggregate evidence. Return ONLY JSON with scores (each rubric dimension integer 0..4), rationale (object), bounded_completion (boolean), original_research_complete (boolean, false unless all original gates met), limitations (array). Do not infer unmeasured claims.'), dict(role='user', content=json.dumps(payload))]))
    response.raise_for_status()
    raw=response.json(); write_json(output / 'review-response.json', raw)
    content=raw['choices'][0]['message']['content'].strip()
    if content.startswith('```'): content=content.split('\n',1)[1].rsplit('```',1)[0]
    verdict=json.loads(content)
    for dimension in protocol['rubric']['dimensions']:
        score=verdict['scores'][dimension]
        if type(score) is not int or not 0 <= score <= 4: raise ValueError('Invalid rubric score')
    if verdict['original_research_complete'] is not False: raise ValueError('Reviewer overclaimed original completion')
    result=dict(input_hash=digest, verdict=verdict, usage=raw.get('usage'), cost=None, kind='same_provider_llm_silver')
    write_json(path,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--recover-observed',action='store_true',help='Explicitly recover a blocked job only after a returned coding response was observed')
    args=parser.parse_args(); output=args.output.resolve()
    if not output.is_relative_to(ROOT / '.cpu-runtime'): raise ValueError('Use .cpu-runtime')
    output.mkdir(parents=True,exist_ok=True)
    run_key=hashlib.sha256(str(output).encode()).hexdigest()[:16]
    config=dotenv_values(ROOT / '.env')
    if urlparse(config['RESEARCHCLAW_MODEL_BASE_URL']).hostname != 'newapi.dragon3api.com' or config['RESEARCHCLAW_MODEL_NAME'] != 'gpt-6.1-sol':
        raise ValueError('Endpoint/model differ from explicit authorization')
    os.environ.update(RESEARCHCLAW_POSTGRES_DSN='postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw', RESEARCHCLAW_QDRANT_URL='http://127.0.0.1:58333', RESEARCHCLAW_REDIS_URL='', RESEARCHCLAW_SHARED_CORPUS='off')
    state_path=output/'acceptance.json'
    evidence=json.loads(state_path.read_text(encoding='utf8')) if state_path.exists() else dict(status='running',checks={},private_sources_local_only=True)
    prepared=ROOT/'.cpu-runtime/a14-s3-prepared'
    with TestClient(create_app(workspace=output/'web',password='a14-public-only',secret='a'*40)) as client:
        registration=client.post('/api/v1/auth/register',json=dict(user_id='a14_public_acceptance',password='A14Public!2026',invite_code='a14-public-only'))
        if registration.status_code != 409: require(registration)
        require(client.post('/api/v1/auth/login',json=dict(user_id='a14_public_acceptance',password='A14Public!2026')))
        data=require(client.post('/api/v1/execution-datasets',json=dict(name='Public annual sunspots 1700-2008',packet=json.loads((prepared/'dataset-packet.json').read_text(encoding='utf8')))))
        spec=A14Contract(dataset_id=data['id'],dataset_hash=data['manifest']['content_hash']).model_dump()
        card=dict(understanding='Public constant-block shared residual L2 certificate audit; original full research remains partial.', evidence=['Public statsmodels sunspots series'], alternatives=['raw','full decode','independent','difference'], uncertainty=['Joint equals difference; warm timings descriptive'],budget='CPU Docker; authorized model; no additional token cap')
        if 'task_id' not in evidence:
            sessions=require(client.get('/api/v1/sessions'))
            sid=sessions[0]['id'] if sessions else require(client.post('/api/v1/sessions',json={}))['id']
            card=dict(understanding='Public constant-block shared residual L2 certificate audit. Original full research goal remains partial.', evidence=['Public statsmodels sunspots annual series'], alternatives=['raw','zlib full decode','independent certificate','ordinary difference certificate'], uncertainty=['Joint and difference use identical certificate; warm timings descriptive only'],budget='CPU no-network Docker; configured authorized model; no additional token cap')
            task=require(client.post('/api/v1/research-tasks',json=dict(session_id=sid,request_id='a14-public-create-'+run_key,title='A14 public bounded static P0 audit',requested_scope='bounded_iteration',card=card)))
            evidence['task_id']=task['id'];write_json(state_path,evidence)
        url='/api/v1/research-tasks/'+evidence['task_id']
        task=require(client.get(url))
        if 'job_id' not in evidence:
            if task['confirmed_card_version'] is None: task=require(client.post(url,json=dict(request_id='a14-g1',expected_version=task['version'],action='confirm')))
            for gate in ('G2','G3'):
                task=require(client.get(url))
                payload=dict(request_id='a14-revise-'+gate,expected_version=task['version'],action='revise',card=card,details={name:'Bounded static L2 protocol on frozen public sunspots. No physical I/O, cold-cache, novelty or full research completion claim.' for name in FIELDS[gate]})
                if gate=='G3': payload['experiment_spec']=spec
                task=require(client.post(url+'/gates/'+gate,json=payload))
                task=require(client.post(url+'/gates/'+gate,json=dict(request_id='a14-confirm-'+gate,expected_version=task['version'],action='confirm')))
            task=require(client.get(url));body=dict(request_id='a14-start',expected_version=task['version'],basis_hash=task['execution_basis_hash'])
            job=require(client.post(url+'/executions',json=body))
            assert require(client.post(url+'/executions',json=body))['id']==job['id']
            evidence['job_id']=job['id'];evidence['checks']['duplicate_submit_same_job']=True;write_json(state_path,evidence)
        last=None
        if args.recover_observed:
            prior=next(j for j in require(client.get(url+'/executions')) if j['id']==evidence['job_id'])
            checkpoint=json.loads((output/'web/research-execution'/prior['id']/'checkpoint.json').read_text(encoding='utf8'))
            if prior['status']=='blocked' and checkpoint['stage'] in ('coding_observed','engineering_observed') and not checkpoint.get('provider_failed'):
                require(client.post('/api/v1/research-executions/'+prior['id'],json=dict(action='recover')))
        for _ in range(1900):
            job=next(j for j in require(client.get(url+'/executions')) if j['id']==evidence['job_id'])
            if job['stage']!=last: print(json.dumps(dict(stage=job['stage'],status=job['status'])),flush=True);last=job['stage']
            if job['status'] not in ('queued','running'): break
            time.sleep(1)
        evidence['job']=job;write_json(state_path,evidence)
        if job['status']!='completed': raise RuntimeError(str(job.get('error',job['status'])))
        result=job['result'];report=result['evaluation']
        assert report['validity_status']=='verified' and result['engineering']['passed']
        for artifact in result['manifest']:
            response=client.get('/api/v1/research-executions/'+job['id']+'/artifact',params=dict(path=artifact['path']))
            assert response.status_code==200 and hashlib.sha256(response.content).hexdigest()==artifact['sha256']
        evidence['checks']['all_artifacts_download_and_hash']=True
        assert require(client.get(url))['delivery_status']=='partial'
        cached=CPUPipeline(output/'web/research-execution'/job['id'],spec).run()
        assert cached['manifest_hash']==result['manifest_hash'] and cached['coding_invocations']==result['coding_invocations']
        evidence['checks'].update(cache_no_extra_model_invocation=True,original_research_remains_partial=True,independent_correctness=True)
        assert client.post('/api/v1/research-executions/'+job['id'],json=dict(action='recover')).status_code==409
        evidence['checks']['terminal_recovery_cannot_reexecute']=True
        latest=require(client.get(url))
        duplicate=client.post(url+'/executions',json=dict(request_id='a14-duplicate-final-'+run_key,expected_version=latest['version'],basis_hash=latest['execution_basis_hash']))
        assert duplicate.status_code==409
        evidence['checks']['new_request_same_contract_cannot_reexecute']=True
        cursor=0;events=[]
        while True:
            page=require(client.get('/api/v1/research-execution-events',params=dict(after=cursor)))
            assert page['durable']
            if not page['events']: break
            events.extend(page['events']);cursor=page['events'][-1]['seq']
        assert any(event['job_id']==job['id'] and event['event']=='execution.completed' for event in events)
        assert require(client.get('/api/v1/research-execution-events',params=dict(after=cursor)))['events']==[]
        evidence['checks']['durable_completion_event_and_cursor_reconnect']=True
        evidence['llm_review']=review(output,report,spec,data['manifest'],config)
        evidence.update(status='passed',current_bounded_case_verified=True,original_research_complete=False,five_task_release_set_complete=False,human_intervention_minutes=None,cost=None)
        write_json(state_path,evidence)
        # Include failed and unknown earlier admitted jobs; never report only
        # the successful output directory as the overall completion rate.
        cohort=[]
        for candidate in sorted((ROOT/'.cpu-runtime').glob('a14-s3-live-authorized*/acceptance.json')):
            item=json.loads(candidate.read_text(encoding='utf8'))
            if not item.get('job_id'): continue
            observed=item.get('job',{})
            verified=observed.get('status')=='completed' and observed.get('result',{}).get('evaluation',{}).get('validity_status')=='verified'
            cohort.append(dict(job_id=item['job_id'],verified=verified,status=observed.get('status','unknown_after_dispatch')))
        cohort=list({row['job_id']:row for row in cohort}.values())
        write_json(output/'completion-cohort.json',dict(scope='this_A14_continuation_bounded_jobs_not_five_task_release_set',attempted_jobs=len(cohort),verified_jobs=sum(row['verified'] for row in cohort),v_ecr=sum(row['verified'] for row in cohort)/len(cohort) if cohort else None,jobs=cohort,original_research_complete=False,cost=None))
        print(json.dumps(dict(status=evidence['status'],metrics=report['metrics'],review=evidence['llm_review'])),flush=True)


if __name__=='__main__': main()
