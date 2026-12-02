"""Persistent queue lifecycle and fencing, with no model requests."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
from fastapi.testclient import TestClient
import pytest
from researchclaw_api.main import create_app
from researchclaw_api.execution_queue import ExecutionQueue
from researchclaw.experiments.cpu_pipeline import Stopped,CPUPipeline
from .test_research_tasks import client
from .test_research_execution import ready,start,wait,fake_pipeline
from .auth import login_account


def test_reconnectable_notifications_are_scoped_and_cursor_based(client,monkeypatch):
    fake_pipeline(monkeypatch);task=ready(client);start(client,task);job=wait(client,task)
    response=client.get('/api/v1/research-execution-events').json()
    assert response['durable']
    events=response['events'];assert [e['seq'] for e in events]==sorted(e['seq'] for e in events)
    assert any(e['event']=='execution.completed' and e['job_id']==job['id'] for e in events)
    assert client.get('/api/v1/research-execution-events',params={'after':events[-1]['seq']}).json()['events']==[]
    assert client.get('/api/v1/research-execution-events',params={'project_id':'other'}).json()['events']==[]
    login_account(client,'bob')
    assert client.get('/api/v1/research-execution-events').json()['events']==[]


def test_queued_admission_survives_application_restart(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCHCLAW_REDIS_URL','')
    fake_pipeline(monkeypatch)
    root=tmp_path/'restart'
    with TestClient(create_app(workspace=root,password='test',secret='s'*40)) as first:
        login_account(first);first.app.state.execution_queue.close()
        task=ready(first);job=start(first,task).json()
        assert job['status']=='queued'
    with TestClient(create_app(workspace=root,password='test',secret='s'*40)) as second:
        login_account(second)
        assert wait(second,task)['status']=='completed'


def test_two_workers_claim_once_and_expired_worker_cannot_commit(client):
    dispatcher=client.app.state.execution_queue;dispatcher.close()
    task=ready(client);job=start(client,task).json()
    first=ExecutionQueue(client.app.state.store,lambda *args:None)
    second=ExecutionQueue(client.app.state.store,lambda *args:None)
    with ThreadPoolExecutor(2) as workers:
        claimed=list(workers.map(lambda queue:queue.claim(),[first,second]))
    assert sum(value is not None for value in claimed)==1
    _,token=next(value for value in claimed if value)
    with client.app.state.store.connect() as db:
        db.execute('UPDATE research_execution_jobs SET lease_until=? WHERE id=?',(time.time()-1,job['id']))
    first.repair()
    with client.app.state.store.connect() as db:
        with pytest.raises(Stopped):first.active(db,job['id'],token)
    latest=client.get('/api/v1/research-tasks/'+task['id']+'/executions').json()[0]
    assert latest['status']=='blocked'
    assert second.claim() is None  # Lease expiry never automatically repeats paid work.
    response=client.post('/api/v1/research-executions/'+job['id'],json={'action':'recover'})
    assert response.status_code==200 and response.json()['status']=='queued'
    recovered=second.claim();assert recovered and recovered[1]!=token
    with client.app.state.store.connect() as db:
        with pytest.raises(Stopped):first.active(db,job['id'],token)


def test_actual_worker_process_crash_requires_explicit_recovery(client,tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    dispatcher=client.app.state.execution_queue;dispatcher.close()
    task=ready(client);job=start(client,task).json()
    script='''import sys,time
from researchclaw_api.store import WebStore
from researchclaw_api.execution_queue import ExecutionQueue
store=WebStore(sys.argv[1])
queue=ExecutionQueue(store,lambda *args:None,lease_seconds=.5)
claimed=queue.claim()
print(claimed[0]['id'] if claimed else 'no-claim',flush=True)
time.sleep(60)
'''
    root=Path(__file__).resolve().parents[2]
    env=dict(os.environ);env['PYTHONPATH']=os.pathsep.join(map(str,[root/'src',root/'backend/src']))
    child=subprocess.Popen([sys.executable,'-B','-u','-c',script,str(client.app.state.store.root)],cwd=tmp_path,
        env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        observed=child.stdout.readline().strip()
        if observed!=job['id']:
            child.wait(timeout=5);pytest.fail('Worker failed: '+child.stderr.read())
        CPUPipeline.kill(child)
        probe=ExecutionQueue(client.app.state.store,lambda *args:None)
        for _ in range(40):
            probe.repair()
            latest=client.get('/api/v1/research-tasks/'+task['id']+'/executions').json()[0]
            if latest['status']=='blocked':break
            time.sleep(.05)
        assert latest['status']=='blocked' and not latest.get('result')
        assert probe.claim() is None
        assert client.post('/api/v1/research-executions/'+job['id'],json={'action':'recover'}).json()['status']=='queued'
        assert probe.claim()[0]['id']==job['id']
    finally:
        if child.poll() is None:CPUPipeline.kill(child)
