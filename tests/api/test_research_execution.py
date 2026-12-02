"""Admission, true version fencing and cross-owner artifact boundaries, without paid calls."""
import threading
import time
from .test_research_tasks import client, create, change
from .test_task_gates import gate
from .auth import login_account
from researchclaw.experiments.cpu_contract import CPUContract
from researchclaw.experiments.cpu_evaluation import evaluate
from tests.experiments.test_cpu_evaluation import observed


def ready(client,key='create'):
    task,_=create(client,key=key)
    task=change(client,task,'confirm',key=key+'-g1').json()
    for name in ['G2','G3']:
        extra={'experiment_spec':CPUContract().model_dump()} if name=='G3' else {}
        task=gate(client,task,name,**extra).json()
        task=gate(client,task,name,'confirm').json()
    return client.get('/api/v1/research-tasks/'+task['id']).json()


def start(client,task,key='start'):
    return client.post('/api/v1/research-tasks/'+task['id']+'/executions',json=dict(request_id=key,expected_version=task['version'],basis_hash=task['execution_basis_hash']))


def jobs(client,task):
    return client.get('/api/v1/research-tasks/'+task['id']+'/executions').json()


def wait(client,task):
    for _ in range(200):
        job=jobs(client,task)[0]
        if job['status'] not in ('queued','running'):
            return job
        time.sleep(.02)
    raise AssertionError('Job did not settle')


def fake_pipeline(monkeypatch,entered=None,release=None,check=True):
    class Pipeline:
        def __init__(self,root,spec,**kwargs):
            self.spec=CPUContract.model_validate(spec)
            self.callbacks=kwargs
        def run(self):
            self.callbacks['notify']('running_test')
            if entered:
                entered.set()
                assert release.wait(10)
            if check:
                self.callbacks['check']()
            report=evaluate(self.spec,'test',observed(self.spec))
            return dict(delivery_status='completed',validity_status=report['validity_status'],hypothesis_outcome=report['hypothesis_outcome'],
                        evaluation=report,engineering={'passed':True},manifest=[],scope=self.spec.scope,next_iteration={'reason':'new contract required'})
    monkeypatch.setattr('researchclaw_api.research_execution.CPUPipeline',Pipeline)


def test_admission_and_idempotency_no_broader_completion(client,monkeypatch):
    fake_pipeline(monkeypatch)
    task=ready(client)
    response=start(client,task)
    assert response.status_code==202,response.text
    assert start(client,task).json()==response.json()
    job=wait(client,task)
    assert job['status']=='completed'
    assert job['result']['iteration_decision']['signal']=='reflection_required'
    assert job['result']['iteration_decision']['human_review_required']
    events=client.get('/api/v1/research-execution-events').json()['events']
    assert any(event['job_id']==job['id'] and event['event']=='iteration.reflection_required' for event in events)
    latest=client.get('/api/v1/research-tasks/'+task['id']).json()
    assert (latest['delivery_status'],latest['validity_status'],latest['hypothesis_outcome'])==('partial','verified','not_supported')
    assert latest['requested_scope']=='full_experiment'
    assert start(client,latest,key='unnecessary-paid-rerun').status_code==409
    # Discussing next variables must not erase an already verified negative result.
    updated=gate(client,latest,'G4').json()
    assert updated['validity_status']=='verified' and updated['hypothesis_outcome']=='not_supported'


def test_late_result_does_not_publish_over_revised_goal(client,monkeypatch):
    entered,release=threading.Event(),threading.Event()
    fake_pipeline(monkeypatch,entered,release,check=False)
    task=ready(client)
    assert start(client,task).status_code==202
    assert entered.wait(5)
    try:
        revised=change(client,task,'revise',card=dict(task['card'],understanding='全新研究问题')).json()
    finally:
        release.set()
    job=wait(client,task)
    assert job['status']=='stale' and job['result']['validity_status']=='verified'
    latest=client.get('/api/v1/research-tasks/'+task['id']).json()
    assert latest['version']==revised['version'] and latest['hypothesis_outcome']=='not_tested'
    assert 'latest_execution' not in latest


def test_cancel_and_scope_isolation(client,monkeypatch):
    entered,release=threading.Event(),threading.Event()
    fake_pipeline(monkeypatch,entered,release)
    task=ready(client)
    job=start(client,task).json()
    assert entered.wait(5)
    try:
        url='/api/v1/research-executions/'+job['id']
        assert client.post(url,json={'action':'cancel'}).status_code==200
        login_account(client,'bob')
        assert client.get('/api/v1/research-tasks/'+task['id']+'/executions').status_code==404
        assert client.get(url+'/artifact',params={'path':'../../.env'}).status_code==404
        assert client.post(url,json={'action':'recover'}).status_code==404
        login_account(client)
    finally:
        release.set()
    assert wait(client,task)['status']=='cancelled'
    assert client.get('/api/v1/research-tasks/'+task['id']).json()['hypothesis_outcome']=='not_tested'


def test_unstructured_contract_and_pause_cannot_run(client):
    task,_=create(client)
    task=change(client,task,'confirm').json()
    for name in ['G2','G3']:
        task=gate(client,task,name).json()
        task=gate(client,task,name,'confirm').json()
    task=client.get('/api/v1/research-tasks/'+task['id']).json()
    assert start(client,task).status_code==409
    task=gate(client,task,'G3',experiment_spec=CPUContract().model_dump()).json()
    task=gate(client,task,'G3','confirm').json()
    task=change(client,task,'pause').json()
    task=client.get('/api/v1/research-tasks/'+task['id']).json()
    assert start(client,task).status_code==409


def test_task_discussion_receives_scoped_independent_negative_result(client,monkeypatch):
    from researchclaw_api.task_inputs import task_context
    fake_pipeline(monkeypatch)
    task=ready(client)
    assert start(client,task).status_code==202
    job=wait(client,task)
    latest=client.get('/api/v1/research-tasks/'+task['id']).json()
    context=task_context(client.app.state.store,task['id'],'alice','default',task['session_id'],latest['version'])
    assert context['execution_result']['job_id']==job['id']
    assert context['execution_result']['scope']=='synthetic_mechanism_only'
    assert context['execution_result']['evaluation']['hypothesis_outcome']=='not_supported'
