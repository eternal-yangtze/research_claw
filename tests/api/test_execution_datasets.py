"""Owned immutable data, frozen admission and API-to-runner snapshot."""
import json
import time
from .test_research_tasks import client
from .test_research_execution import ready,start,jobs,wait
from .test_task_gates import gate
from .auth import login_account
from tests.experiments.test_integer_data import packet
from researchclaw.experiments.integer_data import IntegerPacket
from researchclaw.experiments.cpu_contract import DatasetCPUContract,A14Contract


def upload(client):
    response=client.post('/api/v1/execution-datasets',json=dict(name='owned integers',packet=packet()))
    assert response.status_code==201,response.text
    return response.json()


def prepare(client,data):
    task=ready(client)
    spec=DatasetCPUContract(dataset_id=data['id'],dataset_hash=data['manifest']['content_hash']).model_dump()
    task=gate(client,task,'G3',experiment_spec=spec).json()
    task=gate(client,task,'G3','confirm').json()
    return client.get('/api/v1/research-tasks/'+task['id']).json()


def test_dedup_scope_and_changed_version(client):
    data=upload(client)
    assert upload(client)['id']==data['id']
    raw=packet();raw['provenance']['citation']='new citation'
    new=client.post('/api/v1/execution-datasets',json=dict(name='new',packet=raw)).json()
    assert new['id']!=data['id']
    login_account(client,'bob')
    assert client.get('/api/v1/execution-datasets').json()==[]
    assert client.get('/api/v1/execution-datasets/'+data['id']).status_code==404
    task=ready(client)
    spec=DatasetCPUContract(dataset_id=data['id'],dataset_hash=data['manifest']['content_hash']).model_dump()
    assert gate(client,task,'G3',experiment_spec=spec).status_code==404


def test_snapshot_is_staged_before_pipeline(client,monkeypatch):
    data=upload(client);task=prepare(client,data)
    class Pipeline:
        def __init__(self,root,spec,**kwargs):
            snapshot=IntegerPacket.model_validate(json.loads((root/'dataset-packet.json').read_text(encoding='utf8')))
            assert snapshot.manifest()['content_hash']==spec['dataset_hash']
        def run(self):
            return dict(delivery_status='completed',validity_status='verified',hypothesis_outcome='supported',
                scope='versioned_integer_dataset_only',manifest=[],evaluation={},next_iteration={})
    monkeypatch.setattr('researchclaw_api.research_execution.CPUPipeline',Pipeline)
    assert start(client,task).status_code==202
    assert wait(client,task)['status']=='completed'
    assert client.get('/api/v1/research-tasks/'+task['id']).json()['delivery_status']=='partial'


def test_storage_tamper_rejected_before_paid_admission(client):
    data=upload(client);task=prepare(client,data)
    raw=packet();raw['splits']['test'][0]['values'][0]=99
    with client.app.state.store.connect() as db:
        db.execute('UPDATE execution_datasets SET payload=? WHERE id=?',(json.dumps(raw),data['id']))
    assert start(client,task).status_code==409
    assert jobs(client,task)==[]


def test_a14_contract_reuses_dataset_ownership_and_version_fences(client):
    data=upload(client);task=ready(client)
    raw=A14Contract(dataset_id=data['id'],dataset_hash='f'*64).model_dump()
    assert gate(client,task,'G3',experiment_spec=raw).status_code==409
    raw['dataset_hash']=data['manifest']['content_hash']
    task=gate(client,task,'G3',experiment_spec=raw).json()
    task=gate(client,task,'G3','confirm').json()
    assert task['gates']['G3']['experiment_spec']['protocol']=='a14_static_certificate_v1'
    assert task['gates']['G3']['experiment_spec']['scope']=='a14_bounded_static_p0_only'
    login_account(client,'bob');other=ready(client,key='other-a14')
    assert gate(client,other,'G3',experiment_spec=raw).status_code==404
