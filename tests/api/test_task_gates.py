"""User-visible approval boundaries, including a scientifically negative conclusion."""
import uuid
from .test_research_tasks import client, create, change
from researchclaw_api.task_gates import FIELDS


def gate(client, task, name, action='revise', **extra):
    body=dict(project_id='default', request_id=uuid.uuid4().hex,
              expected_version=task['version'], action=action)
    if action == 'revise':
        body.update(card=dict(task['card']), details={key:'明确记录：未执行真实实验' for key in FIELDS[name]})
    body.update(extra)
    return client.post(f"/api/v1/research-tasks/{task['id']}/gates/{name}", json=body)


def test_gate_order_selective_invalidation_and_stale_browser(client):
    task, _ = create(client)
    task = gate(client, task, 'G3').json()
    assert gate(client, task, 'G3', 'confirm').status_code == 409
    task = change(client, task, 'confirm').json()
    for name in ['G2','G3','G4']:
        task = gate(client, task, name).json()
        response = gate(client, task, name, 'confirm')
        assert response.status_code == 200, response.text
        task = response.json()
    old = task
    task = gate(client, task, 'G3').json()
    assert task['gates']['G2']['confirmed_version'] == 1
    assert task['confirmed_card_version'] == task['card_version']
    assert task['gates']['G4']['stale']
    assert gate(client, old, 'G4', 'confirm').status_code == 409
    assert gate(client, task, 'G4', 'confirm').status_code == 409
    assert task['state'] == 'ready'  # Independent goal discussion remains available.
    detail = client.get('/api/v1/research-tasks/'+task['id']).json()
    assert detail['timeline'][-2]['snapshot']['gates']['G4']['confirmed_version'] == 1


def test_manual_negative_conclusion_does_not_certify_science(client):
    task,_ = create(client)
    task = change(client, task, 'confirm').json()
    for name in ['G2','G3','G4']:
        task = gate(client, task, name).json()
        task = gate(client, task, name, 'confirm').json()
    assert (task['delivery_status'],task['validity_status'],task['hypothesis_outcome']) == ('partial','insufficient','not_tested')
    revised = change(client, task, 'revise', key='new-goal', card=task['card']).json()
    assert all(revised['gates'][name]['stale'] for name in FIELDS)
    assert gate(client, revised, 'G2', 'confirm').status_code == 409


def test_missing_contract_fields_and_paused_confirm(client):
    task,_ = create(client)
    assert gate(client, task, 'G3', details={'metrics':'P95'}).status_code == 422
    task=change(client, task, 'confirm').json()
    task=gate(client, task, 'G2').json()
    task=change(client, task, 'pause').json()
    assert gate(client, task, 'G2', 'confirm').status_code == 409
    task=gate(client, task, 'G3').json()
    assert task['state']=='paused'


def test_old_artifact_cannot_attach_to_new_contract_and_smoke_is_not_science(client):
    task,_=create(client)
    task=change(client,task,'confirm').json()
    for name in ['G2','G3']:
        task=gate(client,task,name).json()
        task=gate(client,task,name,'confirm').json()
    detail=client.get('/api/v1/research-tasks/'+task['id']).json()
    receipt=dict(request_id='smoke',expected_version=task['version'],basis_hash=detail['execution_basis_hash'],
                 kind='engineering_smoke',title='工程测试记录',content='pytest passed; no scientific evaluation performed')
    url='/api/v1/research-tasks/'+task['id']+'/artifacts'
    response=client.post(url,json=receipt)
    assert response.status_code==200,response.text
    task=response.json()
    assert task['validity_status']=='insufficient' and task['hypothesis_outcome']=='not_tested'
    assert client.post(url,json=receipt).json()==task
    task=gate(client,task,'G3').json()
    task=gate(client,task,'G3','confirm').json()
    receipt.update(request_id='late-result',expected_version=task['version'])
    assert client.post(url,json=receipt).status_code==409  # Even with fresh CAS, old basis is refused.
    latest=client.get('/api/v1/research-tasks/'+task['id']).json()
    assert len(latest['artifacts'])==1
    assert latest['artifacts'][0]['basis_hash']!=latest['execution_basis_hash']
