"""User journeys for durable, versioned G1 decisions (not scientific execution)."""
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from researchclaw_api.main import create_app
from researchclaw_api.store import WebStore
from .auth import login_account


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCHCLAW_REDIS_URL', '')
    monkeypatch.setenv('RESEARCHCLAW_SHARED_CORPUS', 'off')
    with TestClient(create_app(workspace=tmp_path / 'web', password='test', secret='s' * 40)) as c:
        login_account(c)
        yield c


def create(client, key='create', project='default'):
    sid = client.post('/api/v1/sessions', json={'project_id': project}).json()['id']
    body = dict(session_id=sid, request_id=key, project_id=project, title='误差约束实验',
                requested_scope='full_experiment', card=dict(understanding='逐点误差不超过 epsilon',
                evidence=['用户提出的目标，尚非论文证据'], alternatives=['固定分段 / 自适应分段'],
                uncertainty=['数据拆分待确认'], budget='不设 token 上限；尚未授权 GPU 或付费资源'))
    r = client.post('/api/v1/research-tasks', json=body)
    assert r.status_code == 201, r.text
    return r.json(), body


def change(client, task, action, key=None, **extra):
    return client.post('/api/v1/research-tasks/' + task['id'], json=dict(
        project_id='default', request_id=key or action, expected_version=task['version'], action=action, **extra))


def test_duplicate_create_and_different_payload(client):
    task, body = create(client)
    assert client.post('/api/v1/research-tasks', json=body).json() == task
    body['title'] = '不同任务'
    assert client.post('/api/v1/research-tasks', json=body).status_code == 409
    assert len(client.get('/api/v1/research-tasks').json()) == 1


def test_old_tab_cannot_confirm_revised_goal_and_history_is_immutable(client):
    task, _ = create(client)
    card = dict(task['card'], understanding='新目标：最大误差 0.01')
    revised = change(client, task, 'revise', card=card).json()
    stale = change(client, task, 'confirm')
    assert stale.status_code == 409
    assert stale.json()['detail']['current']['card']['understanding'] == card['understanding']
    confirmed = change(client, revised, 'confirm', key='confirm-new').json()
    assert confirmed['state'] == 'ready'
    assert confirmed['requested_scope'] == 'full_experiment'
    assert (confirmed['delivery_status'], confirmed['validity_status'], confirmed['hypothesis_outcome']) == ('partial', 'insufficient', 'not_tested')
    detail = client.get('/api/v1/research-tasks/' + task['id']).json()
    assert [e['version'] for e in detail['timeline']] == [1, 2, 3]
    assert detail['timeline'][0]['snapshot']['card'] == task['card']
    assert detail['timeline'][1]['snapshot']['confirmed_card_version'] is None
    assert client.app.state.store.sessions('alice','default')
    with client.app.state.store.connect() as db:
        assert db.execute('SELECT count(*) FROM runs').fetchone()[0] == 0


def test_double_confirm_concurrent_is_idempotent(client):
    task, _ = create(client)
    with ThreadPoolExecutor(2) as pool:
        responses = list(pool.map(lambda _: change(client, task, 'confirm', key='double'), range(2)))
    assert [r.status_code for r in responses] == [200, 200]
    assert responses[0].json() == responses[1].json()
    assert len(client.get('/api/v1/research-tasks/' + task['id']).json()['timeline']) == 2


def test_concurrent_distinct_decisions_one_wins(client):
    task, _ = create(client)
    with ThreadPoolExecutor(2) as pool:
        responses = list(pool.map(lambda action: change(client, task, action), ['confirm','pause']))
    assert sorted(r.status_code for r in responses) == [200, 409]


def test_pause_revise_resume_requires_new_confirmation(client):
    task, _ = create(client)
    ready = change(client, task, 'confirm').json()
    paused = change(client, ready, 'pause').json()
    assert change(client, paused, 'confirm', key='paused-confirm').status_code == 409
    revised = change(client, paused, 'revise', card=dict(task['card'], budget='仅本地 CPU')).json()
    assert revised['state'] == 'paused'
    resumed = change(client, revised, 'resume').json()
    assert resumed['state'] == 'awaiting_confirmation'
    assert resumed['confirmed_card_version'] is None
    ended = change(client, resumed, 'cancel').json()
    assert ended['delivery_status'] == 'cancelled'
    assert change(client, ended, 'resume', key='revive').status_code == 409


def test_resume_unchanged_confirmed_card_does_not_ask_again(client):
    task, _ = create(client)
    ready = change(client, task, 'confirm').json()
    paused = change(client, ready, 'pause').json()
    assert change(client, paused, 'resume').json()['state'] == 'ready'


def test_restart_preserves_pending_decision_and_scope_isolation(client):
    task, body = create(client)
    # New store instance, same portable workspace/database binding; no replay.
    other = WebStore(client.app.state.store.root)
    with other.connect() as db:
        assert db.execute('SELECT version FROM research_tasks WHERE id=?', (task['id'],)).fetchone()[0] == 1
    assert client.get('/api/v1/research-tasks', params={'project_id':'other'}).json() == []
    assert client.get('/api/v1/research-tasks/' + task['id'], params={'project_id':'other'}).status_code == 404
    foreign = dict(body, project_id='other', request_id='foreign')
    assert client.post('/api/v1/research-tasks', json=foreign).status_code == 404
    login_account(client, user='bob')
    assert client.get('/api/v1/research-tasks').json() == []
    assert client.get('/api/v1/research-tasks/' + task['id']).status_code == 404
    assert change(client, task, 'confirm').status_code == 404


def test_deleted_session_keeps_project_decision_history(client):
    task, _ = create(client)
    client.app.state.store.edit_session(task['session_id'], 'alice', 'default', delete=True)
    detail = client.get('/api/v1/research-tasks/' + task['id']).json()
    assert detail['session_id'] is None
    assert detail['timeline'][0]['snapshot']['session_id'] == task['session_id']
    assert len(client.get('/api/v1/research-tasks').json()) == 1


def test_blank_goal_and_unowned_session_rejected(client):
    task, body = create(client)
    body.update(request_id='blank', card=dict(task['card'], understanding='   '))
    assert client.post('/api/v1/research-tasks', json=body).status_code == 422
    body.update(request_id='missing', session_id='does-not-exist', card=task['card'])
    assert client.post('/api/v1/research-tasks', json=body).status_code == 404
    assert change(client, task, 'confirm', card=task['card']).status_code == 422


def test_cannot_silently_downgrade_scope_or_claim_success(client):
    task, _ = create(client)
    assert change(client, task, 'confirm', requested_scope='evidence_review').status_code == 422
    assert change(client, task, 'confirm', delivery_status='completed').status_code == 422
    assert client.get('/api/v1/research-tasks/' + task['id']).json()['version'] == 1
