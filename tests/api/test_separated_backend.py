import time
import json
import uuid

import pytest

pytest.importorskip('fastapi')
pytest.importorskip('httpx')
pytest.importorskip('jwt')
pytest.importorskip('dotenv')
from fastapi.testclient import TestClient

from researchclaw_api.main import create_app
from researchclaw.harness.runtime import ModelTurn


class Model:
    def complete(self, messages, tools, max_tokens):
        if 'ROLE: Reviewer' in messages[0]['content']:
            return ModelTurn(json.dumps(dict(verdict='PASS',target='worker',failed_criteria=[],reason='conversation reply')),usage={'total_tokens':10})
        data=json.loads(messages[-1]['content'])
        prior=sum(m['role']=='user' for m in data['context'])
        return ModelTurn(json.dumps(dict(mode='direct',answer='answer '+str(prior+1),tasks=[])),usage={'total_tokens':10})


@pytest.fixture
def client(tmp_path):
    app = create_app(workspace=tmp_path, model_factory=Model, password='local-test', secret='s' * 40)
    with TestClient(app) as client:
        yield client


def login(client, owner='alice'):
    login_account(client, owner, invite='local-test')


def wait_run(client, run_id):
    for _ in range(200):
        row = client.get('/api/v1/runs/' + run_id).json()
        if row['status'] != 'running':
            return row
        time.sleep(.02)
    raise AssertionError('Run did not settle')


def test_api_has_no_static_frontend_and_enforces_login(client):
    assert client.get('/').status_code == 404
    assert client.get('/api/v1/ready').json()['database']
    assert client.post('/api/v1/chat', json={'message': 'question'}).status_code == 401
    assert client.post('/api/v1/auth/login', json={'user_id': '../alice', 'password': 'local-test'}).status_code == 422
    assert client.post('/api/v1/auth/login', json={'user_id': 'alice', 'password': 'bad'}).status_code == 401


def test_continuation_owner_project_and_sse(client):
    login(client)
    first = client.post('/api/v1/chat', json={'message': 'first'}).json()
    assert wait_run(client, first['run_id'])['answer'] == 'answer 1'
    second = client.post('/api/v1/chat', json={'message': 'second', 'session_id': first['session_id']}).json()
    assert wait_run(client, second['run_id'])['answer'] == 'answer 2'
    assert 'answer 2' in client.get('/api/v1/runs/' + second['run_id'] + '/events').text
    assert client.post('/api/v1/chat', json={'message': 'x', 'project_id': 'other', 'session_id': first['session_id']}).status_code == 404
    login(client, 'bob')
    assert client.get('/api/v1/runs/' + first['run_id']).status_code == 404
    assert client.post('/api/v1/chat', json={'message': 'x', 'session_id': first['session_id']}).status_code == 404


def test_real_document_ingestion_and_origin_guard(client):
    login(client)
    assert client.post('/api/v1/knowledge/upload?suffix=md', content=b'# Local evidence\nLow rank adaptation reduces trainable parameters.').status_code == 201
    assert client.post('/api/v1/knowledge/upload?project_id=..%2Fother&suffix=md', content=b'text').status_code == 422
    assert client.post('/api/v1/knowledge/upload?suffix=pdf', content=b'not pdf').status_code == 422
    assert client.post('/api/v1/chat', json={'message': 'x'}, headers={'Origin': 'https://untrusted.invalid'}).status_code == 403


def test_origin_guard_accepts_ephemeral_same_host_only(client):
    user = 'tunnel_' + uuid.uuid4().hex[:16]
    body = {'user_id': user, 'password': 'individual-password', 'invite_code': 'local-test'}
    same_host = {'Origin': 'https://temporary-name.trycloudflare.com',
                 'Host': 'temporary-name.trycloudflare.com'}
    assert client.post('/api/v1/auth/register', json=body, headers=same_host).status_code == 201
    wrong_host = {'Origin': 'https://attacker.invalid',
                  'Host': 'temporary-name.trycloudflare.com'}
    body['user_id'] = 'tunnel_' + uuid.uuid4().hex[:16]
    assert client.post('/api/v1/auth/register', json=body, headers=wrong_host).status_code == 403
from .auth import login_account
