"""Actual local DB ownership/import invariants; no provider calls."""
import hashlib
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient
from researchclaw_api.main import create_app
from researchclaw_api import local_workbench
from researchclaw_api.local_credentials import load_credentials,save_credentials


@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setenv('RESEARCHCLAW_REDIS_URL','')
    monkeypatch.setenv('RESEARCHCLAW_LOCAL_CAPACITY','1')
    monkeypatch.setenv('RESEARCHCLAW_ADMIN_USER_ID','')
    monkeypatch.setenv('RESEARCHCLAW_SERVE_WEB_UI','0')
    sources=tmp_path/'sources';campaign=sources/'.cpu-runtime/a14-test';campaign.mkdir(parents=True)
    (campaign/'result.json').write_text(json.dumps({'valid':True,'latency_ratio':1.2}),encoding='utf8')
    (campaign/'datasets.json').write_text(json.dumps({'datasets':[{'name':'sample','values':[1,2,3]}]}),encoding='utf8')
    (campaign/'.env').write_text('PRIVATE=do-not-index',encoding='utf8')
    monkeypatch.setattr(local_workbench,'PROJECT_ROOT',sources)
    original=local_workbench.import_a14
    monkeypatch.setattr(local_workbench,'import_a14',lambda store,owner,project:original(store,owner,project,project_root=sources))
    with TestClient(create_app(workspace=tmp_path/'web',password='internal-unused',secret='s'*40)) as c:
        yield c,campaign


def login(c,name):
    body={'user_id':name,'password':'safe-test-password'}
    assert c.post('/api/v1/auth/register',json=body).status_code==201
    assert c.post('/api/v1/auth/login',json=body).status_code==200


def test_no_invite_owned_idempotent_import_and_changed_source(client):
    c,campaign=client;login(c,'owner')
    receipt=c.post('/api/v1/local/import-a14',json={}).json()
    assert receipt['assets']==2 and receipt['warnings']==[]
    assert c.post('/api/v1/local/import-a14',json={}).json()['session_id']==receipt['session_id']
    listing=c.get('/api/v1/local/assets',params={'project_id':'a14'}).json()
    dataset=next(r for r in listing['items'] if r['kind']=='dataset')
    assert dataset['metadata']['datasets'][0]['samples']==3
    result=next(r for r in listing['items'] if r['kind']=='result')
    detail=c.get('/api/v1/local/assets/'+result['id'],params={'project_id':'a14','limit':8}).json()
    assert detail['verified'] and len(detail['text'])==8 and detail['next_offset']==8
    login(c,'other')
    assert c.get('/api/v1/local/assets',params={'project_id':'a14'}).json()['total']==0
    assert c.get('/api/v1/local/assets/'+result['id'],params={'project_id':'a14'}).status_code==404
    assert c.post('/api/v1/local/import-a14',json={}).status_code==403
    assert c.post('/api/v1/auth/login',json={'user_id':'owner','password':'safe-test-password'}).status_code==200
    (campaign/'result.json').write_text('{"valid":false}',encoding='utf8')
    assert c.get('/api/v1/local/assets/'+result['id'],params={'project_id':'a14'}).status_code==409
    assert c.post('/api/v1/local/import-a14',json={}).status_code==409


def test_credential_storage_roundtrip_is_not_plaintext_on_windows(tmp_path):
    import os
    path=tmp_path/'credentials.bin';values={'RESEARCHCLAW_MODEL_API_KEY':'private-test-value'}
    save_credentials(path,values)
    assert load_credentials(path)==values
    if os.name=='nt':assert b'private-test-value' not in path.read_bytes()


def test_password_change_requires_current_password(client):
    c,_=client;login(c,'owner')
    assert c.post('/api/v1/auth/change-password',json={'current_password':'wrong','new_password':'replacement-safe-password'}).status_code==403
    assert c.post('/api/v1/auth/change-password',json={'current_password':'safe-test-password','new_password':'replacement-safe-password'}).status_code==200
    assert c.post('/api/v1/auth/login',json={'user_id':'owner','password':'safe-test-password'}).status_code==401
    assert c.post('/api/v1/auth/login',json={'user_id':'owner','password':'replacement-safe-password'}).status_code==200


def test_imported_history_is_readonly_and_owned(client):
    c,_=client;login(c,'owner')
    sid=c.post('/api/v1/sessions',json={'project_id':'a14','title':'Actual imported history'}).json()['id']
    # The local maintenance importer, not a public route, installs provenance.
    from researchclaw_api.store import WebStore
    store=c.app.state.store
    with store.connect() as db:
        db.execute('INSERT INTO local_history_sessions VALUES(?,?,?,?,?,?)',(sid,'owner','a14','fixture/source','f'*64,'{"historical":true}'))
    detail=c.get('/api/v1/sessions/'+sid,params={'project_id':'a14'}).json()
    assert detail['read_only'] and detail['history_import']['source']=='fixture/source'
    response=c.post('/api/v1/chat',json={'project_id':'a14','session_id':sid,'message':'Never dispatch a model on private history'})
    assert response.status_code==409
    assert c.post('/api/v1/sessions',json={'project_id':'a14','source_session':sid}).status_code==409
    assert c.post('/api/v1/sessions/'+sid+'/suggest-title',json={'project_id':'a14'}).status_code==409
    login(c,'other')
    assert c.get('/api/v1/sessions/'+sid,params={'project_id':'a14'}).status_code==404


def test_bounded_local_admission_releases_on_failed_execution(client,monkeypatch):
    c,_=client;login(c,'owner')
    entered=threading.Event();release=threading.Event()
    def blocked(*args,**kwargs):
        entered.set();release.wait(5);raise RuntimeError('controlled no-model failure')
    monkeypatch.setattr('researchclaw_api.main.ResearchClawApp',blocked)
    first=c.post('/api/v1/chat',json={'message':'test only'})
    assert first.status_code==202 and entered.wait(5)
    assert c.post('/api/v1/chat',json={'message':'over capacity'}).status_code==429
    release.set()
    for _ in range(100):
        if c.get('/api/v1/health').json()['local_admission']['pending']==0:break
        time.sleep(.02)
    assert c.get('/api/v1/health').json()['local_admission']['pending']==0
    assert c.post('/api/v1/chat',json={'message':'slot returned'}).status_code==202
