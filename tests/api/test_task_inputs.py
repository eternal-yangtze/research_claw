"""Changes are previewed, versioned, scoped and adopted explicitly."""
from concurrent.futures import ThreadPoolExecutor

from fastapi import HTTPException
import pytest

from .test_research_tasks import client, create, change
from researchclaw_api.task_inputs import task_context


def document(client, text='old constraints'):
    r=client.post('/api/v1/research-context/upload',params={'filename':'idea.md','suffix':'md'},content=text.encode())
    assert r.status_code==201,r.text
    return r.json()['id']


def profile(client, content='CPU only'):
    r=client.post('/api/v1/research-profile',json={'category':'constraint','key':'resources','content':content,'explicit':True})
    assert r.status_code==201,r.text
    return r.json()['id']


def preview(client,task,docs=None,profiles=None,correction='',key='preview'):
    return client.post(f"/api/v1/research-tasks/{task['id']}/inputs/preview",json={
        'request_id':key,'expected_version':task['version'],'document_ids':docs or [],'profile_ids':profiles or [],'correction':correction})


def apply(client,task,proposal,key='apply'):
    return client.post(f"/api/v1/research-tasks/{task['id']}/inputs/apply",json={
        'request_id':key,'expected_version':task['version'],'proposal_id':proposal['id']})


def get(client, task):
    return client.get('/api/v1/research-tasks/'+task['id']).json()


def test_preview_does_not_mutate_and_confirm_replaces_inputs(client):
    task,_=create(client); task=change(client,task,'confirm').json()
    doc=document(client);pid=profile(client)
    p=preview(client,task,[doc],[pid],'epsilon=0.01').json()
    assert get(client,task)['state']=='ready'
    assert p['before']['documents']==[] and p['changed']
    updated=apply(client,task,p).json()
    assert updated['state']=='awaiting_confirmation'
    assert updated['inputs']['documents'][0]['id']==doc
    assert updated['inputs']['profiles'][0]['content']=='CPU only'
    assert apply(client,task,p).json()==updated
    approved=change(client,updated,'confirm',key='reconfirm').json()
    actual=task_context(client.app.state.store,task['id'],'alice','default',task['session_id'],approved['version'])
    assert actual['inputs']['correction']=='epsilon=0.01'


def test_correction_keeps_old_artifact_and_does_not_touch_other_task(client):
    first,_=create(client);other,_=create(client,key='other')
    old=document(client);new=document(client,'corrected constraints')
    first=apply(client,first,preview(client,first,[old]).json()).json()
    first=apply(client,first,preview(client,first,[new],correction='replace old',key='preview2').json(),key='apply2').json()
    detail=get(client,first)
    assert detail['timeline'][1]['snapshot']['inputs']['documents'][0]['id']==old
    assert detail['inputs']['documents'][0]['id']==new
    assert get(client,other)['version']==1
    assert len(client.get('/api/v1/research-context/documents').json())==2


def test_stale_preview_rejected_and_noop_preserves_approval(client):
    task,_=create(client);task=change(client,task,'confirm').json()
    p=preview(client,task).json()
    assert not p['changed']
    assert apply(client,task,p).json()['version']==task['version']
    pending=preview(client,task,correction='new',key='new-preview').json()
    paused=change(client,task,'pause').json()
    assert apply(client,task,pending,key='stale-apply').status_code==409
    with pytest.raises(HTTPException) as error:
        task_context(client.app.state.store,task['id'],'alice','default',task['session_id'],paused['version'])
    assert error.value.status_code==409


def test_memory_disable_invalidates_only_dependents_and_blocks_stale_context(client):
    task,_=create(client);other,_=create(client,key='other')
    pid=profile(client)
    task=apply(client,task,preview(client,task,profiles=[pid]).json()).json()
    ready=change(client,task,'confirm').json()
    assert client.post(f'/api/v1/research-profile/{pid}',json={'action':'delete'}).status_code==200
    invalid=get(client,task)
    assert invalid['state']=='awaiting_confirmation' and invalid['input_warning']
    assert get(client,other)['version']==1
    assert change(client,invalid,'confirm',key='invalid-confirm').status_code==409
    assert client.get(f'/api/v1/research-profile/{pid}/impact').json()['affected_tasks'][0]['id']==task['id']
    client.post(f'/api/v1/research-profile/{pid}',json={'action':'delete'})
    assert get(client,task)['version']==invalid['version']
    assert preview(client,invalid,profiles=[pid],key='bad-selection').status_code==409
    assert client.get('/api/v1/research-profile',params={'include_proposed':False}).json()==[]
    assert client.get('/api/v1/research-profile',params={'history':True}).json()[0]['status']=='deleted'
    with pytest.raises(HTTPException):
        task_context(client.app.state.store,task['id'],'alice','default',task['session_id'],ready['version'])
    # Explicitly removing retired memory clears the warning, never auto-confirms.
    cleared=apply(client,invalid,preview(client,invalid,key='clear').json(),key='clear-apply').json()
    assert not cleared['input_warning'] and cleared['state']=='awaiting_confirmation'


def test_profile_revision_conflicts_and_versions_do_not_restart(client):
    pid=profile(client)
    revised=client.post(f'/api/v1/research-profile/{pid}/revise',json={'content':'GPU allowed'})
    assert revised.status_code==200
    assert client.post(f'/api/v1/research-profile/{pid}/revise',json={'content':'stale tab'}).status_code==409
    current=revised.json()['id']
    client.post(f'/api/v1/research-profile/{current}',json={'action':'delete'})
    third=profile(client,'CPU again')
    assert next(p for p in client.get('/api/v1/research-profile').json() if p['id']==third)['version']==3


def test_concurrent_upload_deduplicates_and_input_request_mismatch_rejected(client):
    with ThreadPoolExecutor(2) as pool:
        ids=list(pool.map(lambda _:document(client,'identical upload'),range(2)))
    assert len(set(ids))==1
    task,_=create(client)
    assert preview(client,task,[ids[0]]).status_code==200
    assert preview(client,task,correction='different payload').status_code==409
    assert preview(client,task,['not-owned'],key='unknown').status_code==404


def test_chat_task_binding_rejects_unapproved_and_other_session_without_model_calls(client):
    task,_=create(client)
    r=client.post('/api/v1/chat',json={'session_id':task['session_id'],'message':'discuss','task_id':task['id'],'task_version':1})
    assert r.status_code==409
    ready=change(client,task,'confirm').json()
    other,_=create(client,key='other')
    r=client.post('/api/v1/chat',json={'session_id':other['session_id'],'message':'discuss','task_id':task['id'],'task_version':ready['version']})
    assert r.status_code==404
    with client.app.state.store.connect() as db:
        assert db.execute('SELECT count(*) FROM runs').fetchone()[0]==0


def test_actual_context_and_tools_use_only_adopted_inputs(tmp_path,monkeypatch):
    import json
    import time
    from fastapi.testclient import TestClient
    from researchclaw_api.main import create_app
    from researchclaw_api.conversation_tools import register_conversation_tools
    from researchclaw.harness.runtime import ModelTurn, ToolRegistry
    from .auth import login_account
    monkeypatch.setenv('RESEARCHCLAW_REDIS_URL','')
    observed=[]
    class Model:
        def complete(self,messages,tools,max_tokens):
            observed.append(json.dumps(messages,ensure_ascii=False))
            return ModelTurn('ok')
    with TestClient(create_app(workspace=tmp_path/'runtime',model_factory=Model,password='test',secret='s'*40)) as c:
        login_account(c)
        task,_=create(c)
        old=document(c,'old document TOKEN_OLD');new=document(c,'new document TOKEN_NEW')
        pid=profile(c,'ADOPTED_CPU')
        c.post('/api/v1/research-profile',json={'category':'constraint','key':'unrelated','content':'UNADOPTED_PRIVATE','explicit':True})
        task=apply(c,task,preview(c,task,[new],[pid],'CORRECTION_MAX_ERROR_001').json()).json()
        task=change(c,task,'confirm').json()
        from .test_task_gates import gate
        task=gate(c,task,'G2',details=dict(nearest_work='GATE_CONTEXT_PRIOR_WORK_731',atomic_claims='待证实主张',candidate_differences='待验证差异',unknowns='尚缺真实实验')).json()
        registry=ToolRegistry()
        register_conversation_tools(registry,c.app.state.store,task['session_id'],'alice','default','agent',task_inputs=task['inputs'])
        assert [p['id'] for p in registry.get('read_research_profile').handler()]==[pid]
        assert all(r['document_id']==new for r in registry.get('search_research_context').handler('TOKEN',20))
        with pytest.raises(ValueError):registry.get('search_research_context').handler('TOKEN',8,old)
        response=c.post('/api/v1/chat',json={'session_id':task['session_id'],'message':'Clarify the goal without external tools','task_id':task['id'],'task_version':task['version']})
        assert response.status_code==202,response.text
        for _ in range(400):
            if c.get('/api/v1/runs/'+response.json()['run_id']).json()['status']!='running':break
            time.sleep(.02)
        assert observed
        assert any('CORRECTION_MAX_ERROR_001' in message for message in observed)
        assert any('GATE_CONTEXT_PRIOR_WORK_731' in message for message in observed)
        assert all('UNADOPTED_PRIVATE' not in message for message in observed)
        snapshots=get(c,task)['context_snapshots']
        assert snapshots and snapshots[0]['task']['version']==task['version']
        assert snapshots[0]['task']['gates']['G2']['confirmed_version'] is None
        assert [p['id'] for p in snapshots[0]['adopted_profiles']]==[pid]


@pytest.mark.parametrize('changed',[False,True])
def test_task_recovery_preserves_binding_and_rejects_changed_goal(tmp_path,monkeypatch,changed):
    from fastapi.testclient import TestClient
    from researchclaw_api.main import create_app
    from .auth import login_account
    from .test_agent_recovery import InterruptedModel, settled
    monkeypatch.setenv('RESEARCHCLAW_REDIS_URL','')
    model=InterruptedModel()
    with TestClient(create_app(workspace=tmp_path/'recovery',model_factory=lambda:model,password='test',secret='s'*40)) as c:
        login_account(c)
        task,_=create(c);task=change(c,task,'confirm').json()
        admitted=c.post('/api/v1/chat',json={'session_id':task['session_id'],'message':'Clarify a draft scope','task_id':task['id'],'task_version':task['version']}).json()
        assert settled(c,admitted['run_id'])['status']=='failed'
        if changed:change(c,task,'pause')
        recovery=c.post('/api/v1/runs/'+admitted['run_id']+'/recover')
        assert recovery.status_code==(409 if changed else 202),recovery.text
        if not changed:
            assert settled(c,admitted['run_id'])['status']=='completed'
            assert get(c,task)['context_snapshots'][0]['task']['id']==task['id']
