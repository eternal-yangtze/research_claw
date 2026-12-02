import hmac,hashlib
from researchclaw.core.artifacts import canonical_hash
from .test_research_tasks import client
from .auth import login_account

def test_scoped_plan_restart_stale_review_and_evaluator_proof(client):
    from tests.experiments.test_scientific_review import packet,review
    evidence=packet()
    r=client.post('/api/v1/research-plans',json=dict(goal='bound query error',steps=[dict(id='run',acceptance='oracle',depends_on=[])],success_criteria={'p95':'baseline'}))
    assert r.status_code==201,r.text
    state=r.json();identity=state['id'];url='/api/v1/research-plans/'+identity
    def act(action,payload,version=None):return client.post(url,json=dict(expected_version=version or state['version'],action=action,payload=payload))
    state=act('begin',{'contract':{'epsilon':1,'review_gate':evidence['frozen_gate']}}).json()
    payload=dict(contract_hash=state['iterations'][-1]['contract_hash'],result={'valid':True,'target_met':False},artifacts=['host-sha'],review_packet=evidence)
    assert act('result',payload).status_code==403
    digest=canonical_hash(dict(domain='research-plan-action-v2',action='result',owner=state['owner'],project='default',plan=identity,version=state['version'],payload=payload))
    payload['host_proof']=hmac.new(('s'*40).encode(),digest.encode(),hashlib.sha256).hexdigest()
    state=act('result',payload).json();assert state['status']=='review_required'
    assert client.get(url).json()==state
    prior=state['version']
    state=act('review_submit',dict(kind='llm_delegate',review=review(evidence))).json()
    assert state['status']=='review_awaiting_user'
    assert act('begin',{'contract':{'epsilon':2}},prior).status_code==409
    assert client.get('/api/v1/research-plans').json()[0]['id']==identity
    login_account(client,'otherplanowner')
    assert client.get(url).status_code==404
    assert client.get('/api/v1/research-plans').json()==[]

def test_new_api_plans_cannot_disable_review_or_choose_unbounded_limits(client):
    body=dict(goal='g',steps=[dict(id='r',acceptance='oracle')],success_criteria={})
    assert client.post('/api/v1/research-plans',json=dict(body,structured_reviews=False)).status_code==422
    assert client.post('/api/v1/research-plans',json=dict(body,limits=dict(max_iterations=0,max_operations=100000,max_consecutive_failures=0))).status_code==422
    assert client.get('/api/v1/research-review-schema').status_code==200
