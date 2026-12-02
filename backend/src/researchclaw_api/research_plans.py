"""Authenticated portable research plans; artifacts remain in each user's project."""
import re,uuid,hmac,hashlib
from typing import Literal
from fastapi import Depends,HTTPException
from pydantic import BaseModel,Field,ConfigDict
from researchclaw.experiments.research_plan import ResearchPlan,PlanConflict
from researchclaw.core.artifacts import canonical_hash

class NewPlan(BaseModel):
    model_config=ConfigDict(extra='forbid')
    project_id:str=Field(default='default',pattern=r'^[a-zA-Z0-9_-]{1,64}$')
    goal:str=Field(min_length=1,max_length=16000)
    steps:list[dict]
    success_criteria:dict
    experience_scope:str|None=Field(default=None,max_length=500)
    limits:dict=Field(default_factory=lambda:dict(max_iterations=6,max_operations=48,max_consecutive_failures=2))
    structured_reviews:Literal[True]=True

class PlanAction(BaseModel):
    model_config=ConfigDict(extra='forbid')
    project_id:str=Field(default='default',pattern=r'^[a-zA-Z0-9_-]{1,64}$')
    expected_version:int=Field(ge=1)
    action:str
    payload:dict

def register_plan_routes(app,current_user,project,signing_key):
    def ledger(owner,identity,pid):
        if not re.fullmatch('[a-f0-9]{32}',identity):raise HTTPException(404,'Unknown plan')
        return ResearchPlan(project(owner,pid)/'research-plans'/identity)

    @app.get('/api/v1/research-review-schema')
    def review_schema(owner=Depends(current_user)):
        from researchclaw.experiments.scientific_review import ScientificReview
        return ScientificReview.model_json_schema()

    @app.get('/api/v1/research-plans/{identity}/training-snapshot')
    def training_snapshot(identity:str,project_id:str='default',owner=Depends(current_user)):
        from researchclaw.experiments.scientific_review import training_records
        try:
            state=ledger(owner,identity,project_id).read();sft=[];dpo=[];excluded=[];blocked=set()
            root=project(owner,project_id)/'research-plans'
            for sibling in root.glob('*/plan.json'):
                prior=ResearchPlan(sibling.parent).read()
                for iteration in prior['iterations']:
                    packet=iteration.get('review_packet',{})
                    if packet.get('split') in ('regression','confirmation','holdout') or packet.get('contains_exposed_holdout'):
                        blocked.update(e.get('sha256') for e in packet.get('evidence',[]) if e.get('sha256'))
            for row in state['iterations']:
                if not row.get('review_decision'):continue
                decision=row['review_decision'];packet=row['review_packet']
                result=training_records(packet,row['structured_review']['content'],decision['content'],decision=decision['action'],provenance=decision['kind'],family=packet.get('family',project_id),blocked_hashes=blocked)
                sft.extend(result['sft']);dpo.extend(result['dpo'])
                if result['excluded']:excluded.append(result['excluded'])
            return dict(sft=sft,dpo=dpo,excluded=excluded,auto_deploy=False)
        except FileNotFoundError:raise HTTPException(404,'Unknown plan')

    @app.post('/api/v1/research-plans',status_code=201)
    def create(body:NewPlan,owner=Depends(current_user)):
        identity=uuid.uuid4().hex
        try:
            candidates=[]
            if body.experience_scope:
                from researchclaw.experiments.corpus_assessment import retrieve_experiences
                root=project(owner,body.project_id)/'research-plans'
                prior=[ResearchPlan(p.parent).read() for p in root.glob('*/plan.json') if re.fullmatch('[a-f0-9]{32}',p.parent.name)]
                candidates=retrieve_experiences(prior,scope=body.experience_scope)
            return ledger(owner,identity,body.project_id).create(body.goal,body.steps,owner=owner,project=body.project_id,success_criteria=body.success_criteria,experience_candidates=candidates,limits=body.limits,structured_reviews=body.structured_reviews)
        except ValueError as e:raise HTTPException(422,str(e))

    @app.get('/api/v1/research-plans/{identity}')
    def get(identity:str,project_id:str='default',owner=Depends(current_user)):
        try:return ledger(owner,identity,project_id).read()
        except FileNotFoundError:raise HTTPException(404,'Unknown plan')

    @app.get('/api/v1/research-plans')
    def listing(project_id:str='default',owner=Depends(current_user)):
        root=project(owner,project_id)/'research-plans'
        rows=[]
        for path in sorted(root.glob('*/plan.json')):
            if re.fullmatch('[a-f0-9]{32}',path.parent.name):
                state=ResearchPlan(path.parent).read()
                rows.append({key:state[key] for key in ('id','goal','version','status','parent_goal_complete')})
        return rows

    @app.post('/api/v1/research-plans/{identity}')
    def act(identity:str,body:PlanAction,owner=Depends(current_user)):
        payload=dict(body.payload)
        if body.action in ('result','step_result','confirmation','settle_operation','literature_result','host_packet_update'):
            proof=payload.pop('host_proof','')
            digest=canonical_hash(dict(domain='research-plan-action-v2',action=body.action,owner=owner,project=body.project_id,plan=identity,version=body.expected_version,payload=payload))
            expected=hmac.new(signing_key.encode(),digest.encode(),hashlib.sha256).hexdigest()
            if not isinstance(proof,str) or not hmac.compare_digest(proof,expected):raise HTTPException(403,'Independent host evaluator proof required; user text cannot promote scientific validity')
        if body.action in ('review','review_submit','review_decision','approve_execution'):payload['reviewer_actor']=owner
        try:return ledger(owner,identity,body.project_id).apply(body.expected_version,body.action,payload)
        except FileNotFoundError:raise HTTPException(404,'Unknown plan')
        except PlanConflict as e:raise HTTPException(409,str(e))
        except (ValueError,KeyError,IndexError) as e:raise HTTPException(422,str(e))
