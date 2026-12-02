import pytest
from researchclaw.experiments.research_plan import ResearchPlan,PlanConflict

def make(tmp_path):
    plan=ResearchPlan(tmp_path/'portable')
    state=plan.create('epsilon query',[dict(id='evidence',depends_on=[],acceptance='verified citations'),dict(id='run',depends_on=['evidence'],acceptance='independent oracle')],owner='u',project='p',success_criteria={'metric':'p95'})
    return plan,state

def test_restart_unknown_dispatch_never_replayed(tmp_path):
    plan,s=make(tmp_path);s=plan.apply(s['version'],'begin',{'contract':{'epsilon':1}})
    s=plan.apply(s['version'],'dispatch',{'request_hash':'hash'})
    restored=ResearchPlan(plan.root)
    with pytest.raises(PlanConflict):restored.apply(s['version'],'dispatch',{'request_hash':'hash'})
    with pytest.raises(PlanConflict):restored.apply(s['version'],'begin',{'contract':{'epsilon':1}})
    assert restored.verify_chain()

def test_review_revision_reexperiment_and_scoped_learning(tmp_path):
    plan,s=make(tmp_path)
    s=plan.apply(s['version'],'begin',{'contract':{'epsilon':1}})
    s=plan.apply(s['version'],'result',dict(contract_hash=s['iterations'][-1]['contract_hash'],result={'valid':True,'target_met':False},artifacts=['sha:1']))
    version=s['version']
    s=plan.apply(version,'review',dict(kind='llm_delegate',delegation_authorized=True,verdict='accept',evidence=['sha:1'],revision='segment prefix'))
    with pytest.raises(PlanConflict):plan.apply(version,'begin',{'contract':{}})
    with pytest.raises(PlanConflict):plan.apply(s['version'],'learn',dict(scope='x',evidence=['x']))
    s=plan.apply(s['version'],'begin',{'contract':{'epsilon':1,'revision':2}})
    s=plan.apply(s['version'],'result',dict(contract_hash=s['iterations'][-1]['contract_hash'],result={'valid':True,'target_met':True},artifacts=['sha:2']))
    assert s['status']=='stop_eligible' and not s['parent_goal_complete']
    with pytest.raises(PlanConflict):plan.apply(s['version'],'begin',{'contract':{}})
    s=plan.apply(s['version'],'learn',dict(scope='static sum only',evidence=['sha:2'],rule='index full segments'))
    assert not s['experiences'][-1]['human_gold'] and plan.verify_chain()

def test_dag_and_stale_contract_rejected(tmp_path):
    with pytest.raises(ValueError):ResearchPlan.validate_steps([dict(id='a',depends_on=['b'],acceptance='x')])
    plan,s=make(tmp_path);s=plan.apply(s['version'],'begin',{'contract':{'epsilon':1}})
    with pytest.raises(PlanConflict):plan.apply(s['version'],'result',dict(contract_hash='wrong',result={},artifacts=['x']))

def test_approach_requires_frozen_contract_and_independent_confirmation(tmp_path):
    plan,s=make(tmp_path)
    s=plan.apply(s['version'],'begin',{'contract':{'approach':'latency <=1.25x and bytes <=0.8x'}})
    digest=s['iterations'][-1]['contract_hash']
    report={'valid':True,'target_met':False,'approach_target_met':True}
    s=plan.apply(s['version'],'result',dict(contract_hash=digest,result=report,artifacts=['development']))
    assert s['status']=='stop_eligible' and 'stop_signal' not in s
    s=plan.apply(s['version'],'confirmation',dict(contract_hash=digest,result=report,artifacts=['new-unseen-data']))
    assert s['stop_signal']['can_stop'] and not s['parent_goal_complete']
    with pytest.raises(PlanConflict):plan.apply(s['version'],'confirmation',dict(contract_hash=digest,result=report,artifacts=['replacement']))

def test_failed_confirmation_revokes_stop_eligibility(tmp_path):
    plan,s=make(tmp_path);s=plan.apply(s['version'],'begin',{'contract':{}})
    digest=s['iterations'][-1]['contract_hash']
    s=plan.apply(s['version'],'result',dict(contract_hash=digest,result={'valid':True,'target_met':False,'approach_target_met':True},artifacts=['dev']))
    assert s['status']=='reflection_required' # No predeclared approach target.
    s=plan.apply(s['version'],'confirmation',dict(contract_hash=digest,result={'valid':False,'target_met':True},artifacts=['confirmation']))
    assert not s['stop_signal']['can_stop'] and s['status']=='reflection_required'

def test_dependency_outputs_pause_resume_and_idea_change_fence_late_result(tmp_path):
    plan=ResearchPlan(tmp_path/'dependency')
    s=plan.create('g',[dict(id='data',depends_on=[],acceptance='hash'),dict(id='run',kind='experiment',depends_on=['data'],acceptance='oracle')],owner='u',project='p',success_criteria={})
    with pytest.raises(PlanConflict):plan.apply(s['version'],'begin',{'contract':{}})
    s=plan.apply(s['version'],'step_result',dict(step_id='data',dependency_hashes={},artifacts=['sha']))
    s=plan.apply(s['version'],'begin',{'contract':{'epsilon':1}})
    s=plan.apply(s['version'],'pause',{});s=plan.apply(s['version'],'resume',{})
    assert s['status']=='running'
    old=s['iterations'][-1]['contract_hash']
    s=plan.apply(s['version'],'revise_goal',dict(goal='new epsilon'))
    assert all(step['status']=='pending' for step in s['steps'])
    with pytest.raises(PlanConflict):plan.apply(s['version'],'result',dict(contract_hash=old,result={'valid':True,'target_met':True},artifacts=['late']))
