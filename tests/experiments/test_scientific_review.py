import copy
import pytest
from researchclaw.core.artifacts import canonical_hash
from researchclaw.experiments.scientific_review import host_assessment,validate_review,training_records
from researchclaw.experiments.research_plan import ResearchPlan,PlanConflict
from researchclaw.experiments.review_harness import ReviewHarness

def packet():
    return dict(scope='static sum',split='train',contains_exposed_holdout=False,
        idea_validation=dict(passed=True,evidence_id='oracle',checked_source_sha256='b'*64),
        evidence=[dict(id='oracle',sha256='a'*64)],correctness_passed=True,fair_comparison=True,
        trials=[dict(id='c',role='idea',executed=True,source_sha256='b'*64,evaluation_evidence_id='oracle'),
                dict(id='b',role='baseline',executed=True,source_sha256='c'*64,evaluation_evidence_id='oracle')],
        comparisons=[dict(dataset='d1',candidate_trial='c',baseline_trial='b',metric='p95',unit='ns',lower_is_better=True,candidate_value=102,baseline_value=100)],
        frozen_gate=dict(primary_ratio=.95,approach_ratio=1.25,required_baseline_ids=['b'],required_comparisons=[dict(dataset='d1',candidate_trial='c',baseline_trial='b',metric='p95',unit='ns',lower_is_better=True)]),tradeoff_gate_passed=True,
        fresh_confirmation_passed=False,statistical_test_passed=False,replication_passed=False)

def review(p):
    claim=dict(text='Similar query time',evidence_ids=['oracle'],limitation='One machine')
    return dict(schema_version=1,packet_hash=canonical_hash(p),summary='Scoped tradeoff',evidence_summary=[claim],
        result_assessment='approaching',baseline_fairness=[claim],causes=[dict(claim,status='hypothesis',falsification_experiment='Same-kernel ablation')],
        experimental_gaps=[claim],literature=[dict(question='Prior art?',queries=['quantized prefix sums'],local_first=True,comparison_axes=['error bound'],download_if_missing=True)],
        novelty='unknown',novelty_evidence_ids=[],next_revision=dict(idea='Block endpoints',mechanism='Compress block residuals',differs_from_baseline='Lossy within blocks',
        experiment='Frozen paired timing',baselines=['exact prefix'],metrics=['p95','bytes'],ablations=['no quantization'],falsification='No byte reduction',changes_protocol=False,heldout_policy='New family'),
        recommendation='retrieve_first',uncertainty=['No statistical significance'])

def make(tmp_path,p=None,limits=None):
    p=p or packet();plan=ResearchPlan(tmp_path/'plan')
    s=plan.create('g',[dict(id='run',acceptance='oracle')],owner='u',project='p',success_criteria={},structured_reviews=True,limits=limits)
    s=plan.apply(s['version'],'begin',dict(contract={'review_gate':p['frozen_gate']}))
    s=plan.apply(s['version'],'result',dict(contract_hash=s['iterations'][-1]['contract_hash'],result={'valid':True,'target_met':False},review_packet=p,artifacts=['oracle']))
    return plan,s,p

def test_baseline_only_and_missing_oracle_never_count_as_idea():
    p=packet();p['trials']=p['trials'][1:]
    assert host_assessment(p)['level']=='invalid'
    p=packet();p['trials'][0]['executed']=False
    assert not host_assessment(p)['can_stop']
    p=packet();p['trials'][0]['evaluation_evidence_id']='invented'
    assert host_assessment(p)['level']=='invalid'

def test_confirmation_dispatch_has_own_budget_and_requires_current_acceptance(tmp_path):
    plan,s,p=make(tmp_path)
    with pytest.raises(PlanConflict):
        plan.apply(s['version'],'reserve_operation',dict(id='confirmation',kind='confirmation',request_hash='f'*64))
    r=review(p)
    s=plan.apply(s['version'],'review_submit',dict(kind='llm_delegate',review=r))
    s=plan.apply(s['version'],'review_decision',dict(review_hash=canonical_hash(r),action='accept',kind='llm_delegate',delegation_authorized=True))
    s=plan.apply(s['version'],'reserve_operation',dict(id='confirmation',kind='confirmation',request_hash='f'*64))
    s=plan.apply(s['version'],'settle_operation',dict(id='confirmation',receipt_hash='a'*64))
    with pytest.raises(PlanConflict):
        plan.apply(s['version'],'reserve_operation',dict(id='confirmation-again',kind='confirmation',request_hash='d'*64))

def test_core_micro_review_is_proposal_only_cached_and_result_bound(tmp_path):
    plan,s,p=make(tmp_path);harness=ReviewHarness(plan,tmp_path/'operations');calls=[]
    def model(request):
        calls.append(request)
        return dict(evidence_packet_hash=canonical_hash(p),diagnosis='Observed query overhead',evidence_ids=['oracle'],changed_axes=['endpoint_decode'],change='Inline two endpoint reads',expected_effect='Lower dispatch cost',falsifier='No p95 decrease',keep_protocol=True,decision='iterate')
    proposal=harness.micro_review(model)
    assert proposal['keep_protocol'] and plan.read()['status']=='review_required'
    assert harness.micro_review(lambda q:pytest.fail('Repeated paid call'))==proposal
    assert len(calls)==1 and len(plan.read()['iterations'])==1
    s=plan.read();plan.apply(s['version'],'pause',{})
    with pytest.raises(ValueError):harness.micro_review(model)

def test_budget_can_tighten_but_never_expand_or_hide_consumption(tmp_path):
    plan,s,p=make(tmp_path)
    limits=dict(max_iterations=2,max_operations=10,max_consecutive_failures=1)
    s=plan.apply(s['version'],'tighten_limits',dict(limits=limits))
    with pytest.raises(PlanConflict):
        plan.apply(s['version'],'tighten_limits',dict(limits=dict(limits,max_iterations=3)))

def test_late_micro_review_keeps_receipt_but_does_not_publish_after_pause(tmp_path):
    plan,s,p=make(tmp_path);harness=ReviewHarness(plan,tmp_path/'operations')
    def model(request):
        harness.action('pause',{})
        return dict(evidence_packet_hash=canonical_hash(p),diagnosis='Decode cost',evidence_ids=['oracle'],changed_axes=['endpoint_decode'],change='Inline decode',expected_effect='Lower dispatch',falsifier='No speed gain',keep_protocol=True,decision='iterate')
    with pytest.raises(ValueError,match='stopped or stale'):harness.micro_review(model)
    assert plan.read()['status']=='paused'
    assert plan.read()['operations'][0]['status']=='settled'
    assert not list((tmp_path/'operations').glob('micro-for-user-*.json'))

def test_strong_claim_requires_confirmation_stats_replication_and_no_novelty_promotion():
    p=packet();p['comparisons'][0]['candidate_value']=80
    assert host_assessment(p)['level']=='approaching'
    p.update(fresh_confirmation_passed=True,statistical_test_passed=True,replication_passed=True)
    assert host_assessment(p)['level']=='approaching' # Booleans are not statistics.
    p['frozen_gate']['statistical_spec']=dict(method='paired_process_bootstrap',confidence=.95,resamples=1000)
    p['comparisons'][0]['paired_process_ratios']=[.8]*10
    p['evaluation_protocol_hash']='protocol';p['replication_evidence_id']='replication'
    p['evidence'].append(dict(id='replication',kind='replication',protocol_hash='protocol',independent_run=True))
    h=host_assessment(p);assert h['level']=='strong_breakthrough' and h['can_stop'] and not h['novelty_established']
    p['correctness_passed']=False
    assert host_assessment(p)['level']=='invalid'

def test_unknown_citation_stale_packet_and_hallucinated_fields_rejected():
    p=packet();r=review(p);r['evidence_summary'][0]['evidence_ids']=['invented']
    with pytest.raises(ValueError):validate_review(r,p)
    r=review(p);r['packet_hash']='0'*64
    with pytest.raises(ValueError):validate_review(r,p)
    r=review(p);r['automatic_success']=True
    with pytest.raises(ValueError):validate_review(r,p)

def test_user_edit_is_versioned_bound_to_dispatch_and_training_pair(tmp_path):
    plan,s,p=make(tmp_path);r=review(p)
    s=plan.apply(s['version'],'review_submit',dict(kind='llm_delegate',review=r))
    with pytest.raises(PlanConflict):plan.apply(s['version'],'begin',dict(contract={}))
    edited=copy.deepcopy(r);edited['next_revision']['idea']='User refined blocks'
    with pytest.raises(PlanConflict):plan.apply(s['version'],'review_decision',dict(review_hash='wrong',action='edit',kind='human',edited_review=edited))
    s=plan.apply(s['version'],'review_decision',dict(review_hash=canonical_hash(r),action='edit',kind='human',edited_review=edited))
    with pytest.raises(PlanConflict):plan.apply(s['version'],'begin',dict(contract={'review_gate':p['frozen_gate']},approved_revision_hash='wrong'))
    data=training_records(p,r,edited,decision='edit',provenance='human',family='f1')
    assert len(data['dpo'])==1 and data['sft'][0]['metadata']['human_reviewed'] and not data['sft'][0]['metadata']['human_gold']
    assert not training_records(p,r,r,decision='accept',provenance='llm_delegate',family='f1')['dpo']
    p['contains_exposed_holdout']=True;r=review(p)
    assert not training_records(p,r,r,decision='accept',provenance='human',family='a14')['sft']

def test_operation_ceiling_restart_receipt_and_unknown_paid_fence(tmp_path):
    plan,s,p=make(tmp_path,limits=dict(max_iterations=1,max_operations=1,max_consecutive_failures=1))
    harness=ReviewHarness(plan,tmp_path/'ops')
    calls=[]
    assert harness.operation('one','review',{'x':1},lambda q:calls.append(q) or {'answer':2})=={'answer':2}
    assert ReviewHarness(plan,tmp_path/'ops').operation('one','review',{'x':1},lambda q:pytest.fail('replayed'))=={'answer':2}
    with pytest.raises(PlanConflict):harness.operation('two','review',{},lambda q:None)
    assert len(calls)==1 and plan.verify_chain()
    plan2,s,p=make(tmp_path/'other')
    plan2.apply(s['version'],'reserve_operation',dict(id='ambiguous',kind='review',request_hash=canonical_hash({})))
    with pytest.raises(ValueError):ReviewHarness(plan2,tmp_path/'other/ops').operation('ambiguous','review',{},lambda q:pytest.fail('replayed'))

def test_iteration_cap_does_not_reset_on_goal_revision(tmp_path):
    plan,s,p=make(tmp_path,limits=dict(max_iterations=1,max_operations=3,max_consecutive_failures=1))
    with pytest.raises(PlanConflict):plan.apply(s['version'],'revise_goal',dict(goal='different wording'))
    with pytest.raises(PlanConflict):plan.apply(s['version'],'begin',dict(contract={'review_gate':p['frozen_gate']}))

def test_frozen_gate_cannot_be_lowered_after_execution(tmp_path):
    p=packet();plan=ResearchPlan(tmp_path/'plan')
    s=plan.create('g',[dict(id='r',acceptance='oracle')],owner='u',project='p',success_criteria={},structured_reviews=True)
    s=plan.apply(s['version'],'begin',dict(contract={'review_gate':p['frozen_gate']}))
    altered=copy.deepcopy(p);altered['frozen_gate']['approach_ratio']=2
    with pytest.raises(PlanConflict):plan.apply(s['version'],'result',dict(contract_hash=s['iterations'][-1]['contract_hash'],result={'valid':True},review_packet=altered,artifacts=['oracle']))

def test_model_cannot_self_promote_an_approach_to_breakthrough():
    p=packet();r=review(p);r['result_assessment']='strong_breakthrough'
    with pytest.raises(ValueError):validate_review(r,p)

def test_approved_retrieval_reuses_local_and_deduplicates_downloads(tmp_path):
    plan,s,p=make(tmp_path);r=review(p)
    s=plan.apply(s['version'],'review_submit',dict(kind='llm_delegate',review=r))
    s=plan.apply(s['version'],'review_decision',dict(review_hash=canonical_hash(r),action='accept',kind='human'))
    harness=ReviewHarness(plan,tmp_path/'ops');downloads=[]
    local=lambda q:dict(sufficient_evidence=False,papers=[dict(paper_id='plato',doi='d1',local_verified=True)],evidence=[[dict(chunk_id='observed-chunk',text='Observed public paper passage',page=1)]])
    remote=lambda q:dict(papers=[dict(paper_id='plato',doi='d1'),dict(paper_id='new',doi='d2'),dict(paper_id='new',doi='d2')])
    harness.retrieve(local,remote,lambda p:downloads.append(p['paper_id']) or dict(downloaded=True))
    assert downloads==['new']
    harness.retrieve(local,remote,lambda p:pytest.fail('Repeated download'))
    assert len(plan.read()['operations'])==3
    changed=harness.attach_literature()
    assert changed['status']=='review_required'
    row=changed['iterations'][-1]
    assert row['literature_followup_checked'] and len(row['review_history'])==1
    with pytest.raises(ValueError):validate_review(r,row['review_packet'])
    assert row['review_packet']['comparisons']==p['comparisons']

def test_actual_revision_adapter_result_rejects_baseline_only_and_resumes_receipts(tmp_path):
    plan,s,p=make(tmp_path);r=review(p)
    r['recommendation']='iterate'
    s=plan.apply(s['version'],'review_submit',dict(kind='llm_delegate',review=r))
    plan.apply(s['version'],'review_decision',dict(review_hash=canonical_hash(r),action='accept',kind='human'))
    harness=ReviewHarness(plan,tmp_path/'ops');coding_calls=[]
    contract=dict(review_gate=p['frozen_gate'],revision=2,approved_revision=r['next_revision'],evaluation_protocol=dict(baselines=r['next_revision']['baselines'],metrics=r['next_revision']['metrics'],mechanism_hash=canonical_hash(r['next_revision']['mechanism']),evaluator_sha256='e'*64))
    harness.action('approve_execution',dict(contract=contract))
    code=lambda q:coding_calls.append(q) or dict(returncode=0,source_exists=True,source_sha256='d'*64)
    def interrupted(q):raise TimeoutError('Unknown evaluator outcome')
    with pytest.raises(TimeoutError):harness.execute_revision(contract,code,interrupted)
    assert len(coding_calls)==1
    with pytest.raises(ValueError):harness.execute_revision(contract,lambda q:pytest.fail('Paid code replay'),interrupted)
    assert len(coding_calls)==1

def test_missing_registered_comparison_and_relabelled_source_are_invalid():
    p=packet();p['frozen_gate']['required_comparisons'].append(dict(p['frozen_gate']['required_comparisons'][0],dataset='missing'))
    assert host_assessment(p)['level']=='invalid'
    p=packet();p['trials'][0]['source_sha256']=p['trials'][1]['source_sha256']
    assert host_assessment(p)['level']=='invalid'
    p=packet();p['idea_validation']['passed']=False
    assert host_assessment(p)['level']=='invalid'

@pytest.mark.parametrize('stop',['pause','cancel'])
def test_stopped_plan_fences_dispatch_confirmation_and_goal_rewrite(tmp_path,stop):
    plan,s,p=make(tmp_path)
    s=plan.apply(s['version'],stop,{})
    for action,payload in [('dispatch',dict(request_hash='x')),('confirmation',{}),('revise_goal',dict(goal='new'))]:
        with pytest.raises(PlanConflict):plan.apply(s['version'],action,payload)

def test_unknown_iteration_cannot_be_relabelled_and_paid_again(tmp_path):
    plan=ResearchPlan(tmp_path/'legacy')
    s=plan.create('g',[dict(id='r',acceptance='oracle')],owner='u',project='p',success_criteria={})
    s=plan.apply(s['version'],'begin',dict(contract={}))
    s=plan.apply(s['version'],'dispatch',dict(request_hash='unknown'))
    with pytest.raises(PlanConflict):plan.apply(s['version'],'revise_goal',dict(goal='renamed'))

def test_state_commitment_and_completed_step_immutability(tmp_path):
    from researchclaw.core.artifacts import write_json
    plan=ResearchPlan(tmp_path/'steps')
    s=plan.create('g',[dict(id='r',acceptance='oracle')],owner='u',project='p',success_criteria={})
    s=plan.apply(s['version'],'step_result',dict(step_id='r',artifacts=['one']))
    with pytest.raises(PlanConflict):plan.apply(s['version'],'step_result',dict(step_id='r',artifacts=['two']))
    s['limits']['max_iterations']=1000;write_json(plan.path,s)
    with pytest.raises(PlanConflict):plan.read()

def test_coding_requires_review_and_exact_executable_contract(tmp_path):
    plan,s,p=make(tmp_path);r=review(p);r['recommendation']='iterate'
    with pytest.raises(PlanConflict):plan.apply(s['version'],'reserve_operation',dict(id='illegal-code',kind='coding',request_hash='x'))
    s=plan.apply(s['version'],'review_submit',dict(kind='llm_delegate',review=r))
    s=plan.apply(s['version'],'review_decision',dict(review_hash=canonical_hash(r),action='accept',kind='human'))
    contract=dict(review_gate=p['frozen_gate'],approved_revision=r['next_revision'])
    with pytest.raises(PlanConflict):plan.apply(s['version'],'begin',dict(contract=contract,approved_revision_hash=canonical_hash(r['next_revision'])))
    with pytest.raises(PlanConflict):plan.apply(s['version'],'approve_execution',dict(contract=contract))

def test_failed_or_stale_coding_is_never_sent_to_evaluator(tmp_path):
    plan,s,p=make(tmp_path);r=review(p);r['recommendation']='iterate'
    s=plan.apply(s['version'],'review_submit',dict(kind='llm_delegate',review=r))
    plan.apply(s['version'],'review_decision',dict(review_hash=canonical_hash(r),action='accept',kind='human'))
    harness=ReviewHarness(plan,tmp_path/'ops')
    protocol=dict(baselines=r['next_revision']['baselines'],metrics=r['next_revision']['metrics'],mechanism_hash=canonical_hash(r['next_revision']['mechanism']),evaluator_sha256='e'*64)
    contract=dict(review_gate=p['frozen_gate'],approved_revision=r['next_revision'],evaluation_protocol=protocol)
    harness.action('approve_execution',dict(contract=contract))
    result=harness.execute_revision(contract,lambda q:dict(returncode=1,source_exists=True,source_sha256='b'*64),lambda q:pytest.fail('Stale candidate evaluated'))
    assert result['status']=='review_required' and result['iterations'][-1]['host_assessment']['level']=='invalid'

def test_data_identity_ignores_dataset_label_and_numeric_type():
    from researchclaw.experiments.scientific_review import dataset_fingerprints
    p=dict(datasets=[dict(id='old',values=[1,2,0])]);q=dict(datasets=[dict(id='renamed',values=[1.0,2.0,-0.0])])
    assert dataset_fingerprints(p)==dataset_fingerprints(q)

def test_known_exposed_evidence_cannot_be_relabelled_as_train():
    p=packet();r=review(p)
    data=training_records(p,r,r,decision='accept',provenance='human',family='renamed',blocked_hashes={'a'*64})
    assert not data['sft'] and 'exposed' in data['excluded']

def test_confirmation_binds_data_content_protocol_baselines_and_scope(tmp_path):
    p=packet();p.update(dataset_ids=['d1'],datasets=[dict(id='d1',values=[1,2,3])]);p['comparisons'][0]['candidate_value']=80
    expected=copy.deepcopy(p['frozen_gate']['required_comparisons'][0]);expected['dataset']='d2'
    p['frozen_gate']['required_comparisons_by_split']={'confirmation':[expected]}
    protocol=dict(metric='p95',unit='ns',evaluator_sha256='e'*64);p['evaluation_protocol_hash']=canonical_hash(protocol)
    plan=ResearchPlan(tmp_path/'confirm')
    s=plan.create('g',[dict(id='r',acceptance='oracle')],owner='u',project='p',success_criteria={},structured_reviews=True)
    contract=dict(review_gate=p['frozen_gate'],evaluation_protocol=protocol)
    s=plan.apply(s['version'],'begin',dict(contract=contract));digest=s['iterations'][-1]['contract_hash']
    s=plan.apply(s['version'],'result',dict(contract_hash=digest,result=dict(valid=True,target_met=True),review_packet=p,artifacts=['development']))
    r=review(p);s=plan.apply(s['version'],'review_submit',dict(kind='llm_delegate',review=r))
    s=plan.apply(s['version'],'review_decision',dict(review_hash=canonical_hash(r),action='accept',kind='human'))
    q=copy.deepcopy(p);q.update(split='confirmation',dataset_ids=['d2'],fresh_confirmation_passed=True)
    q['datasets'][0]['id']='d2';q['comparisons'][0]['dataset']='d2'
    payload=dict(contract_hash=digest,result=dict(valid=True,target_met=True),review_packet=q,artifacts=['confirmation'])
    with pytest.raises(PlanConflict):plan.apply(s['version'],'confirmation',payload) # Renamed same samples.
    q['datasets'][0]['values']=[4,5,6]
    q['evaluation_protocol_hash']='changed'
    with pytest.raises(PlanConflict):plan.apply(s['version'],'confirmation',payload)
    q['evaluation_protocol_hash']=canonical_hash(protocol);q['trials'][1]['source_sha256']='x'*64
    with pytest.raises(PlanConflict):plan.apply(s['version'],'confirmation',payload)
    q['trials'][1]['source_sha256']='c'*64
    final=plan.apply(s['version'],'confirmation',payload)
    assert final['stop_signal']['can_stop'] and final['status']=='stop_eligible'

def test_baseline_only_evaluator_through_full_revision_never_becomes_success(tmp_path):
    plan,s,p=make(tmp_path);r=review(p);r['recommendation']='iterate'
    s=plan.apply(s['version'],'review_submit',dict(kind='llm_delegate',review=r))
    plan.apply(s['version'],'review_decision',dict(review_hash=canonical_hash(r),action='accept',kind='human'))
    harness=ReviewHarness(plan,tmp_path/'ops')
    contract=dict(review_gate=p['frozen_gate'],approved_revision=r['next_revision'],evaluation_protocol=dict(baselines=r['next_revision']['baselines'],metrics=r['next_revision']['metrics'],mechanism_hash=canonical_hash(r['next_revision']['mechanism']),evaluator_sha256='e'*64))
    harness.action('approve_execution',dict(contract=contract))
    bad=copy.deepcopy(p);bad['trials']=bad['trials'][1:]
    result=harness.execute_revision(contract,lambda q:dict(returncode=0,source_exists=True,source_sha256='d'*64),
        lambda q:dict(result=dict(valid=True,target_met=True),review_packet=bad,artifacts=['actual-baseline-only']))
    row=result['iterations'][-1]
    assert row['reported_result']['valid'] and not row['result']['valid']
    assert row['host_assessment']['level']=='invalid' and 'stop_signal' not in result
