"""Versioned local plan/reflection ledger, independent of install location.

Paid dispatch is deliberately not retried after an ambiguous interruption.
LLM delegated reviews have their own provenance, never a human signature.
"""
from copy import deepcopy
import json,time,uuid
from pathlib import Path
from researchclaw.core.artifacts import canonical_hash,write_json,workspace_lock

class PlanConflict(ValueError): pass

class ResearchPlan:
    def __init__(self,root):
        self.root=Path(root);self.path=self.root/'plan.json'

    def read(self):
        state=json.loads(self.path.read_text(encoding='utf8'))
        if state.get('events') and state['events'][-1].get('state_hash'):
            if state['events'][-1]['state_hash']!=canonical_hash({k:v for k,v in state.items() if k!='events'}):
                raise PlanConflict('State commitment mismatch; do not execute modified ledger')
        return state

    def create(self,goal,steps,*,owner,project,success_criteria,experience_candidates=None,limits=None,structured_reviews=False):
        with workspace_lock(self.root):
            if self.path.exists():raise PlanConflict('Plan already exists')
            self.validate_steps(steps)
            limits=self.validate_limits(limits or dict(max_iterations=6,max_operations=48,max_consecutive_failures=2))
            state=dict(schema=2,id=self.root.name,owner=owner,project=project,version=1,limits=limits,
                structured_reviews=structured_reviews,operations=[],
                goal=goal,success_criteria=success_criteria,steps=[dict(s,status='pending',output_hash=None) for s in steps],iterations=[],reviews=[],
                experiences=[],experience_candidates=experience_candidates or [],events=[],status='planned',parent_goal_complete=False)
            self._event(state,'plan.created',dict(goal=goal,steps=steps))
            write_json(self.path,state);return state

    @staticmethod
    def validate_limits(limits):
        ceilings=dict(max_iterations=20,max_operations=200,max_consecutive_failures=5)
        if set(limits)!=set(ceilings) or any(type(limits[k]) is not int or not 1<=limits[k]<=v for k,v in ceilings.items()):
            raise ValueError('Finite positive iteration/operation/failure limits required (ceilings 20/200/5)')
        return limits

    @staticmethod
    def validate_steps(steps):
        ids=[s['id'] for s in steps]
        if not ids or len(ids)!=len(set(ids)):raise ValueError('Unique nonempty step ids required')
        seen=set()
        for s in steps:
            if not set(s.get('depends_on',[]))<=seen:raise ValueError('Dependencies must exist earlier in DAG')
            if not s.get('acceptance'):raise ValueError('Step acceptance required')
            seen.add(s['id'])

    @staticmethod
    def _event(state,kind,payload):
        previous=state['events'][-1]['hash'] if state['events'] else None
        row=dict(seq=len(state['events'])+1,at=time.time(),version=state['version'],kind=kind,payload=payload,previous_hash=previous)
        row['state_hash']=canonical_hash({k:v for k,v in state.items() if k!='events'})
        row['hash']=canonical_hash(row);state['events'].append(row)

    def apply(self,expected_version,action,payload):
        with workspace_lock(self.root):
            state=self.read()
            if state['version']!=expected_version:raise PlanConflict('Stale plan/review version')
            state=deepcopy(state)
            if state['status']=='cancelled' and action!='settle_operation':raise PlanConflict('Cancelled plan cannot execute or be revived')
            if state['status']=='paused' and action not in ('resume','cancel','settle_operation'):raise PlanConflict('Explicit resume required before mutating stopped plan')
            if action=='step_result':
                step=next((s for s in state['steps'] if s['id']==payload['step_id']),None)
                if step is None:raise ValueError('Unknown plan step')
                if step['status']=='completed':raise PlanConflict('Completed step output is immutable; revise the plan before recomputing descendants')
                dependencies={s['id']:s for s in state['steps'] if s['id'] in step.get('depends_on',[])}
                if any(s.get('status')!='completed' for s in dependencies.values()):raise PlanConflict('Step dependencies not completed')
                if payload.get('dependency_hashes',{})!={key:s['output_hash'] for key,s in dependencies.items()}:raise PlanConflict('Stale dependency outputs')
                if not payload.get('artifacts'):raise ValueError('Real step artifacts required')
                step.update(status='completed',output_hash=canonical_hash(payload['artifacts']),artifacts=payload['artifacts'])
            elif action=='revise_goal':
                if any(i['status']=='dispatched_unknown' for i in state['iterations']):raise PlanConflict('Reconcile ambiguous iteration dispatch before goal revision')
                if state.get('structured_reviews') and state['iterations']:raise PlanConflict('Use a versioned review edit for idea changes; do not bypass review by rewriting the goal')
                state['goal']=payload['goal'];state['status']='planned'
                for step in state['steps']:step.update(status='pending',output_hash=None)
                for iteration in state['iterations']:
                    if iteration['status'] in ('prepared','dispatched_unknown'):iteration['status']='superseded'
            elif action=='begin':
                if state['status'] not in ('planned','revision_approved'):raise PlanConflict('Review or reconciliation required before dispatch')
                limits=state.get('limits',dict(max_iterations=6,max_operations=48,max_consecutive_failures=2))
                if len(state['iterations'])>=limits['max_iterations']:raise PlanConflict('Iteration ceiling reached; create an explicitly approved new campaign')
                failures=0
                for item in reversed(state['iterations']):
                    if (item.get('result') or {}).get('valid') is True:break
                    failures+=1
                if failures>=limits['max_consecutive_failures']:raise PlanConflict('Consecutive execution failure ceiling reached')
                for step in state['steps']:
                    if step.get('kind')=='experiment':
                        dependencies=[s for s in state['steps'] if s['id'] in step.get('depends_on',[])]
                        if any(s.get('status')!='completed' for s in dependencies):raise PlanConflict('Evidence/data dependencies are not completed')
                contract=payload['contract'];identity=canonical_hash(contract)
                if state.get('structured_reviews'):
                    if not contract.get('review_gate'):raise ValueError('Frozen review_gate required')
                    if any(o['status']=='unknown' for o in state.get('operations',[])):raise PlanConflict('Reconcile unresolved operations before beginning another iteration')
                    if state.get('approved_revision_hash') and payload.get('approved_revision_hash')!=state['approved_revision_hash']:
                        raise PlanConflict('Dispatch must bind to user-approved revision')
                    if state['iterations'] and state.get('approved_contract_hash')!=identity:raise PlanConflict('Exact execution contract must be approved before dispatch')
                state.pop('stop_signal',None)
                row=dict(id=uuid.uuid4().hex,contract=contract,contract_hash=identity,status='prepared',
                    plan_version=expected_version,artifacts=[],result=None)
                state['iterations'].append(row);state['status']='running'
            elif action=='reserve_operation':
                if state['status'] in ('paused','cancelled'):raise PlanConflict('Plan is stopped')
                operations=state.setdefault('operations',[])
                if any(o['status']=='unknown' for o in operations):raise PlanConflict('Reconcile ambiguous operation before another dispatch')
                if len(operations)>=state.get('limits',{}).get('max_operations',48):raise PlanConflict('Operation ceiling reached; no further paid/retrieval dispatch')
                if any(o['id']==payload['id'] for o in operations):raise PlanConflict('Reserved operation may already be billed; reconcile, never replay')
                if payload['kind'] not in ('coding','review','search','download','training','evaluation','confirmation'):raise ValueError('Unknown operation kind')
                if payload['kind']=='confirmation':
                    if state['status']!='revision_approved' or not state['iterations'][-1].get('review_decision',{}).get('approved'):
                        raise PlanConflict('Confirmation dispatch requires accepted current review')
                    if state['iterations'][-1].get('confirmation'):raise PlanConflict('Confirmation already disclosed; no replay')
                if payload['kind'] in ('coding','evaluation') and state['status']!='running':raise PlanConflict('Coding/evaluation requires an approved running iteration')
                per_iteration={'coding':1,'review':4,'search':8,'download':2,'training':1,'evaluation':2,'confirmation':1}
                if sum(o['kind']==payload['kind'] and o['iteration']==len(state['iterations']) for o in operations)>=per_iteration[payload['kind']]:
                    raise PlanConflict('Per-iteration operation ceiling reached')
                if not payload.get('request_hash'):raise ValueError('Request identity required')
                operations.append(dict(id=payload['id'],kind=payload['kind'],request_hash=payload['request_hash'],status='unknown',iteration=len(state['iterations'])))
            elif action=='settle_operation':
                operation=next((o for o in state.get('operations',[]) if o['id']==payload['id']),None)
                if operation is None or operation['status']!='unknown':raise PlanConflict('No unresolved operation')
                if not payload.get('receipt_hash'):raise ValueError('Actual receipt required')
                operation.update(status='settled',receipt_hash=payload['receipt_hash'])
            elif action=='dispatch':
                row=state['iterations'][-1]
                if row['status']!='prepared':raise PlanConflict('Existing dispatch may be billed; no replay')
                row.update(status='dispatched_unknown',request_hash=payload['request_hash'],dispatch_at=time.time())
            elif action=='result':
                if state['status'] in ('cancelled','paused'):raise PlanConflict('Task is stopped; retain late artifacts without applying')
                row=state['iterations'][-1]
                if row['status'] not in ('prepared','dispatched_unknown'):raise PlanConflict('Iteration already ended')
                if payload['contract_hash']!=row['contract_hash']:raise PlanConflict('Result is for a different frozen contract')
                result=payload['result']
                if not payload.get('artifacts'):raise ValueError('Artifact references required')
                if state.get('structured_reviews'):
                    from researchclaw.experiments.scientific_review import host_assessment,dataset_fingerprints
                    packet=payload['review_packet']
                    if packet['frozen_gate']!=row['contract']['review_gate']:raise PlanConflict('Review gate changed after dispatch')
                    row['review_packet']=packet;row['host_assessment']=host_assessment(packet)
                    state['exposed_dataset_hashes']=sorted(set(state.get('exposed_dataset_hashes',[]))|dataset_fingerprints(packet))
                    if row['host_assessment']['level']=='invalid':
                        row['reported_result']=result
                        result=dict(result,valid=False,target_met=False,approach_target_met=False,host_invalid_reasons=row['host_assessment']['reasons'])
                row.update(status='evaluated',result=result,artifacts=payload['artifacts'])
                # Scope-specific host evaluation, not a model's assertion of success.
                success=result.get('valid') is True and (result.get('target_met') is True or
                    bool(row['contract'].get('approach')) and result.get('approach_target_met') is True)
                state['status']='stop_eligible' if success else 'reflection_required'
                if state.get('structured_reviews'):state['status']='review_required'
                state['parent_goal_complete']=False
            elif action=='confirmation':
                row=state['iterations'][-1]
                if state.get('structured_reviews') and not row.get('review_decision',{}).get('approved'):raise PlanConflict('User review decision required before confirmation')
                if row['status']!='evaluated' or payload['contract_hash']!=row['contract_hash']:raise PlanConflict('Confirmation requires current evaluated contract')
                if not payload.get('artifacts'):raise ValueError('Independent confirmation artifacts required')
                if row.get('confirmation'):raise PlanConflict('Confirmation is immutable; revise the idea in a new iteration')
                result=payload['result']
                def accepted(report):
                    return report.get('valid') is True and (report.get('target_met') is True or
                        bool(row['contract'].get('approach')) and report.get('approach_target_met') is True)
                success=accepted(row['result']) and accepted(result)
                if state.get('structured_reviews'):
                    from researchclaw.experiments.scientific_review import host_assessment,dataset_fingerprints
                    packet=payload['review_packet']
                    if packet['frozen_gate']!=row['contract']['review_gate'] or packet.get('split')!='confirmation':raise PlanConflict('Fresh confirmation packet under the same gate required')
                    protocol=row['contract'].get('evaluation_protocol')
                    if not protocol or packet.get('evaluation_protocol_hash')!=canonical_hash(protocol) or row['review_packet'].get('evaluation_protocol_hash')!=canonical_hash(protocol):
                        raise PlanConflict('Full evaluator, metric, baseline and numerical protocol must remain frozen')
                    if packet.get('scope')!=row['review_packet'].get('scope'):raise PlanConflict('Confirmation scope changed')
                    old_baselines={r['id']:r['source_sha256'] for r in row['review_packet']['trials'] if r['role']=='baseline'}
                    new_baselines={r['id']:r['source_sha256'] for r in packet['trials'] if r['role']=='baseline'}
                    if old_baselines!=new_baselines:raise PlanConflict('Confirmation baseline implementation changed')
                    identities=dataset_fingerprints(packet)
                    if not identities or identities & set(state.get('exposed_dataset_hashes',[])):raise PlanConflict('Confirmation contains previously exposed dataset content')
                    if set(payload['artifacts']) & set(row['artifacts']):raise PlanConflict('Confirmation must have distinct execution artifacts')
                    old_data=set(row['review_packet'].get('dataset_ids',[]));new_data=set(packet.get('dataset_ids',[]))
                    if not old_data or not new_data or old_data & new_data or packet.get('contains_exposed_holdout'):
                        raise PlanConflict('Confirmation datasets must be new, disjoint and unexposed')
                    old_sources={r['source_sha256'] for r in row['review_packet']['trials'] if r['role']=='idea'}
                    new_sources={r['source_sha256'] for r in packet['trials'] if r['role']=='idea'}
                    if old_sources!=new_sources:raise PlanConflict('Candidate changed after development selection')
                    assessed=host_assessment(packet);row['confirmation_assessment']=assessed
                    dev=row['host_assessment'];allow_approach=bool(row['contract'].get('approach'))
                    dev_ok=dev.get('all_primary_passed') or allow_approach and dev.get('approach_passed')
                    confirm_ok=assessed.get('all_primary_passed') or allow_approach and assessed.get('approach_passed')
                    success=bool(success and dev_ok and confirm_ok and assessed.get('registered_coverage_passed') and dev.get('registered_coverage_passed') and packet.get('fresh_confirmation_passed') and row.get('review_decision',{}).get('approved'))
                    state['exposed_dataset_hashes']=sorted(set(state.get('exposed_dataset_hashes',[]))|identities)
                row['confirmation']=dict(result=result,artifacts=payload['artifacts'])
                state['stop_signal']=dict(can_stop=success,scope=row['contract'],basis='independent development and held-out confirmation',parent_goal_complete=False)
                state['status']='stop_eligible' if success else 'reflection_required'
                state['parent_goal_complete']=False
            elif action=='review_submit':
                from researchclaw.experiments.scientific_review import validate_review
                if state['status']!='review_required':raise PlanConflict('Current evaluated packet required')
                row=state['iterations'][-1]
                review=validate_review(payload['review'],row['review_packet'])
                if payload.get('kind') not in ('human','llm_delegate'):raise ValueError('Review provenance required')
                row['structured_review']=dict(content=review,hash=canonical_hash(review),kind=payload['kind'])
                state['status']='review_awaiting_user'
            elif action=='host_packet_update':
                if state['status'] not in ('review_required','review_awaiting_user'):raise PlanConflict('Only unelected review evidence may be supplemented')
                row=state['iterations'][-1];old=row['review_packet'];new=payload['packet']
                allowed={'evidence','idea_validation'}
                if {k:v for k,v in old.items() if k not in allowed}!={k:v for k,v in new.items() if k not in allowed}:raise PlanConflict('Cannot rewrite historical trial measurements or protocol')
                row.setdefault('review_history',[]).append(dict(review=row.get('structured_review'),decision=row.get('review_decision'),packet_hash=canonical_hash(old)))
                row['review_packet']=new
                from researchclaw.experiments.scientific_review import host_assessment
                row['host_assessment']=host_assessment(new)
                row.pop('structured_review',None);row.pop('review_decision',None);state['status']='review_required'
            elif action=='literature_result':
                if state['status']!='revision_approved':raise PlanConflict('Approved literature follow-up required')
                row=state['iterations'][-1]
                if not payload.get('evidence') or not payload.get('summary'):raise ValueError('Real retrieval/read receipts required')
                if not payload['summary'].get('read_passage_hashes'):raise ValueError('Read paper passages, not only metadata, before claiming literature follow-up')
                original=row['review_packet'];packet=deepcopy(original)
                from researchclaw.experiments.scientific_review import literature_basis
                if payload.get('basis')!=literature_basis(row['review_decision']['content']):raise PlanConflict('Literature receipts do not match current approved research questions')
                known={r['id'] for r in original['evidence']}
                if any(r['id'] in known for r in payload['evidence']):raise ValueError('Do not overwrite original evidence')
                packet['evidence'].extend(payload['evidence']);packet['literature_followup']=payload['summary']
                row.setdefault('review_history',[]).append(dict(review=row['structured_review'],decision=row['review_decision'],packet_hash=canonical_hash(original)))
                row['review_packet']=packet;row['literature_followup_checked']=True;row['literature_basis']=payload['basis']
                row.pop('structured_review',None);row.pop('review_decision',None)
                state.pop('approved_revision_hash',None);state['status']='review_required'
            elif action=='approve_execution':
                from researchclaw.experiments.scientific_review import literature_basis
                if state['status']!='revision_approved':raise PlanConflict('Accept/edit current review first')
                row=state['iterations'][-1];content=row['review_decision']['content'];revision=content['next_revision'];contract=payload['contract']
                if contract.get('approved_revision')!=revision or not contract.get('review_gate'):raise PlanConflict('Contract must contain exact approved idea, mechanism, baselines, metrics and heldout policy')
                protocol=contract.get('evaluation_protocol',{})
                if protocol.get('baselines')!=revision['baselines'] or protocol.get('metrics')!=revision['metrics'] or protocol.get('mechanism_hash')!=canonical_hash(revision['mechanism']):
                    raise PlanConflict('Executable protocol must retain approved baselines, metrics and mechanism identity')
                if not protocol.get('evaluator_sha256'):raise ValueError('Freeze independent evaluator source before execution approval')
                if (revision['changes_protocol'] or content['recommendation']=='retrieve_first') and row.get('literature_basis')!=literature_basis(content):
                    raise PlanConflict('Relevant literature follow-up and re-review required before execution approval')
                state['approved_contract_hash']=canonical_hash(contract);row['approved_execution_contract']=contract
            elif action=='review_decision':
                from researchclaw.experiments.scientific_review import validate_review
                if state['status']!='review_awaiting_user':raise PlanConflict('Current structured review required')
                row=state['iterations'][-1];original=row['structured_review']
                if payload['review_hash']!=original['hash']:raise PlanConflict('Review changed; decision is stale')
                if payload['action'] not in ('accept','edit','reject'):raise ValueError('Unknown review decision')
                if payload.get('kind') not in ('human','llm_delegate'):raise ValueError('Decision provenance required')
                if payload['kind']=='llm_delegate' and not payload.get('delegation_authorized'):raise ValueError('Explicit delegated-review authorization required')
                content=validate_review(payload.get('edited_review',original['content']),row['review_packet'])
                if payload['action']!='edit' and content!=original['content']:raise ValueError('Changed review must be an edit')
                row['review_decision']=dict(action=payload['action'],approved=payload['action']!='reject',kind=payload['kind'],content=content,feedback=payload.get('feedback',''),public_feedback=payload.get('public_feedback',''),review_hash=original['hash'],at=time.time())
                state['reviews'].append(dict(row['review_decision'],iteration=row['id'],basis_version=expected_version))
                if payload['action']=='reject':state['status']='review_required'
                else:
                    state['approved_revision_hash']=canonical_hash(content['next_revision'])
                    state.pop('approved_contract_hash',None)
                    state['status']='revision_approved'
            elif action=='review':
                if state.get('structured_reviews'):raise PlanConflict('Structured review and version-bound user decision required')
                if state['status']!='reflection_required':raise PlanConflict('Review requires current failed/negative iteration')
                if payload['kind'] not in ('human','llm_delegate'):raise ValueError('Review provenance required')
                if payload['verdict'] not in ('accept','revise','reject'):raise ValueError('Unknown review verdict')
                if payload['kind']=='llm_delegate' and not payload.get('delegation_authorized'):raise ValueError('Explicit delegated-review authorization required')
                if not payload.get('evidence') or not payload.get('revision'):raise ValueError('Evidence and concrete revision required')
                state['reviews'].append(dict(payload,basis_version=expected_version,iteration=state['iterations'][-1]['id'],at=time.time()))
                state['status']='revision_approved' if payload['verdict']=='accept' else 'reflection_required'
            elif action=='learn':
                if not state['reviews']:raise PlanConflict('Unreviewed experience cannot be promoted')
                latest=state['reviews'][-1]
                if not (latest.get('approved') is True or latest.get('verdict')=='accept'):raise PlanConflict('Rejected/unapproved review cannot promote experience')
                if state.get('structured_reviews'):
                    current=state['iterations'][-1]
                    if current.get('host_assessment',{}).get('level')=='invalid' or payload.get('review_hash')!=current.get('structured_review',{}).get('hash'):
                        raise PlanConflict('Experience must bind to accepted current review and valid host evidence')
                    evidence={str(a) for a in current.get('artifacts',[])}|{e.get('sha256') for e in current['review_packet']['evidence']}
                    if not set(payload.get('evidence',[]))<=evidence:raise PlanConflict('Experience cites unrelated artifacts')
                if not any(i['status']=='evaluated' and i.get('result',{}).get('valid') for i in state['iterations'][1:]):raise PlanConflict('A real valid re-experiment is required')
                if not payload.get('scope') or not payload.get('evidence'):raise ValueError('Scoped evidence required')
                state['experiences'].append(dict(payload,provenance='llm_delegate' if state['reviews'][-1]['kind']=='llm_delegate' else 'human',
                    id=uuid.uuid4().hex,human_gold=False,revoked=False))
            elif action=='revoke_experience':
                item=next((e for e in state['experiences'] if e['id']==payload['id']),None)
                if item is None:raise ValueError('Unknown experience')
                item['revoked']=True
            elif action=='tighten_limits':
                limits=self.validate_limits(payload['limits']);old=state['limits']
                if any(limits[k]>old[k] for k in old):raise PlanConflict('Budget may only tighten; expansion requires a new explicitly approved campaign')
                if limits['max_iterations']<len(state['iterations']) or limits['max_operations']<len(state.get('operations',[])):
                    raise PlanConflict('Cannot erase already consumed budget')
                state['limits']=limits
            elif action=='pause':
                if state['status'] in ('paused','cancelled'):raise PlanConflict('Already stopped')
                state['resume_status']=state['status'];state['status']='paused'
            elif action=='resume':
                if state['status']!='paused':raise PlanConflict('Plan is not paused')
                state['status']=state.pop('resume_status')
            elif action=='cancel':state['status']='cancelled'
            else:raise ValueError('Unsupported plan action')
            state['version']+=1;self._event(state,action,payload);write_json(self.path,state);return state

    def verify_chain(self):
        previous=None
        for row in self.read()['events']:
            body={k:v for k,v in row.items() if k!='hash'}
            if body['previous_hash']!=previous or canonical_hash(body)!=row['hash']:return False
            previous=row['hash']
        return True
