"""Durable bounded review/retrieve/code/evaluate adapters for research plans.

Adapters execute existing RC tools. Every side effect reserves an immutable
operation first; an ambiguous operation requires reconciliation, never replay.
"""
from __future__ import annotations
import json
from pathlib import Path
from researchclaw.core.artifacts import canonical_hash, file_hash, write_json
from researchclaw.experiments.scientific_review import REVIEW_SYSTEM, ScientificReview, validate_review, training_records,literature_basis

_CONFIGURED_POLICY = object()

def verified_evidence(root: Path, paths: list[tuple[str, str]]) -> list[dict]:
    root=root.resolve();rows=[]
    for identity,name in paths:
        path=(root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file():raise ValueError('Evidence must be a real workspace file')
        rows.append(dict(id=identity,path=str(path.relative_to(root)),sha256=file_hash(path),bytes=path.stat().st_size))
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate evidence IDs')
    return rows

class ReviewHarness:
    def __init__(self,plan,artifact_root,*,evidence_root=None,review_policy=_CONFIGURED_POLICY):
        self.plan=plan;self.root=Path(artifact_root);self.root.mkdir(parents=True,exist_ok=True)
        self.evidence_root=Path(evidence_root).resolve() if evidence_root else None
        from researchclaw.experiments.review_policy import configured_policy
        self.review_policy=configured_policy() if review_policy is _CONFIGURED_POLICY else review_policy

    def action(self,action,payload):
        return self.plan.apply(self.plan.read()['version'],action,payload)

    def operation(self,identity,kind,request,execute):
        import re
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,120}',identity):raise ValueError('Invalid operation identity')
        receipt=self.root/(identity+'.json')
        state=self.plan.read();old=next((o for o in state.get('operations',[]) if o['id']==identity),None)
        if old:
            if old['request_hash']!=canonical_hash(request):raise ValueError('Operation identity/request changed')
            if not receipt.exists():raise ValueError('Unknown paid/tool operation; reconcile original receipt, no automatic replay')
            saved=json.loads(receipt.read_text(encoding='utf8'))
            if saved['request_hash']!=canonical_hash(request):raise ValueError('Receipt request mismatch')
            if old['status']=='unknown':self.action('settle_operation',dict(id=identity,receipt_hash=file_hash(receipt)))
            elif old['receipt_hash']!=file_hash(receipt):raise ValueError('Receipt was modified')
            return saved['response']
        self.action('reserve_operation',dict(id=identity,kind=kind,request_hash=canonical_hash(request)))
        response=execute(request)
        write_json(receipt,dict(request_hash=canonical_hash(request),request=request,response=response))
        self.action('settle_operation',dict(id=identity,receipt_hash=file_hash(receipt)))
        return response

    def review(self,model):
        state=self.plan.read();row=state['iterations'][-1]
        packet=row['review_packet']
        if self.evidence_root:
            for evidence in packet['evidence']:
                path=(self.evidence_root/evidence['path']).resolve()
                if not path.is_relative_to(self.evidence_root) or file_hash(path)!=evidence['sha256']:raise ValueError('Evidence changed after host evaluation')
        if state['status']!='review_required':raise ValueError('No evaluated packet awaiting review')
        # Local feedback can contain private notes; forward only the separately
        # designated public feedback, never the full local decision/chat.
        rejections=[dict(review_hash=r['review_hash'],public_feedback=r.get('public_feedback','')) for r in state['reviews'] if r.get('iteration')==row['id'] and r.get('action')=='reject']
        request=dict(system=REVIEW_SYSTEM,schema=ScientificReview.model_json_schema(),packet=packet,packet_hash=canonical_hash(packet),host_assessment=row['host_assessment'],user_rejections=rejections[-4:])
        if len(state['iterations']) > 1:
            from researchclaw.experiments.iteration_metrics import summarize_plan_trajectories
            trajectories = summarize_plan_trajectories(state)
            # Only measured numeric history and immutable source identities;
            # never forward earlier private user edits or free-text notes.
            history = []
            fields = ('dataset','candidate_trial','baseline_trial','metric','unit',
                      'lower_is_better','candidate_value','baseline_value')
            for previous in state['iterations'][-6:-1]:
                measured = previous.get('review_packet', {})
                history.append(dict(iteration_id=previous['id'],
                    host_level=previous.get('host_assessment', {}).get('level'),
                    source_hashes=[t.get('source_sha256') for t in measured.get('trials', []) if t.get('role')=='idea'],
                    comparisons=[{k:c[k] for k in fields if k in c} for c in measured.get('comparisons', [])]))
            for trajectory in trajectories:
                if trajectory['incumbent']:
                    trajectory['incumbent'].pop('artifacts', None)
            request['trajectory_context'] = dict(recent_measured_history=history,
                trajectories=trajectories, instruction=(
                    'Compare the current result with comparable earlier measurements and the best valid incumbent. '
                    'Do not equate keeping an incumbent with improving a new attempt. '
                    'Do not repeat a failed mechanism without a specific falsifiable reason. '
                    'A noisy or negative trajectory is not evidence of self-learning.'))
        if self.review_policy:
            advice=self.review_policy.predict(packet)
            request['trained_action_advice']=advice
            request['trained_advice_contract']='Advisory only. Verify against observed evidence; never treats a policy score as proof, novelty or execution authorization.'
            write_json(self.root/('policy-'+row['id']+'.json'),advice)
        output=self.operation('review-'+row['id']+'-'+canonical_hash(request)[:12],'review',request,model)
        review=validate_review(output,packet)
        self.action('review_submit',dict(review=review,kind='llm_delegate'))
        write_json(self.root/'review-for-user.json',dict(review_hash=canonical_hash(review),review=review,instructions='Accept unchanged or edit review; submit review_decision with expected plan version. No execution before decision.'))
        return review

    def assess(self,model):
        """Agent entry: locally triage broken execution, otherwise full LLM review.

        A confident trained prediction AND independent host invalidity are
        necessary for the local route. This returns a repair proposal, never a
        scientific PASS, review acceptance, authorization, or another iteration.
        """
        state=self.plan.read()
        if state['status']!='review_required':raise ValueError('No current result to assess')
        row=state['iterations'][-1];packet=row['review_packet']
        if self.evidence_root:
            for evidence in packet['evidence']:
                path=(self.evidence_root/evidence['path']).resolve()
                if not path.is_relative_to(self.evidence_root) or file_hash(path)!=evidence['sha256']:
                    raise ValueError('Evidence changed before trained preflight')
        advice=self.review_policy.predict(packet) if self.review_policy else None
        if (advice and advice['action']=='repair_execution' and advice['confidence']>=.85
                and row['host_assessment']['level']=='invalid'):
            result=dict(kind='repair_proposal',recommendation='repair_execution',
                packet_hash=canonical_hash(packet),plan_version=state['version'],
                trained_action_advice=advice,independent_failures=row['host_assessment']['reasons'],
                execution_authorized=False,scientific_success=False,paid_review_calls=0,
                next_step='Repair the reported execution/evidence defects; obtain approval before a new experiment.')
            write_json(self.root/('repair-proposal-'+row['id']+'.json'),result)
            return result
        return dict(kind='scientific_review',review=self.review(model),paid_review_calls=1)

    def export_training(self,family):
        state=self.plan.read();row=state['iterations'][-1];decision=row['review_decision']
        result=training_records(row['review_packet'],row['structured_review']['content'],decision['content'],decision=decision['action'],provenance=decision['kind'],family=family)
        write_json(self.root/'training-export.json',result)
        return result

    def micro_review(self,model):
        """Propose, never silently execute, at most two result-driven changes.

        This consumes the same finite review budget and unknown-call fence as
        full review. A proposal does not replace the versioned user decision
        or approve a changed experiment protocol.
        """
        from researchclaw.experiments.micro_revision import MicroRevision,validate_micro_revision
        state=self.plan.read();row=state['iterations'][-1]
        if state['status'] not in ('review_required','review_awaiting_user','revision_approved','reflection_required','stop_eligible') or not row.get('review_packet'):
            raise ValueError('Micro-review requires current evaluated results')
        packet=row['review_packet']
        original_packet_hash=canonical_hash(packet)
        if row.get('confirmation') and self.evidence_root:
            from copy import deepcopy
            packet=deepcopy(packet)
            for number,name in enumerate(row['confirmation']['artifacts']):
                path=Path(name).resolve()
                if not path.is_relative_to(self.evidence_root):raise ValueError('Confirmation evidence outside workspace')
                packet['evidence'].append(dict(id='confirmation-'+str(number),path=str(path.relative_to(self.evidence_root)),sha256=file_hash(path),content=json.loads(path.read_text(encoding='utf8'))))
        if self.evidence_root:
            for evidence in packet['evidence']:
                if 'path' not in evidence:continue
                path=(self.evidence_root/evidence['path']).resolve()
                if not path.is_relative_to(self.evidence_root) or file_hash(path)!=evidence['sha256']:
                    raise ValueError('Micro-review evidence changed')
        request=dict(schema=MicroRevision.model_json_schema(),packet_hash=canonical_hash(packet),
            evidence=[dict(id=e['id'],content=e.get('content')) for e in packet['evidence']],host=row['host_assessment'],
            remaining_iterations=max(0,state['limits']['max_iterations']-len(state['iterations'])),
            instruction='Return only schema JSON. Diagnose actual results, change at most two local axes, keep data/epsilon/metrics/baselines/gates fixed. State an implementable change, expected effect and falsifier. Stop_budget when remaining_iterations is zero; future changes then require a separately approved campaign. Stop_no_progress if further local changes lack rationale. stop_scoped requires host can_stop. Proposal is not execution approval.')
        output=self.operation('micro-'+row['id'],'review',request,model)
        result=validate_micro_revision(output,packet)
        # Do not publish stale output after cancellation or a concurrent user edit.
        current=self.plan.read()
        current_row=current['iterations'][-1]
        decision_basis=lambda item:canonical_hash({key:item.get(key) for key in ('id','structured_review','review_decision')})
        if current['status'] in ('paused','cancelled') or canonical_hash(current_row['review_packet'])!=original_packet_hash or decision_basis(current_row)!=decision_basis(row):
            raise ValueError('Retain receipt, but do not apply stopped or stale micro-review')
        if request['remaining_iterations']==0 and result['decision']=='iterate':
            raise ValueError('No iteration budget remains; preserve proposal without execution')
        write_json(self.root/('micro-for-user-'+row['id']+'.json'),dict(proposal=result,requires_versioned_review_decision=True,automatic_execution_authorized=False))
        return result

    def retrieve(self,search_local,search_remote,download):
        """Local-first, bounded searches and hash dedup; tools return receipts.

        Local tool result must expose sufficient_evidence; an empty/unverified
        match never silently suppresses a required external search.
        """
        row=self.plan.read()['iterations'][-1]
        decision=row.get('review_decision',{})
        if not decision.get('approved'):raise ValueError('Approve/edit review before executing its plan')
        found=[];seen=set();downloaded=0
        basis=literature_basis(decision['content']);generation=basis[:12]
        for number,direction in enumerate(decision['content']['literature']):
            request=dict(direction=direction,limit=4)
            local=self.operation(f'local-{row["id"]}-{generation}-{number}','search',request,search_local)
            found.append(local)
            remote=[]
            if not local.get('sufficient_evidence'):
                remote_result=self.operation(f'remote-{row["id"]}-{generation}-{number}','search',request,search_remote)
                found.append(remote_result);remote=remote_result.get('papers',[])[:4]
            for paper in [*local.get('papers',[]),*remote]:
                identity=paper.get('sha256') or paper.get('doi') or paper.get('paper_id')
                if not identity:continue
                if identity in seen:continue
                seen.add(identity)
                if paper.get('local_verified'):continue
                if direction['download_if_missing'] and downloaded<2:
                    found.append(self.operation(f'download-{row["id"]}-{generation}-{downloaded}','download',paper,download));downloaded+=1
        report=dict(plan=self.plan.root.name,iteration=row['id'],basis=basis,results=found,unique_papers=sorted(seen),downloads=downloaded,novelty_established=False)
        path=self.root/('literature-followup-'+row['id']+'-'+generation+'.json')
        if path.exists() and json.loads(path.read_text(encoding='utf8'))!=report:raise ValueError('Immutable literature receipt differs')
        write_json(path,report)
        return found

    def attach_literature(self):
        """New evidence invalidates the old review/approval, never trial metrics."""
        state=self.plan.read();row=state['iterations'][-1]
        basis=literature_basis(row['review_decision']['content']);path=self.root/('literature-followup-'+row['id']+'-'+basis[:12]+'.json')
        if not path.exists():
            # Read old receipts only after the existing plan/iteration/basis
            # identity checks below; never overwrite an earlier iteration.
            path=self.root/('literature-followup-'+basis[:12]+'.json')
        report=json.loads(path.read_text(encoding='utf8'))
        if report['plan']!=self.plan.root.name or report['iteration']!=row['id'] or report['basis']!=basis:raise ValueError('Stale literature follow-up')
        if not report['results']:raise ValueError('No actual literature receipts')
        def passages(value):
            if isinstance(value,dict):
                if value.get('text') and (value.get('chunk_id') or value.get('page') is not None):return [value]
                return [p for item in value.values() for p in passages(item)]
            if isinstance(value,list):return [p for item in value for p in passages(item)]
            return []
        read=passages(report['results'])
        if not read:raise ValueError('Metadata/download receipts are not inspected paper passages; read full text before protocol revision')
        evidence=dict(id='literature-followup-'+file_hash(path)[:16],sha256=file_hash(path),kind='literature',content=report)
        if self.evidence_root:
            resolved=path.resolve()
            if not resolved.is_relative_to(self.evidence_root):raise ValueError('Follow-up evidence outside workspace')
            evidence['path']=str(resolved.relative_to(self.evidence_root))
        return self.action('literature_result',dict(basis=basis,evidence=[evidence],summary=dict(downloads=report['downloads'],read_passage_hashes=[canonical_hash(p) for p in read],metadata_is_not_fulltext=True,novelty_established=False)))

    def execute_revision(self,contract,coding,evaluator):
        """Both actual idea and baseline are evaluator requirements, not prompts."""
        state=self.plan.read()
        resuming=state['status']=='running'
        row=state['iterations'][-2] if resuming and len(state['iterations'])>1 else state['iterations'][-1]
        decision=row.get('review_decision',{})
        if not decision.get('approved'):raise ValueError('No approved revision')
        revision=decision['content']['next_revision']
        if (revision['changes_protocol'] or decision['content']['recommendation']=='retrieve_first') and not row.get('literature_followup_checked'):
            raise ValueError('Retrieve/read prior art, attach evidence and re-review before revised experiment')
        if revision['changes_protocol'] and contract==row['contract']:raise ValueError('Changed metric/baseline requires a NEW frozen protocol')
        if resuming:
            if state['iterations'][-1]['contract_hash']!=canonical_hash(contract):raise ValueError('Resume contract changed')
        else:self.action('begin',dict(contract=contract,approved_revision_hash=canonical_hash(revision)))
        state=self.plan.read();iteration=state['iterations'][-1]
        request=dict(revision=revision,contract=contract,require_idea_and_baseline=True)
        code=self.operation('coding-'+iteration['id'],'coding',request,coding)
        if code.get('returncode')!=0 or code.get('timeout') or code.get('source_exists') is not True or not code.get('source_sha256') or code.get('source_sha256')==code.get('seed_source_sha256'):
            receipt=self.root/('coding-'+iteration['id']+'.json')
            evidence=dict(id='coding-failure',content=code,sha256=file_hash(receipt))
            if self.evidence_root:evidence['path']=str(receipt.resolve().relative_to(self.evidence_root))
            failure=dict(scope='Coding failure, no new idea admitted',split='regression',evidence=[evidence],trials=[],comparisons=[],correctness_passed=False,fair_comparison=False,frozen_gate=contract['review_gate'])
            self.action('result',dict(contract_hash=iteration['contract_hash'],result=dict(valid=False,target_met=False),review_packet=failure,artifacts=[str(self.root/('coding-'+iteration['id']+'.json'))]))
            return self.plan.read()
        result=self.operation('evaluate-'+iteration['id'],'evaluation',dict(code=code,contract=contract),evaluator)
        sources={r.get('source_sha256') for r in result['review_packet'].get('trials',[]) if r.get('role')=='idea'}
        if sources!={code['source_sha256']}:
            result=json.loads(json.dumps(result));result['review_packet']['correctness_passed']=False
            result['review_packet']['source_binding_error']='Evaluator did not run the admitted OpenCode candidate source'
        self.action('result',dict(contract_hash=iteration['contract_hash'],result=result['result'],review_packet=result['review_packet'],artifacts=result['artifacts']))
        return self.plan.read()

class RCLiteratureTools:
    """Wire review follow-up into RC's existing domain RAG and connectors."""
    def __init__(self,app,output):
        from researchclaw.application.paper_library import PaperLibrary
        self.app=app;self.library=PaperLibrary(app);self.output=Path(output)

    def _local_paper(self,paper):
        import re
        normalize=lambda value:re.sub(r'\W+','',str(value or '').casefold())
        for store in self.library.stores:
            with store.database.connect(read_only=True) as db:
                candidates=[dict(r) for r in db.execute('SELECT paper_id,title,doi FROM papers').fetchall()]
            for candidate in candidates:
                same=candidate['paper_id']==paper.get('paper_id') or bool(paper.get('doi') and str(candidate.get('doi') or '').casefold()==paper['doi'].casefold())
                same=same or bool(paper.get('title') and normalize(candidate['title'])==normalize(paper['title']))
                if same:
                    row=store.get_paper(candidate['paper_id']);row=dict(row) if row else {}
                    if row.get('file_path') and Path(row['file_path']).is_file():
                        return dict(row,local_verified=True,sha256=file_hash(row['file_path']))
        return None

    def local(self,request):
        results=[self.library.search(query=q,limit=4) for q in request['direction']['queries']]
        # RAG hits are evidence candidates, not automatic proof of novelty or
        # sufficient coverage. Explicitly retain coverage uncertainty.
        papers=[]
        for result in results:
            for hit in result:
                paper=self._local_paper(hit)
                if paper:papers.append({key:paper.get(key) for key in ('paper_id','title','doi','local_verified','sha256')})
        return dict(evidence=results,papers=papers,sufficient_evidence=False,source='RC PaperLibrary domain retrieval')

    def remote(self,request):
        papers=[];statuses=[]
        for query in request['direction']['queries'][:2]:
            result=self.app.literature.search(query,'review-followup',limit_per_source=2,sources=['arxiv','crossref'])
            statuses.extend(result['sources'])
            for paper in result['papers']:
                local=self._local_paper(paper)
                papers.append(dict(paper,local_verified=bool(local),sha256=local['sha256'] if local else None))
        return dict(papers=papers,sources=statuses,metadata_only=True)

    def download(self,paper):
        from researchclaw.papers.connectors import download_pdf
        row=self._local_paper(paper)
        if row:
            return dict(reused=True,paper_id=paper['paper_id'],sha256=file_hash(row['file_path']))
        url=paper.get('pdf_url')
        if not url:return dict(downloaded=False,reason='No verified public PDF URL; metadata is not full text')
        receipt=download_pdf(url,self.output,filename=paper['paper_id']+'.pdf')
        from researchclaw.papers.ingestion import DocumentIngestor
        ingested=DocumentIngestor(self.app.store).ingest_file(receipt['path'])
        chunks=[dict(chunk) for chunk in self.app.store.paper_chunks(ingested.paper_id)]
        return dict(receipt,paper_id=ingested.paper_id,ingestion=ingested.to_dict(),
            passages=[{key:chunk.get(key) for key in ('chunk_id','paper_id','page','section','text')} for chunk in chunks[:12]],
            passages_truncated=len(chunks)>12,requires_published_index_update=True)

class OpenCodeRevision:
    """Actual OpenCode edits, with a fixed candidate file and bounded wall time.

    Use through ReviewHarness.operation so interruption cannot replay billing.
    Evaluation is always a separate sandbox adapter, never OpenCode's verdict.
    """
    def __init__(self,folder,*,seed_source=None,timeout_seconds=600):
        if type(timeout_seconds) is not int or not 1<=timeout_seconds<=1800:raise ValueError('Coding wall-time ceiling is 1800 seconds')
        self.folder=Path(folder);self.seed_source=Path(seed_source) if seed_source else None;self.timeout=timeout_seconds

    def __call__(self,request):
        import subprocess,shutil
        from researchclaw.coding.opencode import environment,executable
        self.folder.mkdir(parents=True,exist_ok=True);candidate=self.folder/'candidate';candidate.mkdir(exist_ok=True)
        source=candidate/'compression.py'
        if self.seed_source and not source.exists():shutil.copyfile(self.seed_source,source)
        seed_hash=file_hash(source) if source.exists() else None
        prompt=self.folder/'public-revision-request.txt'
        prompt.write_text(json.dumps(request,ensure_ascii=False,indent=2),encoding='utf8')
        env,model=environment(self.folder/'opencode-runtime')
        command=[str(executable()),'run','--standalone','--format','json','--model','researchclaw/'+model,'--auto','--file',str(prompt),
            'Implement the approved new idea in compression.py. Do not merely run or rename baselines. No shell or network. Independent host evaluation will compare actual candidate and baselines.']
        with (self.folder/'opencode.jsonl').open('w',encoding='utf8') as stdout,(self.folder/'opencode.stderr').open('w',encoding='utf8') as stderr:
            import os
            process=subprocess.Popen(command,cwd=candidate,env=env,stdout=stdout,stderr=stderr,start_new_session=os.name!='nt')
            try:returncode=process.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                import os
                if os.name=='nt':subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,timeout=20)
                else:
                    import signal
                    os.killpg(process.pid,signal.SIGKILL)
                process.wait(timeout=20)
                return dict(valid=False,timeout=True,source_exists=source.is_file(),paid_usage_may_have_occurred=True,host_wrote_candidate=False)
        return dict(returncode=returncode,source_exists=source.is_file(),source=str(source),source_sha256=file_hash(source) if source.is_file() else None,
            seed_source_sha256=seed_hash,host_wrote_candidate=False,request_hash=file_hash(prompt))
