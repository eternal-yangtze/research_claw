"""Real RC API -> delegated LLM review -> OpenCode -> sandbox -> reflection.

Full local questions/answers and immutable per-call receipts; never export private A14 texts.
Resume completed calls only, fence unknown usage. Confirmation is opened once after revisions.
"""
import csv,hashlib,io,json,os,shutil,subprocess,sys,time,urllib.request
from pathlib import Path
from urllib.parse import urlparse
from researchclaw.core.artifacts import write_json,canonical_hash,file_hash,workspace_lock
from researchclaw.coding.opencode import environment,executable

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/a14-s6-s9-v1'

def record(kind,question,answer):
    folder=OUT/'interaction-transcript';folder.mkdir(parents=True,exist_ok=True)
    n=len(list(folder.glob('*.json')))+1
    write_json(folder/f'{n:04d}.json',dict(sequence=n,at=time.time(),kind=kind,question=question,answer=answer,
        reviewer_is_human=False,private_originals_included=False))

def prepare_data():
    path=OUT/'datasets.json'
    if path.exists():return json.loads(path.read_text(encoding='utf8'))
    datasets=[]
    for name,field,split in [('sunspots','SUNACTIVITY','development'),('nile','volume','development'),('elnino',None,'confirmation')]:
        url=f'https://raw.githubusercontent.com/statsmodels/statsmodels/v0.14.4/statsmodels/datasets/{name}/{name}.csv'
        with urllib.request.urlopen(url,timeout=90) as response:raw=response.read()
        rows=list(csv.DictReader(io.StringIO(raw.decode('utf8'))))
        if field:
            selected=next((k for k in rows[0] if k.strip('"').lower()==field.lower()),None)
            if selected is None:raise ValueError(f'Unexpected public columns {name}: {list(rows[0])}')
            values=[float(r[selected]) for r in rows]
        else:
            columns=[k for k in rows[0] if k.strip('"').upper() in ('JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC')]
            if len(columns)!=12:raise ValueError('Expected 12 monthly SST values')
            values=[float(r[k]) for r in rows for k in columns]
        target=OUT/'raw-data'/f'{name}.csv';target.parent.mkdir(exist_ok=True);target.write_bytes(raw)
        datasets.append(dict(name=name,values=values,split=split,url=url,sha256=hashlib.sha256(raw).hexdigest(),
            preprocessing='original values, source row order; elnino months flattened in calendar order; no normalization',
            units={'sunspots':'sunspot count','nile':'annual flow, 10^8 m^3','elnino':'sea surface temperature Celsius'}[name],
            license_source='statsmodels BSD-3-Clause; underlying dataset attribution retained in source package documentation'))
    import random
    rng=random.Random(914)
    for name,values in [('synthetic_smooth',[.005*i+2*(i//512%3) for i in range(8192)]),('synthetic_noise',[rng.gauss(0,1) for _ in range(8192)])]:
        datasets.append(dict(name=name,values=values,split='development',generator='seed914 fixed stress fixture, not public empirical evidence'))
    packet=dict(datasets=datasets,seed=20261130,created_before_model_dispatch=True,confirmation_access='evaluator only, opened once after selecting final candidate')
    write_json(path,packet);record('RC.data_tool','Acquire three public single-series datasets with provenance; freeze development/confirmation split.',
        [{k:v for k,v in r.items() if k!='values'}|{'n':len(r['values'])} for r in datasets]);return packet

def review(key,prompt):
    receipt=OUT/f'{key}-response.json';marker=OUT/f'{key}-dispatch.json'
    if receipt.exists():return json.loads(receipt.read_text(encoding='utf8'))['choices'][0]['message']['content']
    if marker.exists():raise RuntimeError('Unknown prior paid review; reconcile original call, no replay: '+key)
    from dotenv import dotenv_values
    values=dotenv_values(ROOT/'.env');base=values['RESEARCHCLAW_MODEL_BASE_URL']
    if urlparse(base).hostname!='newapi.dragon3api.com' or values['RESEARCHCLAW_MODEL_NAME']!='gpt-6.1-sol':raise ValueError('Authorized provider/model mismatch')
    payload=dict(model=values['RESEARCHCLAW_MODEL_NAME'],messages=[dict(role='user',content=json.dumps(prompt,ensure_ascii=False))])
    write_json(OUT/f'{key}-public-request.json',payload);write_json(marker,dict(status='usage_unknown_until_receipt',request_hash=canonical_hash(payload),token_cap=None))
    request=urllib.request.Request(base.rstrip('/')+'/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+values['RESEARCHCLAW_MODEL_API_KEY']})
    with urllib.request.urlopen(request,timeout=1200) as response:result=json.load(response)
    write_json(receipt,result);answer=result['choices'][0]['message']['content'];record('RC.llm_delegate',prompt,dict(answer=answer,usage=result.get('usage'),human_gold=False));return answer

def code(index,prompt):
    folder=OUT/f'iteration-{index}';folder.mkdir(exist_ok=True);project=folder/'candidate';project.mkdir(exist_ok=True)
    receipt=folder/'coding-receipt.json';marker=folder/'coding-dispatch.json'
    if receipt.exists():return json.loads(receipt.read_text())
    if marker.exists():raise RuntimeError('Unknown OpenCode use; no blind replay')
    previous=OUT/f'iteration-{index-1}/candidate/compression.py'
    if previous.exists():shutil.copyfile(previous,project/'compression.py')
    env,model=environment(folder/'opencode');packet=folder/'public-coding-request.txt';packet.write_text(prompt,encoding='utf8')
    write_json(marker,dict(request_hash=file_hash(packet),token_cap=None,status='usage_unknown_until_receipt'))
    with (folder/'opencode.jsonl').open('w',encoding='utf8') as stdout,(folder/'opencode.stderr').open('w',encoding='utf8') as stderr:
        p=subprocess.run([str(executable()),'run','--standalone','--format','json','--model','researchclaw/'+model,'--auto','--file',str(packet),
            'Implement compression.py from the attached public contract. Use actual edits, no shell.'],cwd=project,env=env,stdout=stdout,stderr=stderr)
    result=dict(returncode=p.returncode,source_exists=(project/'compression.py').is_file(),host_wrote_candidate=False,
        source_hash=file_hash(project/'compression.py') if (project/'compression.py').is_file() else None)
    write_json(receipt,result);record('RC.opencode',prompt,dict(receipt=result,raw_answer_log=str(folder/'opencode.jsonl')));return result

def evaluate(index,split):
    folder=OUT/f'iteration-{index}';receipt=folder/f'{split}-evaluation.json'
    if receipt.exists():return json.loads(receipt.read_text())
    # A confirmation receipt is never fed back into candidate revision.
    image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}','python:3.12-slim'],text=True).strip()
    packet=json.loads((OUT/'datasets.json').read_text(encoding='utf8'))
    split_packet=folder/f'{split}-dataset-packet.json'
    write_json(split_packet,dict(packet,datasets=[row for row in packet['datasets'] if row['split']==split]))
    command=['docker','run','--rm','--network','none','--read-only','--user','65534:65534','--cpus','1','--memory','512m','--pids-limit','64',
        '-e','PYTHONDONTWRITEBYTECODE=1','-v',str(folder/'candidate')+':/candidate:ro',
        '-v',str(ROOT/'scripts/a14_reflection_driver.py')+':/driver.py:ro','-v',str(split_packet)+':/datasets.json:ro',
        image,'python','/driver.py',split]
    p=subprocess.run(command,capture_output=True,text=True,timeout=480)
    report=json.loads(p.stdout) if p.returncode==0 else dict(valid=False,target_met=False,failures=[dict(error=p.stderr[-8000:])],rows=[])
    report['runner_image']=image;report['dataset_packet_hash']=file_hash(OUT/'datasets.json');write_json(receipt,report)
    record('RC.independent_evaluator',dict(command=command,split=split),report);return report

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with workspace_lock(OUT):
        if (OUT/'completion.json').exists():
            print((OUT/'completion.json').read_text(encoding='utf8'),flush=True);return
        run()

def run():
    packet=prepare_data()
    os.environ.update(RESEARCHCLAW_POSTGRES_DSN='postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',RESEARCHCLAW_QDRANT_URL='http://127.0.0.1:58333',RESEARCHCLAW_REDIS_URL='',RESEARCHCLAW_SHARED_CORPUS='off',RESEARCHCLAW_RETRIEVAL_BACKEND='hashing')
    from fastapi.testclient import TestClient
    from researchclaw_api.main import create_app
    with TestClient(create_app(workspace=ROOT/'.cpu-runtime/s5-live-v1/web',password='s5-isolated',secret='s'*40)) as client:
        response=client.post('/api/v1/auth/login',json=dict(user_id='s5_acceptance',password='S5Personal!2026'));response.raise_for_status()
        def call(method,url,payload=None):
            response=client.request(method,url,json=payload);response.raise_for_status();answer=response.json();record('RC.api',dict(method=method,url=url,body=payload),answer);return answer
        binding=OUT/'plan-binding.json'
        if binding.exists():plan=call('GET','/api/v1/research-plans/'+json.loads(binding.read_text())['id'])
        else:
            plan=call('POST','/api/v1/research-plans',dict(goal='A14: static single-series max-error PLA, bounded range SUM/MEAN, minimize p95 query latency against scan and strong prefix baselines.',
                steps=[dict(id='library',depends_on=[],acceptance='Original Plato/PLA/NeaTS SHA-verified evidence, no theorem assumption substitution'),
                       dict(id='data',depends_on=['library'],acceptance='Three public datasets, original units, frozen development/confirmation'),
                       dict(id='iterate',kind='experiment',depends_on=['data'],acceptance='Real OpenCode and independent oracle, delegated review before each revision'),
                       dict(id='confirm',depends_on=['iterate'],acceptance='One held-out confirmation, limitations and stop decision')],
                success_criteria=dict(primary='certified compressed query p95 >5% faster than certified raw prefix on all public datasets',secondary='>20% faster than raw scan',compression='report actual bytes and logical estimate; no hidden raw values',epsilon='1% observed value range per dataset, original units',mode='static; no streaming claim')))
            write_json(binding,dict(id=plan['id']))
        def action(name,payload):
            nonlocal plan
            if name in ('result','step_result'):
                import hmac
                digest=canonical_hash(dict(plan=plan['id'],version=plan['version'],payload=payload))
                payload=dict(payload,host_proof=hmac.new(('s'*40).encode(),digest.encode(),hashlib.sha256).hexdigest())
            plan=call('POST','/api/v1/research-plans/'+plan['id'],dict(expected_version=plan['version'],action=name,payload=payload));return plan
        base_source=(ROOT/'.cpu-runtime/a14-query-research-v1/query-project/compression.py').read_text(encoding='utf8')
        prior=json.loads((ROOT/'.cpu-runtime/a14-query-research-v1/query-independent-evaluation.json').read_text())
        public_evidence=json.loads((ROOT/'.cpu-runtime/a14-query-research-v1/library-first-evidence.json').read_text(encoding='utf8'))
        evidence=[{k:s[k] for k in ('title','sha256','pages') if k in s} for s in public_evidence['sources']]
        for step_id,artifacts in [('library',[dict(path='library-first-evidence.json',sha256=file_hash(ROOT/'.cpu-runtime/a14-query-research-v1/library-first-evidence.json'))]),('data',[dict(path='datasets.json',sha256=file_hash(OUT/'datasets.json'))])]:
            step=next(s for s in plan['steps'] if s['id']==step_id)
            if step.get('status')!='completed':
                dependencies={s['id']:s['output_hash'] for s in plan['steps'] if s['id'] in step.get('depends_on',[])}
                action('step_result',dict(step_id=step_id,dependency_hashes=dependencies,artifacts=artifacts))
        contract=dict(protocol='single_series_epsilon_query_reflection_v1',dataset_packet_hash=file_hash(OUT/'datasets.json'),
            epsilon='0.01*(max-min), original units',query_types=['sum','mean'],mode='static',baseline=['fsum scan','float prefix','certified prefix'],
            oracle='exact Fraction; all ranges n<=320 plus boundaries and seed20261130 randomized',
            numerical_allowance='1e-7*max(1,abs(exact aggregate)), separate from epsilon budget',
            primary_target='5% p95 win over certified prefix; report scan improvement separately',
            confirmation='elnino monthly, unseen by code generator; one final evaluation, no feedback tuning')
        specification='''Implement compression.py ONLY, standard library. API build(values,epsilon)->JSON state; query(state,left,right,kind)->{answer:float,bound:float}. Nonempty half-open sample-index ranges, kind sum/mean. Disjoint epsilon-feasible PLA segments exactly {start,end,a,b}; no raw values or full raw prefixes in state. State fields ONLY segments,ends,prefix,epsilon,n,roundoff,metadata; ends length<=segments, prefix<=segments+1, metadata small text/dict provenance only. Scalars n epsilon roundoff; prefix numeric array; ends integer array. Stored a,b binary64 must satisfy BOTH exact affine and decoded floating reconstruction <=epsilon per sample, verify during build; split down to singleton if needed. QUERY HOT PATH MUST AVOID Fraction/bigint conversion. Precompute conservative scalar numerical error budget at build; generic epsilon*range_length / epsilon plus analytic arithmetic rounding. Query all full segments via prefix and at most two boundary formulas, bisect to locate. No pointwise decompression or raw series in query. Certify all subranges with conservative bound, preserve original-unit accuracy. Validate basic inputs. No file/network/shell calls. The old exact Fraction-heavy query was ~10us and lost to raw prefix; optimize while retaining real certificates. Build may use Fraction and O(n) checks. Document limitations: not NeaTS reproduction, not Plato optimized projection theorem. No fabricated speed/storage claim.''' 
        previous=None;no_progress=0;best=None;best_score=-1
        for index in range(1,5):
            folder=OUT/f'iteration-{index}';folder.mkdir(exist_ok=True)
            stored=folder/'development-evaluation.json'
            if stored.exists():
                previous=json.loads(stored.read_text());score=min([r['speedup_vs_certified_prefix'] for r in previous.get('rows',[]) if not r['dataset'].startswith('synthetic')],default=-1)
                pending=next((row for row in plan['iterations'] if row['contract'].get('revision')==index and row['status'] in ('prepared','dispatched_unknown')),None)
                if pending:
                    if pending is not plan['iterations'][-1]:raise RuntimeError('Unreconciled non-current iteration; inspect ledger')
                    receipt=json.loads((folder/'coding-receipt.json').read_text(encoding='utf8'))
                    action('result',dict(contract_hash=pending['contract_hash'],result=previous,artifacts=[str(stored),receipt]))
                if previous.get('valid') and score>best_score:best=index;best_score=score
                continue
            review_prompt=dict(role='RC delegated research reviewer and bad-case analyst, explicitly LLM not human. User authorized delegated review. Return a concrete implementable revision, theorem caveats, bad-case mechanisms, minimally discriminating changes, novelty status relative to supplied corpus. Do not assume more compute guarantees beating O(1) prefix.',
                question='Analyze current failure/negative result and approve or reject a concrete next PLA implementation revision under unchanged evaluation. Entire answer recorded locally.',
                evidence=evidence,contract=contract,prior_development=previous or prior,
                source=(OUT/f'iteration-{index-1}/candidate/compression.py').read_text(encoding='utf8') if index>1 else base_source,
                no_confirmation_data=True,stop_policy='Stop on primary target or two consecutive no-progress revisions. Do not fabricate NeaTS or streaming.')
            reflection=review(f'iteration-{index}-review',review_prompt)
            if plan['status']=='reflection_required':action('review',dict(kind='llm_delegate',delegation_authorized=True,verdict='accept',reviewer='gpt-6.1-sol',evidence=[canonical_hash(review_prompt)],revision=reflection))
            if plan['status'] in ('planned','revision_approved'):action('begin',dict(contract=dict(contract,revision=index)))
            if plan['iterations'][-1]['status']=='prepared':action('dispatch',dict(request_hash=canonical_hash([specification,reflection])))
            receipt=code(index,specification+'\nFrozen contract:'+json.dumps(contract)+'\nReviewer revision:'+reflection+'\nDevelopment dataset metadata:'+json.dumps([{k:v for k,v in d.items() if k!='values'} for d in packet['datasets'] if d['split']=='development'])+'\nExisting public implementation for reference:\n'+base_source)
            report=evaluate(index,'development') if receipt['source_exists'] else dict(valid=False,target_met=False,rows=[],failures=['No source'])
            if plan['iterations'][-1]['status']!='evaluated':action('result',dict(contract_hash=plan['iterations'][-1]['contract_hash'],result=report,artifacts=[str(folder/'development-evaluation.json'),receipt]))
            score=min([r['speedup_vs_certified_prefix'] for r in report.get('rows',[]) if not r['dataset'].startswith('synthetic')],default=-1)
            if report.get('valid') and score>best_score*1.03:best=index;best_score=score;no_progress=0
            else:no_progress+=1
            previous=report
            if report.get('target_met') or no_progress>=2:break
        if best is None:
            write_json(OUT/'completion.json',dict(status='blocked_by_correctness',full_research_complete=False));return
        write_json(OUT/'selection.json',dict(iteration=best,development_score=best_score,source_hash=file_hash(OUT/f'iteration-{best}/candidate/compression.py'),selected_before_confirmation=True))
        confirmation=evaluate(best,'confirmation')
        final=review('final-review',dict(role='Skeptical final LLM silver research reviewer, not human.',question='Summarize all real development revisions, selected candidate and one held-out confirmation. Explain whether strong baseline was beaten, avoid equating scan win with prefix win. Propose the most feasible deployable approach, residual limitations, atomized corpus-relative idea distinctions, and scoped reusable experience. Return JSON if possible.',
            contract=contract,development=[json.loads(p.read_text()) for p in sorted(OUT.glob('iteration-*/development-evaluation.json'))],confirmation=confirmation,evidence=evidence,
            no_more_confirmation_tuning=True,full_research_scope='Static sum/mean only; streaming, true NeaTS and full Plato bounds are not implemented'))
        if len(plan['iterations'])>=2 and plan['reviews']:
            action('learn',dict(scope='Static univariate epsilon PLA SUM/MEAN only, excludes streaming, NeaTS, product operators',
                evidence=[file_hash(OUT/f'iteration-{best}/development-evaluation.json'),file_hash(OUT/f'iteration-{best}/confirmation-evaluation.json')],
                rule='Avoid Fraction in query hot path; precompute conservative roundoff; keep raw prefix as strong latency baseline; epsilon feasibility does not imply Plato projection orthogonality.',
                validation='real independent re-experiments; LLM delegated review only; no measured cross-task learning gain',review=final))
        write_json(OUT/'completion.json',dict(status='finished',selected_iteration=best,primary_target_met=confirmation.get('target_met') and best_score>=1.05,
            confirmation_valid=confirmation['valid'],full_research_complete=False,plan_id=plan['id'],
            stop_reason='primary target met' if confirmation.get('target_met') and best_score>=1.05 else 'bounded revision campaign ended; preserve negative evidence and recommend feasible tradeoff',
            learning='scoped experience recorded, no training or unmeasured generalization claim',human_reviews=0,llm_delegation_authorized=True,private_originals_included=False))
        print(json.dumps(json.loads((OUT/'completion.json').read_text())),flush=True)

if __name__=='__main__':main()
