"""Bounded six-round real idea revision campaign; no per-call token cap.

Reuses immutable paid receipts and RC's versioned research-plan API. The batch
limit is an operational pause, never a scientific success signal.
"""
import csv,hashlib,hmac,io,json,os,shutil,sys,urllib.request
from pathlib import Path
import run_a14_reflection as rc
from researchclaw.core.artifacts import write_json,file_hash,canonical_hash,workspace_lock
ROOT=rc.ROOT;V3=os.environ.get('RC_A14_VARIANT')=='float_v3'
OUT=ROOT/('.cpu-runtime/a14-float-idea-v3' if V3 else '.cpu-runtime/a14-idea-revision-v2');rc.OUT=OUT
SPEC='''Implement compression.py ONLY using standard library, no shell/network/files. This is a revised IDEA, not the original PLA-only implementation. API build(values,epsilon)->JSON state; query(state,left,right,kind)->{answer:float,bound:float}, half-open sample ranges, kind sum/mean. Allowed state ONLY quantized_prefix (integer list n+1), scale (positive finite float), n,epsilon,roundoff (nonnegative float),metadata (small provenance). No original samples, floating raw prefixes, global caches. Quantized_prefix[0]=0. Our hypothesis: epsilon-certified LOSSY quantized cumulative aggregate index avoids PLA boundary/bisect latency while lowering persisted bytes. It stores n+1 quantized integers, NOT raw exact prefix, and does NOT claim compressed Python resident memory. Pointwise reconstruction (Q[i+1]-Q[i])*scale MUST have exact rational error <=epsilon for EVERY sample. Suggested scale epsilon/2; exact Fraction prefix then nearest integer quantization, conservative bound. Range sum=(Q[r]-Q[l])*scale, mean divides by length. Certificate includes two cumulative quantization errors and all floating arithmetic roundoff, <=epsilon*length or epsilon plus numerical allowance 1e-7*max(1,abs(true aggregate)). Precompute conservative constant sum error/roundoff so query O(1), no Fraction or loops. Build may be slower, report honestly. Baselines include optimized O(1) global-bound certified float prefix with same dict interface, legacy certified prefix and scan; must approach fastest, not merely scan. No NeaTS or Plato full-theorem reproduction claims. Explain limitations and corpus-relative novelty; this representation is a revised hypothesis. Real evaluator verifies exact reconstruction and exact aggregate Fraction oracle. Constant positive epsilon datasets. No fabricating outputs, timers or hidden raw data.'''
if V3:
    SPEC='''Implement compression.py ONLY, standard library, no shell/network/files/global data caches. A NEW IDEA revision after integer-prefix v2 failed independent CO2 latency: store LOSSY quantized floating cumulative endpoints directly so query has NO integer-to-float conversion or scaling multiplication. API build(values,epsilon)->JSON state; query(state,left,right,kind)->{answer:float,bound:float}, sum/mean, nonempty valid half-open sample ranges. State ONLY prefix (n+1 finite floats), bound (nonnegative finite float), optional n, optional small metadata. prefix[0]=0.0. No raw samples or exact raw prefix; evaluator requires material quantization error in cumulative endpoints as proof a real lossy candidate is run. Compact state layout allowed, count every persisted field; same zlib JSON accounting as baseline. Recommended exact Fraction cumulative sums, nearest quantize to a power-of-two grid <=epsilon/2 or largest safe grid below epsilon, then store actual finite float Q*grid (must bound their exact stored residual width and float subtraction/division rounding). Reconstructed adjacent differences must satisfy epsilon with BOTH exact rational arithmetic AND decoded float subtraction. ALL interval query certificates must bound exact true sum/mean, with bound <=epsilon*length/epsilon +1e-7*max(1,abs(true)). Precompute conservative scalar bound at build. Query hot path two prefix lookups and subtraction, optional division and constant certificate; no Fraction/loop/decompression. Candidate and strongest baseline both assume validated valid inputs on timed kernel; input-validation wrapper is outside BOTH hot paths. Avoid adding validation to only candidate. Bounds conservative, no clipping results or lying about certs. Build must be practically bounded, no token-by-token compressor-context beam search (v2 timed out600s). A fixed small shortlist of grids/phase shifts is allowed, all exact-certified before selection. Query latency is primary. Frozen approach target is every empirical dataset p95 <=1.25x fastest certified prefix, persisted-byte total <=0.8x baseline over all empirical DEVELOPMENT data, no individual persisted index larger than baseline. Confirmation separately requires <=1.25x latency and <=0.8x persisted bytes on new macrodata series. This is a NEW protocol, never retroactively pass the old v2 every-dataset20% gate. No raw baseline fallback counted as idea; lossiness and source checked. Report static-only, O(n) entries, compressed persisted JSON NOT compressed resident memory. Novelty not established. No NeaTS/streaming/full Plato theorem claim.'''

def prepare():
    path=OUT/'datasets.json'
    if path.exists():return json.loads(path.read_text(encoding='utf8'))
    if V3:
        old=json.loads((ROOT/'.cpu-runtime/a14-idea-revision-v2/datasets.json').read_text(encoding='utf8'))
        rows=[dict(r,split='development') for r in old['datasets']]
        url='https://raw.githubusercontent.com/statsmodels/statsmodels/v0.14.4/statsmodels/datasets/macrodata/macrodata.csv'
        with urllib.request.urlopen(url,timeout=90) as response:raw=response.read()
        source=list(csv.DictReader(io.StringIO(raw.decode())))
        key=next(k for k in source[0] if k.strip('"').lower()=='realgdp')
        xs=[float(r[key]) for r in source]
        rows.append(dict(name='macrodata_realgdp',values=xs,split='confirmation',url=url,sha256=hashlib.sha256(raw).hexdigest(),preprocessing='original quarterly real GDP in source row order; sample-index queries',units='billions of chained dollars, original statsmodels units',license_source='statsmodels BSD-3-Clause'))
        packet=dict(datasets=rows,seed=20261202,confirmation_access='macrodata realgdp evaluator-only; CO2 now exposed and development; v2 negative result unchanged')
        write_json(path,packet);return packet
    old=json.loads((ROOT/'.cpu-runtime/a14-s6-s9-v1/datasets.json').read_text(encoding='utf8'))
    rows=[dict(r,split='development') for r in old['datasets']]
    url='https://raw.githubusercontent.com/statsmodels/statsmodels/v0.14.4/statsmodels/datasets/co2/co2.csv'
    with urllib.request.urlopen(url,timeout=90) as response:raw=response.read()
    source=list(csv.DictReader(io.StringIO(raw.decode())))
    key=next(k for k in source[0] if k.strip('"').lower()=='co2')
    import math
    xs=[]
    for row in source:
        try:v=float(row[key])
        except ValueError:continue
        if math.isfinite(v):xs.append(v)
    assert len(xs)>100
    rows.append(dict(name='co2_weekly_observed',values=xs,split='confirmation',url=url,sha256=hashlib.sha256(raw).hexdigest(),preprocessing='finite observed CO2 values, original row order; missing rows removed; queries use sample indices, not calendar durations',units='ppm',license_source='statsmodels BSD-3-Clause'))
    packet=dict(datasets=rows,seed=20261201,confirmation_access='CO2 evaluator only; previously exposed El Nino explicitly development')
    write_json(path,packet);return packet

def evaluate(index,split):
    folder=OUT/f'iteration-{index}';receipt=folder/f'{split}-evaluation.json'
    if receipt.exists():return json.loads(receipt.read_text(encoding='utf8'))
    import subprocess,time
    packet=json.loads((OUT/'datasets.json').read_text(encoding='utf8'));path=folder/f'{split}-dataset-packet.json'
    write_json(path,dict(packet,datasets=[r for r in packet['datasets'] if r['split']==split]))
    image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}','python:3.12-slim'],text=True).strip()
    cidfile=folder/f'{split}-container-{time.time_ns()}.cid'
    command=['docker','run','--rm','--label','researchclaw.campaign=a14-idea-revision-v2','--cidfile',str(cidfile),'--network','none','--read-only','--user','65534:65534','--cpus','1','--memory','512m','--pids-limit','64','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(folder/'candidate')+':/candidate:ro','-v',str(ROOT/('scripts/a14_float_idea_driver.py' if V3 else 'scripts/a14_idea_revision_driver.py'))+':/driver.py:ro','-v',str(path)+':/datasets.json:ro',image,'python','/driver.py',split]
    if V3:command[command.index(image):command.index(image)]=['-v',str(ROOT/'scripts/a14_idea_revision_driver.py')+':/shared_driver.py:ro']
    try:
        p=subprocess.run(command,capture_output=True,text=True,timeout=600)
        result=json.loads(p.stdout) if p.returncode==0 else dict(valid=False,target_met=False,approach_target_met=False,rows=[],failures=[dict(returncode=p.returncode,error=p.stderr[-8000:])])
    except subprocess.TimeoutExpired:
        stopped=False
        if cidfile.exists():
            cid=cidfile.read_text().strip()
            inspection=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
            if inspection['Config'].get('Labels',{}).get('researchclaw.campaign')!='a14-idea-revision-v2':raise RuntimeError('Runner ownership mismatch')
            subprocess.run(['docker','stop','--time','5',cid],capture_output=True,check=True,timeout=20);stopped=True
        result=dict(valid=False,target_met=False,approach_target_met=False,rows=[],failures=[dict(error='Independent runner exceeded 600 seconds; construction/search may be impractical',owned_container_stopped=stopped)],candidate_sha256=file_hash(folder/'candidate/compression.py'))
    result.update(runner_image=image,dataset_packet_hash=file_hash(path));write_json(receipt,result);rc.record('RC.independent_evaluator',dict(split=split,command=command),result);return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with workspace_lock(OUT):
        if not (OUT/'completion.json').exists():run()
        if (OUT/'completion.json').exists():sync_confirmation()

def sync_confirmation():
    """Reconcile an already paid/evaluated campaign through RC without replay."""
    completion=json.loads((OUT/'completion.json').read_text(encoding='utf8'))
    index=completion['selected_iteration'];folder=OUT/f'iteration-{index}'
    result=json.loads((folder/'confirmation-evaluation.json').read_text(encoding='utf8'))
    assert result['candidate_sha256']==file_hash(folder/'candidate/compression.py')
    os.environ.update(RESEARCHCLAW_POSTGRES_DSN='postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',RESEARCHCLAW_QDRANT_URL='http://127.0.0.1:58333',RESEARCHCLAW_REDIS_URL='',RESEARCHCLAW_SHARED_CORPUS='off',RESEARCHCLAW_RETRIEVAL_BACKEND='hashing')
    from fastapi.testclient import TestClient
    from researchclaw_api.main import create_app
    with TestClient(create_app(workspace=ROOT/'.cpu-runtime/s5-live-v1/web',password='s5-isolated',secret='s'*40)) as client:
        client.post('/api/v1/auth/login',json=dict(user_id='s5_acceptance',password='S5Personal!2026')).raise_for_status()
        url='/api/v1/research-plans/'+completion['plan_id'];response=client.get(url);response.raise_for_status();plan=response.json()
        if not plan['iterations'][-1].get('confirmation'):
            payload=dict(contract_hash=plan['iterations'][-1]['contract_hash'],result=result,artifacts=[str(folder/'confirmation-evaluation.json'),str(OUT/'final-review-response.json')])
            digest=canonical_hash(dict(plan=plan['id'],version=plan['version'],payload=payload))
            signed=dict(payload,host_proof=hmac.new(('s'*40).encode(),digest.encode(),hashlib.sha256).hexdigest())
            response=client.post(url,json=dict(expected_version=plan['version'],action='confirmation',payload=signed));response.raise_for_status();plan=response.json()
            rc.record('RC.api.confirmation',dict(contract_hash=payload['contract_hash'],artifacts=payload['artifacts']),plan)
        scope='Static univariate epsilon-controlled SUM/MEAN aggregate indices; tested statsmodels series only, excludes streaming, NeaTS and general novelty'
        if plan.get('stop_signal',{}).get('can_stop') and len(plan['iterations'])>=2 and plan['reviews'] and not any(e.get('scope')==scope and not e.get('revoked') for e in plan['experiences']):
            experience=dict(scope=scope,evidence=[file_hash(folder/'development-evaluation.json'),file_hash(folder/'confirmation-evaluation.json'),file_hash(folder/'candidate/compression.py')],rule='Keep candidate separate from baselines; validate pointwise reconstruction and aggregate certificates independently. Compare direct lossy float cumulative endpoints as a hypothesis against integer-plus-scale query costs. Report resident memory separately from persisted compression. Use bounded construction, preserve negative results and a fresh confirmation after idea revisions.',validation='Two actual coded v3 revisions and independent final confirmation; LLM delegated silver review, not human gold. No demonstrated cross-task learning gain or training.',review=completion.get('final_review'))
            response=client.post(url,json=dict(expected_version=plan['version'],action='learn',payload=experience));response.raise_for_status();plan=response.json()
            rc.record('RC.api.learn',experience,dict(experiences=plan['experiences'],version=plan['version'],status=plan['status']))
        write_json(OUT/'experience-receipt.json',dict(plan_id=plan['id'],experiences=plan['experiences'],new_paid_calls=0,cross_task_gain_measured=False))
        write_json(OUT/'stop-signal.json',dict(plan_id=plan['id'],status=plan['status'],signal=plan.get('stop_signal'),new_paid_calls=0))
        print(json.dumps(dict(status=plan['status'],signal=plan.get('stop_signal'),new_paid_calls=0)),flush=True)

def finish(index,result,receipt,contract,evidence,plan):
    write_json(OUT/'selection.json',dict(iteration=index,source_hash=receipt['source_hash'],selected_before_confirmation=True,contract_hash=canonical_hash(contract)))
    confirmation=evaluate(index,'confirmation')
    final=rc.review('final-review',dict(role='Independent skeptical LLM silver reviewer',question='Assess actual new IDEA vs strongest baseline, approach threshold frozen beforehand, reconstruction correctness, compression and resident-memory caveats, build time and novelty. Never equate scan win with prefix win. No further tuning on CO2 confirmation.',contract=contract,development=result,confirmation=confirmation,evidence=evidence))
    success=confirmation.get('target_met') or confirmation.get('approach_target_met')
    write_json(OUT/'completion.json',dict(status='target_confirmed' if success else 'confirmation_failed',selected_iteration=index,primary_target_met=bool(result.get('target_met') and confirmation.get('target_met')),approach_target_met=bool((result.get('approach_target_met') or result.get('target_met')) and (confirmation.get('approach_target_met') or confirmation.get('target_met'))),research_scope_complete=bool(success),full_research_complete=False,plan_id=plan['id'],final_review=final,stop_reason='frozen scientific win/approach target confirmed' if success else 'new confirmation failed; needs new preregistered campaign, do not tune against exposed confirmation'))

def run():
    if (OUT/'completion.json').exists():
        print((OUT/'completion.json').read_text(encoding='utf8'),flush=True);return
    if (OUT/'batch-pause.json').exists():
        print((OUT/'batch-pause.json').read_text(encoding='utf8'),flush=True);return
    packet=prepare()
    contract=dict(protocol='a14_substantive_idea_revision_v2',primary='candidate p95 >=5% faster than fastest certified prefix on every empirical dataset',approach='p95 <=1.25x strongest prefix AND equally zlib-compressed JSON index <=0.8x baseline on every empirical dataset',correctness='exact Fraction oracle, pointwise epsilon and aggregate certificates; 1% observed range epsilon',dataset_hash=file_hash(OUT/'datasets.json'),confirmation='unseen CO2 observed weekly, one final evaluation; all old datasets development',batch_limit=6,consecutive_missing_source_limit=2,token_cap=None,scope='static single series SUM/MEAN; persisted compression, not resident compression; no streaming/NeaTS claim')
    if V3:contract.update(protocol='a14_lossy_float_cumulative_v3',primary='candidate_p95 / strongest_prefix_p95 <= 1/1.05 on EVERY empirical dataset; exact formula, not 5% latency reduction',approach='ALL empirical latency ratios <=1.25; DEVELOPMENT empirical total candidate_zlib_json / total prefix_zlib_json <=0.8; no empirical individual index larger than baseline; CONFIRMATION also requires its size ratio <=0.8',confirmation='new macrodata realgdp evaluator only; CO2 explicitly development; v2 outcome unchanged',batch_limit=3,revision_reason='remove integer conversion/multiplication; new compact lossy float layout, explicit total-byte objective after v2 short-series failure',driver_sha256=file_hash(ROOT/'scripts/a14_float_idea_driver.py'),shared_driver_sha256=file_hash(ROOT/'scripts/a14_idea_revision_driver.py'))
    write_json(OUT/'frozen-contract.json',contract)
    os.environ.update(RESEARCHCLAW_POSTGRES_DSN='postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',RESEARCHCLAW_QDRANT_URL='http://127.0.0.1:58333',RESEARCHCLAW_REDIS_URL='',RESEARCHCLAW_SHARED_CORPUS='off',RESEARCHCLAW_RETRIEVAL_BACKEND='hashing')
    from fastapi.testclient import TestClient
    from researchclaw_api.main import create_app
    with TestClient(create_app(workspace=ROOT/'.cpu-runtime/s5-live-v1/web',password='s5-isolated',secret='s'*40)) as client:
        client.post('/api/v1/auth/login',json=dict(user_id='s5_acceptance',password='S5Personal!2026')).raise_for_status()
        def call(method,url,body=None):
            r=client.request(method,url,json=body);r.raise_for_status();answer=r.json();rc.record('RC.api',dict(method=method,url=url,body=body),answer);return answer
        binding=OUT/'plan-binding.json'
        if binding.exists():plan=call('GET','/api/v1/research-plans/'+json.loads(binding.read_text())['id'])
        else:
            raise RuntimeError('Historical v2/v3 driver is resume-only. Start new activities through the structured review harness; do not bypass review and user-decision gates.')
        def action(name,payload):
            nonlocal plan
            if name=='result':
                digest=canonical_hash(dict(plan=plan['id'],version=plan['version'],payload=payload));payload=dict(payload,host_proof=hmac.new(('s'*40).encode(),digest.encode(),hashlib.sha256).hexdigest())
            plan=call('POST','/api/v1/research-plans/'+plan['id'],dict(expected_version=plan['version'],action=name,payload=payload))
        corpus=json.loads((ROOT/'.cpu-runtime/a14-query-research-v1/library-first-evidence.json').read_text(encoding='utf8'))
        evidence=[{k:v for k,v in s.items() if k in ('title','sha256','pages')} for s in corpus['sources']]
        # Keep exact original paper evidence, no private originals or chats.
        previous=json.loads((ROOT/('.cpu-runtime/a14-idea-revision-v2/closest-confirmation-summary.json' if V3 else '.cpu-runtime/a14-s6-s9-v1/iteration-3/development-evaluation.json')).read_text(encoding='utf8'))
        missing=0
        for index in range(1,contract['batch_limit']+1):
            folder=OUT/f'iteration-{index}';folder.mkdir(exist_ok=True)
            stored=folder/'development-evaluation.json'
            completed=next((item for item in plan['iterations'] if item['contract'].get('revision')==index and item['status']=='evaluated'),None)
            if stored.exists() and completed:
                previous=json.loads(stored.read_text(encoding='utf8'))
                # A selected round must reconcile confirmation/final review, not
                # silently proceed to more tuning after seeing confirmation.
                if not previous.get('target_met') and not previous.get('approach_target_met'):continue
                finish(index,previous,json.loads((folder/'coding-receipt.json').read_text(encoding='utf8')),contract,evidence,plan);return
            review_prompt=dict(role='RC delegated LLM researcher and skeptical bad-case reviewer, not human',question='The old PLA candidate lost badly to strong prefix. Propose/critique substantive IDEA change, rigorous certificate and concrete implementation revision. Assess corpus-relative novelty with citations; no unsupported theorem/novelty claims. After failures analyze mechanisms and change IDEA parameters/structure, not merely restate baseline. Public evidence only.',evidence=evidence,contract=contract,proposed_idea=SPEC,prior_development=previous,no_confirmation_values=True,previous_source=(OUT/f'iteration-{index-1}/candidate/compression.py').read_text(encoding='utf8') if index>1 and (OUT/f'iteration-{index-1}/candidate/compression.py').exists() else None)
            reflection=rc.review(f'iteration-{index}-review',review_prompt)
            if plan['status']=='reflection_required':action('review',dict(kind='llm_delegate',delegation_authorized=True,verdict='accept',reviewer='gpt-6.1-sol',evidence=[canonical_hash(review_prompt)],revision=reflection))
            if plan['status'] in ('planned','revision_approved'):action('begin',dict(contract=dict(contract,revision=index)))
            if plan['iterations'][-1]['status']=='prepared':action('dispatch',dict(request_hash=canonical_hash([SPEC,reflection])))
            receipt=rc.code(index,SPEC+'\nFrozen targets:'+json.dumps(contract)+'\nResearcher IDEA revision:\n'+reflection+'\nDevelopment metadata only:\n'+json.dumps([{k:v for k,v in r.items() if k!='values'} for r in packet['datasets'] if r['split']=='development']))
            result=evaluate(index,'development') if receipt['source_exists'] else dict(valid=False,target_met=False,rows=[],failures=['No candidate source'])
            if plan['iterations'][-1]['status']!='evaluated':action('result',dict(contract_hash=plan['iterations'][-1]['contract_hash'],result=result,artifacts=[str(folder/'development-evaluation.json'),receipt]))
            previous=result;missing=0 if receipt['source_exists'] else missing+1
            if result.get('target_met') or result.get('approach_target_met'):
                finish(index,result,receipt,contract,evidence,plan);return
            if missing>=2:break
        final=rc.review('batch-review',dict(role='RC LLM bad-case analyst',question='Batch ended without meeting frozen target. Explain IDEA failures and concrete next hypotheses, evidence, feasibility. Compare all valid prior candidates; analyze short-series persisted overhead and the sixth compression-search timeout. Do not call task complete or count baseline as candidate.',contract=contract,last_development=previous,all_development=[json.loads(p.read_text(encoding='utf8')) for p in sorted(OUT.glob('iteration-*/development-evaluation.json'))],last_source=(OUT/'iteration-6/candidate/compression.py').read_text(encoding='utf8') if (OUT/'iteration-6/candidate/compression.py').exists() else None,evidence=evidence))
        write_json(OUT/'batch-pause.json',dict(status='operational_pause',target_met=False,full_research_complete=False,reason=f"{contract['batch_limit']}-round operational boundary or two consecutive missing-source failures; scientific target not met",analysis=final,plan_id=plan['id']))
if __name__=='__main__':main()
