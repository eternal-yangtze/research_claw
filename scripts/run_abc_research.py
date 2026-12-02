"""Finite, paired, isolated ABC time-series acceptance campaign.

Commands prepare / pilot / main / confirm / judge / report are resumable.
No outcome-dependent budget expansion; no private A14 data leaves the host.
"""
import argparse
import copy
import csv
import io
import json
import math
import random
import shutil
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse
from dotenv import dotenv_values
from researchclaw.core.artifacts import canonical_hash,file_hash,write_json,workspace_lock
from researchclaw.experiments.abc_harness import visible_packet,paid_operation,parse_object,validate_plan,validate_review,validate_candidate
from researchclaw.experiments.review_harness import OpenCodeRevision
import run_packed_research as packed

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.cpu-runtime/abc-v08'
CONFIGS=[dict(id='ordinary',epsilon_fraction=.01,query_mix='uniform'),dict(id='tight',epsilon_fraction=.001,query_mix='uniform'),dict(id='short',epsilon_fraction=.01,query_mix='short')]
SEED=ROOT/'.cpu-runtime/packed-research-v7/iteration-1/candidate/compression.py'


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def model_call(folder,packet,timeout=180):
    def result_fields(result):
        return dict(text=result['choices'][0]['message']['content'],usage=result.get('usage'),requested_model='gpt-6.1-sol',served_model=result.get('model'),fingerprint=result.get('system_fingerprint'),temperature=0,token_cap=None)
    if (folder/'provider-response.json').exists() and not (folder/'receipt.json').exists():
        marker=read(folder/'dispatch.json')
        if marker['request_hash']!=canonical_hash(packet):raise ValueError('Recovery request changed')
        write_json(folder/'receipt.json',dict(request_hash=canonical_hash(packet),elapsed_seconds=max(0,(folder/'provider-response.json').stat().st_mtime-marker['started']),result=result_fields(read(folder/'provider-response.json')),reconciled_from_saved_provider_response=True))
    def action():
        values=dotenv_values(ROOT/'.env');base=values['RESEARCHCLAW_MODEL_BASE_URL'];model=values['RESEARCHCLAW_MODEL_NAME']
        if urlparse(base).hostname!='newapi.dragon3api.com' or model!='gpt-6.1-sol':raise ValueError('Authorization mismatch')
        payload=dict(model=model,messages=[dict(role='user',content=json.dumps(packet,ensure_ascii=False))],temperature=0)
        req=urllib.request.Request(base.rstrip('/')+'/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+values['RESEARCHCLAW_MODEL_API_KEY']})
        with urllib.request.urlopen(req,timeout=timeout) as response:result=json.load(response)
        write_json(folder/'provider-response.json',result)
        return result_fields(result)
    return paid_operation(folder,packet,action)


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    url='https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv'
    with urllib.request.urlopen(url,timeout=90) as response:raw=response.read()
    # Store exact public acquisition, not preprocessed private records.
    (OUT/'ETTh1.csv').write_bytes(raw)
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf8'))))
    values=[float(r['OT']) for r in rows]
    assert len(values)>=16384 and all(math.isfinite(x) for x in values)
    data=dict(development=values[:4096],confirmation=values[8192:12288],source=url,variable='OT',units='oil temperature; source dataset units retained',preprocessing='original row order; no scaling/imputation; disjoint contiguous slices [0,4096),[8192,12288)',raw_sha256=file_hash(OUT/'ETTh1.csv'),license_note='Public ETDataset source; redistribution/license must be independently reviewed before product bundling',first_timestamp=rows[0]['date'],confirmation_timestamp=rows[8192]['date'])
    write_json(OUT/'data.json',data)
    literature=read(ROOT/'.cpu-runtime/a14-query-research-v1/library-first-evidence.json')
    evidence=[dict(id=s['paper_id'],title=s['title'],sha256=s['sha256'],passages=[dict(page=p['page'],text=p['text']) for p in s['pages'][:3]]) for s in literature['sources']]
    write_json(OUT/'evidence.json',evidence)
    image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}','python:3.12-slim'],text=True).strip()
    from researchclaw.coding.opencode import executable
    version=subprocess.check_output([str(executable()),'--version'],text=True,timeout=30).strip()
    manifest=dict(protocol='rc-ts-abc-v08-execution-1',created=time.time(),data_hash=file_hash(OUT/'data.json'),evidence_hash=file_hash(OUT/'evidence.json'),seed_hash=file_hash(SEED),image=image,opencode_version=version,configs=CONFIGS,pilot=dict(configs=1,repeats=1,rounds=3),main=dict(configs=3,repeats=3,rounds=4),per_arm_seconds=3600,pilot_arm_seconds=2400,planner_seconds=180,reviewer_seconds=300,coding_seconds=600,evaluation_seconds=300,confirmation_processes=10,per_generation_token_cap=None,primary='C-B',secondary='B-A',latency_target='<=1.25 times fastest prefix reference with resident ratio<=0.8',strong_claim=False,training_policy='off',confirmation_opened=False,limitations=['Three constraint configs of one dataset/method family, not domain-wide power','Candidate restricted numeric Python; not arbitrary hostile code security','Provider model alias may change; fingerprint recorded if supplied','Historical public-method seed, no private A14 texts or chat'])
    manifest['source_hashes']={str(p.relative_to(ROOT)):file_hash(p) for p in [Path(__file__),ROOT/'scripts/abc_idea_evaluator.py',ROOT/'scripts/packed_idea_evaluator_v3.py',ROOT/'src/researchclaw/experiments/abc_harness.py']}
    write_json(OUT/'manifest.json',manifest)
    print('PREPARED '+canonical_hash(manifest),flush=True)
    return manifest


def evaluate(source,folder,config,split='development',process_id=0):
    folder.mkdir(parents=True,exist_ok=True);receipt=folder/'evaluation.json'
    if receipt.exists():return read(receipt)
    data=read(OUT/'data.json');manifest=read(OUT/'manifest.json')
    row=dict(name='ETTh1_OT_'+split,values=data[split],epsilon_fraction=config['epsilon_fraction'],query_mix=config['query_mix'],baseline_names=['raw_prefix','fixed_quantized','float32_prefix'])
    packet=folder/'datasets.json';write_json(packet,dict(datasets=[row],seed=81201+process_id))
    command=['docker','run','--rm','--network','none','--read-only','--user','65534:65534','--cpus','1','--memory','512m','--pids-limit','64','--cap-drop','ALL','--security-opt','no-new-privileges','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=/src:/scripts','-v',str(source.parent)+':/candidate:ro','-v',str(ROOT/'scripts')+':/scripts:ro','-v',str(ROOT/'src')+':/src:ro','-v',str(packet)+':/datasets.json:ro',manifest['image'],'python','/scripts/abc_idea_evaluator.py']
    started=time.monotonic()
    try:
        validate_candidate(source.read_text(encoding='utf8'))
        proc=subprocess.run(command,capture_output=True,text=True,timeout=300)
        report=parse_object(proc.stdout) if proc.returncode==0 else dict(valid=False,rows=[],failures=[dict(error=proc.stderr[-4000:])])
        if report.get('valid') and report.get('candidate_sha256')!=file_hash(source):raise ValueError('Candidate source hash mismatch')
    except (ValueError,SyntaxError,subprocess.TimeoutExpired) as error:report=dict(valid=False,rows=[],failures=[dict(error=str(error))])
    result=dict(report,elapsed_seconds=time.monotonic()-started,source_sha256=file_hash(source),data_hash=canonical_hash(row),query_seed=81201+process_id,process_id=process_id,config=config,split=split,image=manifest['image'])
    write_json(receipt,result);return result


def feedback(report):
    # No evaluator source/path, raw values, other arms, or future results.
    return dict(valid=report['valid'],rows=[{k:r[k] for k in ('dataset','n','epsilon','pointwise_error','performance','resident','build_ns','latency_ratio','memory_ratio')} for r in report['rows']],failures=[dict(error=f['error'].splitlines()[-1][:600]) for f in report.get('failures',[])])


def score(report):
    if not report.get('valid') or not report.get('rows'):return None
    if any(r['memory_ratio']>.8 for r in report['rows']):return None
    return max(r['latency_ratio'] for r in report['rows'])


def coding_usage(folder):
    # Preserve every event; report only explicit step_finish tokens, no guessed zeros.
    events=[];path=folder/'opencode.jsonl'
    if path.exists():
        for line in path.read_text(encoding='utf8').splitlines():
            try:item=json.loads(line)
            except json.JSONDecodeError:continue
            part=item.get('part',{})
            if part.get('type')=='step-finish' or item.get('type') in ('step_finish','step-finish'):
                events.append(dict(tokens=part.get('tokens',item.get('tokens')),cost=part.get('cost',item.get('cost')),event_id=part.get('id')))
    return dict(status='observed' if events and all(e['tokens'] is not None for e in events) else 'unknown',steps=events)


def common_packet(config):
    return dict(task='Optimize bounded-error packed cumulative endpoints for static single-series SUM/MEAN; actual candidate versus all strong host baselines.',specification=packed.SPEC+' Main-stage extra comparator: independently certified direct float32 prefix (array f). All three prefix references count in the latency target. Rediscovering float32 prefixes is not scientific novelty.',candidate_language=dict(imports=['math','sys (getsizeof/float_info only)','array','fractions','struct','bisect'],prohibited='No open/eval/exec/compile/globals/locals/vars/getattr/setattr/delattr/__import__/type/object/super; no dunder introspection, module/function attribute assignment, global/nonlocal statements or classes. All persistent state in returned numeric containers.'),config=config,data_metadata=dict(source='ETTh1',variable='OT',n=4096,split='development',no_raw_values=True),evidence=read(OUT/'evidence.json'),limits=dict(local_change_axes=2,rounds=4),instruction='Use only supplied evidence, never assert global novelty, independent significance, or unseen confirmation success. Do not request evaluator or hidden files. Frozen error/memory/baseline contract cannot change.')


def one_round(folder,common,history,raw,reviews,group,seed,round_id):
    receipt=folder/'round.json'
    if receipt.exists():return read(receipt)
    visible=visible_packet(group,common,history,raw,reviews)
    visible['own_source']=seed.read_text(encoding='utf8')
    plan_request=dict(role='research_planner',input=visible,output='Return JSON only: idea:string, mechanism:string, prediction:string, falsifier:string, change_axes:[one or two strings]. Propose actual mechanism changes, not only baseline runs. At most two small axes; no change to metrics/constraints.')
    started=time.monotonic()
    response=model_call(folder/'planner',plan_request)
    try:plan=validate_plan(parse_object(response['text']))
    except (ValueError,KeyError) as error:
        row=dict(round=round_id,status='invalid_plan',failure=str(error),plan=None,source=str(seed),source_hash=file_hash(seed),evaluation=dict(valid=False,rows=[],failures=[dict(error='Invalid planner JSON')]),elapsed_seconds=time.monotonic()-started,visibility_hash=canonical_hash(visible))
        write_json(receipt,row);return row
    request=dict(implementation_contract=common['specification'],config=common['config'],approved_plan=plan,permitted_context=visible,seed_sha256=file_hash(seed))
    adapter=OpenCodeRevision(folder/'coding',seed_source=seed,timeout_seconds=600)
    code=paid_operation(folder/'coding-dispatch',request,lambda:adapter(request))
    write_json(folder/'coding-usage.json',coding_usage(folder/'coding'))
    source=Path(code['source']) if code.get('source') else seed
    if code.get('returncode')!=0 or not code.get('source_exists'):
        report=dict(valid=False,rows=[],failures=[dict(error='OpenCode failed/timeout; slot consumed, no retry')])
    else:report=evaluate(source,folder/'host-evaluation',common['config'])
    row=dict(round=round_id,status='measured' if report.get('valid') else 'failed',plan=plan,source=str(source),source_hash=file_hash(source),evaluation=report,elapsed_seconds=time.monotonic()-started,visibility_hash=canonical_hash(visible),seed_hash=file_hash(seed),coding_receipt=code)
    write_json(receipt,row);print(f'ROUND {folder.relative_to(OUT)} {row["status"]} score={score(report)}',flush=True);return row


def campaign(stage,block_filter=None):
    manifest=read(OUT/'manifest.json')
    for name,key in [('data.json','data_hash'),('evidence.json','evidence_hash')]:
        if file_hash(OUT/name)!=manifest[key]:raise ValueError('Frozen input changed: '+name)
    if file_hash(SEED)!=manifest['seed_hash']:raise ValueError('Frozen initial source changed')
    for path,digest in manifest['source_hashes'].items():
        if file_hash(ROOT/path)!=digest:raise ValueError('Frozen execution source changed: '+path)
    if stage=='main':
        gate=read(OUT/'pilot-gate.json')
        if not gate.get('passed'):raise ValueError('Pilot engineering gate not passed')
    spec=manifest[stage];root=OUT/stage
    for ci,config in enumerate(CONFIGS[:spec['configs']]):
        for repeat in range(spec['repeats']):
            if block_filter is not None and block_filter!=(config['id'],repeat):continue
            block=root/f'{config["id"]}-r{repeat}';common=common_packet(config)
            initial=one_round(block/'shared-initial',common,[],[],[],'A',SEED,1)
            states={g:dict(history=[dict(round=1,plan=initial['plan'],round_closed=True)],raw=[feedback(initial['evaluation'])],reviews=[],seed=Path(initial['source']),rows=[initial],spent=initial['elapsed_seconds']) for g in 'ABC'}
            for index in range(2,spec['rounds']+1):
                order=list('ABC');rotation=(ci+repeat+index)%3;order=order[rotation:]+order[:rotation]
                for group in order:
                    s=states[group];folder=block/group/f'round-{index}'
                    # Completed receipts may always resume. New dispatch cannot exceed budget.
                    arm_limit=manifest['pilot_arm_seconds'] if stage=='pilot' else manifest['per_arm_seconds']
                    if s['spent']>=arm_limit and not (folder/'round.json').exists():
                        write_json(block/group/'budget-stop.json',dict(round=index,spent=s['spent'],limit=arm_limit));continue
                    if group=='C':
                        from researchclaw.experiments.abc_review import scientific_packet,review_request as strict_request,checked_review
                        packet=scientific_packet(s['rows'][-1]['evaluation'],s['raw'][-1],s['seed'],common['evidence'],canonical_hash(manifest),file_hash(ROOT/'scripts/packed_idea_evaluator_v3.py'))
                        review_request=strict_request(packet,s['history'],s['reviews'])
                        review_request['common_constraints']=common
                        review_response=model_call(folder/'reviewer',review_request,300)
                        try:review=checked_review(parse_object(review_response['text']),packet)
                        except ValueError as error:review=dict(invalid_review=str(error),no_scientific_advice=True)
                        s['reviews'].append(review)
                        s['spent']+=read(folder/'reviewer/receipt.json')['elapsed_seconds']
                    row=one_round(folder,common,s['history'],s['raw'],s['reviews'],group,s['seed'],index)
                    s['rows'].append(row);s['spent']+=row['elapsed_seconds'];s['seed']=Path(row['source'])
                    s['history'].append(dict(round=index,plan=row['plan'],round_closed=True));s['raw'].append(feedback(row['evaluation']))
            for group,s in states.items():
                valid=[r for r in s['rows'] if score(r['evaluation']) is not None]
                incumbent=min(valid,key=lambda r:score(r['evaluation'])) if valid else None
                write_json(block/group/'trajectory.json',dict(group=group,config=config,repeat=repeat,rows=s['rows'],spent_seconds=s['spent'],incumbent=incumbent))
    if stage=='pilot':
        paths=list(root.glob('*/*/trajectory.json'));trajectories=[read(p) for p in paths]
        passed=len(trajectories)==3 and all(len(t['rows'])==3 for t in trajectories) and all(r['evaluation'].get('valid') for t in trajectories for r in t['rows'])
        write_json(OUT/'pilot-gate.json',dict(passed=passed,trajectories=len(trajectories),purpose='Engineering gate only, no arm-winner based selection',failures=[dict(group=t['group'],round=r['round'],status=r['status']) for t in trajectories for r in t['rows'] if not r['evaluation'].get('valid')]))
    print('CAMPAIGN FINISHED '+stage,flush=True)


def confirm():
    # Freeze every arm before opening any new confirmation result.
    paths=sorted((OUT/'main').glob('*/*/trajectory.json'))
    if len(paths)!=27:raise ValueError('All 27 main trajectories required')
    frozen=[dict(trajectory=str(p.relative_to(OUT)),source=t['incumbent']['source'] if t['incumbent'] else None,source_hash=t['incumbent']['source_hash'] if t['incumbent'] else None,config=t['config']) for p in paths for t in [read(p)]]
    freeze=OUT/'confirmation-freeze.json'
    if freeze.exists() and read(freeze)!=frozen:raise ValueError('Confirmation candidates changed')
    write_json(freeze,frozen)
    for row in frozen:
        if row['source']:
            source=Path(row['source'])
            if file_hash(source)!=row['source_hash']:raise ValueError('Source changed')
            folder=OUT/Path(row['trajectory']).parent/'confirmation'
            for process_id in range(10):evaluate(source,folder/f'process-{process_id}',row['config'],'confirmation',process_id)
    print('CONFIRMATION FINISHED',flush=True)


def judge():
    unique={}
    for path in sorted((OUT/'main').glob('**/round.json')):
        row=read(path)
        if row['plan']:unique.setdefault(canonical_hash(row['plan']),row)
    # Anonymous random IDs and order; judgments never fed back into experiment.
    rows=list(unique.values());random.Random(8801).shuffle(rows)
    for i,row in enumerate(rows):
        context=dict(task='Single-series bounded-error compression and SUM/MEAN queries',plan=row['plan'],evidence=read(OUT/'evidence.json'),rubric='Score each 0..3: problem,evidence,mechanism,difference,falsifiability,baseline_fairness,coverage,reproducibility. Flag unsupported citations/false scientific success. Assess plan as stated, do not assume access to experimental feedback. Difference is scoped distinction, not global novelty. Return JSON {scores:{eight named dimensions:int},fatal_flags:[strings],rationale:string}. You are an independent blind silver judge, not the experimental Reviewer.')
        for judge_id in range(2):model_call(OUT/'blind-judgments'/f'{i:03d}-{judge_id}',context,300)
    write_json(OUT/'blind-judgments/index.json',[dict(id=i,plan_hash=canonical_hash(r['plan'])) for i,r in enumerate(rows)])


def report():
    trajectories=[read(p) for p in sorted((OUT/'main').glob('*/*/trajectory.json'))]
    groups={g:[] for g in 'ABC'}
    for t in trajectories:
        incumbent=t['incumbent'];groups[t['group']].append(dict(config=t['config']['id'],repeat=t['repeat'],valid_incumbent=incumbent is not None,score=score(incumbent['evaluation']) if incumbent else None,spent_seconds=t['spent_seconds'],round_scores=[score(r['evaluation']) for r in t['rows']]))
    paired=[]
    for config in CONFIGS:
        for repeat in range(3):
            arms={g:next((r for r in groups[g] if r['config']==config['id'] and r['repeat']==repeat),None) for g in 'ABC'}
            if all(arms.values()):paired.append(dict(config=config['id'],repeat=repeat,C_minus_B=(arms['C']['score']-arms['B']['score']) if arms['C']['score'] is not None and arms['B']['score'] is not None else None,B_minus_A=(arms['B']['score']-arms['A']['score']) if arms['B']['score'] is not None and arms['A']['score'] is not None else None))
    receipts=list(OUT.glob('**/provider-response.json'));usage=[read(p).get('usage') for p in receipts];coding=[read(p) for p in OUT.glob('**/coding-usage.json')]
    summary=dict(protocol=read(OUT/'manifest.json'),pilot_gate=read(OUT/'pilot-gate.json') if (OUT/'pilot-gate.json').exists() else None,main_trajectories=len(trajectories),groups=groups,paired_effects=paired,negative_is_better=True,direct_model_calls=len(receipts),direct_usage=usage,coding_dispatches=len(coding),coding_usage=coding,unknown_operations=[str(p.relative_to(OUT)) for p in OUT.glob('**/dispatch.json') if not (p.parent/'receipt.json').exists()],limitations=['Exploratory, three configs of one public series; no domain-wide statistical claim','Same provider/model blind judges are silver, not independent human gold','No per-generation token cap; incomplete nested usage forbids exact token fairness'])
    write_json(OUT/'summary.json',summary);print(json.dumps(dict(main_trajectories=len(trajectories),direct_model_calls=len(receipts),coding_dispatches=len(coding),unknown_operations=summary['unknown_operations'],paired_effects=paired)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','pilot','main','confirm','judge','report']);args=p.parse_args()
    with workspace_lock(OUT/'campaign-lock'):
        if args.stage=='prepare':prepare()
        elif args.stage in ('pilot','main'):campaign(args.stage)
        elif args.stage=='confirm':confirm()
        elif args.stage=='judge':judge()
        else:report()
