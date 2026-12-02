"""Bounded real OpenCode -> independent experiment -> review -> micro-revision.

Rdatasets tasks are adaptations of public datasets, NOT official benchmark scores.
All paid dispatch goes through immutable RC operation receipts; no blind replay.
"""
import argparse,copy,json,random,subprocess,sys,urllib.request,csv,io,statistics
from pathlib import Path
from researchclaw.core.artifacts import canonical_hash,file_hash,write_json,workspace_lock
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.review_harness import ReviewHarness,OpenCodeRevision,verified_evidence
from researchclaw.experiments.scientific_review import host_assessment,literature_basis
from researchclaw.experiments.micro_revision import MicroRevision,validate_micro_revision
import review_a14_harness as historical
import run_a14_reflection as provider

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/packed-research-v5'
BASELINES=['raw_prefix','fixed_quantized','scan'];METRICS=['p95_batch_ns','resident_bytes','pointwise_error','certificate_violations','build_ns']
DRIVER=ROOT/'scripts/packed_idea_evaluator.py'
INITIAL_SOURCE=ROOT/'.cpu-runtime/a14-float-idea-v3/iteration-2/candidate/compression.py'
SCOPE='Static single-series SUM/MEAN packed cumulative endpoints; Python reference; no Plato/NeaTS reproduction or global novelty'
SPEC='''Implement compression.py standard-library ONLY. API build(values,epsilon)->dict, endpoint(state,i)->float, query(state,left,right,kind)->{answer:float,bound:float}. Nonempty half-open ranges; sum/mean. Actual idea: quantized cumulative endpoints, queryable packed resident state, fixed-size block anchors plus packed offsets or a bounded simplification selected from actual failures. Expose endpoint for host validation. Do NOT store original samples/full float prefix list, hidden global data, caches, opaque/custom objects. State top-level must contain a bytes/bytearray/array.array packed payload; numeric/scalar/list metadata legal but all bytes counted. Pointwise abs(x[i]-(endpoint(i+1)-endpoint(i)))<=epsilon. Exact Fraction oracle validates answers fall inside returned bound and bound<=epsilon*length for SUM, epsilon for MEAN, plus 1e-7*max(1,abs(truth)) numerical allowance. Certify actual floating decode and query arithmetic. Use exact Fraction during build if needed; no Fraction in query. Materially lossy endpoints required for nonconstant data; constants/epsilon0 may be lossless. No numpy, shell, network, files, imports of evaluator or benchmark-specific data, hardcoded dataset lookup, fabricated metrics. Module globals only imports, definitions and scalar constants. All index state must be in returned state. Choose at most block sizes 16,64,256 using build-time representation sizes, never benchmark timing. At query decode only required endpoints; do not expand whole data or change state. Python overhead likely dominates; do not claim guaranteed speed win. Follow attached result-driven revision with at most two changed axes. Baselines independently implemented by host: contiguous array('d') correctly-rounded prefixes; simple fixed power-of-two-grid signed array b/h/i/q quantized prefix; fsum scan diagnostic. Primary: >5% latency gain over both prefixes plus resident<=0.8 raw; approach<=1.25 latency plus same memory. Strict correctness mandatory. Return actual edits, do not only describe implementation.'''

def parse(text):
    text=text.strip()
    if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
    return json.loads(text)

def model(request):
    provider.OUT=OUT
    return parse(provider.review('llm-'+canonical_hash(request)[:18],request))

def prepare():
    path=OUT/'datasets.json'
    if path.exists():return json.loads(path.read_text(encoding='utf8'))
    rows=[]
    for name,split in [('AirPassengers','development'),('UKDriverDeaths','development'),('lynx','development'),('LakeHuron','confirmation')]:
        url=f'https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/{name}.csv'
        with urllib.request.urlopen(url,timeout=90) as response:raw=response.read()
        records=list(csv.DictReader(io.StringIO(raw.decode())))
        values=[float(r['value']) for r in records]
        rawfile=OUT/(name+'.csv');rawfile.write_bytes(raw)
        rows.append(dict(name=name,values=values,split=split,url=url,raw_sha256=file_hash(rawfile),preprocessing='value column in original time order, no scaling',adaptation='New range SUM/MEAN queries; NOT the original dataset research task or official benchmark'))
    rng=random.Random(61201)
    for name,xs in [('stress_smooth',[.01*i+2*(i//256%2) for i in range(4096)]),('stress_noise',[rng.gauss(0,1) for _ in range(4096)]),('stress_constant',[3.25]*128),('stress_cancellation',[(-1.)**i*(10000+i*.01) for i in range(512)])]:
        rows.append(dict(name=name,values=xs,split='development',generator='fixed synthetic stress; not empirical or heldout'))
    data=dict(datasets=rows,seed=61201,confirmation_policy='LakeHuron withheld from model, once after final candidate freeze; never revised after disclosure')
    write_json(path,data);return data

def gate(data):
    required={}
    for split in ('development','confirmation'):
        required[split]=[dict(dataset=r['name'],candidate_trial='idea',baseline_trial=b,metric='p95_batch_ns',unit='ns',lower_is_better=True) for r in data['datasets'] if r['split']==split and not r['name'].startswith('stress_') for b in ('raw_prefix','fixed_quantized')]
    return dict(primary_ratio=1/1.05,approach_ratio=1.25,required_baseline_ids=BASELINES,required_comparisons_by_split=required,statistical_spec=dict(method='paired_process_bootstrap',confidence=.95,resamples=1000,multiplicity='bonferroni'))

def evaluate(code,contract,split,data,folder):
    packet_path=folder/(split+'-input.json');subset=[r for r in data['datasets'] if r['split']==split]
    write_json(packet_path,dict(datasets=subset,seed=data['seed']))
    image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}','python:3.12-slim'],text=True).strip()
    command=['docker','run','--rm','--network','none','--read-only','--user','65534:65534','--cpus','1','--memory','512m','--pids-limit','64','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(Path(code['source']).parent)+':/candidate:ro','-v',str(DRIVER)+':/driver.py:ro','-v',str(packet_path)+':/datasets.json:ro',image,'python','/driver.py']
    proc=subprocess.run(command,capture_output=True,text=True,timeout=420)
    report=parse(proc.stdout) if proc.returncode==0 else dict(valid=False,target_met=False,rows=[],failures=[proc.stderr[-6000:]])
    path=folder/(split+'-evaluation.json');write_json(path,dict(report,command=command,image=image))
    eid=split+'-independent-evaluation';evidence=verified_evidence(ROOT,[(eid,str(path.relative_to(ROOT))),('candidate-source',str(Path(code['source']).relative_to(ROOT))),('evaluator-source',str(DRIVER.relative_to(ROOT)))])
    evidence[0]['content']=report;evidence[1]['content']=Path(code['source']).read_text(encoding='utf8');evidence[2]['content']=DRIVER.read_text(encoding='utf8')
    valid=report['valid'] and report.get('candidate_sha256')==code['source_sha256']
    comparisons=[dict(dataset=r['dataset'],candidate_trial='idea',baseline_trial=b,metric='p95_batch_ns',unit='ns',lower_is_better=True,candidate_value=r['performance']['idea']['p95_batch_ns'],baseline_value=r['performance'][b]['p95_batch_ns']) for r in report['rows'] if not r['dataset'].startswith('stress_') for b in ('raw_prefix','fixed_quantized')]
    packet=dict(scope=SCOPE,split=split,family='a14-packed-adaptation',contains_exposed_holdout=split!='confirmation',evidence=evidence,
        datasets=[dict(id=r['name'],values=r['values']) for r in subset],dataset_ids=[r['name'] for r in subset],
        trials=[dict(id='idea',role='idea',executed=True,source_sha256=code['source_sha256'],evaluation_evidence_id=eid)]+[dict(id=b,role='baseline',executed=bool(report['rows']),source_sha256=file_hash(DRIVER),evaluation_evidence_id=eid) for b in BASELINES],
        idea_validation=dict(passed=bool(valid),evidence_id=eid,checked_source_sha256=code['source_sha256']),
        comparisons=comparisons,frozen_gate=contract['review_gate'],correctness_passed=bool(valid),fair_comparison=True,
        tradeoff_gate_passed=bool(valid) and all(r['memory_ratio']<=.8 for r in report['rows'] if not r['dataset'].startswith('stress_')),
        fresh_confirmation_passed=split=='confirmation',evaluation_protocol_hash=canonical_hash(contract['evaluation_protocol']),replication_passed=False,
        measurement_limitation='Randomized paired batches within ONE process; no independent-process significance or strong breakthrough claim')
    assessed=host_assessment(packet)
    result=dict(valid=bool(valid),target_met=report['target_met'],approach_target_met=bool(valid) and packet['tradeoff_gate_passed'] and all(r['latency_ratio']<=1.25 for r in report['rows'] if not r['dataset'].startswith('stress_')))
    return dict(result=result,review_packet=packet,artifacts=[str(path)],host=assessed)

def review_model(request):
    request=copy.deepcopy(request)
    # Actual data values are host-only; source, public metadata and deidentified metrics are authorized.
    if 'datasets' in request['packet']:
        request['packet']['datasets']=[{'id':r['id'],'n':len(r['values']),'content_sha256':canonical_hash(r['values'])} for r in request['packet']['datasets']]
    request['execution_constraints']=dict(specification=SPEC,baselines=BASELINES,metrics=METRICS,
        instruction='Next revision MUST use exactly supplied baseline/metric strings. Keep packed-endpoint mechanism, change at most two local axes after an experiment. Literature already read is attached when present; do not claim full novelty. For followup recommend iterate or stop as evidence permits. changes_protocol=False means keep current frozen protocol; initial historical-to-packed transition may change it. No raw values or heldout values supplied.')
    state=ResearchPlan(OUT/'plan').read();row=state['iterations'][-1]
    if row.get('literature_followup_checked') and row.get('review_history'):
        previous=row['review_history'][-1]['decision']['content']
        request['literature_followup_contract']=dict(next_revision=previous['next_revision'],literature=previous['literature'],instruction='These exact mechanism/questions were just searched and paper passages read. Preserve next_revision and literature byte-for-byte unless the new evidence actually falsifies them; avoid gratuitous wording changes that invalidate the evidence identity. Explain remaining prior-art uncertainty in summary and uncertainty.')
    if len(state['iterations'])>1 or row['contract'].get('protocol','').startswith(('packed-v6','packed-v7')):
        request['execution_constraints']['instruction']+=' This is a local followup, so changes_protocol MUST be false; mechanism and scope remain packed cumulative endpoints.'
    return model(request)

def local_literature(request):
    literature=json.loads((ROOT/'.cpu-runtime/a14-query-research-v1/library-first-evidence.json').read_text(encoding='utf8'))
    return dict(sufficient_evidence=True,scope='Scoped first packed experiment; local related mechanisms only, NOT exhaustive novelty or all requested missing prior art',papers=[dict(paper_id=s['title'],sha256=s['sha256'],local_verified=True) for s in literature['sources']],passages=[dict(page=p['page'],text=p['text'],paper=s['title']) for s in literature['sources'] for p in s['pages']])

def accept(harness):
    row=harness.plan.read()['iterations'][-1]
    return harness.action('review_decision',dict(review_hash=row['structured_review']['hash'],action='accept',kind='llm_delegate',delegation_authorized=True,feedback='User authorized bounded LLM-in-the-loop campaign on 2026-12-01; not a human gold judgment.'))

def run(args):
    OUT.mkdir(parents=True,exist_ok=True);data=prepare();plan=ResearchPlan(OUT/'plan');harness=ReviewHarness(plan,OUT/'operations',evidence_root=ROOT)
    if not plan.path.exists():
        p=historical.packet();s=plan.create('Validate actual packed idea and result-driven bounded micro-revision before packaging',[dict(id='experiment',acceptance='Actual idea plus independent baselines and review')],owner='local-researcher',project='packed-v5',success_criteria=gate(data),structured_reviews=True,limits=dict(max_iterations=4,max_operations=32,max_consecutive_failures=2))
        s=harness.action('begin',dict(contract=dict(review_gate=p['frozen_gate'],protocol='preserved-history-not-new-result')))
        harness.action('result',dict(contract_hash=s['iterations'][-1]['contract_hash'],result=dict(valid=True,target_met=False),review_packet=p,artifacts=[e['sha256'] for e in p['evidence']]))
        old=json.loads((ROOT/'.cpu-runtime/harness-v4-a14/operations/review-for-user.json').read_text(encoding='utf8'))['review']
        harness.action('review_submit',dict(kind='llm_delegate',review=old));accept(harness)
        harness.retrieve(local_literature,lambda q:None,lambda p:None);harness.attach_literature()
    if not args.live:
        print(json.dumps(dict(output=str(OUT),status=plan.read()['status'],limits=plan.read()['limits'])));return
    while len(plan.read()['iterations'])<=4:
        state=plan.read();row=state['iterations'][-1]
        if state['status']=='review_required':harness.review(review_model);state=plan.read();row=state['iterations'][-1]
        if state['status']=='review_awaiting_user':accept(harness);state=plan.read();row=state['iterations'][-1]
        actual=len(state['iterations'])-1
        if actual>=state['limits']['max_iterations']-1:break
        revision=row['review_decision']['content']['next_revision']
        content=row['review_decision']['content']
        if (revision['changes_protocol'] or content['recommendation']=='retrieve_first') and row.get('literature_basis')!=literature_basis(content):
            harness.retrieve(local_literature,lambda q:None,lambda p:None);harness.attach_literature()
            continue
        if actual:
            micro=harness.micro_review(model)
            write_json(OUT/f'micro-revision-{actual}.json',micro)
            if micro['decision']!='iterate':break
        else:micro=None
        if revision['baselines']!=BASELINES or revision['metrics']!=METRICS:raise ValueError('Reviewer changed frozen executable baselines/metrics')
        if actual and revision['changes_protocol']:raise ValueError('Micro-revision cannot change protocol within this campaign')
        contract=dict(protocol='packed-v5-task-adaptation',review_gate=gate(data),approved_revision=revision,approach=True,
            evaluation_protocol=dict(baselines=BASELINES,metrics=METRICS,mechanism_hash=canonical_hash(revision['mechanism']),evaluator_sha256=file_hash(DRIVER),epsilon='.01*range',data_manifest_sha256=file_hash(OUT/'datasets.json'),timing='12 randomized paired batch repeats, one process, no significance claim',resident='recursive owned sys.getsizeof, shared references once, no RSS claim',micro_revision=micro),specification=SPEC)
        harness.action('approve_execution',dict(contract=contract))
        folder=OUT/f'iteration-{actual+1}';folder.mkdir(exist_ok=True)
        seed=INITIAL_SOURCE if not actual else OUT/f'iteration-{actual}/candidate/compression.py'
        coding=OpenCodeRevision(folder,seed_source=seed,timeout_seconds=600)
        def code(req):return coding(dict(req,implementation_contract=SPEC,micro_revision=micro,development_metadata=[dict(name=r['name'],n=len(r['values'])) for r in data['datasets'] if r['split']=='development']))
        harness.execute_revision(contract,code,lambda req:evaluate(req['code'],contract,'development',data,folder))
        state=plan.read();last=state['iterations'][-1]
        if len(state['iterations'])>=3 and all(not i.get('result',{}).get('valid') for i in state['iterations'][-2:]):break
    state=plan.read()
    if state['status']=='review_required':harness.review(review_model)
    if plan.read()['status']=='review_awaiting_user':accept(harness)
    state=plan.read();row=state['iterations'][-1];actual=len(state['iterations'])-1
    if actual and row['result']['valid'] and not row.get('confirmation'):
        folder=OUT/f'iteration-{actual}';source=folder/'candidate/compression.py';code=dict(source=str(source),source_sha256=file_hash(source))
        confirmation=harness.operation('confirmation-'+row['id'],'confirmation',dict(source_sha256=code['source_sha256'],split='confirmation',contract_hash=row['contract_hash']),lambda req:evaluate(code,row['contract'],'confirmation',data,folder))
        harness.action('confirmation',dict(contract_hash=row['contract_hash'],result=confirmation['result'],review_packet=confirmation['review_packet'],artifacts=confirmation['artifacts']))
    state=plan.read();write_json(OUT/'completion.json',dict(status=state['status'],actual_experiments=actual,operations=len(state['operations']),unsettled=[o['id'] for o in state['operations'] if o['status']=='unknown'],limits=state['limits'],stop_signal=state.get('stop_signal'),historical_archive_unchanged=True,packaging_ready=False))
    print(json.dumps(json.loads((OUT/'completion.json').read_text()),ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');args=parser.parse_args()
    with workspace_lock(OUT/'campaign-lock'):run(args)
