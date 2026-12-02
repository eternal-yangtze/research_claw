"""Audited library-first, real OpenCode pilot. No private A14 inputs are read.

Run in background: paid dispatch markers deliberately prevent blind replay.
This is an exploratory static pilot, not full task completion or NeaTS reproduction.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from urllib.parse import urlparse

from researchclaw.core.artifacts import write_json
from researchclaw.coding.opencode import environment, executable
from researchclaw.papers.library_first import resolve_inventory_source

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.cpu-runtime/a14-query-research-v1'
TITLES=[
    'Plato: Approximate Analytics over Compressed Time Series with Tight Deterministic Error Guarantees',
    'Piecewise linear approximation of streaming time series data with max-error guarantees',
    'Learned Compression of Nonlinear Time Series with Random Access',
]

def prepare():
    import pymupdf
    inventory=ROOT/'self-revisev0.5/baseline/p012-final/paper-inventory.local.json'
    rows=json.loads(inventory.read_text(encoding='utf8'))
    sources=[]
    # Exact known public titles only; no broad private-document extraction.
    for title in TITLES:
        source=resolve_inventory_source(inventory,title,[ROOT.parent/'论文库',ROOT.parent/'papers1'])
        if source['status']!='verified_local' and source.get('metadata_matches',0)>0:
            # Locate renamed roots via public filename + hash, never online fallback.
            source=resolve_inventory_source(inventory,title,[p for p in ROOT.parent.iterdir() if p.is_dir() and p.name not in ('ResearchClaw','.git')])
        if source['status']=='verified_local':
            with pymupdf.open(source['path']) as pdf:
                source['pages']=[dict(page=i+1,text=p.get_text()) for i,p in enumerate(pdf)]
        sources.append(source)
    write_json(OUT/'library-first-evidence.json',dict(inventory_papers=len(rows),sources=sources,
        cause='Previous isolated preparation set RESEARCHCLAW_SHARED_CORPUS=off and skipped original inventory lookup.',
        downloaded_plato_sha256=json.loads((OUT/'public-download-0.json').read_text())['output']['sha256']))
    if sources[0]['status']!='verified_local' or sources[1]['status']!='verified_local':
        raise RuntimeError('Original Plato and max-error PLA sources must verify before dispatch')
    evidence=[]
    for source in sources:
        if source['status']!='verified_local':continue
        pages=source['pages']
        # Plato theoretical pages plus PLA method/assumptions; explicit page citations.
        selected=[p for p in pages if p['page'] in ([3,4,7,8,9] if source is sources[0] else [1,2,3,4,5])]
        evidence.append(dict(paper_id=source['paper_id'],title=source['title'],sha256=source['sha256'],pages=selected))
    contract=dict(protocol='single_series_epsilon_query_pilot_v1',scope='exploratory_static_single_series',
        epsilon_values=[0.0,0.5,2.0,5.0],query_types=['sum','mean'],range_semantics='half-open integer sample indexes',
        accuracy_targets='loose: sum=n*epsilon, mean=epsilon; strict: sum=0, mean=0; account numerical roundoff separately',
        compression_objective=None,main_metric='query p95 ns at declared target including fallback',
        dataset='309 public statsmodels sunspots points, original units; smoke only',
        source_provenance='original corpus exact-title and SHA256 checked; no new paper download',
        not_claimed=['Plato tight-bound reproduction','NeaTS reproduction','streaming','full task completion','novelty'])
    write_json(OUT/'pilot-contract.json',contract)
    prompt='''Implement compression.py only using Python standard library. You may read/edit only compression.py. Produce working code, not just a plan. Include a module docstring with source-cited research rationale and limitations. Research goal: one time series, pointwise maximum absolute error epsilon in original units, then range SUM/MEAN with guaranteed error, optimize query time. Static exploratory pilot only. Based on original library sources below, repair compatibility: epsilon-feasible PLA is not necessarily least-squares orthogonal projection; do not use Plato optimized VS product cancellation without its assumptions. Whole-segment signed residual gamma cannot bound arbitrary subranges. For SUM/MEAN use generic epsilon*n / epsilon, explicitly account float rounding conservatively. Include optional full-segment signed residual correction only if valid partial-boundary handling. Do not claim NeaTS implemented: this pilot uses your clearly named PLA variant, with future NeaTS-L integration limitations.
Required API: build(values, epsilon) -> JSON serializable dictionary state. State must contain segments: list of dict {start:int,end:int,a:float,b:float} covering [0,n) without gaps, reconstruction is a*(i-start)+b. Store no original raw series in state. Can include segment prefix aggregate index for faster queries. Must verify pointwise epsilon at build time and split/fallback to singleton if needed, especially epsilon=0. Need feasible linear segments (anchored slope interval or another correct approach), not only constants. query(state,left,right,kind) -> {'answer':float,'bound':float}, kind sum or mean, nonempty half-open range. Query must compute aggregates directly on compressed segments with an efficient segment prefix index/binary search where useful, no point-by-point decompression for full segments. Bound must safely upper-bound absolute error for EVERY subrange under epsilon, include a justified conservative floating arithmetic allowance based on values/state. It is acceptable for a stricter requested target to require host raw fallback; query has no raw input and no target. validate invalid input. No third-party dependencies, file/network/shell calls or tests embedded. Host independently verifies all ranges and benchmarks raw scan and exact raw prefix baseline including fallback. Compression bytes descriptive only, no invented threshold. Do not make unsupported performance or novelty claims.
Frozen pilot contract: '''+json.dumps(contract)+'\nOriginal public corpus evidence: '+json.dumps(evidence,ensure_ascii=True)
    # Keep the Windows cmd command below its limit: use OpenCode's file option.
    write_json(OUT/'coding-public-request.json',dict(prompt=prompt,private_originals_included=False,token_cap=None))
    print(json.dumps(dict(stage='prepared',inventory_papers=len(rows),sources=[dict(title=s['title'],status=s['status']) for s in sources])),flush=True)
    return prompt

def code(prompt,attempt=0,feedback=None):
    project=OUT/'query-project';project.mkdir(exist_ok=True)
    env,model=environment(OUT/'query-opencode-runtime')
    if model!='gpt-6.1-sol' or urlparse(env['RESEARCHCLAW_MODEL_BASE_URL']).hostname!='newapi.dragon3api.com':
        raise RuntimeError('Authorized endpoint/model mismatch')
    marker=OUT/f'query-coding-{attempt}-dispatch.json'
    receipt=OUT/f'query-coding-{attempt}-receipt.json'
    if marker.exists():
        if not receipt.exists():raise RuntimeError('Prior dispatch usage unknown; no blind retry')
        return json.loads(receipt.read_text())
    # File attachment is passed via stdin-independent public file; no Windows newline/length truncation.
    packet=OUT/f'query-coding-{attempt}-prompt.txt'
    packet.write_text(prompt+('\nIndependent feedback: '+json.dumps(feedback) if feedback else ''),encoding='utf8')
    command=[str(executable()),'run','--standalone','--format','json','--model','researchclaw/'+model,'--auto',
        '--file',str(packet),'Read the attached public research specification and implement compression.py.']
    write_json(marker,dict(model=model,endpoint='newapi.dragon3api.com',usage='unknown_until_receipt',
        prompt_sha256=hashlib.sha256(packet.read_bytes()).hexdigest(),token_cap=None,private_originals_included=False))
    with (OUT/f'query-coding-{attempt}.jsonl').open('w',encoding='utf8') as out,(OUT/f'query-coding-{attempt}.stderr').open('w',encoding='utf8') as err:
        result=subprocess.run(command,cwd=project,env=env,stdout=out,stderr=err)
    source=project/'compression.py'
    result=dict(returncode=result.returncode,source_exists=source.is_file(),host_wrote_candidate=False,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None,
        usage='see_raw_opencode_log',token_cap=None)
    write_json(receipt,result);print(json.dumps(dict(stage='coding_returned',attempt=attempt,**result)),flush=True)
    return result

def evaluate():
    driver=ROOT/'scripts/a14_query_pilot_driver.py'
    dataset=OUT/'research/datasets/single-series/statsmodels_sunspots_annual/series.json'
    command=['docker','run','--rm','--network','none','--read-only','--user','65534:65534','--cpus','1','--memory','256m','--pids-limit','64',
        '-e','PYTHONDONTWRITEBYTECODE=1','-v',str(OUT/'query-project')+':/candidate:ro','-v',str(driver)+':/driver.py:ro',
        '-v',str(dataset)+':/series.json:ro','python:3.12-slim','python','/driver.py']
    result=subprocess.run(command,capture_output=True,text=True,timeout=240)
    (OUT/'query-evaluation.stderr').write_text(result.stderr,encoding='utf8')
    if result.returncode:
        report=dict(passed=False,error=result.stderr[-6000:],returncode=result.returncode)
    else:report=json.loads(result.stdout)
    write_json(OUT/'query-independent-evaluation.json',report)
    print(json.dumps(dict(stage='evaluated',passed=report['passed'])),flush=True)
    return report

def review(report,revision=''):
    from dotenv import dotenv_values
    values=dotenv_values(ROOT/'.env')
    marker=OUT/f'query-review-{revision}dispatch.json';receipt=OUT/f'query-llm-review-{revision.rstrip("-")}.json' if revision else OUT/'query-llm-review.json'
    if marker.exists():
        if receipt.exists():return
        raise RuntimeError('Review dispatch usage unknown; not replaying')
    prompt=dict(task='Independent skeptical silver research review. Return JSON with scores 0..4 for scientific_validity, evidence_grounding, experiment_fairness, reproducibility, goal_coverage, bad_case_handling; bounded_pilot_complete/full_research_complete; issues and next experiments. Do not equate valid negative results with failure. Same-provider review is not independent human gold. Critique numerical guarantees, fallback accounting, small dataset and missing NeaTS/streaming. Original goal remains full research, compression metric undecided.',
        contract=json.loads((OUT/'pilot-contract.json').read_text()),metrics=report,
        candidate_source=(OUT/'query-project/compression.py').read_text(encoding='utf8'),
        independent_host_driver=(ROOT/'scripts/a14_query_pilot_driver.py').read_text(encoding='utf8'),
        original_source_evidence=[{k:s[k] for k in ('title','paper_id','sha256','pages') if k in s}
            for s in json.loads((OUT/'library-first-evidence.json').read_text(encoding='utf8'))['sources']],
        review_instruction='The public driver and exact dataset/query hashes, seed, fixtures, environment and exact-oracle checks are supplied. Assess their actual implementation; do not treat the old fsum-based audit as current. Public original excerpts establish provenance, not independent human verification.')
    payload=dict(model=values['RESEARCHCLAW_MODEL_NAME'],messages=[dict(role='user',content=json.dumps(prompt))])
    write_json(OUT/f'query-review-{revision}public-request.json',payload)
    write_json(marker,dict(status='dispatched_usage_unknown',token_cap=None,private_originals_included=False))
    request=urllib.request.Request(values['RESEARCHCLAW_MODEL_BASE_URL'].rstrip('/')+'/chat/completions',data=json.dumps(payload).encode(),
        headers={'Authorization':'Bearer '+values['RESEARCHCLAW_MODEL_API_KEY'],'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=1200) as response:result=json.load(response)
    write_json(receipt,result);print(json.dumps(dict(stage='review_complete',usage=result.get('usage'))),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--evaluate-only',action='store_true');parser.add_argument('--audit-and-review',action='store_true');args=parser.parse_args()
    if args.audit_and_review:
        import shutil
        archived=OUT/'query-independent-evaluation-initial.json'
        if not archived.exists():shutil.copyfile(OUT/'query-independent-evaluation.json',archived)
        report=evaluate();review(report,'v2-');return
    if args.evaluate_only:evaluate();return
    prompt=prepare()
    if args.prepare_only:return
    result=code(prompt)
    report=evaluate() if result['source_exists'] else dict(passed=False,error='No candidate source delivered')
    if not report['passed']:
        result=code(prompt,1,report)
        report=evaluate() if result['source_exists'] else dict(passed=False,error='No candidate source delivered')
    review(report)
    write_json(OUT/'query-run-completion.json',dict(status='finished',pilot_valid=report['passed'],full_research_complete=False,
        host_wrote_candidate=False,token_cap=None,scope='exploratory_static_single_series',coding_attempts=len(list(OUT.glob('query-coding-*-dispatch.json')))))

if __name__=='__main__':main()
