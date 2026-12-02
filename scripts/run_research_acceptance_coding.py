"""Two real OpenCode idea+baseline experiments, bounded and receipted; no A14."""
import argparse
import json
import subprocess
from pathlib import Path
from researchclaw.coding.opencode import environment,executable
from researchclaw.core.artifacts import write_json,file_hash,canonical_hash,workspace_lock

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.cpu-runtime/research-acceptance-v1/coding'
TASKS={
    'threshold': 'Optimize repeated exact threshold-count queries on a static numeric dataset. Implement build(values) and query(index, thresholds), returning counts of original values <= each threshold in query order. Our proposed mechanism is an index of sorted DISTINCT values with cumulative duplicate counts, binary-searching those keys. Compare against scan and a strong sorted-original-values+bisect baseline, not just scan. This is a known engineering idea, no global novelty claim. Handle empty values, duplicate/negative/float values, +/-infinity thresholds; do not mutate inputs. Finite stored values only, no NaN contract.',
    'documents': 'Optimize repeated all-term document retrieval. Implement build(documents) and query(index, term_lists), returning for EACH query the sorted original document indices whose casefold().split() tokens include ALL casefolded query terms. Empty query matches all documents; unknown term matches none. Our proposed mechanism is an inverted index intersecting postings in rarest-first order, with memoization of normalized repeated termsets. Compare against scan and a normal inverted-set-intersection baseline, not just scan. This is a known engineering hypothesis, no global novelty claim. Handle empty datasets/documents, repeated terms, uppercase. Query results must remain correct across repeated calls.'}


def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--launch-revision',type=int,choices=[1,2],default=1);args=parser.parse_args()
    if args.launch_revision==2:OUT=ROOT/'.cpu-runtime/research-acceptance-v1/coding-launch-r2'
    OUT.mkdir(parents=True,exist_ok=True)
    with workspace_lock(OUT):
        write_json(OUT/'protocol.json',dict(tasks=TASKS,max_dispatches=2,timeout_seconds=600,
            max_candidate_revisions=0,per_generation_token_cap=None,
            evaluator_sha256=file_hash(ROOT/'scripts/research_acceptance_driver.py'),
            purpose='Actual candidate and fair baseline execution for research-harness acceptance, not a new A14 iteration'))
        image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}','python:3.12-slim'],text=True).strip()
        for task,contract in TASKS.items():
            folder=OUT/task;project=folder/'candidate';project.mkdir(parents=True,exist_ok=True)
            marker=folder/'coding-dispatch.json';receipt=folder/'coding-receipt.json'
            request=dict(task=task,contract=contract,output='candidate.py; Python standard library only; no shell or subprocess; do not run experiments, host will evaluate independently')
            if not receipt.exists():
                if marker.exists():raise RuntimeError('Unknown coding outcome; no replay')
                env,model=environment(folder/'opencode',allowed_files=('candidate.py',))
                write_json(folder/'public-request.json',request)
                write_json(marker,dict(request_hash=canonical_hash(request),token_cap=None))
                with (folder/'opencode.jsonl').open('w',encoding='utf8') as out,(folder/'opencode.stderr').open('w',encoding='utf8') as err:
                    # Windows .cmd must never receive JSON or shell metacharacters
                    # as prompt arguments. Attach the immutable JSON file instead.
                    process=subprocess.Popen([str(executable()),'run','--standalone','--format','json','--model','researchclaw/'+model,'--auto','--file',str(folder/'public-request.json'),
                        'Implement candidate.py from the attached public contract. Do not run shell commands.'],cwd=project,env=env,stdout=out,stderr=err)
                    try:code=process.wait(timeout=600)
                    except subprocess.TimeoutExpired:
                        subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True)
                        write_json(folder/'timeout.json',dict(status='unknown-paid-outcome',pid=process.pid))
                        raise
                source=project/'candidate.py'
                write_json(receipt,dict(returncode=code,source_exists=source.exists(),source_sha256=file_hash(source) if source.exists() else None))
            if (folder/'evaluation.json').exists():continue
            coding=json.loads(receipt.read_text())
            if coding['returncode']!=0 or not coding['source_exists']:raise RuntimeError('Coding failed; preserve receipts')
            command=['docker','run','--rm','--network','none','--read-only','--user','65534:65534','--cpus','1','--memory','512m','--pids-limit','64',
                '-e','PYTHONDONTWRITEBYTECODE=1','-v',str(project)+':/candidate:ro','-v',str(ROOT/'scripts/research_acceptance_driver.py')+':/driver.py:ro',image,'python','/driver.py',task]
            p=subprocess.run(command,capture_output=True,text=True,timeout=180)
            result=json.loads(p.stdout) if p.returncode==0 else dict(correctness_passed=False,returncode=p.returncode,error=p.stderr)
            write_json(folder/'evaluation.json',dict(result,source_sha256=coding['source_sha256'],evaluator_sha256=file_hash(ROOT/'scripts/research_acceptance_driver.py'),image=image))
            print(json.dumps(dict(task=task,correctness_passed=result['correctness_passed'])),flush=True)


if __name__=='__main__':main()
