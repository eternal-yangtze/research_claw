"""One bounded, result-driven RC review -> OpenCode revision -> execution loop."""
import json
import subprocess
from pathlib import Path
import run_research_acceptance_coding as coding
from researchclaw.core.artifacts import write_json,file_hash

ROOT=Path(__file__).resolve().parents[1]
CAMPAIGN=ROOT/'.cpu-runtime/research-acceptance-v1'


def main():
    review_path=CAMPAIGN/'heldout-experiments/held-reflection-3/output.json'
    review=json.loads(review_path.read_text(encoding='utf8'))['review']
    source=CAMPAIGN/'coding-launch-r2/documents/candidate/candidate.py'
    output=CAMPAIGN/'review-driven-revision'
    # A single new candidate revision; never repeats A14 or edits holdout inputs.
    coding.OUT=output
    coding.TASKS={'documents':coding.TASKS['documents']+'\nObserved RC scientific review: '+json.dumps(review,ensure_ascii=False)+
        '\nBOUND THIS REVISION: implement only the proposed 2x2 attribution ablation, not all review suggestions. Preserve the public build/query contract, adding optional keyword parameters build(documents, *, use_cache=True, use_rarest=True). False use_cache must disable memoization; false use_rarest must retain normalized input term order. Query correctness and default behavior must stay identical. Existing source for reference: '+source.read_text(encoding='utf8')}
    write_json(output/'revision-protocol.json',dict(max_new_opencode_calls=1,max_revisions=1,max_post_review_calls=1,
        triggering_review=str(review_path.relative_to(ROOT)),triggering_review_sha256=file_hash(review_path),
        original_candidate_sha256=file_hash(source),a14=False,
        success='Actual candidate source change, independent all-variant correctness, honest attribution assessment; not a required speedup'))
    coding.main()
    folder=output/'documents'
    evaluation=folder/'factorial-evaluation.json'
    if evaluation.exists():return
    image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}','python:3.12-slim'],text=True).strip()
    command=['docker','run','--rm','--network','none','--read-only','--user','65534:65534','--cpus','1','--memory','512m','--pids-limit','64','-e','PYTHONDONTWRITEBYTECODE=1',
        '-v',str(folder/'candidate')+':/candidate:ro','-v',str(ROOT/'scripts/research_review_factorial_driver.py')+':/driver.py:ro',image,'python','/driver.py']
    p=subprocess.run(command,capture_output=True,text=True,timeout=180)
    if p.returncode:raise RuntimeError(p.stderr)
    write_json(evaluation,dict(json.loads(p.stdout),image=image,source_sha256=file_hash(folder/'candidate/candidate.py'),
        evaluator_sha256=file_hash(ROOT/'scripts/research_review_factorial_driver.py'),command=command))
    print(json.dumps(dict(factorial_correctness=True,changed_source=file_hash(source)!=file_hash(folder/'candidate/candidate.py'))),flush=True)


if __name__=='__main__':main()
