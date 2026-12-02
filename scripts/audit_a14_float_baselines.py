"""One supplemental post-selection audit, no LLM calls and no revision."""
import json,subprocess
from pathlib import Path
from researchclaw.core.artifacts import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/a14-float-idea-v3'
def main():
    completion=json.loads((OUT/'completion.json').read_text(encoding='utf8'));index=completion['selected_iteration']
    target=OUT/'supplemental-compression-baselines.json'
    if target.exists():print('Supplemental audit already exists; no replay');return
    candidate=OUT/f'iteration-{index}/candidate'
    command=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','512m','--pids-limit','64','--user','65534:65534','-e','PYTHONDONTWRITEBYTECODE=1',
        '-v',str(candidate)+':/candidate:ro','-v',str(ROOT/'.cpu-runtime/a14-s6-s9-v1/iteration-3/candidate')+':/pla:ro',
        '-v',str(ROOT/'scripts/a14_compression_baseline_driver.py')+':/driver.py:ro','-v',str(ROOT/'scripts/a14_idea_revision_driver.py')+':/shared_driver.py:ro',
        '-v',str(ROOT/'scripts/audit_a14_baselines.py')+':/legacy_audit.py:ro','-v',str(OUT/'datasets.json')+':/datasets.json:ro',
        'python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016','python','/driver.py']
    p=subprocess.run(command,capture_output=True,text=True,timeout=480)
    if p.returncode:raise RuntimeError(p.stderr)
    result=json.loads(p.stdout);assert result['candidate_sha256']==file_hash(candidate/'compression.py')
    write_json(target,result);print(json.dumps(dict(valid=result['valid'],datasets=len(result['rows']),errors=result['errors'])),flush=True)
if __name__=='__main__':main()
