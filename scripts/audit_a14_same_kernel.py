import json,subprocess
from pathlib import Path
from researchclaw.core.artifacts import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/a14-float-idea-v3'
def main():
    target=OUT/'same-kernel-prefix-audit.json'
    if target.exists():print('Supplemental stronger baseline already audited; no replay');return
    index=json.loads((OUT/'completion.json').read_text(encoding='utf8'))['selected_iteration'];candidate=OUT/f'iteration-{index}/candidate'
    command=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','512m','--pids-limit','64','--user','65534:65534','-e','PYTHONDONTWRITEBYTECODE=1',
        '-v',str(candidate)+':/candidate:ro','-v',str(ROOT/'scripts/a14_same_kernel_driver.py')+':/driver.py:ro',
        '-v',str(ROOT/'scripts/a14_idea_revision_driver.py')+':/shared_driver.py:ro','-v',str(OUT/'datasets.json')+':/datasets.json:ro',
        'python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016','python','/driver.py']
    p=subprocess.run(command,capture_output=True,text=True,timeout=180)
    if p.returncode:raise RuntimeError(p.stderr)
    report=json.loads(p.stdout);assert report['candidate_sha256']==file_hash(candidate/'compression.py')
    write_json(target,report);print(json.dumps(dict(valid=report['valid'],datasets=len(report['rows']),all_empirical_within_25_percent=report['all_empirical_within_25_percent'],errors=report['errors'])),flush=True)
if __name__=='__main__':main()
