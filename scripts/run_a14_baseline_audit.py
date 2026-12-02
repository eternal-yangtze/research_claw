import json,subprocess
from pathlib import Path
from researchclaw.core.artifacts import write_json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/a14-s6-s9-v1'
def main():
    selected=json.loads((OUT/'completion.json').read_text())['selected_iteration']
    command=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','512m','--pids-limit','64','--user','65534:65534','-e','PYTHONDONTWRITEBYTECODE=1',
        '-v',str(OUT/f'iteration-{selected}/candidate')+':/selected:ro','-v',str(ROOT/'.cpu-runtime/a14-query-research-v1/query-project')+':/original:ro',
        '-v',str(ROOT/'scripts/audit_a14_baselines.py')+':/driver.py:ro','-v',str(OUT/'datasets.json')+':/datasets.json:ro','python:3.12-slim','python','/driver.py']
    p=subprocess.run(command,capture_output=True,text=True,timeout=480)
    if p.returncode:raise RuntimeError(p.stderr)
    report=json.loads(p.stdout);write_json(OUT/'additional-baseline-audit.json',report)
    print(json.dumps(report))
if __name__=='__main__':main()
