"""Finite local supervisor: wait for frozen jobs, audit once, publish reports."""
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.cpu-runtime/research-acceptance-v1'
DEADLINE=time.monotonic()+2400


def wait_for(path):
    while not path.exists():
        if time.monotonic()>=DEADLINE:raise TimeoutError('Bounded finalization deadline: '+str(path))
        time.sleep(10)


def run(script,*args):
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts'/script),*args],cwd=ROOT,check=True,timeout=1200)


def main():
    for number,folder in ((2,'confirmation'),(3,'confirmation-r3')):
        base=OUT/folder
        wait_for(base/'production/heldout-scores.json')
        flags=('--confirmation','--confirmation-round',str(number))
        run('judge_production_research_tasks.py','--suite','heldout',*flags)
        wait_for(base/'heldout-experiment-scores.json')
        run('audit_research_acceptance_experiments.py',*flags)
    wait_for(OUT/'review-driven-revision/loop-summary.json')
    for flags in ((),('--confirmation',),('--confirmation','--confirmation-round','3')):
        run('summarize_research_acceptance.py',*flags)
        run('report_research_acceptance.py',*flags)
    print('All frozen runs audited and local reports published',flush=True)


if __name__=='__main__':main()
