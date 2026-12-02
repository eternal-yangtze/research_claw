"""Durable full regression receipt for prepackaging research, no model calls."""
import json,subprocess,sys
from pathlib import Path
from researchclaw.core.artifacts import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/packed-research-v7'
if __name__=='__main__':
    command=[sys.executable,'-m','pytest','tests','-q','--basetemp='+str(ROOT/'.cpu-runtime/packed-v7-all-pytest'),'--junitxml='+str(OUT/'regression.xml')]
    with (OUT/'regression.stdout').open('w',encoding='utf8') as stdout,(OUT/'regression.stderr').open('w',encoding='utf8') as stderr:
        p=subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,timeout=900)
    write_json(OUT/'regression-receipt.json',dict(returncode=p.returncode,command=command,stdout_sha256=file_hash(OUT/'regression.stdout')))
    print(json.dumps(dict(returncode=p.returncode)),flush=True)
