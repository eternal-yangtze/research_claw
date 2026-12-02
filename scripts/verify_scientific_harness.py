"""Save a durable regression receipt; no model or experimental dispatch."""
import json,subprocess,sys
from pathlib import Path
from researchclaw.core.artifacts import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/harness-v4-a14'
def main():
    command=[sys.executable,'-m','pytest','tests','-q','--basetemp='+str(ROOT/'.cpu-runtime/harness-v4-all-pytest'),'--junitxml='+str(OUT/'regression.xml')]
    with (OUT/'regression.stdout').open('w',encoding='utf8') as stdout,(OUT/'regression.stderr').open('w',encoding='utf8') as stderr:
        result=subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,timeout=600)
    write_json(OUT/'regression-receipt.json',dict(returncode=result.returncode,command=command,stdout_sha256=file_hash(OUT/'regression.stdout')))
    print(json.dumps(dict(returncode=result.returncode)),flush=True)
if __name__=='__main__':main()
