"""Run the named frozen 30-scenario protocol regression against isolated services."""
import json
import os
from pathlib import Path
import subprocess
import sys
from researchclaw.core.artifacts import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1]
def main():
    manifest=ROOT/'config/s5-regression-v1.json'
    frozen=json.loads(manifest.read_text(encoding='utf8'))
    assert len(frozen['selectors'])==len(set(frozen['selectors']))==30
    env=dict(os.environ,RESEARCHCLAW_POSTGRES_DSN='postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',RESEARCHCLAW_QDRANT_URL='http://127.0.0.1:58333',RESEARCHCLAW_REDIS_URL='',RESEARCHCLAW_SHARED_CORPUS='off')
    result=subprocess.run([sys.executable,'-m','pytest',*frozen['selectors'],'-q','--basetemp=.cpu-runtime/pytest-s5-frozen-30','--junitxml=.cpu-runtime/s5-frozen-30.xml'],cwd=ROOT,env=env)
    write_json(ROOT/'.cpu-runtime/s5-frozen-30-acceptance.json',dict(passed=result.returncode==0,scenarios=30,manifest_hash=file_hash(manifest),model_calls=0))
    raise SystemExit(result.returncode)
if __name__=='__main__':main()
