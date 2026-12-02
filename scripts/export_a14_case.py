"""Explicit allowlist export; never include .env/OpenCode runtime or private chat."""
import hashlib,json,subprocess,zipfile
from pathlib import Path
from researchclaw.core.artifacts import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/a14-float-idea-v3'
def indices():
    target=OUT/'index-artifacts';target.mkdir(exist_ok=True)
    if (target/'manifest.json').exists():return
    index=json.loads((OUT/'completion.json').read_text(encoding='utf8'))['selected_iteration'];candidate=OUT/f'iteration-{index}/candidate'
    command=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','512m','--pids-limit','64','--user','65534:65534','-e','PYTHONDONTWRITEBYTECODE=1',
        '-v',str(candidate)+':/candidate:ro','-v',str(ROOT/'scripts/a14_export_index_driver.py')+':/driver.py:ro','-v',str(OUT/'datasets.json')+':/datasets.json:ro','-v',str(target)+':/output:rw',
        'python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016','python','/driver.py']
    p=subprocess.run(command,capture_output=True,text=True,timeout=120)
    if p.returncode:raise RuntimeError(p.stderr)
    manifest=json.loads((target/'manifest.json').read_text(encoding='utf8'));assert manifest['candidate_sha256']==file_hash(candidate/'compression.py')
    expected=json.loads((OUT/'same-kernel-prefix-audit.json').read_text(encoding='utf8'))
    for row in manifest['rows']:
        reference=next(r for r in expected['rows'] if r['dataset']==row['dataset'])
        assert row['bytes']['candidate']==reference['sizes']['candidate_zlib_json']
        assert row['bytes']['exact-prefix']==reference['sizes']['same_kernel_exact_prefix_zlib_json']
    print(p.stdout.strip(),flush=True)

def bundle():
    target=ROOT/'.cpu-runtime/A14-真实实验与完整过程-v3.zip'
    files=[]
    for phase in ('a14-idea-revision-v2','a14-float-idea-v3'):
        base=ROOT/'.cpu-runtime'/phase
        for path in base.iterdir():
            if path.is_file() and path.name!='delivery-bundle.json' and (path.suffix=='.json' or path.name=='full-process.html'):files.append((path,phase+'/'+path.name))
        for pattern in ('interaction-transcript/*.json','iteration-*/candidate/compression.py','iteration-*/coding-receipt.json','iteration-*/*-evaluation.json','iteration-*/timeout-reconciliation.json','iteration-*/public-coding-request.txt','index-artifacts/*'):
            for path in base.glob(pattern):
                if path.is_file():files.append((path,phase+'/'+path.relative_to(base).as_posix()))
    for name in ('a14_idea_revision_driver.py','a14_float_idea_driver.py','a14_compression_baseline_driver.py','a14_same_kernel_driver.py','a14_export_index_driver.py','audit_a14_baselines.py'):
        files.append((ROOT/'scripts'/name,'evaluators/'+name))
    rows=[]
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path,name in sorted(set(files),key=lambda pair:pair[1]):
            assert '/opencode/' not in name and '.env' not in name and not path.is_symlink()
            data=path.read_bytes();archive.writestr(name,data);rows.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        archive.writestr('EXPORT-MANIFEST.json',json.dumps(dict(allowlist_only=True,excluded=['.env','OpenCode runtime/config','private A14 original text and chat','account databases','cookies'],public_data_only=True,files=rows),ensure_ascii=False,indent=2))
    write_json(OUT/'delivery-bundle.json',dict(path=str(target),sha256=file_hash(target),bytes=target.stat().st_size,files=len(rows),allowlist_only=True))
    print(json.dumps(dict(bundle=str(target),bytes=target.stat().st_size,files=len(rows))),flush=True)
if __name__=='__main__':
    import sys
    if '--bundle' in sys.argv:bundle()
    else:indices()
