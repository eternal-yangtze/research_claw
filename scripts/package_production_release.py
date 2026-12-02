"""Create a secret-free source release archive for remote Docker builds."""
from __future__ import annotations
import argparse,hashlib,json,os,time,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'dist'
FILES=('pyproject.toml','README.md','RUNNING.md','docs/V08_SYSTEM.md','.env.example','config/gpu/.env.example','LICENSE','.dockerignore')
DEPLOY_SCRIPTS=('scripts/validate_production_deploy.py','scripts/workspace_v07.py','scripts/benchmark_scratch_coding.py',
                'scripts/package_production_release.py','scripts/audit_v07_s1.py','scripts/verify_v07_clean_release.py',
                'scripts/verify_v07_storage_restore.py','scripts/verify_v07_user_journeys.py',
                'scripts/audit_v07_release_compatibility.py','scripts/manage_rag_release.py',
                'scripts/verify_v07_tasks_browser.cjs','scripts/verify_v07_execution_browser.cjs',
                'scripts/verify_v07_cpu_pipeline.py','scripts/verify_v07_real_dataset.py','scripts/serve_backend.py',
                'scripts/verify_v07_s5.py','scripts/verify_v07_s5_regression.py',
                'scripts/run_a14_reflection.py','scripts/a14_reflection_driver.py',
                'scripts/run_a14_idea_revision.py','scripts/a14_idea_revision_driver.py',
                'scripts/a14_float_idea_driver.py','scripts/confirm_a14_closest.py',
                'scripts/reconcile_a14_timeout.py','scripts/report_a14_idea_revision.py',
                'scripts/a14_compression_baseline_driver.py','scripts/audit_a14_float_baselines.py',
                'scripts/audit_a14_baselines.py','scripts/audit_a14_review_facts.py',
                'scripts/a14_same_kernel_driver.py','scripts/audit_a14_same_kernel.py',
                'scripts/a14_export_index_driver.py','scripts/export_a14_case.py')
DIRS=('src','backend/src','frontend/src','config','skills','deploy','runtime-assets','tests','docs/images')
EXCLUDED={'.env.production','.env','.env.web','config/gpu/.env.current.local','.gpu.env'}

def allowed(path):
    relative=path.relative_to(ROOT)
    if path.is_symlink() or not path.is_file():return False
    if any(part.startswith('.') for part in relative.parts):return False
    if {'__pycache__','node_modules','dist'} & set(relative.parts):return False
    if path.name in EXCLUDED or path.name=='known_hosts' or path.suffix in {'.pyc','.pem','.key'} or '.local.' in path.name:return False
    if relative.parts[0]=='deploy':
        return len(relative.parts)==2 and (path.name.startswith('compose.') and path.suffix=='.yaml' or path.name in {'README.md','STORAGE-MIGRATION.md','Caddyfile'})
    return True

def selected():
    for name in FILES:
        path=ROOT/name
        if path.is_file():yield path
    for name in DEPLOY_SCRIPTS:
        path=ROOT/name
        if path.is_file():yield path
    for name in DIRS:
        root=ROOT/name
        # Prune excluded directories before descending (desktop/node_modules can
        # contain hundreds of thousands of files and is never release source).
        for current, directories, files in os.walk(root, followlinks=False):
            directories[:]=sorted(d for d in directories if not d.startswith('.')
                and d not in {'__pycache__','node_modules','dist'}
                and not (Path(current)/d).is_symlink())
            for filename in sorted(files):
                path=Path(current)/filename
                if allowed(path):yield path
    # Only named placeholder examples; never walk hidden deployment state.
    for name in ('.env.production.example','.env.public.example'):
        path=ROOT/'deploy'/name
        if path.is_file() and not path.is_symlink():yield path
    for path in (ROOT/'frontend').glob('*'):
        if path.is_file() and path.name in {'Dockerfile','index.html','nginx.conf','package.json','package-lock.json','vite.config.js'}:yield path
    for path in (ROOT/'backend').glob('Dockerfile*'):
        if path.is_file():yield path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    archive=output/'researchclaw-v0.7-dev-production-source.zip';rows=[]
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as target:
        for path in sorted(set(selected())):
            relative=path.relative_to(ROOT).as_posix();data=path.read_bytes()
            if relative.startswith('.env') or any(key in relative.casefold() for key in ('secret','credential')):raise ValueError('Secret-like path selected: '+relative)
            target.writestr(relative,data);rows.append({'path':relative,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest={'schema_version':1,'created_at':time.time(),'archive':archive.name,'sha256':digest,'files':rows,
        'excluded':'Populated .env files, hidden Docker state, runtime workspaces, databases, uploads, model weights and user data. Only named placeholder deployment examples are included; migrate data separately.'}
    (output/'release-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'archive':str(archive),'sha256':digest,'files':len(rows),'bytes':archive.stat().st_size},ensure_ascii=False))

if __name__=='__main__':main()
