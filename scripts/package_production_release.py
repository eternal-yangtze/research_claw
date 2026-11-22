"""Create a secret-free source release archive for remote Docker builds."""
from __future__ import annotations
import hashlib,json,time,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'self-revisev0.6/artifacts/public-deploy-r1'
FILES=('pyproject.toml','README.md','LICENSE','.dockerignore')
DEPLOY_SCRIPTS=('scripts/validate_production_deploy.py',)
DIRS=('src','backend/src','frontend/src','config','skills','deploy','self-revise/backend-revise/internal_experiments/assets/tokenizers')
EXCLUDED={'.env.production','.env','.env.web','.env.gpu.local','.gpu.env'}

def selected():
    for name in FILES:
        path=ROOT/name
        if path.is_file():yield path
    for name in DEPLOY_SCRIPTS:
        path=ROOT/name
        if path.is_file():yield path
    for name in DIRS:
        root=ROOT/name
        for path in sorted(root.rglob('*')):
            if path.is_file() and not ({'__pycache__','node_modules','dist'} & set(path.parts)) and path.name not in EXCLUDED and path.suffix!='.pyc':yield path
    for path in (ROOT/'frontend').glob('*'):
        if path.is_file() and path.name in {'Dockerfile','index.html','nginx.conf','package.json','package-lock.json','vite.config.js'}:yield path
    for path in (ROOT/'backend').glob('Dockerfile*'):
        if path.is_file():yield path

def main():
    OUT.mkdir(parents=True,exist_ok=True);archive=OUT/'researchclaw-v0.6-production-source.zip';rows=[]
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as target:
        for path in sorted(set(selected())):
            relative=path.relative_to(ROOT).as_posix();data=path.read_bytes()
            if relative.startswith('.env') or any(key in relative.casefold() for key in ('secret','credential')):raise ValueError('Secret-like path selected: '+relative)
            target.writestr(relative,data);rows.append({'path':relative,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest={'schema_version':1,'created_at':time.time(),'archive':archive.name,'sha256':digest,'files':rows,
        'excluded':'All populated .env files, runtime workspaces, databases, uploads, model weights and user data. Only the placeholder production example is included; migrate data separately.'}
    (OUT/'release-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'archive':str(archive),'sha256':digest,'files':len(rows),'bytes':archive.stat().st_size},ensure_ascii=False))

if __name__=='__main__':main()
