"""Single-origin local Web launcher. No cloud, dev server, or default password.

Run with the project Python. The local first registered account becomes the owner.
Existing historical web stores are not modified; A14 is imported explicitly in UI.
"""
import argparse
import json
import os
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'backend/src')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8011)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'local-data')
    args=parser.parse_args()
    os.chdir(ROOT)
    from researchclaw.core.config import load_project_env
    load_project_env()
    root=args.data_dir.resolve();root.mkdir(parents=True,exist_ok=True)
    from researchclaw_api.local_credentials import load_credentials
    os.environ.update(load_credentials(root/'model-credentials.bin'))
    config=root/'server-identity.json'
    if config.exists():identity=json.loads(config.read_text(encoding='utf8'))
    else:
        identity={'jwt_secret':secrets.token_urlsafe(48),'internal_secret':secrets.token_urlsafe(48)}
        # Exclusive create prevents competing launchers from choosing different JWTs.
        try:
            with config.open('x',encoding='utf8') as out:json.dump(identity,out)
        except FileExistsError:identity=json.loads(config.read_text(encoding='utf8'))
    os.environ.update(RESEARCHCLAW_JWT_SECRET=identity['jwt_secret'],
        RESEARCHCLAW_WEB_PASSWORD=identity['internal_secret'],
        RESEARCHCLAW_WEB_WORKSPACE=str(root/'web'),RESEARCHCLAW_SECURE_COOKIE='0',
        RESEARCHCLAW_ALLOW_LEGACY_LOGIN='0',RESEARCHCLAW_ADMIN_USER_ID='',
        RESEARCHCLAW_REDIS_URL='',
        RESEARCHCLAW_SERVE_WEB_UI='1',
        RESEARCHCLAW_FRONTEND_ORIGINS=f'http://127.0.0.1:{args.port},http://localhost:{args.port}')
    os.environ.setdefault('RESEARCHCLAW_KNOWLEDGE_BACKEND','qdrant')
    os.environ.setdefault('RESEARCHCLAW_VECTOR_BACKEND','qdrant')
    os.environ.setdefault('RESEARCHCLAW_NEURAL_BACKEND','local_cpu')
    os.environ.setdefault('RESEARCHCLAW_PDF_PARSER','pymupdf')
    if not (ROOT/'frontend/dist/index.html').is_file():
        raise SystemExit('WebUI missing: run npm.cmd --prefix frontend run build')
    from researchclaw.core.postgres import preflight
    preflight()
    print(f'ResearchClaw local Web: http://127.0.0.1:{args.port}',flush=True)
    print('Register your own username/password. First account is local administrator.',flush=True)
    print('Import A14 using Research assets. Original research remains on this machine.',flush=True)
    import uvicorn
    uvicorn.run('researchclaw_api.main:create_app',factory=True,host='127.0.0.1',port=args.port)


if __name__=='__main__':main()
