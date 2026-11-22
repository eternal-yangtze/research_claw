"""Fail-fast validation for the production Compose contract; no cloud mutations."""
from __future__ import annotations
import os,re,sys,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEPLOY=ROOT/'deploy'
REQUIRED=('RESEARCHCLAW_DOMAIN','POSTGRES_PASSWORD','RESEARCHCLAW_WEB_PASSWORD','RESEARCHCLAW_JWT_SECRET','RESEARCHCLAW_ADMIN_USER_ID')
PLACEHOLDERS=('replace-','example.com')

def main():
    from dotenv import dotenv_values
    path=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else DEPLOY/'.env.production'
    values={**dotenv_values(path),**os.environ}
    issues=[]
    for key in REQUIRED:
        value=str(values.get(key) or '')
        if not value or any(part in value for part in PLACEHOLDERS):issues.append(f'{key} is missing or placeholder')
    domain=str(values.get('RESEARCHCLAW_DOMAIN') or '')
    if domain and not re.fullmatch(r'(?=.{4,253}$)(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[A-Za-z]{2,63}',domain):issues.append('RESEARCHCLAW_DOMAIN is not a DNS hostname')
    for key in ('POSTGRES_PASSWORD','RESEARCHCLAW_WEB_PASSWORD','RESEARCHCLAW_JWT_SECRET'):
        if len(str(values.get(key) or ''))<32:issues.append(f'{key} must contain at least 32 characters')
    for file in ('compose.production.yaml','Caddyfile'):
        if not (DEPLOY/file).is_file():issues.append(file+' is missing')
    report={'passed':not issues,'env_file':str(path),'checks':len(REQUIRED)+5,'issues':issues}
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if issues:raise SystemExit(1)

if __name__=='__main__':main()
