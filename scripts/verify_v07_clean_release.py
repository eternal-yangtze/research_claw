"""Build/extract a clean release and verify it without historical directories."""
import json
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-services', action='store_true', help='Use only the isolated S1 test service ports')
    args = parser.parse_args()
    # Preserved under ignored runtime for review; no production state copied.
    base = ROOT / '.cpu-runtime' / 's1-clean'
    base.mkdir(parents=True, exist_ok=True)
    quarantined = 0
    # Quarantine this task's earlier local builds if the old recursive selector
    # included Docker client state. Keep them recoverable, never distribution ZIPs.
    for previous in base.glob('release-*/researchclaw-v0.7-dev-production-source.zip'):
        with zipfile.ZipFile(previous) as bundle:
            unsafe = any('/.docker-' in name or '.token_seed' in name for name in bundle.namelist())
        if unsafe:
            previous.rename(previous.with_suffix('.zip.quarantined'))
            quarantined += 1
    run = Path(tempfile.mkdtemp(prefix='release-', dir=base))
    subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/package_production_release.py'), '--output', str(run)], check=True)
    archive = run / 'researchclaw-v0.7-dev-production-source.zip'
    clean = run / 'source'
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        assert not any(n.startswith('self-revise') or n.startswith('.env') or '/.docker-' in n or '.token_seed' in n or '/.env' in n and not n.endswith('.example') for n in names)
        bundle.extractall(clean)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('RESEARCHCLAW_', 'TIKTOKEN_'))}
    env['PYTHONPATH'] = os.pathsep.join([str(clean / 'src'), str(clean / 'backend/src')])
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    if args.with_services:
        env.update(RESEARCHCLAW_POSTGRES_DSN='postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw',
                   RESEARCHCLAW_QDRANT_URL='http://127.0.0.1:58333', RESEARCHCLAW_REDIS_URL='redis://127.0.0.1:58379/0',
                   RESEARCHCLAW_RETRIEVAL_BACKEND='hashing', RESEARCHCLAW_SHARED_CORPUS='off',
                   RESEARCHCLAW_SECURE_COOKIE='0', RESEARCHCLAW_ALLOW_LEGACY_LOGIN='0')
    smoke = '''
from pathlib import Path
from researchclaw.harness.context import TokenCounter
from researchclaw.core.workspace import initialize
from researchclaw.core.config import PROJECT_ROOT
from researchclaw.core.paths import release_root
import researchclaw_api.main
assert not (PROJECT_ROOT / 'self-revise').exists()
assert not (PROJECT_ROOT / '.env').exists()
assert TokenCounter().text('offline token counter works') > 0
assert release_root().is_relative_to(PROJECT_ROOT / 'runtime-data')
print('clean imports and offline tokenizer passed')
'''
    result = subprocess.run([sys.executable, '-B', '-c', smoke], cwd=clean, env=env, capture_output=True, text=True)
    if result.returncode:
        print(result.stderr)
        raise SystemExit(result.returncode)
    if args.with_services:
        live = '''
from pathlib import Path
from fastapi.testclient import TestClient
from researchclaw_api.main import create_app
from researchclaw.core.qdrant_store import QdrantResearchStore
from researchclaw.core.workspace import initialize
from researchclaw.papers.ingestion import DocumentIngestor
from researchclaw.knowledge.retrieval import HybridRetriever
root = Path.cwd().parent / 'service-workspace'
with TestClient(create_app(workspace=root, password='s1-test-invite', secret='s'*40)) as client:
    assert client.get('/api/v1/ready').status_code == 200
    assert client.post('/api/v1/auth/register',json={'user_id':'s1tester','password':'s1-test-password','invite_code':'s1-test-invite'}).status_code == 201
    assert client.post('/api/v1/auth/login',json={'user_id':'s1tester','password':'s1-test-password'}).status_code == 200
    session = client.post('/api/v1/sessions',json={})
    assert session.status_code in (200, 201) and 'id' in session.json(), (session.status_code, session.text)
paper_root = root / 'synthetic-evidence'
initialize(paper_root)
paper = paper_root / 'source.md'
paper.write_text('# Synthetic scientific fixture\\n\\nCompression preserves deterministic error bounds.', encoding='utf-8')
store = QdrantResearchStore(paper_root)
DocumentIngestor(store).ingest_file(paper)
assert HybridRetriever(store).search('compression error bounds')
print('clean API ready, registered login, session, ingest and retrieval passed')
'''
        service = subprocess.run([sys.executable, '-B', '-c', live], cwd=clean, env=env, capture_output=True, text=True)
        if service.returncode:
            print(service.stderr)
            raise SystemExit(service.returncode)
    # Build wheel from clean tree with installed build tooling, no network.
    wheel = subprocess.run([sys.executable, '-B', '-m', 'pip', 'wheel', '--no-deps', '--no-build-isolation', '--wheel-dir', str(run / 'wheel'), str(clean)], cwd=clean, env=env, capture_output=True, text=True)
    if wheel.returncode:
        print(wheel.stderr)
        raise SystemExit(wheel.returncode)
    wheel_path = next((run / 'wheel').glob('*.whl'))
    with zipfile.ZipFile(wheel_path) as bundle:
        assert any('/share/researchclaw/tokenizers/' in name for name in bundle.namelist())
    # Run the relocated tests from the clean tree; they must not import old helpers.
    regression = subprocess.run([sys.executable, '-B', '-m', 'pytest', 'tests/core',
        'tests/application/test_release_namespace.py', 'tests/harness/test_history_retrieval.py',
        'tests/inference', '--basetemp', str(run / 'pytest-temp'), '-q'], cwd=clean, env=env, capture_output=True, text=True)
    if regression.returncode:
        print(regression.stdout, regression.stderr)
        raise SystemExit(regression.returncode)
    report = {'clean_source': str(clean), 'source_files': len(names), 'historical_directories': False,
              'offline_tokenizer': True, 'api_import': True, 'wheel_build': True, 'wheel_tokenizer_asset': True,
              'clean_regression': regression.stdout.strip(), 'previous_local_archives_quarantined': quarantined,
              'clean_api_and_retrieval': args.with_services,
              'database_restore': 'see separate storage rehearsal'}
    (run / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
