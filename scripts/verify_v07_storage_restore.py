"""Isolated S1 restore rehearsal; never connects to the production DSN."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
CONTAINER = 'researchclaw-v07-s1-postgres'


def docker(*args, data=None):
    result = subprocess.run(['docker', 'exec', '-i', CONTAINER, *args], input=data, capture_output=True, check=True)
    return result.stdout


def main():
    # Always use the isolated test instances, regardless of the user's .env.
    os.environ['RESEARCHCLAW_POSTGRES_DSN'] = 'postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw'
    os.environ['RESEARCHCLAW_QDRANT_URL'] = 'http://127.0.0.1:58333'
    from researchclaw.core.workspace import initialize, artifact_locator, resolve_artifact
    from researchclaw.core.config import resolve_source_path
    from researchclaw.core.postgres import PostgresDatabase
    from researchclaw.core.qdrant_store import QdrantResearchStore
    from researchclaw.papers.ingestion import DocumentIngestor
    from researchclaw.knowledge.vector_backend import _project_id
    from qdrant_client import QdrantClient
    from workspace_v07 import rehearse
    base = ROOT / '.cpu-runtime/s1-storage'
    base.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='restore-', dir=base))
    source = run / 'original'
    identity = initialize(source)
    document = source / 'paper.md'
    document.write_text('# Synthetic S1 paper\n\nImmutable evidence for portable workspace restore.\n', encoding='utf-8')
    locator = artifact_locator(source, document)
    store = QdrantResearchStore(source)
    ingested = DocumentIngestor(store).ingest_file(document)
    store.flush_outbox()
    schema = store.database.schema
    with store.connect() as db:
        count = db.execute('SELECT count(*) FROM papers').fetchone()[0]
        assert count == 1
    client = QdrantClient(url=os.environ['RESEARCHCLAW_QDRANT_URL'])
    original_points = client.count(store.collection, exact=True).count
    assert original_points > 0
    # A quiescent synthetic fixture: no concurrent writers, jobs, or Redis PEL.
    dump = docker('pg_dump', '-U', 'researchclaw', '-d', 'researchclaw', '-Fc', '-n', schema)
    (run / 'postgres.dump').write_bytes(dump)
    snapshot = client.create_snapshot(store.collection)
    import urllib.request
    with urllib.request.urlopen(os.environ['RESEARCHCLAW_QDRANT_URL'] + '/collections/' + store.collection + '/snapshots/' + snapshot.name) as response:
        snapshot_bytes = response.read()
    (run / 'qdrant.snapshot').write_bytes(snapshot_bytes)
    backup_points = client.scroll(store.collection, limit=100, with_payload=True, with_vectors=True)[0]
    target = run / 'restored'
    plan = rehearse(source, target)
    assert not target.exists()
    copied = rehearse(source, target, apply=True, quiesced=True)
    assert copied['mode'] == 'verified_file_copy'
    assert initialize(target) == identity
    assert _project_id(source) == _project_id(target)
    assert resolve_artifact(target, locator).read_bytes() == document.read_bytes()
    mapping = run / 'path-map.json'
    mapping.write_text(json.dumps({str(source): str(target)}), encoding='utf-8')
    os.environ['RESEARCHCLAW_PATH_MAP'] = str(mapping)
    assert Path(resolve_source_path(str(document))) == target / 'paper.md'
    restored_db = 's1_restore_' + uuid.uuid4().hex[:12]
    docker('createdb', '-U', 'researchclaw', restored_db)
    docker('pg_restore', '-U', 'researchclaw', '-d', restored_db, '--exit-on-error', data=dump)
    os.environ['RESEARCHCLAW_POSTGRES_DSN'] = 'postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/' + restored_db
    restored = QdrantResearchStore(target, recover=False)
    assert restored.database.schema == schema
    with restored.connect() as db:
        paper = db.execute('SELECT * FROM papers WHERE paper_id=?', (ingested.paper_id,)).fetchone()
        assert paper and paper['file_path'] == str(document)
    # Recover Qdrant snapshot into a separate collection; original stays intact.
    recovery_collection = store.collection + '_restore'
    recovery = client.recover_snapshot(recovery_collection,
        'http://127.0.0.1:6333/collections/' + store.collection + '/snapshots/' + snapshot.name,
        wait=True)
    assert recovery
    assert client.count(recovery_collection, exact=True).count == original_points
    restored_points = client.scroll(recovery_collection, limit=100, with_payload=True, with_vectors=True)[0]
    assert [p.model_dump() for p in sorted(backup_points, key=lambda p: str(p.id))] == [p.model_dump() for p in sorted(restored_points, key=lambda p: str(p.id))]
    result = {'passed': True, 'workspace_uuid': identity['workspace_uuid'], 'schema_preserved': True,
              'postgres_restored_into_new_database': True, 'qdrant_snapshot_restored_into_new_collection': True,
              'qdrant_points': original_points, 'source_path_unchanged': True, 'original_source_retained': source.is_dir(),
              'artifact_hash_verified': True, 'dry_run_files': len(plan['files']),
              'backup_sha256': hashlib.sha256(dump).hexdigest(), 'run_directory': str(run),
              'production_migrated': False}
    (run / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
