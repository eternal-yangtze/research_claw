"""Read-only local RAG compatibility inventory; never opens/migrates a live store."""
import argparse
import json
import os
from pathlib import Path
from researchclaw.core.artifacts import file_hash
from researchclaw.core.config import PROJECT_ROOT


def audit(inspect_live=False):
    from dotenv import dotenv_values
    # Match Web initialization order while exposing only the corpus path.
    configured = os.environ.get('RESEARCHCLAW_SHARED_CORPUS')
    if configured is None:
        for name in ('config/runtime/.env.web', '.env'):
            value = dotenv_values(PROJECT_ROOT / name).get('RESEARCHCLAW_SHARED_CORPUS')
            if value is not None:
                configured = value
                break
    configured = configured if configured is not None else str(PROJECT_ROOT / 'knowledge_base/rag_corpora/time_series_domain_release_v3_1')
    shared = {'configured_path': configured, 'enabled': bool(configured and configured != 'off'),
              'web_reader': 'PaperLibrary opens corpus directly; no ReleaseRegistry channel resolution'}
    if shared['enabled']:
        root = Path(configured).resolve()
        index = root / 'rag-search-index.json'
        shared.update(exists=root.is_dir(), index_exists=index.is_file())
        if index.is_file():
            data = json.loads(index.read_text(encoding='utf8'))
            shared.update({k: data.get(k) for k in ('project_id', 'corpus_version', 'embedding_key', 'document_count', 'dense_collection', 'sparse_collection')})
            shared['index_sha256'] = file_hash(index)
    releases = []
    for base in (PROJECT_ROOT / 'self-revisev0.5/workspace', PROJECT_ROOT / 'runtime-data/rag'):
        if not base.is_dir():
            continue
        for path in sorted(base.glob('**/manifests/*.json')):
            try:
                data = json.loads(path.read_text(encoding='utf8'))
                if 'release_id' not in data or 'code' not in data:
                    continue
                mismatches = [name for name, digest in data['code'].items()
                              if not (PROJECT_ROOT / name).is_file() or file_hash(PROJECT_ROOT / name) != digest]
                releases.append({'manifest': str(path), 'manifest_sha256': file_hash(path),
                                 'release_id': data['release_id'], 'workspace': data['workspace'],
                                 'code_compatible': not mismatches, 'code_mismatches': mismatches,
                                 'active_channel': 'not determined; requires read-only registry DB inspection'})
            except (OSError, ValueError) as exc:
                releases.append({'manifest': str(path), 'error_type': type(exc).__name__})
    live = {'requested': inspect_live, 'channels': []}
    if inspect_live:
        import psycopg
        from psycopg import sql
        from researchclaw.core.postgres import connection_info
        try:
            # No store/registry constructor, migrations, outbox repair or writes.
            with psycopg.connect(connection_info(), connect_timeout=5,
                                 options='-c default_transaction_read_only=on') as db:
                schemas = db.execute("SELECT table_schema FROM information_schema.tables WHERE table_name='rag_channels' ORDER BY table_schema").fetchall()
                for (schema,) in schemas:
                    rows = db.execute(sql.SQL('SELECT c.channel,c.release_id,c.generation,r.manifest_json FROM {}.rag_channels c LEFT JOIN {}.rag_releases r USING(release_id)').format(sql.Identifier(schema), sql.Identifier(schema))).fetchall()
                    for channel, release, generation, encoded in rows:
                        manifest = json.loads(encoded) if encoded else {}
                        mismatches = [name for name, digest in manifest.get('code', {}).items()
                                      if not (PROJECT_ROOT / name).is_file() or file_hash(PROJECT_ROOT / name) != digest]
                        live['channels'].append({'schema': schema, 'channel': channel, 'release_id': release,
                                                 'generation': generation, 'workspace': manifest.get('workspace'),
                                                 'code_compatible': bool(manifest) and not mismatches,
                                                 'code_mismatches': mismatches})
            live['status'] = 'read_only_inspection_completed'
        except Exception as exc:
            live.update(status='unavailable', error_type=type(exc).__name__)
    return {'scope': 'read-only configuration/manifests and optional registry SQL; no vector/model verification',
            'shared_corpus': shared, 'sealed_manifests': releases,
            'live_registries': live,
            'production_cutover_performed': False,
            'gate': 'Do not equate isolated channel acceptance with the direct Web corpus deployment. Validate both paths on the target installation.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inspect-live', action='store_true', help='Read existing registry tables with a read-only database connection')
    args = parser.parse_args()
    report = audit(args.inspect_live)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({'output': str(args.output), 'sealed_manifests': len(report['sealed_manifests']),
                      'incompatible': sum(r.get('code_compatible') is False for r in report['sealed_manifests']),
                      'shared_corpus': report['shared_corpus']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
