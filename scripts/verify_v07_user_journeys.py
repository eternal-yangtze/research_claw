"""S1.1 isolated user journeys: publication, old citations, crash and queue repair.

Real PostgreSQL/Qdrant/Redis; deterministic models isolate lifecycle behavior.
This is not neural retrieval quality acceptance or a production migration.
"""
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.environ['RESEARCHCLAW_POSTGRES_DSN'] = 'postgresql://researchclaw:s1-isolated-test-only@127.0.0.1:58432/researchclaw'
    os.environ['RESEARCHCLAW_QDRANT_URL'] = 'http://127.0.0.1:58333'
    os.environ['RESEARCHCLAW_REDIS_URL'] = 'redis://127.0.0.1:58379/0'
    os.environ['RESEARCHCLAW_SHARED_CORPUS'] = 'off'
    base = ROOT / '.cpu-runtime/s11-journeys'
    base.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='acceptance-', dir=base))
    os.environ['RESEARCHCLAW_RELEASE_ROOT'] = str(run)
    from researchclaw.core.artifacts import file_hash, write_json
    from researchclaw.core.models import Chunk, Paper
    from researchclaw.core.qdrant_store import QdrantResearchStore
    from researchclaw.knowledge.retrieval import hashing_vector, lexical_similarity
    from researchclaw.knowledge.vector_backend import QdrantVectorBackend
    from researchclaw.knowledge.qdrant_lexical import build_lexical_index
    from researchclaw.knowledge.rag_release import ReleaseRegistry, ReleaseError
    from researchclaw_api.store import WebStore
    from researchclaw_api.durable import DurableQueue, LeaseLost

    class Embedding:
        model_name, model_revision = 's11-deterministic-hashing', 'v1'
        def encode(self, texts):
            return [hashing_vector(t) for t in texts]

    class Reranker:
        model_name, model_revision = 's11-deterministic-lexical', 'v1'
        def score(self, query, documents):
            return [lexical_similarity(query, d) for d in documents]

    embedding, reranker = Embedding(), Reranker()
    key = embedding.model_name + '@' + embedding.model_revision
    models = dict(embedding_model=embedding.model_name, embedding_revision=embedding.model_revision,
                  reranker_model=reranker.model_name, reranker_revision=reranker.model_revision)
    checks = []

    def passed(name):
        checks.append({'scenario': name, 'passed': True})
        print(name + ' PASS', flush=True)

    def rejects(action, kind=ReleaseError):
        try:
            action()
        except kind:
            return
        raise AssertionError('Expected rejection')

    def build(name):
        store = QdrantResearchStore(run / name)
        source = store.root / 'evidence.md'
        text = 'Maximum absolute reconstruction error is bounded by epsilon at every time point.'
        source.write_text(text, encoding='utf8')
        digest = file_hash(source)
        provenance = {'structure': {'source_spans': [{'page': 1, 'start': 0, 'end': len(text)}]}}
        store.upsert_paper(Paper(paper_id='error-bound', title='Pointwise error guarantee',
                                file_path=str(source), content_hash=digest))
        store.replace_chunks('error-bound', [
            Chunk('parent', 'error-bound', 'Guarantee', text, page=1, node_type='parent',
                  source_hash=digest, provenance=provenance),
            Chunk('child', 'error-bound', 'Guarantee', text, page=1, node_type='child',
                  parent_chunk_id='parent', source_hash=digest, provenance=provenance)])
        write_json(store.root / 'paper-structure/error-bound.json', provenance)
        store.flush_outbox()
        with store.connect() as db:
            rows = [dict(r) for r in db.execute("SELECT c.*,p.title AS paper_title FROM chunks c JOIN papers p USING(paper_id) WHERE node_type='child'")]
        QdrantVectorBackend(store, embedding, corpus_version=name).sync(rows, {'child': embedding.encode([text])[0]})
        build_lexical_index(store, corpus_version=name, embedding_key=key)
        registry.register(name, store, corpus_version=name, embedding_key=key, models=models,
                          provenance={'scope': 'deterministic lifecycle fixture; not model quality'})
        return store

    report = {'scope': 'isolated lifecycle acceptance; not production or neural quality', 'checks': checks}
    try:
        registry = ReleaseRegistry(run / 'registry')
        a, b = build('baseline'), build('successor')
        old = registry.activate('pilot', 'baseline', expected_generation=0)
        assert registry.inspect('successor').release_id == 'successor'
        assert registry.inspect('successor').generation == 0
        rejects(lambda: registry.inspect('does-not-exist'))
        assert registry.resolve('pilot').generation == 1
        passed('candidate_verification_checks_requested_release_without_switching')
        query = 'maximum absolute error bounded epsilon'
        def hits(snapshot):
            return snapshot.retriever(embedding=embedding, reranker=reranker).search(query)
        old_hits = [h.to_dict() for h in hits(old)]
        assert old_hits and old_hits[0]['chunk_id'] == 'child'
        passed('existing_paper_and_citation_retrievable')

        def crash():
            assert registry.resolve('pilot').release_id == 'baseline'
            raise InterruptedError('Injected publication interruption')
        rejects(lambda: registry.activate('pilot', 'successor', expected_generation=1, before_commit=crash), InterruptedError)
        assert registry.resolve('pilot').generation == 1
        with registry.database.connect(read_only=True) as db:
            assert db.execute('SELECT count(*) FROM rag_release_events').fetchone()[0] == 1
        assert [h.to_dict() for h in hits(old)] == old_hits
        passed('interrupted_upgrade_keeps_existing_search_and_citation')
        new = registry.activate('pilot', 'successor', expected_generation=1)
        assert [h.to_dict() for h in hits(new)] == old_hits
        assert [h.to_dict() for h in hits(old)] == old_hits
        passed('same_content_successor_and_old_citation_parity')
        rejects(lambda: registry.activate('pilot', 'baseline', expected_generation=1))
        passed('stale_upgrade_cannot_overwrite_newer_publication')

        point = b.client.scroll(new.manifest['inventory']['dense_collection'], limit=1, with_vectors=True)[0][0]
        collection = new.manifest['inventory']['dense_collection']
        b.client.set_payload(collection, {'content_hash': 'damaged'}, points=[point.id], wait=True)
        try:
            rejects(lambda: hits(new))
            rejects(lambda: registry.inspect('successor'))
            rollback = registry.rollback('pilot', 'baseline', expected_generation=2)
            assert rollback.generation == 3
            assert [h.to_dict() for h in hits(registry.resolve('pilot'))] == old_hits
            passed('damaged_successor_rejected_and_baseline_restored')
        finally:
            b.client.overwrite_payload(collection, point.payload, points=[point.id], wait=True)

        # Simulate process restart by reopening both registry and pinned snapshot.
        restarted = ReleaseRegistry(run / 'registry').resolve('pilot')
        assert [h.to_dict() for h in hits(restarted)] == old_hits
        source = a.root / 'evidence.md'
        assert file_hash(source) == old.manifest['inventory']['files'][str(source)]
        passed('restart_preserves_original_source_and_citation')

        store = WebStore(run / 'queue-workspace')
        queue = DurableQueue(store, os.environ['RESEARCHCLAW_REDIS_URL'], workers=1, lease_seconds=3)
        sid = store.new_session('alice', 'default')
        rid = uuid.uuid4().hex
        store.create_run(rid, sid, 'alice', 'default', True, 'Preserve my research request')
        with store.connect() as db:
            queue.admit(db, rid, 'alice', {'session_id': sid})
        queue.ensure_group()
        queue.publish(rid)
        pending = queue.redis.xreadgroup(queue.group, 'dead-worker', {queue.stream: '>'}, count=1)
        message_id = pending[0][1][0][0]
        assert queue.redis.xpending(queue.stream, queue.group)['pending'] == 1
        queue.redis.xclaim(queue.stream, queue.group, 'dead-worker', 0, [message_id], idle=7000)
        with store.connect() as db:
            db.execute('UPDATE durable_tasks SET published=0 WHERE run_id=?', (rid,))
        queue.repair()
        assert queue.redis.xpending(queue.stream, queue.group)['pending'] == 0
        token, payload = queue.claim(rid)
        assert payload['session_id'] == sid and queue.claim(rid) is None
        passed('abandoned_pending_delivery_recovered_without_duplicate_execution')
        with store.connect() as db:
            db.execute('UPDATE durable_tasks SET lease_until=? WHERE run_id=?', (time.time() - 1, rid))
        queue.repair()
        with store.connect() as db:
            row = db.execute('SELECT * FROM durable_tasks WHERE run_id=?', (rid,)).fetchone()
            assert row['state'] == 'interrupted' and row['deliveries'] == 1
        rejects(lambda: queue.assert_active(rid, token), LeaseLost)
        assert queue.claim(rid) is None
        passed('lost_worker_requires_explicit_recovery_and_rejects_stale_result')
        queue.redis.close()
        report['status'] = 'passed'
    except Exception:
        import traceback
        report.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        write_json(run / 'result.json', report)
    print(json.dumps({'status': report['status'], 'checks': len(checks), 'output': str(run)}))


if __name__ == '__main__':
    main()
