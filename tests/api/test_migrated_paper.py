"""A researcher can reopen a paper and bibliography after a path-only migration."""
import json
import time

import fitz
from fastapi.testclient import TestClient

from researchclaw.application.paper_library import PaperLibrary
from researchclaw.application.workflow import ResearchClawApp
from researchclaw.core.artifacts import file_hash
from researchclaw.core.models import Paper
from researchclaw_api.main import create_app
from .auth import login_account


def test_old_paper_link_and_bibliography_survive_path_mapping(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCHCLAW_REDIS_URL', '')
    monkeypatch.setenv('RESEARCHCLAW_SHARED_CORPUS', 'off')
    old = tmp_path / 'old-machine/papers'
    restored = tmp_path / 'restored/papers'
    restored.mkdir(parents=True)
    source = restored / 'paper.pdf'
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((40, 40), 'References\n[1] Original immutable bibliography evidence.')
    doc.save(source)
    doc.close()
    mapping = tmp_path / 'mapping.json'
    mapping.write_text(json.dumps({str(old): str(restored)}), encoding='utf8')
    monkeypatch.setenv('RESEARCHCLAW_PATH_MAP', str(mapping))
    with TestClient(create_app(workspace=tmp_path / 'web', password='test', secret='s' * 40)) as client:
        login_account(client)
        root = client.app.state.store.root / 'users/alice/projects/default'
        app = ResearchClawApp(root)
        stored_path = str(old / 'paper.pdf')
        app.store.upsert_paper(Paper('migrated', 'Original paper', file_path=stored_path,
                                    content_hash=file_hash(source)))
        response = client.get('/api/v1/library/paper', params={'paper_id': 'migrated'})
        assert response.status_code == 200, response.text
        assert response.content == source.read_bytes()
        references = PaperLibrary(app).references('migrated')
        assert references['available']
        assert 'Original immutable bibliography' in references['excerpts'][0]['text']
        # Public reads resolve aliases; the persisted provenance stays original.
        with app.store.connect() as db:
            assert db.execute('SELECT file_path FROM papers WHERE paper_id=?', ('migrated',)).fetchone()[0] == stored_path
        assert client.get('/api/v1/library/paper', params={'paper_id': 'unknown'}).status_code == 404


def test_migrated_document_cascade_deletes_knowledge_and_reuses_index(tmp_path, monkeypatch):
    monkeypatch.setenv('RESEARCHCLAW_REDIS_URL', '')
    monkeypatch.setenv('RESEARCHCLAW_SHARED_CORPUS', 'off')
    monkeypatch.setenv('RESEARCHCLAW_RETRIEVAL_BACKEND', 'hashing')
    with TestClient(create_app(workspace=tmp_path / 'web', password='test', secret='s' * 40)) as client:
        login_account(client)
        sid = client.post('/api/v1/sessions', json={}).json()['id']
        upload = client.post('/api/v1/knowledge/upload', params={'session_id': sid, 'suffix': 'md', 'stage': 'true'},
                             content=b'Title: Migrated document\n\nPointwise error is bounded by epsilon.')
        assert upload.status_code == 201
        request = {'action': 'index', 'session_id': sid, 'confirm': True}
        assert client.post('/api/v1/workbench/action', json=request).status_code == 200
        snapshot = client.get('/api/v1/workbench').json()
        paper_id = snapshot['knowledge'][0]['paper_id']
        document = snapshot['documents'][0]['document']
        root = client.app.state.store.root / 'users/alice/projects/default'
        original_root = tmp_path / 'old-machine/project'
        mapping = tmp_path / 'mapping.json'
        mapping.write_text(json.dumps({str(original_root): str(root)}), encoding='utf8')
        monkeypatch.setenv('RESEARCHCLAW_PATH_MAP', str(mapping))
        app = ResearchClawApp(root)
        with app.store.connect() as db:
            db.execute('UPDATE papers SET file_path=? WHERE paper_id=?', (str(original_root / document), paper_id))
        # A repeat operation must reuse the original index rather than parse again.
        repeat = client.post('/api/v1/workbench/action', json=request)
        assert repeat.status_code == 200, repeat.text
        assert repeat.json()['results'][0]['status'] == 'unchanged'
        deleted = client.post('/api/v1/workbench/action', json={
            'action': 'delete-file', 'session_id': sid, 'document': document, 'cascade': True, 'confirm': True})
        assert deleted.status_code == 200, deleted.text
        for _ in range(200):
            current = client.get('/api/v1/workbench').json()
            job = next(j for j in current['jobs'] if j['id'] == deleted.json()['id'])
            if job['status'] not in {'queued', 'running'}:
                break
            time.sleep(.03)
        assert job['status'] == 'completed', job
        assert current['documents'] == []
        assert current['knowledge'] == []
        assert not app.store.get_paper(paper_id)
        assert list((root / 'trash').rglob('*.md'))
