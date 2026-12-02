import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from researchclaw.core.config import workspace_identity
from researchclaw.core.postgres import PostgresDatabase
from researchclaw.core.workspace import initialize, artifact_locator, resolve_artifact
from researchclaw.knowledge.vector_backend import _project_id


def test_new_workspace_move_preserves_all_namespace_and_artifact_bindings(tmp_path):
    source = tmp_path / 'old'
    identity = initialize(source)
    (source / 'paper.txt').write_text('original evidence', encoding='utf-8')
    locator = artifact_locator(source, source / 'paper.txt')
    target = tmp_path / 'new'
    shutil.copytree(source, target)
    assert initialize(target) == identity
    assert workspace_identity(source) == workspace_identity(target)
    assert PostgresDatabase(source).schema == PostgresDatabase(target).schema
    assert _project_id(source) == _project_id(target)
    assert resolve_artifact(target, locator).read_text() == 'original evidence'
    (target / 'paper.txt').write_text('tampered')
    with pytest.raises(ValueError, match='hash mismatch'):
        resolve_artifact(target, locator)
    with pytest.raises(ValueError, match='escapes'):
        resolve_artifact(target, {**locator, 'path': '../outside'})


def test_adoption_keeps_historical_schema_and_collection(tmp_path):
    root = tmp_path / 'historical'
    root.mkdir()
    (root / 'knowledge-storage.json').write_text(json.dumps({'collection': 'existing_collection'}))
    before = PostgresDatabase(root).schema
    project = _project_id(root)
    with pytest.raises(ValueError, match='explicit'):
        initialize(root)
    identity = initialize(root, adopt=True)
    assert identity['knowledge_collection'] == 'existing_collection'
    assert PostgresDatabase(root).schema == before
    assert _project_id(root) == project
    moved = tmp_path / 'moved'
    shutil.copytree(root, moved)
    assert PostgresDatabase(moved).schema == before
    assert _project_id(moved) == project


def test_identity_corruption_fails_closed(tmp_path):
    initialize(tmp_path)
    (tmp_path / 'workspace-identity.json').write_text('{broken')
    with pytest.raises(ValueError):
        workspace_identity(tmp_path)


def test_concurrent_new_workspace_publishes_one_complete_identity(tmp_path):
    root = tmp_path / 'concurrent'
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: initialize(root), range(16)))
    assert len({item['workspace_uuid'] for item in results}) == 1
    assert len({item['namespace_identity'] for item in results}) == 1


def test_release_roots_reject_escape_and_allow_configured_root(tmp_path, monkeypatch):
    from researchclaw.core.paths import require_release_path
    monkeypatch.setenv('RESEARCHCLAW_RELEASE_ROOT', str(tmp_path / 'rag'))
    assert require_release_path(tmp_path / 'rag/corpus') == tmp_path / 'rag/corpus'
    for path in (tmp_path / 'rag', tmp_path / 'rag/../outside'):
        with pytest.raises(ValueError):
            require_release_path(path)


def test_historical_source_mapping_preserves_provenance_and_blocks_escape(tmp_path, monkeypatch):
    from researchclaw.core.config import resolve_source_path
    target = tmp_path / 'restored'
    target.mkdir()
    (target / 'paper.pdf').write_bytes(b'original')
    aliases = tmp_path / 'paths.json'
    aliases.write_text(json.dumps({'D:/old/data': str(target)}))
    monkeypatch.setenv('RESEARCHCLAW_PATH_MAP', str(aliases))
    original = 'D:/old/data/paper.pdf'
    assert resolve_source_path(original) == str(target / 'paper.pdf')
    assert original == 'D:/old/data/paper.pdf'
    assert resolve_source_path('D:/old/database/paper.pdf') == 'D:/old/database/paper.pdf'
    with pytest.raises(ValueError, match='Traversal'):
        resolve_source_path('D:/old/data/../secret')
