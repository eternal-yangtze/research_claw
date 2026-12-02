import importlib.util
from pathlib import Path

import pytest

from researchclaw.core.workspace import initialize

spec = importlib.util.spec_from_file_location('workspace_v07', Path(__file__).resolve().parents[2] / 'scripts/workspace_v07.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_copy_rehearsal_rejects_active_writers_and_keeps_original(tmp_path):
    source, target = tmp_path / 'source', tmp_path / 'target'
    initialize(source)
    (source / 'evidence.txt').write_text('unchanged')
    report = module.rehearse(source, target)
    assert report['mode'] == 'dry_run' and not target.exists()
    with pytest.raises(ValueError, match='writers'):
        module.rehearse(source, target, apply=True)
    copied = module.rehearse(source, target, apply=True, quiesced=True)
    assert not copied['source_deleted']
    assert (source / 'evidence.txt').read_text() == (target / 'evidence.txt').read_text()
    with pytest.raises(ValueError, match='not already exist'):
        module.rehearse(source, target)
    with pytest.raises(ValueError, match='separate'):
        module.rehearse(source, source / 'child')


def test_migration_refuses_secret_files(tmp_path):
    initialize(tmp_path / 'source')
    (tmp_path / 'source/.env').write_text('EXAMPLE=not-a-real-secret')
    with pytest.raises(ValueError, match='separate migration'):
        module.rehearse(tmp_path / 'source', tmp_path / 'target')
