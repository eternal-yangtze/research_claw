"""The operator must verify the requested candidate, never another channel target."""
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest
import researchclaw.knowledge.rag_release as releases


@pytest.mark.parametrize('missing', [False, True])
def test_verify_cli_checks_explicit_candidate(tmp_path, monkeypatch, capsys, missing):
    (tmp_path / 'manifests').mkdir()
    calls = []
    class Registry:
        def __init__(self, root):
            assert root == tmp_path
        def inspect(self, identity):
            calls.append(identity)
            if missing:
                raise releases.ReleaseError('Release is not registered')
            return SimpleNamespace(release_id=identity, generation=0, manifest_hash='fixture',
                                   manifest={'inventory': {}, 'models': {}})
        def resolve(self, channel):
            raise AssertionError('Explicit candidate must not resolve the active channel')
    monkeypatch.setattr(releases, 'ReleaseRegistry', Registry)
    monkeypatch.setattr(sys, 'argv', ['manage_rag_release.py', 'verify', '--registry', str(tmp_path),
                                    '--release', 'successor'])
    script = Path(__file__).resolve().parents[2] / 'scripts/manage_rag_release.py'
    if missing:
        with pytest.raises(releases.ReleaseError):
            runpy.run_path(str(script), run_name='__main__')
        assert not capsys.readouterr().out
    else:
        runpy.run_path(str(script), run_name='__main__')
        result = json.loads(capsys.readouterr().out)
        assert result['release'] == 'successor'
        assert result['scope'] == 'candidate' and result['channel'] is None
    assert calls == ['successor']
