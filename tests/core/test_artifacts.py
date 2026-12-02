import json
import os

from researchclaw.core.artifacts import _replace_path, write_json


def test_atomic_json_publish_supports_long_web_artifact_path(tmp_path):
    target = (tmp_path / ('workspace-' + 'x' * 80) / 'users' / ('user-' + 'y' * 50) /
              'projects' / 'default' / 'runs' / ('a' * 32) / 'tool-artifacts' / (('b' * 64) + '.json'))
    write_json(target, {'status': 'ok', 'text': 'evidence'})
    assert os.path.isfile(_replace_path(target))
    with open(_replace_path(target), encoding='utf-8') as stream:
        assert json.load(stream) == {'status': 'ok', 'text': 'evidence'}
