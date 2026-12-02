import json
from types import SimpleNamespace

import pytest

from researchclaw.core.artifacts import canonical_hash
from researchclaw.knowledge.rag_release import ReleaseError, ReleaseSnapshot


def test_old_release_code_hash_cannot_be_bypassed_by_path_migration():
    manifest = {'code': {'src/researchclaw/core/qdrant_store.py': '0' * 64}}
    snapshot = ReleaseSnapshot(SimpleNamespace(), 'old-release', 1, canonical_hash(manifest), json.dumps(manifest))
    with pytest.raises(ReleaseError, match='Running retrieval code differs'):
        snapshot.verify()
