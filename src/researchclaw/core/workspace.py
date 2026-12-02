"""Portable identities and content-addressed artifact locators.

Existing workspaces require explicit adoption so legacy database bindings never
silently change merely because a new application version opened a directory.
"""
import hashlib
import json
import os
from pathlib import Path
import uuid
import tempfile

MARKER = 'workspace-identity.json'


def read_identity(root):
    path = Path(root) / MARKER
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding='utf-8'))
    if value.get('format') != 1:
        raise ValueError('Unsupported workspace identity format')
    uuid.UUID(value['workspace_uuid'])
    for field in ('namespace_identity', 'knowledge_collection', 'vector_project_id'):
        if not isinstance(value.get(field), str) or not value[field]:
            raise ValueError('Invalid workspace identity: ' + field)
    return value


def initialize(root, *, adopt=False):
    root = Path(root).resolve()
    if not root.exists() and not adopt:
        root.parent.mkdir(parents=True, exist_ok=True)
        # Publish the directory together with its complete identity. Another API
        # process must never see a new empty folder and select legacy namespaces.
        with tempfile.TemporaryDirectory(prefix='.workspace-init-', dir=root.parent) as staged:
            value = initialize(staged)
            try:
                os.rename(staged, root)
            except OSError:
                winner = read_identity(root)
                if not winner:
                    raise ValueError('Concurrent workspace creation has no identity; inspect before adoption')
                return winner
            return value
    existing = read_identity(root)
    if existing:
        return existing
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()) and not adopt:
        raise ValueError('Existing workspace requires explicit --adopt')
    from .config import legacy_workspace_identity
    identifier = str(uuid.uuid4())
    identity = legacy_workspace_identity(root) if adopt else 'workspace:' + identifier
    marker = root / 'knowledge-storage.json'
    storage = json.loads(marker.read_text(encoding='utf-8')) if marker.is_file() else {}
    value = {'format': 1, 'workspace_uuid': identifier, 'namespace_identity': identity,
             'knowledge_collection': storage.get('collection') or 'researchclaw_knowledge_' + hashlib.sha256((str(root) if adopt else identity).encode()).hexdigest()[:16],
             'vector_project_id': 'project_' + hashlib.sha256(identity.encode()).hexdigest()[:16],
             'adopted_legacy': adopt}
    # Exclusive create: another writer must not replace an established identity.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='.identity-', dir=root, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, root / MARKER)
    except FileExistsError:
        return read_identity(root)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return value


def artifact_locator(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    identity = read_identity(root)
    if not identity or not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Artifact must be an existing file in an initialized workspace')
    return {'workspace_uuid': identity['workspace_uuid'], 'path': path.relative_to(root).as_posix(),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def resolve_artifact(root, locator):
    root = Path(root).resolve()
    identity = read_identity(root)
    if not identity or identity['workspace_uuid'] != locator['workspace_uuid']:
        raise ValueError('Artifact workspace mismatch')
    path = (root / locator['path']).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Artifact path escapes workspace or is unavailable')
    if hashlib.sha256(path.read_bytes()).hexdigest() != locator['sha256']:
        raise ValueError('Artifact content hash mismatch')
    return path
