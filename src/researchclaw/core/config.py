from __future__ import annotations

import os
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def workspace_identity(path) -> str:
    from .workspace import read_identity
    value = read_identity(Path(path).resolve())
    return value['namespace_identity'] if value else legacy_workspace_identity(path)


def legacy_workspace_identity(path) -> str:
    """Keep persisted namespaces stable across the documented release archive move."""
    resolved = Path(path).resolve()
    archive = PROJECT_ROOT / 'self-revise/backend-revise/internal_experiments'
    if resolved.is_relative_to(archive):
        return str(PROJECT_ROOT / 'internal_experiments' / resolved.relative_to(archive))
    return str(resolved)


def load_project_env(*, override: bool = False) -> Path | None:
    """Load the project .env without logging or returning secret values."""

    candidates = (Path.cwd() / ".env", PROJECT_ROOT / ".env")
    primary=None
    for env_path in dict.fromkeys(path.resolve() for path in candidates):
        if not env_path.is_file():
            continue
        _load_env_file(env_path,override=override)
        primary=env_path
        break
    # Legacy Web secrets supplement explicit process/model settings, including
    # deployments where model credentials are supplied only in the process.
    runtime_path=PROJECT_ROOT/'config/runtime/.env.web'
    if runtime_path.is_file():_load_env_file(runtime_path,override=False)
    return primary


def _load_env_file(path,*,override=False):
    for raw_line in path.read_text(encoding='utf-8').splitlines():
        line=raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:continue
        key,_,value=line.partition('=');key=key.strip()
        if key and (override or key not in os.environ):os.environ[key]=_clean_value(value.strip())


def _clean_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def resolve_source_path(value: str | None) -> str | None:
    """Map archived absolute paths at read time; retain stored provenance unchanged."""
    mapped = resolve_storage_path(value)
    if mapped != value:
        return mapped
    if not value or Path(value).is_file():
        return value
    normalized = value.replace('\\', '/')
    if normalized.startswith('/app/'):
        relative = Path(normalized[len('/app/'):])
        if '..' not in relative.parts:
            for root in (PROJECT_ROOT, PROJECT_ROOT / 'self-revise/backend-revise/internal_experiments/assets'):
                candidate = root / relative
                if candidate.is_file():
                    return str(candidate.resolve())
    for old_root in ('researchops_mvp', 'ResearchClaw'):
        marker = '/' + old_root + '/'
        position = normalized.casefold().find(marker.casefold())
        if position < 0:
            continue
        relative = Path(normalized[position + len(marker):])
        if '..' in relative.parts or relative.is_absolute():
            return value
        if relative.parts and relative.parts[0] == 'internal_experiments':
            archived = PROJECT_ROOT / 'self-revise/backend-revise' / relative
            if archived.is_file():
                return str(archived.resolve())
        for root in (PROJECT_ROOT, PROJECT_ROOT / 'self-revise/backend-revise/internal_experiments/assets',
                     PROJECT_ROOT / 'knowledge_base', PROJECT_ROOT / 'papers',
                     PROJECT_ROOT / 'self-revise/backend-revise/internal_experiments/assets/knowledge_base'):
            candidate = root / relative
            if candidate.is_file():
                return str(candidate.resolve())
    return value


def resolve_storage_path(value):
    """Explicit migration aliases, with segment boundaries and traversal rejection.

    Alias files belong to the trusted service configuration, never uploaded input.
    Immutable manifests and stored source paths are not modified.
    """
    config = os.environ.get('RESEARCHCLAW_PATH_MAP')
    if not value or not config:
        return value
    normalized = str(value).replace('\\', '/')
    if '..' in normalized.split('/'):
        raise ValueError('Traversal in stored source path')
    mappings = json.loads(Path(config).read_text(encoding='utf-8'))
    for old, new in sorted(mappings.items(), key=lambda pair: len(pair[0]), reverse=True):
        old = old.replace('\\', '/').rstrip('/')
        if normalized == old or normalized.startswith(old + '/'):
            target_root = Path(new).resolve()
            target = (target_root / normalized[len(old):].lstrip('/')).resolve()
            if not target.is_relative_to(target_root):
                raise ValueError('Mapped source escapes target root')
            return str(target)
    return value
