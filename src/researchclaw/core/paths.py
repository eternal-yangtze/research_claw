"""Explicit runtime roots; legacy archives are read compatibility, never defaults."""
import os
import sys
from pathlib import Path
from .config import PROJECT_ROOT


def data_root() -> Path:
    return Path(os.environ.get('RESEARCHCLAW_DATA_ROOT', str(PROJECT_ROOT / 'runtime-data'))).expanduser().resolve()


def release_root() -> Path:
    return Path(os.environ.get('RESEARCHCLAW_RELEASE_ROOT', str(data_root() / 'rag'))).expanduser().resolve()


def require_release_path(value) -> Path:
    path = Path(value).resolve()
    roots = [release_root()]
    # Existing sealed releases remain readable; no implicit migration or new binding.
    legacy = PROJECT_ROOT / 'self-revisev0.5'
    if legacy.is_dir():
        roots.append(legacy.resolve())
    if not any(path != root and path.is_relative_to(root) for root in roots):
        raise ValueError('Path must be a child of the configured RAG root')
    return path


def tokenizer_root() -> Path:
    source = PROJECT_ROOT / 'runtime-assets/tokenizers'
    default = source if source.is_dir() else Path(sys.prefix) / 'share/researchclaw/tokenizers'
    return Path(os.environ.get('RESEARCHCLAW_TOKENIZER_ROOT', str(default))).resolve()
