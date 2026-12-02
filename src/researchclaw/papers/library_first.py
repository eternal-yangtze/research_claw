"""Resolve an exported local inventory before acquisition, verifying original bytes.

This exact-identity source resolver is not a replacement for published RAG search.
It never downloads, rewrites the corpus, or treats a title hit as verified evidence.
"""
import hashlib
import json
from pathlib import Path


def resolve_inventory_source(inventory, title, source_roots=()):
    rows = json.loads(Path(inventory).read_text(encoding='utf-8'))
    matches = [row for row in rows if row['title'].casefold() == title.casefold()]
    candidates = None
    for row in matches:
        paths = [Path(row[key]) for key in ('resolved_path', 'file_path') if row.get(key)]
        if not any(path.is_file() for path in paths):
            # Moved libraries are common; filenames only nominate candidates.
            if candidates is None:
                candidates = [p for root in source_roots for p in Path(root).rglob('*.pdf')]
            names = {p.name for p in paths}
            paths += [p for p in candidates if p.name in names]
        for path in dict.fromkeys(paths):
            if path.is_file():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest == row.get('content_hash'):
                    return dict(status='verified_local', paper_id=row['paper_id'], title=row['title'],
                                path=str(path.resolve()), sha256=digest, inventory=str(Path(inventory).resolve()),
                                acquisition='reuse_original_no_download')
    return dict(status='missing_or_unverified', title=title, metadata_matches=len(matches),
                acquisition='external_fetch_requires_explicit_missing_source_record')
