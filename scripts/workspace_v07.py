"""Explicit workspace adoption and non-destructive file relocation rehearsal.

Database services must be backed up/restored separately while writers are stopped.
This command never moves or deletes the source, and never copies .env or keys.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from researchclaw.core.workspace import initialize, read_identity


def inventory(root):
    root = Path(root).resolve()
    rows = []
    for item in sorted(root.rglob('*')):
        if item.is_symlink() or getattr(item,'is_junction',lambda:False)():
            raise ValueError('Symlink requires explicit migration policy: ' + str(item))
        if item.is_file():
            relative = item.relative_to(root).as_posix()
            if item.name in {'PG_VERSION', 'postmaster.pid', 'dump.rdb', 'appendonly.aof', 'raft_state.json'} or 'pg_wal' in item.relative_to(root).parts:
                raise ValueError('Database runtime files require native backup/restore: ' + relative)
            if item.name.startswith('.env') or item.suffix in {'.key', '.pem'} or any(s in item.name.lower() for s in ('token', 'secret', 'credential', 'password')):
                raise ValueError('Secret-like file requires separate migration: ' + relative)
            rows.append({'path': relative, 'bytes': item.stat().st_size,
                         'sha256': hashlib.sha256(item.read_bytes()).hexdigest()})
    return rows


def rehearse(source, destination, *, apply=False, quiesced=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not source.is_dir() or source == destination or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError('Source and destination must be separate existing-source trees')
    if destination.exists():
        raise ValueError('Destination must not already exist')
    identity = read_identity(source)
    if not identity:
        raise ValueError('Initialize or explicitly adopt the source first')
    rows = inventory(source)
    result = {'mode': 'dry_run', 'workspace_uuid': identity['workspace_uuid'], 'files': rows,
              'database_restored': False, 'source_deleted': False}
    if apply:
        if not quiesced:
            raise ValueError('Apply requires --writers-stopped acknowledgement')
        shutil.copytree(source, destination)
        if inventory(source) != rows or inventory(destination) != rows:
            raise ValueError('Source changed or copied content mismatch; keep source and inspect destination')
        if read_identity(destination) != identity:
            raise ValueError('Identity mismatch')
        result['mode'] = 'verified_file_copy'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    init = sub.add_parser('init'); init.add_argument('root', type=Path); init.add_argument('--adopt', action='store_true')
    copy = sub.add_parser('copy'); copy.add_argument('source', type=Path); copy.add_argument('destination', type=Path)
    copy.add_argument('--apply', action='store_true'); copy.add_argument('--writers-stopped', action='store_true')
    args = parser.parse_args()
    result = initialize(args.root, adopt=args.adopt) if args.command == 'init' else rehearse(args.source, args.destination, apply=args.apply, quiesced=args.writers_stopped)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
