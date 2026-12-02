"""Read-only inventory of runtime historical dependencies and release assets."""
import hashlib
import json
from pathlib import Path
import re
import argparse

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    hits = []
    for folder in ('src', 'backend', 'deploy'):
        for path in sorted((ROOT / folder).rglob('*')):
            if not path.is_file() or path.suffix not in {'.py', '.yaml', '.toml'} and not path.name.startswith('Dockerfile'):
                continue
            for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
                if 'self-revise' in line:
                    hits.append({'path': path.relative_to(ROOT).as_posix(), 'line': number, 'text': line.strip()})
    assets = []
    for path in sorted((ROOT / 'runtime-assets').rglob('*')):
        if path.is_file():
            assets.append({'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size,
                           'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    data_assets=[]
    for name in ('public_runtime','web_workspace','workspace','knowledge_base','papers','datasets','models'):
        path=ROOT/name
        if not path.exists():
            if path.is_symlink() or getattr(path,'is_junction',lambda:False)():
                data_assets.append({'root':name,'resolved_root':str(path.resolve()),'available':False,
                                    'disposition':'broken link; preserve and inspect before migration'})
            continue
        resolved=path.resolve()
        files=[item for item in resolved.rglob('*') if item.is_file() and not item.is_symlink()]
        data_assets.append({'root':name,'resolved_root':str(resolved),'symlink':path.is_symlink(),'junction':getattr(path,'is_junction',lambda:False)(),
                            'file_count':len(files),'bytes':sum(item.stat().st_size for item in files),
                            'disposition':'retain locally; excluded from source release; migrate only after consistent backup'})
    result = {'historical_references': hits, 'runtime_assets': assets,'data_assets':data_assets,
              'coherent_database_snapshot':False,
              'mutates_production': False, 'archives_deleted': False}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
