"""Remove only enumerated disposable test workdirs and stopped installer containers.

Never prune Docker, remove volumes/images, touch corpora/models or remove the
active Python environment. The dry-run manifest precedes every deletion.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from researchclaw.core.artifacts import file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / '.cpu-runtime'
OUT = SCRATCH / 'research-loop-v3/cleanup-manifest.json'
DIRECTORIES = (
    'a14-command-repair-tests-elevated', 'a14-repair-tests',
    'agent-workflows-regression-tmp-20261201', 'final-dev3-pytest',
    'harness-v4-all-pytest', 'harness-v4-final-focused', 'harness-v4-final-unit',
    'harness-v4-tests-1', 'harness-v4-tests-2', 'harness-v4-tests-3',
    'harness-v4-tests-4', 'harness-v4-tests-5', 'harness-v4-tests-full',
    'onboarding-pytest-r1', 'onboarding-pytest-r2', 'packed-v5-focused-pytest',
    'packed-v5-pytest', 'packed-v7-all-pytest', 'packed-v7-final-focused',
    'pytest-library-first-20261130', 'pytest-query-library-agent-20261130',
    'pytest-query-library-agent-20261130b', 'pytest-s45-full-20261130',
    'pytest-s45-iteration', 'pytest-s5-frozen-30', 'pytest-s69-api',
    'pytest-s69-final-policy', 'pytest-s69-full', 'pytest-s69-policy',
    'research-acceptance-broader-regression', 'research-acceptance-final-regression',
    'research-acceptance-fixed-regression', 'research-acceptance-regression-r2',
    'research-acceptance-training-tests-r1', 'loop-v2-regression',
    'loop-v2-regression-r2', 'loop-v2-regression-r3',
)
CONTAINERS = (
    'rc-5fd702ebbf70-postgres-1', 'rc-5fd702ebbf70-redis-1', 'rc-5fd702ebbf70-qdrant-1',
    'rc-packaged-debug-postgres-1', 'rc-packaged-debug-redis-1', 'rc-packaged-debug-qdrant-1',
    'rc-local-acceptance-postgres-1', 'rc-local-acceptance-redis-1', 'rc-local-acceptance-qdrant-1',
    'researchclaw-v07-s1-postgres', 'researchclaw-v07-s1-redis', 'researchclaw-v07-s1-qdrant',
)


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--extended', action='store_true', help='Old disposable browser/bootstrap/tmp workdirs only')
    parser.add_argument('--time-series-tests', action='store_true', help='Only enumerated disposable workdirs from the final time-series checks')
    args = parser.parse_args()
    directories_to_check = DIRECTORIES
    containers_to_check = CONTAINERS
    if args.time_series_tests:
        OUT = SCRATCH / 'time-series-iteration-v2/test-cleanup.json'
        directories_to_check = ('ts-final-check-20261201', 'ts-final-check-human-20261201',
            'ts-human-final-r2', 'ts-domain-regression-20261201',
            'ts-domain-regression-r2-20261201', 'ts-reflection-history-final',
            'ts-integration-regression-20261201')
        containers_to_check = ()
        if args.extended:
            parser.error('Choose one cleanup cohort')
    if args.extended:
        OUT = OUT.with_name('cleanup-scratch-extended.json')
        pattern = re.compile(r'^(?:(?:s21|s3|s32|a14)-browser-[A-Za-z0-9]+|(?:onboarding|packaged-bootstrap|s4-desktop-acceptance|s69-local-gate)-[A-Za-z0-9]{6}|(?:s21|s22|s23|s3|s32)-[A-Za-z0-9-]*tmp(?:-r2)?)$')
        directories_to_check = tuple(p.name for p in SCRATCH.iterdir() if p.is_dir() and pattern.fullmatch(p.name))
        containers_to_check = ()
    if OUT.exists():
        previous = json.loads(OUT.read_text(encoding='utf8'))
        if previous.get('applied'):
            print('Cleanup already completed; original manifest retained.')
            return
        if previous.get('removed_directories'):
            # A docker CLI timeout does not establish that removal failed.
            # Reconcile authoritative inventory before considering any replay;
            # never overwrite the already completed deletion evidence.
            names = set(subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],
                text=True, timeout=15).splitlines())
            pending = [c['name'] for c in previous['containers'] if c['name'] in names]
            remaining = [d['path'] for d in previous['directories'] if (ROOT/d['path']).exists()]
            if pending or remaining:
                raise ValueError('Partial cleanup preserved; inspect remaining exact targets before retrying')
            previous.update(applied=True, removed_containers=[c['name'] for c in previous['containers']],
                reconciliation='Docker CLI timed out on last removal; subsequent complete container inventory confirms all selected names absent. No delete replay.')
            write_json(OUT,previous)
            print(json.dumps(dict(applied=True,reconciled=True,directories=len(previous['directories']),
                containers=len(previous['containers']),bytes=previous['bytes'])),flush=True)
            return
    directories = []
    skipped = []
    for name in directories_to_check:
        path = SCRATCH / name
        if not path.exists():
            continue
        if path.is_symlink() or path.resolve().parent != SCRATCH.resolve():
            skipped.append(dict(path=str(path.relative_to(ROOT)),reason='Linked or redirected workdir; preserved'))
            continue
        files = []
        preserve = False
        candidates = []
        size = 0
        for base, names, filenames in os.walk(path, followlinks=False):
            if any(n.lower() in ('node_modules','models','huggingface','.git') for n in names):
                preserve = True
                break
            for item in [Path(base)/n for n in [*names,*filenames]]:
                if (item.is_symlink() or (hasattr(item,'is_junction') and item.is_junction())
                        or not item.resolve().is_relative_to(path.resolve())):
                    preserve = True
                    break
                if item.is_file():
                    if item.suffix in ('.gguf','.safetensors','.joblib'):
                        preserve = True
                        break
                    size += item.stat().st_size
                    candidates.append(item)
            if preserve or size > 128*1024*1024 or len(candidates) > 3000:
                preserve = True
                break
        if preserve:
            skipped.append(dict(path=str(path.relative_to(ROOT)), reason='Model/runtime cache, linked content or large tree; preserved for separate dependency review'))
        else:
            files=[dict(path=str(item.relative_to(ROOT)),bytes=item.stat().st_size,sha256=file_hash(item)) for item in candidates]
            directories.append(dict(path=str(path.relative_to(ROOT)), bytes=sum(f['bytes'] for f in files), files=files))
    containers = []
    for name in containers_to_check:
        process = subprocess.run(['docker', 'inspect', name], capture_output=True, text=True, timeout=15)
        if process.returncode:
            continue
        data = json.loads(process.stdout)[0]
        if data['State']['Running']:
            raise ValueError('A selected installer container is now running; refuse removal')
        containers.append(dict(name=name, id=data['Id'], image=data['Image'],
            mounts=data['Mounts'], state=data['State']['Status'],
            compose_service=data['Config'].get('Labels', {}).get('com.docker.compose.service')))
    manifest = dict(schema_version=1, applied=False, directories=directories, containers=containers, skipped=skipped,
        bytes=sum(d['bytes'] for d in directories), removed_directories=[], removed_containers=[],
        preserved=['All source regression tests', 'A14 experiments and paid receipts',
            'research-acceptance-v1 final and failed evidence', 'research-loop-v2/v3 evidence',
            'All corpus and model artifacts', 'Active .venv and OpenCode runtime',
            'Docker images and ALL volumes', 'Running research database/vector/queue services'],
        recovery='Disposable test workdirs can be regenerated; container definitions/mounts retained here. No volume deleted.')
    write_json(OUT, manifest)
    if args.apply:
        for entry in directories:
            path = (ROOT / entry['path']).resolve()
            if path.parent != SCRATCH.resolve() or path.name not in directories_to_check:
                raise ValueError('Deletion target changed')
            shutil.rmtree(path)
            manifest['removed_directories'].append(entry['path'])
            write_json(OUT, manifest)
        for entry in containers:
            # Exact inspected immutable ID, no force and no volume removal.
            subprocess.run(['docker', 'rm', entry['id']], check=True, capture_output=True, timeout=15)
            manifest['removed_containers'].append(entry['name'])
            write_json(OUT, manifest)
        manifest['applied'] = True
        write_json(OUT, manifest)
    print(json.dumps(dict(applied=args.apply, directories=len(directories), containers=len(containers),
        bytes=manifest['bytes'], manifest=str(OUT.relative_to(ROOT)))), flush=True)


if __name__ == '__main__':
    main()
