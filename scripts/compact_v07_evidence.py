"""Compact completed campaign presentation traces, retaining executable evidence.

No requests, paid receipts, unknown-effect fences, plans, datasets, candidates,
evaluators, model caches or user data are removed. This deliberately conservative
first pass does not pretend unreviewed experiment directories are disposable.
"""
import argparse
import json
import re
from pathlib import Path
from researchclaw.core.artifacts import canonical_hash, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / '.cpu-runtime'
OUT = ROOT / 'self-revisev0.7/compact-evidence'
CAMPAIGNS = ('research-loop-v2', 'research-loop-v3', 'research-integrated-v4',
             'packed-research-v5', 'packed-research-v6', 'packed-research-v7',
             'time-series-iteration-v1', 'time-series-iteration-v2')


def main(apply=False, dialogues=False, coding_traces=False, batch=''):
    if batch and not re.fullmatch(r'[a-z0-9-]{1,30}', batch):
        raise ValueError('Invalid cleanup batch name')
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / ('coding-trace-cleanup.json' if coding_traces else
                           'dialogue-cleanup.json' if dialogues else 'presentation-cleanup.json')
    if batch:
        manifest_path = manifest_path.with_stem(manifest_path.stem+'-'+batch)
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding='utf8'))
        if prior.get('applied'):
            print(json.dumps(prior['totals']))
            return
    manifest = dict(applied=False, files=[], campaigns=[], removed=[])
    for name in CAMPAIGNS:
        folder = RUNTIME / name
        if not folder.is_dir() or folder.is_symlink() or folder.is_junction():
            continue
        terminal = next((folder/n for n in ('completion.json', 'summary.json') if (folder/n).is_file()), None)
        if terminal is None:
            continue
        record = dict(campaign=name, outcome=json.loads(terminal.read_text(encoding='utf8')),
                      evaluations=[], methods=[], limitation='Historical development evidence, no new acceptance claim')
        # Preserve compact approach/method/result records without full dialogues.
        for source in folder.rglob('*evaluation.json'):
            if source.is_symlink() or not source.resolve().is_relative_to(folder.resolve()):
                raise ValueError('Linked evidence path')
            report = json.loads(source.read_text(encoding='utf8'))
            record['evaluations'].append(dict(path=str(source.relative_to(ROOT)), sha256=file_hash(source),
                valid=report.get('valid', report.get('correctness_passed')),
                target_met=report.get('target_met'),
                rows=[{k:v for k,v in row.items() if k in ('dataset','n','latency_ratio','memory_ratio','target_met','median_ns')}
                      for row in report.get('rows', [])],
                failures=report.get('failures', [])))
        for source in folder.glob('plan/plan.json'):
            state = json.loads(source.read_text(encoding='utf8'))
            for row in state.get('iterations', []):
                record['methods'].append(dict(id=row['id'], contract=row.get('contract'), result=row.get('result'),
                    revision=row.get('review_decision', {}).get('content', {}).get('next_revision')))
        write_json(OUT/(name+'.json'), record)
        manifest['campaigns'].append(dict(name=name, record_hash=canonical_hash(record)))
        # Only redundant top-level rendered reports and worker console streams.
        # Nested stdout can be the sole execution receipt, so it stays untouched.
        trace = folder/'interaction-transcript'
        if coding_traces:
            sources = folder.rglob('opencode.jsonl')
        else:
            sources = trace.iterdir() if dialogues and trace.is_dir() else (() if dialogues else folder.iterdir())
        for source in sources:
            if source.is_file() and not source.is_symlink() and (
                    (coding_traces and source.name == 'opencode.jsonl') or
                    (dialogues and source.suffix == '.json') or
                    (not dialogues and not coding_traces and source.suffix in ('.stdout', '.stderr', '.html'))):
                if coding_traces:
                    accounting = []
                    for line in source.read_text(encoding='utf8').splitlines():
                        try:
                            event = json.loads(line)
                        except ValueError:
                            continue
                        if event.get('type') == 'step_finish':
                            part = event.get('part', {})
                            accounting.append(dict(session=event.get('sessionID'), timestamp=event.get('timestamp'),
                                reason=part.get('reason'), tokens=part.get('tokens'), cost=part.get('cost')))
                    if not accounting:
                        continue  # Unknown/incomplete coding output is not disposable.
                    write_json(OUT/(name+'-'+file_hash(source)[:16]+'-coding-accounting.json'),
                        dict(source_hash=file_hash(source), reported_steps=accounting,
                            limitation='Reported OpenCode counters, not a complete provider invoice',
                            candidate_and_host_evaluation_retained=True))
                manifest['files'].append(dict(path=str(source.relative_to(ROOT)),
                    bytes=source.stat().st_size, sha256=file_hash(source)))
    manifest['totals'] = dict(files=len(manifest['files']), bytes=sum(x['bytes'] for x in manifest['files']))
    write_json(manifest_path, manifest)
    if apply:
        for row in manifest['files']:
            target = ROOT / row['path']
            campaign_root = next((p for p in target.parents if p.parent == RUNTIME), None) if coding_traces else target.parent.parent if dialogues else target.parent
            if campaign_root is None:
                raise ValueError('Outside campaign roots')
            if (campaign_root.resolve().parent != RUNTIME.resolve()
                    or campaign_root.name not in CAMPAIGNS or target.is_symlink()
                    or not target.resolve().is_relative_to(campaign_root.resolve())
                    or (dialogues and target.parent.name != 'interaction-transcript')
                    or target.parent.is_symlink() or target.parent.is_junction()
                    or file_hash(target) != row['sha256']):
                raise ValueError('Deletion target changed')
            target.unlink()
            manifest['removed'].append(row['path'])
            write_json(manifest_path, manifest)
        manifest['applied'] = True
        write_json(manifest_path, manifest)
    print(json.dumps(dict(applied=apply, **manifest['totals'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--dialogues', action='store_true', help='Remove redundant copied dialogues after approach/method/result extraction')
    parser.add_argument('--coding-traces', action='store_true', help='Retain step accounting and remove redundant full coding conversations')
    parser.add_argument('--batch', default='', help='New explicitly named batch after another campaign terminates')
    args = parser.parse_args()
    if args.dialogues and args.coding_traces:
        parser.error('Choose one compaction mode')
    main(args.apply, args.dialogues, args.coding_traces, args.batch)
