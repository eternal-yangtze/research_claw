"""Curate reproducible research evidence without transport logs or databases."""
from pathlib import Path
import json
import zipfile
import random
import statistics
from researchclaw.core.artifacts import file_hash,write_json


def bundle_abc_evidence(project_root,destination):
    project=Path(project_root).resolve();source=project/'.cpu-runtime/abc-v08'
    destination=Path(destination).resolve()
    if not destination.is_relative_to(project):raise ValueError('Evidence destination must stay inside project')
    stage=json.loads((source/'finish-stage.json').read_text(encoding='utf8'))
    if stage.get('stage')!='complete':raise ValueError('Do not compact an active/incomplete experiment')
    destination.mkdir(parents=True,exist_ok=True);archive=destination/'abc-evidence.zip';records=[]
    acceptance=json.loads((destination/'acceptance.json').read_text(encoding='utf8'))
    intervals=[]
    for row in acceptance['confirmation']:
        xs=row['paired_process_ratios'];rng=random.Random(71)
        boot=sorted(statistics.mean(rng.choices(xs,k=len(xs))) for _ in range(1000)) if len(xs)>=2 else []
        intervals.append(dict(trajectory=row['trajectory'],processes=len(xs),mean=statistics.mean(xs) if xs else None,median=statistics.median(xs) if xs else None,sample_sd=statistics.stdev(xs) if len(xs)>=2 else None,bootstrap_95=[boot[24],boot[974]] if boot else None))
    write_json(destination/'measurement-uncertainty.json',dict(rows=intervals,resamples=1000,interpretation='Uncorrected descriptive bootstrap over independent process-level paired ratios, conditional on selected code and frozen query seed distribution. Not a domain/agent-policy confidence interval; no significance or multiple-comparison success claim is based on these intervals.'))
    denied=0;examples=[];completed_reads=0;unexpected_reads=[]
    for path in source.glob('**/opencode.jsonl'):
        for line in path.read_text(encoding='utf8').splitlines():
            try:event=json.loads(line)
            except json.JSONDecodeError:continue
            part=event.get('part',{});state=part.get('state',{})
            if part.get('tool')=='read' and state.get('status')=='completed':
                completed_reads+=1;request=state.get('input',{});requested=request.get('path',request.get('filePath'))
                expected=(path.parent/'candidate/compression.py').resolve()
                actual=Path(requested) if isinstance(requested,str) else None
                if actual is not None and not actual.is_absolute():actual=expected.parent/actual
                if actual is None or actual.resolve()!=expected:
                    unexpected_reads.append(dict(run=str(path.parent.relative_to(source)),input=request))
            if state.get('status')=='error' and 'Permission denied' in str(state.get('error','')):
                denied+=1
                if len(examples)<10:examples.append(dict(run=str(path.parent.relative_to(source)),tool=part.get('tool'),input=state.get('input'),error=state['error'],timestamp=event.get('timestamp')))
    boundary=source/'tool-boundary-evidence.json'
    if not boundary.exists():write_json(boundary,dict(denied_calls=denied,examples=examples,completed_file_reads=completed_reads,unexpected_completed_reads=unexpected_reads,interpretation='Actual tool access audit and denials of unregistered requests; not a proof of arbitrary hostile-code security'))
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as output:
        for path in sorted(source.rglob('*')):
            if not path.is_file():continue
            relative=path.relative_to(source)
            if 'opencode-runtime' in relative.parts or '__pycache__' in relative.parts:continue
            if path.name=='datasets.json' or path.suffix not in ('.json','.py','.csv'):continue
            if not path.resolve().is_relative_to(source.resolve()):raise ValueError('Evidence symlink escapes experiment')
            name='experiment/'+relative.as_posix();output.write(path,name)
            records.append(dict(archive_path=name,sha256=file_hash(path),bytes=path.stat().st_size))
        post=json.loads((source/'finish-manifest.json').read_text(encoding='utf8'))
        for name,digest in post['source_hashes'].items():
            path=project/'scripts'/name
            if file_hash(path)!=digest:raise ValueError('Postprocessing source changed')
            archive_name='postprocessing-source/'+name;output.write(path,archive_name)
            records.append(dict(archive_path=archive_name,sha256=digest,bytes=path.stat().st_size))
        output.write(Path(__file__),'curation-source/abc_evidence.py')
        repair=project/'scripts/finalize_abc_report.py'
        if repair.exists():
            archive_name='postprocessing-source/finalize_abc_report.py'
            output.write(repair,archive_name)
            records.append(dict(archive_path=archive_name,sha256=file_hash(repair),bytes=repair.stat().st_size))
        final_files=[p for p in destination.iterdir() if p.is_file() and p.suffix in ('.json','.png') and p.name!='evidence-bundle.json']
        docs=project/'self-revisev0.8'
        final_files.extend(p for p in docs.glob('*.md') if p.name!='prompt.md')
        final_files.extend(docs.glob('abc*-regression.xml'))
        final_files.extend((docs/'experiment-design').glob('*.md'))
        for path in final_files:
            archive_name='delivery/'+path.relative_to(docs).as_posix();output.write(path,archive_name)
            records.append(dict(archive_path=archive_name,sha256=file_hash(path),bytes=path.stat().st_size))
        output.writestr('EVIDENCE_INDEX.json',json.dumps(dict(records=records,excluded='OpenCode SQLite/runtime cache, full tool transport JSONL, duplicate per-process dataset files. Exact visible request/response, plans, code, measurements, usage, frozen data and versions retained.'),ensure_ascii=False,indent=2))
    with zipfile.ZipFile(archive) as check:
        if check.testzip() is not None:raise ValueError('Evidence archive CRC failed')
    result=dict(archive=archive.name,sha256=file_hash(archive),bytes=archive.stat().st_size,files=len(records),transport_traces_required_for_recompute=False)
    write_json(destination/'evidence-bundle.json',result)
    return result
