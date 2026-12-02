"""Append-only public A14 evidence snapshot, never copies runtime credentials."""
import json,shutil,zipfile
from pathlib import Path
from researchclaw.core.artifacts import file_hash,write_json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.cpu-runtime/research-history/a14-before-harness-v4'
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'.cpu-runtime/A14-真实实验与完整过程-v3.zip';target=OUT/'public-experiments-v2-v3.zip'
    if target.exists():assert file_hash(target)==file_hash(source),'Immutable snapshot differs'
    else:shutil.copyfile(source,target)
    rows=[]
    for phase in ('a14-s6-s9-v1','a14-idea-revision-v2','a14-float-idea-v3'):
        root=ROOT/'.cpu-runtime'/phase
        for path in sorted(root.rglob('*')):
            if not path.is_file() or 'opencode' in path.relative_to(root).parts:continue
            if path.suffix not in ('.json','.py','.txt','.html','.zlib','.jsonl'):continue
            if path.name.startswith('.') or path.name=='opencode.json':continue
            rows.append(dict(path=str(path.relative_to(ROOT)),sha256=file_hash(path),bytes=path.stat().st_size))
    manifest=OUT/'original-evidence-manifest.json'
    data=dict(schema=1,immutable_originals=True,records=rows,public_archive_sha256=file_hash(target),
        six_round_campaign='a14-idea-revision-v2',later_two_round_campaign='a14-float-idea-v3',
        historical_confirmation_is_now_exposed=True,training_policy='A14 family is regression-only; never train teacher/student on these heldout records',
        continue_from='a14-float-idea-v3/iteration-2',no_paid_replay=True)
    if manifest.exists():assert json.loads(manifest.read_text(encoding='utf8'))==data
    else:write_json(manifest,data)
    with zipfile.ZipFile(target) as archive:
        names=archive.namelist();assert not any('/opencode/' in n or '/.env' in n for n in names)
    print(json.dumps(dict(snapshot=str(OUT),original_files=len(rows),archive_files=len(names),passed=True)))
if __name__=='__main__':main()
