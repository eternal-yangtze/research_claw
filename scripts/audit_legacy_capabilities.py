"""Verify required parity inventory against actual source/tests and release package."""
import json,importlib.util
from pathlib import Path
from researchclaw.core.artifacts import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1]
def main():
    config=json.loads((ROOT/'config/legacy-capabilities-v07.json').read_text(encoding='utf8'))
    spec=importlib.util.spec_from_file_location('release_selector',ROOT/'scripts/package_production_release.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    selected={p.relative_to(ROOT).as_posix() for p in module.selected()}
    rows=[]
    for feature in config['features']:
        row=dict(feature,source_exists=(ROOT/feature['source']).is_file(),tests_exist=(ROOT/feature['tests']).is_file(),source_packaged=feature['source'] in selected)
        if row['source_exists']:row['source_hash']=file_hash(ROOT/feature['source'])
        rows.append(row)
    report=dict(features=rows,all_source_present=all(r['source_exists'] for r in rows),all_tests_present=all(r['tests_exist'] for r in rows),all_source_packaged=all(r['source_packaged'] for r in rows),
        full_migration_confirmed=False,reason='Optional model assets, old registry revalidation and live legacy-data import require separate evidence; code presence alone is not parity')
    write_json(ROOT/'.cpu-runtime/s69-feature-parity.json',report);print(json.dumps(report))
if __name__=='__main__':main()
