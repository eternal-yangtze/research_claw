"""Hash current local delivery evidence without exporting secrets or private texts."""
import json,platform,subprocess,sys
from pathlib import Path
from researchclaw.core.artifacts import file_hash,write_json

ROOT=Path(__file__).resolve().parents[1]
def main():
    names=['config/s5-regression-v1.json','.cpu-runtime/s5-frozen-30.xml',
        '.cpu-runtime/s5-frozen-30-acceptance.json','.cpu-runtime/s45-full-tests.xml',
        '.cpu-runtime/s5-live-v1/acceptance.json','.cpu-runtime/s5-live-v1/cohort.json',
        '.cpu-runtime/s4-installed-profile/smoke-result.json',
        '.cpu-runtime/s4-desktop-dist/ResearchClaw-0.7.0-x64-Setup.exe',
        '.cpu-runtime/s45-review/silver-review.json',
        '.cpu-runtime/s1-clean/release-upevuvdu/verification.json',
        '.cpu-runtime/s1-clean/release-upevuvdu/release-manifest.json',
        '.cpu-runtime/s1-storage/restore-u5dfgko2/result.json']
    for directory in ('desktop','src/researchclaw/experiments','backend/src/researchclaw_api','frontend/src'):
        names.extend(str(p.relative_to(ROOT)) for p in (ROOT/directory).rglob('*') if p.is_file() and not {'node_modules','__pycache__'}.intersection(p.parts))
    names.extend(str(p.relative_to(ROOT)) for p in (ROOT/'.cpu-runtime').glob('s4-desktop-acceptance-*/result.json'))
    names.extend(str(p.relative_to(ROOT)) for p in (ROOT/'scripts').glob('*v07*.py'))
    for pattern in ('*v07*.cjs','*v07*.ps1'):
        names.extend(str(p.relative_to(ROOT)) for p in (ROOT/'scripts').glob(pattern))
    names.extend(str(p.relative_to(ROOT)) for p in (ROOT/'self-revisev0.7').glob('*.md'))
    rows=[dict(path=name.replace('\\','/'),sha256=file_hash(ROOT/name),bytes=(ROOT/name).stat().st_size) for name in sorted(set(names)) if (ROOT/name).is_file()]
    report=dict(schema=1,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_state='dirty working tree; file hashes bind actual implementation, not HEAD alone',
        python=sys.version,platform=platform.platform(),files=rows,
        boundaries=['Local evidence manifest only; no external independent artifact verification claim',
                    'Historical full-suite report predates final policy tests; targeted tests cover those edits',
                    'Same-version installer reinstall is not cross-version upgrade',
                    'External user trial, actual competitors and production deployment not run'])
    output=ROOT/'.cpu-runtime/s45-evidence-manifest.json';write_json(output,report)
    print(json.dumps(dict(path=str(output),sha256=file_hash(output),files=len(rows))))
if __name__=='__main__':main()
