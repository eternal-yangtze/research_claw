"""Remove only named desktop delivery work from active tree; recoverable archive.

This never touches research evidence, normal AppData or backend/data services.
"""
import argparse,json,shutil
from pathlib import Path
from researchclaw.core.artifacts import write_json,file_hash
ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'.cpu-runtime/retired-productization-v4'
TARGETS=('desktop','deploy/compose.desktop.yaml','scripts/build_desktop_release.cjs',
    'scripts/prepare_desktop_assets.py','scripts/probe_desktop_powershell.cjs',
    'scripts/verify_v07_desktop.cjs','scripts/verify_packaged_bootstrap.cjs',
    'scripts/verify_desktop_onboarding.cjs','scripts/verify_desktop_local_gate.cjs',
    'scripts/verify_local_bootstrap.py','scripts/verify_local_retention.py',
    'scripts/serve_local_install.py','scripts/review_v07_delivery.py',
    '.cpu-runtime/desktop-assets','.cpu-runtime/s4-desktop-dist','.cpu-runtime/s69-desktop-dist',
    '.cpu-runtime/RC 非C盘 安装 dev3','.cpu-runtime/RC')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    rows=[]
    for name in TARGETS:
        path=ROOT/name
        # Validate lexical path and resolved target before moving a directory.
        if not path.absolute().is_relative_to(ROOT.resolve()) or (path.exists() and not path.resolve().is_relative_to(ROOT.resolve())):
            raise ValueError('Retirement target outside intended workspace')
        destination=ARCHIVE/name
        if not path.exists():
            if destination.exists():rows.append(dict(path=name,retired=True))
            continue
        row=dict(path=name,retired=False,directory=path.is_dir())
        if path.is_file():row['sha256']=file_hash(path)
        if args.apply:
            if destination.exists():raise ValueError('Refuse to overwrite retirement archive')
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.move(str(path),str(destination));row['retired']=True
        rows.append(row)
    report=dict(recoverable=True,archive=str(ARCHIVE),research_data_untouched=True,normal_appdata_untouched=True,targets=rows)
    if args.apply:write_json(ARCHIVE/'retirement-manifest.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
