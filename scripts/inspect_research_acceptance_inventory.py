"""Public corpus title inventory; no source answers or paid model calls."""
from pathlib import Path
from researchclaw.application.workflow import ResearchClawApp
from researchclaw.application.paper_library import PaperLibrary
from researchclaw.core.artifacts import write_json

ROOT=Path(__file__).resolve().parents[1]

def main():
    library=PaperLibrary(ResearchClawApp(ROOT/'.cpu-runtime/research-acceptance-v1/production/workspace'))
    rows=[]
    for store in library.stores:
        with store.database.connect(read_only=True) as db:
            rows.extend(dict(r) for r in db.execute('SELECT paper_id,title FROM papers').fetchall())
    write_json(ROOT/'.cpu-runtime/research-acceptance-v1/public-paper-inventory.json',dict(papers=rows,paid_calls=0))
    for row in rows:print(row['title'])

if __name__=='__main__':main()
