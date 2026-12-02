"""Probe actual published RAG on CPU; no paid model or A14 experiment."""
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.update(RESEARCHCLAW_NEURAL_BACKEND='local_cpu',RESEARCHCLAW_CPU_LOCAL_ONLY='true',
    HF_HOME=str(ROOT/'.cpu-runtime/local-install-acceptance/data/models/huggingface'))
from researchclaw.application.workflow import ResearchClawApp
from researchclaw.application.paper_library import PaperLibrary
from researchclaw.core.artifacts import write_json

def main():
    out=ROOT/'.cpu-runtime/research-acceptance-v1/production'
    app=ResearchClawApp(out/'workspace')
    library=PaperLibrary(app)
    status=library.status()
    hits=library.search('Gorilla time series compression XOR floating point values',limit=3)
    write_json(out/'rag-probe.json',dict(status=status,hits=hits,backend='published CPU neural RAG',paid_calls=0))
    print(json.dumps(dict(corpora=status['corpora'],hits=len(hits),retrieval=[h.get('retrieval') for h in hits]),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
