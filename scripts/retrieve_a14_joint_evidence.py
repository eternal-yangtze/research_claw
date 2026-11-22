"""Exercise the local ResearchClaw retrieval component without an LLM dependency."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["RESEARCHCLAW_RETRIEVAL_BACKEND"] = "neural"
os.environ["RESEARCHCLAW_NEURAL_BACKEND"] = "local_cpu"
os.environ.setdefault("RESEARCHCLAW_CPU_THREADS", "4")

from researchclaw.application.workflow import ResearchClawApp  # noqa: E402
from researchclaw.application.paper_library import PaperLibrary  # noqa: E402

QUERIES = [
    "PLATO time series compression error bounded query processing",
    "piecewise linear approximation time series maximum absolute error compression",
    "NEATS time series compression query",
    "error bounded lossy time series compression aggregate query error guarantee",
]


def main():
    app = ResearchClawApp(ROOT / ".cpu-runtime" / "a14-joint-retrieval")
    library = PaperLibrary(app)
    output = {"created_at": datetime.now(timezone.utc).isoformat(), "queries": []}
    for query in QUERIES:
        hits = library.search(query, limit=8)
        output["queries"].append({"query": query, "hits": hits})
    target = ROOT / "self-revisev0.6/artifacts/a14-joint-live-r1/local-retrieval.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(target), "counts": [len(row["hits"]) for row in output["queries"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
