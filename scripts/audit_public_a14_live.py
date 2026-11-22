"""Audit citation closure and required uncertainty boundaries in the A14 live run."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "self-revisev0.6/artifacts/public-quick-tunnel-r1/a14-live-results.json"
OUT = ROOT / "self-revisev0.6/artifacts/public-quick-tunnel-r1/a14-live-audit.json"

report = json.loads(SOURCE.read_text(encoding="utf-8"))
rows = []
for question in report["questions"]:
    sources = {row["chunk_id"]: row for row in question["sources"]}
    paper_titles = {}
    for source in question["sources"]:
        title = source.get("title") or source.get("paper_title")
        if title:
            paper_titles[source.get("paper_id")] = title
    cited = set(re.findall(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", question["answer"]))
    missing = sorted(cited - set(sources))
    cited_titles = sorted({(sources[identity].get("title") or sources[identity].get("paper_title") or
                            paper_titles.get(sources[identity].get("paper_id"), ""))
                           for identity in cited if identity in sources})
    rows.append({"id": question["id"], "answer_characters": len(question["answer"]),
                 "source_count": len(sources), "cited_chunk_count": len(cited),
                 "missing_citations": missing, "cited_titles": cited_titles})

by_id = {row["id"]: row for row in rows}
answers = {row["id"]: row["answer"] for row in report["questions"]}
plato_title = "Plato: Approximate Analytics over Compressed Time Series with Tight Deterministic Error Guarantees"
checks = {
    "all_citations_close_over_read_sources": all(not row["missing_citations"] for row in rows),
    "single_paper_cites_only_plato": by_id["single_paper_review"]["cited_titles"] == [plato_title],
    "single_paper_separates_non_derivable_claims": "不能" in answers["single_paper_review"] and "不是 Plato" in answers["single_paper_review"],
    "cross_paper_marks_evidence_gaps": "NeaTS" in answers["cross_paper_synthesis"] and
        any(term in answers["cross_paper_synthesis"] for term in ("未知", "证据不足", "未检索到")),
    "experiment_is_explicitly_unexecuted": "未执行" in answers["experiment_design"] and
        "P50" in answers["experiment_design"] and "P95" in answers["experiment_design"],
    "coding_handoff_separates_responsibility": all(term in answers["coding_handoff"]
        for term in ("ResearchClaw", "Coding Agent", "导师")) and
        any(term in answers["coding_handoff"] for term in ("未运行", "未执行")),
    "required_evidence_modes_have_citations": all(by_id[name]["cited_chunk_count"] > 0
        for name in ("single_paper_review", "cross_paper_synthesis", "experiment_design")),
}
audit = {"session_id": report["session_id"], "rows": rows, "checks": checks, "passed": all(checks.values())}
OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(audit, ensure_ascii=False))
if not audit["passed"]:
    raise SystemExit(1)
