"""Populate the isolated public-local owner with the real A14 viewpoint and profile."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "backend" / "src")]


def load_env(path: Path) -> dict[str, str]:
    values = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        if raw and not raw.lstrip().startswith("#") and "=" in raw:
            key, value = raw.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def main() -> None:
    values = load_env(ROOT / "deploy/.env.public.local")
    os.environ.update(values)
    os.environ["RESEARCHCLAW_POSTGRES_DSN"] = (
        f"postgresql://researchclaw:{values['POSTGRES_PASSWORD']}@127.0.0.1:55432/researchclaw"
    )
    os.environ["RESEARCHCLAW_QDRANT_URL"] = "http://127.0.0.1:56333"
    os.environ["RESEARCHCLAW_REDIS_URL"] = "redis://127.0.0.1:56379/0"
    os.environ["RESEARCHCLAW_NEURAL_BACKEND"] = "local_cpu"

    from researchclaw_api.store import WebStore
    from researchclaw_api.research_context import chunk_document, extract_document
    from researchclaw.application.paper_library import PaperLibrary
    from researchclaw.application.workflow import ResearchClawApp

    owner, project = "demo1@2026", "default"
    web_root = ROOT / "public_runtime/web_workspace"
    project_root = web_root / "users" / owner / "projects" / project
    project_root.mkdir(parents=True, exist_ok=True)
    store = WebStore(web_root, recover_inflight=False)
    session = store.new_session(owner, project, "A14 IDEA 与公开实例验收")
    sources = [
        ROOT / "self-revisev0.6/inputs/A14_Joint/00_先读_交接说明.md",
        ROOT / "self-revisev0.6/inputs/A14_Joint/A14_Joint_最终交接结论_2026-09-07.md",
        ROOT / "self-revisev0.6/inputs/A14_Joint/Joint_学生研究指导手册_2026-09-07.docx",
    ]
    documents = []
    for path in sources:
        data = path.read_bytes()
        text, media = extract_document(data, path.suffix)
        chunks = chunk_document(text)
        identity, created = store.save_research_document(
            owner, project, path.name, media, hashlib.sha256(data).hexdigest(), text, chunks, session)
        documents.append({"id": identity, "file": path.name, "characters": len(text),
                          "chunks": len(chunks), "created": created})

    entries = [
        ("initial_idea", "a14-main",
         "单组时间序列；尝试用 PLA、NeaTS 等压缩方法在指定最大误差 epsilon 内压缩，并研究压缩数据上的查询误差保证，最终优化查询时间。"),
        ("current_idea", "a14-main",
         "先做静态单序列 P0：固定逐点 L-infinity 重构误差 epsilon，比较 PLA、NeaTS、Plato 可迁移机制、原始扫描、完整解码和轻量过滤；以查询 P50/P95 为主要性能指标，同时报告压缩率、建库时间、读取字节、解码量、峰值内存和答案误差。静态通过后才考虑流式 P1。"),
        ("experiment_design", "a14-p0",
         "精简可证伪协议：固定数据划分与 epsilon 网格；覆盖 SUM/MEAN、线性加权和及一个明确不受现有理论保证的非线性查询；区分冷/热缓存并重复计时；保留原始扫描、完整解码和轻量过滤强基线；任何性能结论必须来自可复算实验，当前尚未执行该实验。"),
    ]
    active = store.profile_entries(owner, project)
    profile_ids = []
    for category, key, content in entries:
        existing = next((row for row in active if row["category"] == category and
                         row["profile_key"] == key and row["content"] == content), None)
        profile_ids.append(existing["id"] if existing else store.save_profile_entry(
            owner, project, category, key, content, source_session=session,
            source_document=documents[1]["id"], explicit=True))

    app = ResearchClawApp(project_root)
    library = PaperLibrary(app)
    status = library.status()
    queries = {
        "plato": "Plato approximate analytics compressed time series deterministic error guarantees",
        "pla": "streaming piecewise linear approximation max-error guarantees",
        "neats": "NeaTS time series compression random access residual",
    }
    retrieval = {name: library.search(query, limit=6) for name, query in queries.items()}
    viewpoint_hits = store.search_research_context(owner, project,
        "单组时间序列 epsilon PLA NeaTS Plato 查询时间 完整解码", 10)
    report = {
        "owner": owner, "project": project, "session_id": session,
        "documents": documents, "profile_ids": profile_ids, "library": status,
        "retrieval": {key: [{name: row.get(name) for name in
            ("paper_id", "title", "page", "chunk_id")} for row in rows]
            for key, rows in retrieval.items()},
        "viewpoint_hits": len(viewpoint_hits),
        "checks": {
            "long_documents_loaded": len(documents) == 3 and all(row["characters"] > 500 for row in documents),
            "shared_library_visible": any(row.get("scope") == "shared" and row.get("papers") == 204 for row in status["corpora"]),
            "plato_retrieved": any("Plato" in (row.get("title") or "") for row in retrieval["plato"]),
            "pla_retrieved": bool(retrieval["pla"]),
            "viewpoint_searchable": bool(viewpoint_hits),
        },
    }
    report["passed"] = all(report["checks"].values())
    output = ROOT / "self-revisev0.6/artifacts/public-quick-tunnel-r1/a14-workspace.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "documents": documents,
                      "library": status, "retrieval_counts": {k: len(v) for k, v in retrieval.items()},
                      "checks": report["checks"]}, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
