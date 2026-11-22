"""Run the final A14 workflow through the actual public-local HTTP API."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8080/api/v1"
OWNER = "demo1@2026"
PROJECT = "default"
OUT = ROOT / "self-revisev0.6/artifacts/public-quick-tunnel-r1/a14-live-results.json"

QUESTIONS = (
    ("single_paper_review", "single_paper_review",
     "只深读 Plato: Approximate Analytics over Compressed Time Series with Tight Deterministic Error Guarantees。说明论文原始问题、误差元数据、支持的查询或表达式、确定性保证及局限；再单列哪些内容不能从论文推出，以及对我的 A14 单序列静态 P0 可迁移的部分。每个科学结论必须引用实际读取的 chunk，不得把我们基于逐点 epsilon 的推导写成 Plato 原结论。"),
    ("cross_paper_synthesis", "cross_paper_synthesis",
     "结合我的 A14 长观点，只检索当前论文库，比较 Plato、具有最大误差保证的 PLA，以及 NeaTS/模型加残差路线。建立证据表：论文标题、解决问题、误差保证、流式证据、查询类型、可迁移部分。没有读到原文证据的格子明确写未知；区分论文结论、数学推导和研究假设，不能根据方法名字补全。"),
    ("experiment_design", "experiment_design",
     "基于已经保存的 A14 IDEA、导师长观点和前两轮论文证据，给出一个精简、可证伪的静态单序列 P0 实验协议。固定逐点 L-infinity 重构误差 epsilon；指标包含压缩率、建库时间、查询 P50/P95、读取字节、解码量、峰值内存、答案误差；查询覆盖 SUM/MEAN、线性加权和及一个明确不受现有理论保证的非线性查询。比较原始扫描、完整解码、轻量过滤、PLA，并仅在证据足够时加入 Plato/NeaTS。写清数据划分、epsilon 扫描、冷热缓存、重复次数、正确性合同、停止条件；不得声称实验已执行。"),
    ("coding_handoff", "coding_handoff",
     "把已收敛的 A14 静态 P0 转成可直接交给 Codex 或 Claude Code 的实现合同：模块边界、Compressor/QueryEngine 接口、数据与配置 schema、强基线、测试清单、benchmark 输出 schema、验收门槛、防止伪造结果的规则，以及按依赖排序且最多 8 个任务。明确 ResearchClaw 已完成什么、Coding Agent 负责什么、导师仍需决定什么。"),
)


def values() -> dict[str, str]:
    result = {}
    for raw in (ROOT / "deploy/.env.public.local").read_text(encoding="utf-8-sig").splitlines():
        if raw and not raw.lstrip().startswith("#") and "=" in raw:
            key, value = raw.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def call(token: str, path: str, method: str = "GET", body=None, timeout=60):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(BASE + path, data=data, method=method, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
            return response.status, json.loads(payload) if payload else None
    except urllib.error.HTTPError as error:
        payload = error.read()
        return error.code, json.loads(payload) if payload else None


def wait_run(token: str, run_id: str, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status, run = call(token, f"/runs/{run_id}")
        if status != 200:
            raise RuntimeError(f"read run failed: {status} {run}")
        if run["status"] != "running":
            return run
        time.sleep(1)
    raise TimeoutError(run_id)


def main() -> None:
    secret = values()["RESEARCHCLAW_JWT_SECRET"]
    token = jwt.encode({"sub": OWNER, "iss": "researchclaw",
        "exp": datetime.now(timezone.utc) + timedelta(hours=1)}, secret, algorithm="HS256")
    status, me = call(token, "/auth/me")
    if status != 200 or me.get("role") != "admin":
        raise RuntimeError(f"admin identity failed: {status} {me}")
    status, session = call(token, "/sessions", "POST", {"project_id": PROJECT,
        "title": "A14 公网本机最终验收"})
    if status != 201:
        raise RuntimeError(f"session failed: {status} {session}")
    report = {"owner": OWNER, "role": me["role"], "session_id": session["id"], "questions": []}
    for index, (identity, mode, question) in enumerate(QUESTIONS, 1):
        started = time.monotonic()
        status, admission = call(token, "/chat", "POST", {
            "project_id": PROJECT, "session_id": session["id"], "mode": mode,
            "message": question, "request_id": f"public-a14-{index}-{int(time.time())}"})
        if status != 202:
            raise RuntimeError(f"{identity} admission failed: {status} {admission}")
        run = wait_run(token, admission["run_id"])
        recovered = False
        if run["status"] != "completed":
            status, recovery = call(token,
                f"/runs/{admission['run_id']}/recover?project_id={PROJECT}", "POST", {})
            if status != 202:
                raise RuntimeError(f"{identity} failed: {run}; recovery={status} {recovery}")
            run = wait_run(token, admission["run_id"])
            recovered = True
        source_status, sources = call(token,
            f"/runs/{admission['run_id']}/sources?project_id={PROJECT}")
        if run["status"] != "completed" or not run.get("answer") or source_status != 200:
            raise RuntimeError(f"{identity} incomplete: run={run}, sources={source_status}")
        row = {"id": identity, "mode": mode, "question": question,
               "run_id": admission["run_id"], "seconds": round(time.monotonic() - started, 3),
               "recovered": recovered, "answer": run["answer"],
               "source_count": len(sources), "sources": sources}
        report["questions"].append(row)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["passed"] = all(row["source_count"] > 0 for row in report["questions"][:3])
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "session_id": report["session_id"],
        "questions": [{"id": row["id"], "seconds": row["seconds"],
                       "sources": row["source_count"], "recovered": row["recovered"]}
                      for row in report["questions"]]}, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
