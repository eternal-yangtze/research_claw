"""Run the final v0.6 research-to-coding handoff evaluation for A14/Joint."""
from __future__ import annotations

import http.cookiejar
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8011/api/v1"
OUT = ROOT / "self-revisev0.6/artifacts/a14-joint-live-r1/results.json"

QUESTIONS = [
    {
        "id": "scope_and_ambiguity",
        "mode": "conversation",
        "message": """只根据本条用户输入做问题定义审计，不调用任何工具、不检索论文、不执行实验。任务：单组时间序列；用 PLA、NEATS 等方法在最大误差 epsilon 内压缩；候选系统为流式边压缩边查询，或静态库中更新与查询互斥；希望依据 Plato 一类误差保证控制查询误差；最终优化查询时间；必须保留完整解码、普通差分证书和轻量过滤等强基线，不能把认证率当成端到端加速。请列出：确定约束、必须追问的歧义、epsilon 至少三种不等价语义、压缩与查询指标、当前不能成立的主张。""",
        "min_sources": 0,
    },
    {
        "id": "literature_evidence",
        "mode": "cross_paper_synthesis",
        "message": """现在只检索当前论文知识库，为 Plato、PLA、NEATS 以及“有界误差压缩上的近似/精确查询”建立证据表。每个方法必须给出实际检索到的论文标题、方法解决的问题、误差保证、是否支持流式、查询类型、与本任务的可迁移部分；没有原文证据的格子明确写未知，不能根据名字猜。区分 Plato 论文原结论与我们对查询误差的数学推导，并给出可核验页码或 chunk。""",
        "min_sources": 1,
    },
    {
        "id": "experiment_design",
        "mode": "experiment_design",
        "message": """沿用前两轮已经读取的证据和约束，设计一个精简、可证伪的实验协议。先以静态单序列为 P0，只有静态结果通过才进入流式 P1。固定逐点 L-infinity 重构误差 epsilon 作为第一版语义，同时把压缩率、建库时间、查询 P50/P95、读取字节、解码量、峰值内存和答案误差列为指标。查询至少覆盖 SUM/MEAN、线性加权和，以及一个明确标为暂不由现有理论保证的非线性查询。必须比较 PLA、NEATS、Plato（若知识库证据足够）、原始未压缩扫描、完整解码+批量计算和轻量过滤；给出数据划分、epsilon 扫描、缓存冷热、重复次数、正确性合同、停止条件。不要宣称执行了实验。""",
        "min_sources": 0,
    },
    {
        "id": "coding_handoff",
        "mode": "coding_handoff",
        "message": """把已经收敛的静态 P0 转成可直接交给 Codex 或 Claude Code 的实现交接合同。要求给出仓库模块边界、统一 Compressor/QueryEngine 接口、数据与配置 schema、基线、测试清单、benchmark 输出 schema、验收门槛、禁止伪造结果的规则，以及按依赖排序的最多 8 个任务。明确哪些内容 ResearchClaw 已完成，哪些只能由 Coding Agent 实现，哪些仍需导师人工决定。不要输出泛化建议，要能据此创建代码。""",
        "min_sources": 0,
    },
]


def client():
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def call(opener, path, method="GET", body=None):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(BASE + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with opener.open(request, timeout=30) as response:
            payload = response.read()
            return response.status, json.loads(payload) if payload else None
    except urllib.error.HTTPError as error:
        payload = error.read()
        return error.code, json.loads(payload) if payload else None


def wait_run(opener, run_id, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status, run = call(opener, f"/runs/{run_id}")
        if status != 200:
            raise RuntimeError(f"read run failed: {status} {run}")
        if run["status"] != "running":
            return run
        time.sleep(1)
    raise TimeoutError(run_id)


def complete_run(opener, admission, question_id):
    """Use the public explicit-recovery contract once; never duplicate admission."""
    run = wait_run(opener, admission["run_id"])
    if run["status"] == "completed":
        return run, False
    status, recovered = call(opener, f"/runs/{admission['run_id']}/recover?project_id=a14_joint", "POST", {})
    if status != 202:
        raise RuntimeError(f"{question_id} recovery failed: {status} {recovered}; original={run}")
    rerun = wait_run(opener, admission["run_id"])
    return rerun, True


def main():
    invite = dotenv_values(ROOT / "config/runtime/.env.web").get("RESEARCHCLAW_WEB_PASSWORD")
    if not invite:
        raise RuntimeError("RESEARCHCLAW_WEB_PASSWORD is missing")
    opener = client()
    report = {"schema_version": 1, "started_at": time.time(), "questions": []}
    status, health = call(opener, "/health")
    if status != 200:
        raise RuntimeError(f"health failed: {status} {health}")
    report["health"] = health
    user = f"a14_joint_{int(time.time())}"
    password = "A14Joint!2026"
    status, value = call(opener, "/auth/register", "POST", {
        "user_id": user, "password": password, "invite_code": invite})
    if status != 201:
        raise RuntimeError(f"register failed: {status} {value}")
    status, value = call(opener, "/auth/login", "POST", {"user_id": user, "password": password})
    if status != 200:
        raise RuntimeError(f"login failed: {status} {value}")
    status, session = call(opener, "/sessions", "POST", {"project_id": "a14_joint"})
    if status != 201:
        raise RuntimeError(f"session failed: {status} {session}")
    session_id = session["id"]
    report.update(user=user, session_id=session_id)

    for index, question in enumerate(QUESTIONS, 1):
        started = time.monotonic()
        status, admission = call(opener, "/chat", "POST", {
            "project_id": "a14_joint", "session_id": session_id,
            "message": question["message"],
            "mode": question["mode"],
            "request_id": f"a14-{index}-{int(time.time())}",
        })
        if status not in {200, 202}:
            raise RuntimeError(f"{question['id']} admission failed: {status} {admission}")
        run, recovered = complete_run(opener, admission, question["id"])
        source_status, sources = call(opener, f"/runs/{admission['run_id']}/sources?project_id=a14_joint")
        if run["status"] != "completed" or not run.get("answer"):
            raise RuntimeError(f"{question['id']} run failed: {run}")
        if source_status != 200 or len(sources) < question["min_sources"]:
            raise RuntimeError(f"{question['id']} sources failed: {source_status} {len(sources or [])}")
        report["questions"].append({
            "id": question["id"], "question": question["message"],
            "run_id": admission["run_id"], "seconds": round(time.monotonic() - started, 3),
            "recovered": recovered, "answer": run["answer"],
            "source_count": len(sources), "sources": sources,
        })
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report["status"] = "passed"
    report["finished_at"] = time.time()
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "session_id": session_id,
                      "questions": [{"id": row["id"], "seconds": row["seconds"],
                                     "sources": row["source_count"]} for row in report["questions"]]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
