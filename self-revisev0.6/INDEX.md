# ResearchClaw v0.6 开发索引

更新：2026-11-21。

本目录是 v0.6 的开发规划与中间证据入口。v0.6 在现有 ResearchClaw 仓库和数据模型上继续开发，不创建平行产品。其目标是把 v0.5.1 的 CPU 可运行能力提升为真正使用本地量化小模型、具备模型路由与显式退化的 CPU-first 科研 Agent。

## 版本边界

- `self-revisev0.5/` 及其 GPU 冻结物保持只读，不重写历史协议、指标、模型身份或失败记录。
- v0.5 GPU BGE、Qwen3-Reranker-0.6B、硬标签 LoRA 和 GPT 排序蒸馏 LoRA 作为可选兼容接口保留，v0.6 默认不依赖 GPU。
- v0.5.1 的 CPU BGE、BM25/RRF、MiniLM 和可选 API 证据复核是 v0.6 的基线，不把 API 复核收益归因于本地小模型。
- v0.6 新代码继续进入 `src/`、`backend/`、`scripts/` 和正式测试目录；本目录只保存开发协议、评测入口、结果摘要、审计和证据清单。

## 文档

| 文件 | 用途 |
|---|---|
| [环境约束.md](环境约束.md) | 固定运行环境、模型边界、隐私、资源、退化与证据要求 |
| [ResearchClaw0.6开发规划.md](ResearchClaw0.6开发规划.md) | 定义产品目标、架构、阶段、验收门槛和下一任务 |

## 证据布局

运行产物按任务 ID 隔离，建议布局如下：

```text
self-revisev0.6/
├── benchmarks/                 # 冻结题、标签和公开数据协议
├── artifacts/<task-id>/        # protocol、summary、audit、manifest
├── workspace/<task-id>/        # 中间模型输入、逐题输出和运行账本
├── test-runs/<task-id>/        # 定向测试输出
└── releases/                   # 达到门槛后生成的不可变发布清单
```

`workspace/`、模型权重、供应方原始响应和可能包含论文正文的材料默认不提交 Git；可公开的协议、去敏摘要、审计和 manifest 可以提交。任何结论必须能从 manifest 定位到实际输入、代码 revision、模型身份和原始结果。

## 当前状态

**P0、P1、P2、P3 已完成。** P0/P1 证明固定 Qwen2.5-0.5B-Instruct Q4_K_M 能以 CPU 常驻服务稳定执行受限结构化推理。P2/P3 检验实际业务价值，实验均有效但 Query Planner 和 Evidence Selector 都未通过 promotion；所有新增能力继续 shadow-only、默认关闭，未接入现有 Web/Agent 默认链路。

P1 的 20/20 请求成功且 schema 有效，单一 PID、权重只加载一次；端到端 P50/P95 为 0.978/1.229 秒，RSS 增长 26,058,752 bytes，客户端超时后槽位在 1.035 秒内恢复，21 项相关测试通过。结果入口为 [P1 summary](artifacts/p1-routing-server-r1/summary.json)、[audit](artifacts/p1-routing-server-r1/audit.json) 和 [manifest](artifacts/p1-routing-server-r1/manifest.json)。这些数字证明服务边界和资源行为，不证明生成的查询优于规则或 RRF。

P2 在冻结的 32 道 QASPER 原题上只运行一次主协议，64/64 planner schema 有效，P95 为 1.577 秒，并逐题精确复现 v0.5.1 given-paper RRF 基线。但本地 Qwen 在 given-paper 的 Recall/MRR/nDCG@5 分别下降 0.0417/0.0234/0.0290，在 global-diagnostic 分别下降 0.0417/0.0469/0.0414，超过 0.02 非劣化门槛。因此不使用剩余修正轮做指标驱动调参，不推广、不微调，默认继续使用原问题 RRF。结果入口为 [P2 summary](artifacts/p2-query-planner-r1/summary.json)、[audit](artifacts/p2-query-planner-r1/audit.json) 和 [manifest](artifacts/p2-query-planner-r1/manifest.json)。

P3 在同一 32 题、两个 scope 和固定 RRF top10 上完成 64 次真实选择。64/64 schema 有效，但 62 次返回空选择，另外两次选择全部候选，最终两个 scope 的排名和指标都与 RRF 相同；P50/P95 为 6.286/7.475 秒，超过 3 秒门槛。相同候选视图下 CPU MiniLM 的 P95 为 0.232 秒，并提高 Recall@5，但 MRR/Precision@1 有取舍。结果入口为 [P3 summary](artifacts/p3-evidence-selector-r1/summary.json)、[audit](artifacts/p3-evidence-selector-r1/audit.json) 和 [manifest](artifacts/p3-evidence-selector-r1/manifest.json)。

根据预先冻结的止损规则，原 P4 本地短答不执行；但为保证 v0.6 具有真实训练闭环，在 P5 前新增并完成 **P4T：CPU 小模型训练与 LLM 推理闭环**。P4T 用 100/24/24 个 family-disjoint QASPER train/validation/holdout 组训练 MiniLM relevance fusion head，产出可加载的哈希模型。它在 holdout 上显著提高 Recall/MRR/nDCG@5，但迁移到 P3 自然 RRF 候选后明显退化，因此只作为训练证据冻结，不进入生产路由。结果见 [P4T summary](artifacts/p4t-trained-relevance-r1/summary.json) 和 [audit](artifacts/p4t-trained-relevance-r1/audit.json)。

下一任务为 **P5：服务治理与显式退化**，具体出口见开发规划第 12 节。可部署小模型仍为 CPU MiniLM；Qwen llama.cpp 保留真实 LLM 推理实验接口；P4T 训练模型保持实验路由，三者不混淆。
## P4T-R2 补充证据

- `artifacts/p4t-r2-natural-relevance-r1/`：冻结协议、自然候选训练模型与负结果总结。
- `workspace/p4t-r2-natural-relevance-r1/results.json`：validation 选门、自然 holdout、P3 回归及逐题证据。
## P5 服务治理与修改式金标

- `artifacts/p5-service-governance-r1/`：治理协议、通过的审计和阶段总结。
- `workspace/p5-service-governance-r1/results.json`：并发、过载、熔断、恢复与 profile 退化 trace。
- `annotations/p5-retrieval-gold-r1/review.json`：4 篇论文、20 题的 GPT-6.1 银标预填，等待人工直接修改 `gold_review`。
- `annotations/p5-retrieval-gold-r1/README.md`：修改式金标字段与状态说明。
- `annotations/p5-retrieval-gold-r1/accepted-snapshot.json`：项目负责人确认的 20 条人工 accepted 标签；当前因论文级类别分布不足而不用于训练。
- `artifacts/p6a-web-profile-integration-r1/`：P5 gateway 接入 Web ModelPort、health 和 33 项集成测试证据。
- `artifacts/p6b-live-degradation-r1/`：真实 PostgreSQL/Qdrant/Redis + uvicorn 的 CPU profile 退化、公共错误隐藏和重启恢复证据。
- `workspace/p6b-live-degradation-r1/results.json`：真实 run、SSE、health 和重启后 reload 记录。
- `ResearchClaw0.6启动与完整演示.md`：v0.6 从基础设施到前后端、测试问题、入库确认和退化切换的顺序操作手册。
- `ResearchClaw0.6主线指标总表.md`：默认 RAG、CPU MiniLM、Qwen GGUF、服务治理和 Web 链路的实测指标。
- `artifacts/p6c-release-r1/`：真实浏览器 canary、CPU 检索默认修正和发布审计证据。
- `P6-C模型与Polaris真实性审计.md`：当前在线模型调用图、量化/训练边界、简历项目拆分和 Polaris 借鉴位置。
- `P6-C可复现实例与实测结果.md`：三道独立研究问题、真实 PDF 操作、实际回答要点、run ID 和机器通过判据。
- `artifacts/p6c-demo-examples-r1/results.json`：固定实例的完整回答、来源论文和操作断言。
- `P6-C完整示例问题与实测结果.md`：v0.4 的 15 类原始演示问题、发送顺序、验收条件和 v0.6 逐题实测结果。
- `artifacts/p6c-demo-cases-r1/cases.json`：15 类真实问答的完整回答、来源、工具调用、run ID、耗时和 token 证据。
