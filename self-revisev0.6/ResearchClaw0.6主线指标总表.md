# ResearchClaw v0.6 主线指标总表

## 发布口径

主线默认检索为 BM25/RRF；CPU MiniLM 是可选择的重排档位；`api_enhanced` 通过治理网关调用综合模型；Qwen2.5-0.5B GGUF/llama.cpp 提供已验证的 CPU 常驻推理能力，用于边界明确的本地任务。v0.5 GPU 接口冻结并默认关闭。以下均为仓库内固定协议的实测值，不混用不同候选集或分布。

## RAG 检索

| 路由与评测范围 | Recall@5 | MRR@5 | nDCG@5 | Candidate Recall@40 |
|---|---:|---:|---:|---:|
| BM25/RRF，给定论文 | 0.5241 | 0.4594 | 0.4259 | 0.9762 |
| BM25/RRF，全库诊断 | 0.2979 | 0.2839 | 0.2548 | 0.6000 |
| CPU MiniLM 重排，给定论文 | 0.6104 | 0.4417 | 0.4450 | 与同一候选召回层一致 |
| CPU MiniLM 重排，全库诊断 | 0.3344 | 0.2797 | 0.2680 | 与同一候选召回层一致 |

BM25/RRF 保持默认，因为它提供稳定的高候选召回和更简单的资源边界。CPU MiniLM 的给定论文 Recall@5 提升 0.0863、nDCG@5 提升 0.0191，P95 为 0.232 秒；MRR@5 有 0.0177 的权衡，因此作为 opt-in/canary，而不是无条件替换默认排序。

## RAG 生成质量（冻结公开题协议）

以下是 v0.5 冻结的 8 道公开 QASPER 原题在 RAGAS 0.4.3 下的同题结果；v0.6 沿用其证据失败即拒答原则，但本表不是 A14 回答的新评分，也不外推到所有科研问题。

| 路径 | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---:|---:|---:|---:|
| direct-RAG 基线 | 0.9957 | 0.5537 | 0.6250 | 0.7500 |
| focused CPU 候选 | 0.9583 | 0.5429 | 0.5521 | 0.7500 |

focused CPU 候选没有通过晋升：faithfulness、answer relevancy 和 context precision 均下降，故不替换 direct-RAG。两道证据不足题的合理拒答被 AnswerRelevancy 判为 noncommittal 并计零；系统不为提高自动分数取消拒答或编造答案。8 题样本只用于冻结协议诊断，公网发布后仍需在同一公开题协议上重新评估当前 v0.6 生成链。

## A14 科研工作流实测

2026-11-22 使用真实 Web/API、PostgreSQL、Qdrant、CPU 检索和外部综合模型完成：范围审计 38.765 秒/0 来源；跨论文整合 162.985 秒/20 个读取来源；实验设计 58.453 秒/3 个读取来源；Coding Agent 交接 86.266 秒/0 新来源。另行执行 Plato 单论文深读，85.187 秒、13 个读取来源；回答实际引用只来自同一 Plato `paper_id`。A14 画像和版本链验收 9/9，通过后机器审计 8/8。

该结果证明链路和证据契约可运行，不是科研性能结论。自动检查可确认引用 ID 来自读取来源，不能单独证明语义蕴含；原文摘录仍需可见。运行中观察到一次 embedding tokenizer 超过 512 token 的警告，未使本轮失败，但必须进入公网部署回归。

## CPU 小模型推理

模型为 Qwen2.5-0.5B-Instruct GGUF Q4_K_M，模型 SHA256 为 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`，推理引擎为 llama.cpp `b12602`。

| 指标 | 实测值 |
|---|---:|
| 模型加载中位数 | 0.254 s |
| Prefill 中位数 | 0.254 s |
| TTFT 中位数 | 0.772 s |
| Decode 中位数 | 0.370 s |
| 端到端中位数 | 1.305 s |
| Decode 吞吐 | 78.48 token/s |
| 峰值 RSS | 549,056,512 bytes |
| 60 prompt + 29 generation token 的 KV 估算 | 1,093,632 bytes |

常驻服务 20/20 请求成功且 schema 合法，全程一个 PID、一次模型加载；端到端 P50/P95 为 0.978/1.229 秒，RSS 增长 26,058,752 bytes，deadline 后 slot 在 1.035 秒内恢复。专项测试 21/21 通过。

## 服务治理

CPU 后端并发为 1、队列容量为 2。6 个同时请求中执行 3 个、`queue_full` 3 个，网关未重放请求。外部 API 在注入 2 次失败后熔断，half-open 探针恢复通过；治理、推理和反馈专项测试 18/18 通过。

Web ModelPort 与网关集成测试 33/33 通过。P6-B 真实 PostgreSQL、Qdrant、Redis 与 uvicorn 演练中，CPU profile 的 run 有界结束，公共响应完成内部错误脱敏，进程重启后可重载原 run，后端容量恢复为 active=0/waiting=0，并保持零付费调用；治理与后端分离专项 7/7 通过。

## Web 与上线链路

前端生产构建通过：7 个模块完成转换，产物 JS 115.14 kB（gzip 40.05 kB），CSS 19.11 kB（gzip 5.09 kB）。P6-C 真实浏览器链路完成注册 201、登录、profile 健康检查、chat admission、网关调用、run 完成和回答持久化；实测 run 用时 35.137 秒。

首轮 canary 的论文检索走到了旧 GPU SSH 配置并返回零来源，该证据直接推动 Web 启动器和 v0.6 配置模板将检索默认改为 `local_cpu`。修正后的 run `3ef81bd2b0cc4a72a72936af59ec69b2` 在 42.545 秒完成并返回 6 条来源，回答引用两篇真实论文。上表 RAG 数值仍来自固定检索基准，不使用单次交互替代离线质量评测。

## 证据索引

- P0/P1：`self-revisev0.6/artifacts/p0-cpu-inference-r1/`、`p1-persistent-inference-r1/`
- P2/P3：`self-revisev0.6/artifacts/p2-query-planner-r1/`、`p3-evidence-selector-r1/`
- P5：`self-revisev0.6/artifacts/p5-service-governance-r1/`
- P6-A/P6-B：`self-revisev0.6/artifacts/p6a-web-profile-integration-r1/`、`p6b-live-degradation-r1/`
- P6-C：`self-revisev0.6/artifacts/p6c-release-r1/`
