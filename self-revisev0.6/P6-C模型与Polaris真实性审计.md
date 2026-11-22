# P6-C 模型、量化推理与 Polaris 真实性审计

## 结论

当前上线调用图真实使用了两类模型能力：CPU MiniLM 参与论文候选重排，外部 LLM 通过治理网关完成工具调用与研究综合。BM25/RRF 是默认稳定检索基线，MiniLM 是可选择的 CPU 重排档位。

Qwen2.5-0.5B-Instruct GGUF Q4_K_M 已完成量化模型加载、KV cache 估算、单进程推理、常驻 llama.cpp 服务、schema 校验、deadline 和 slot 恢复实验；但当前配置 `RESEARCHCLAW_LOCAL_ROUTING_ENABLED=false`，Web ModelPort 也未实例化 `RoutedLocalModel`。因此它是“可部署且有实测证据的推理部件”，不是“当前在线业务必经路径”。

P4T/P4T-R2 训练头和 P4G adequacy gate 确实完成了训练与跨分布评测，但没有通过晋升门槛，当前没有接入发布主线。不能把它们描述为线上持续学习模型。v0.5 的 Qwen3-Reranker LoRA 与 GPT 教师蒸馏则有独立训练、隔离评测和正向 MRR 结果，可以作为独立项目经历。

## 简历项目拆分

参考 TaleClaw 的拆法，应按“产品运行时”和“独立 RAG 系统”拆分，而不是按版本号拆分：

1. `ResearchClaw 科研 Agent Runtime`：强调论文证据工具、会话状态、确认边界、恢复、模型网关、CPU/GPU/API profile、PostgreSQL/Qdrant/Redis 和 Web 闭环。
2. `科研文献 RAG 重排模型微调与蒸馏`：强调 404 篇论文、75,717 chunks、Qwen3-Reranker LoRA、教师蒸馏、论文家族隔离和统一候选集指标。

仓库当前 `jianli.tex` 已采用这两个项目，第二个项目的事实依据是 v0.5 实验：监督 LoRA 的 MRR@5 从 0.2714 提升到 0.3266，相对提升 20.35%，家族 bootstrap 差值区间为 [0.0174, 0.0982]。这部分可以独立写入简历。

当前不应把 v0.6 写成第三个“量化推理上线项目”。要达到可写条件，Qwen GGUF 必须承担一个不可替代且有业务流量的明确阶段，并完成启用/禁用 A/B、质量门槛、延迟、资源和退化验证。仅有 benchmark、服务端口和路由类不足以声称上线价值。

## Polaris 使用情况

ResearchClaw 没有直接导入、复制或运行 Polaris 代码。当前属于设计借鉴，并按本项目 Python/FastAPI 架构重写：

- 借鉴 Polaris 的按研究阶段模型路由，形成 `src/researchclaw/inference/routing.py` 的 `ModelStage`、`ModelBackend` 和显式 route decision。
- 借鉴“无模型时诚实退化”和分级检索思想，形成 P5/P6 的 profile、后端熔断、有界队列、结构化退化计划及 CPU 检索默认路径。
- 借鉴 embedding space 不混写原则，在 v0.6 规划中要求 model、revision、dimension、normalization、template 和 corpus hash 共同定义空间；ResearchClaw 现有 Qdrant release/manifest 承担版本边界。
- 借鉴薄 API、业务服务边界和证据可追溯原则，但保留 ResearchClaw 已有的 durable run、用户确认、模型调用账本和恢复语义。

可核验的 Polaris 来源是 `Polaris-main/docs/embedding-and-retrieval.md` 和 `Polaris-main/docs/configuration.md`。当前代码中不存在 Polaris package import，因此简历应写“参考 Polaris 的阶段路由与 embedding-space 设计后重写”，不能写“集成 Polaris 框架”或“基于 Polaris 二次开发”。

## 后续准入条件

下一阶段若要让量化小模型成为可写的线上能力，只做一个任务：选择高频、低风险、可自动校验的受限阶段接入 `RoutedLocalModel`。候选应优先是结构化查询分类或证据充分性判定，而不是已经在 P2/P3 退化的自由 query planning/evidence selection。必须保留 BM25/RRF/MiniLM 主线，通过 shadow 对照后再小流量启用；跨分布主要指标不得实质下降，失败必须退回确定性规则而不是伪造回答。
