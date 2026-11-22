# ResearchClaw：面向长期科研任务的证据型 Research Agent

ResearchClaw 是面向个人科研工作流开发的开源 Research Agent。它把单论文深读、跨论文整合、研究 idea 迭代、实验设计、长期记忆和 Coding Agent 交接连接在同一个可追溯工作区中，当前重点服务于时间序列压缩与误差控制研究。

项目以 **Python / LangGraph / FastAPI** 为核心，采用 **PostgreSQL + Qdrant + Redis Streams** 保存权威状态、论文索引和持久任务；文献检索结合 **BM25、RRF、BGE、MiniLM 与 Qwen 重排器**，模型调用通过显式网关统一治理。v0.6 已形成可本地开发、可完整 Web 运行、可通过 Cloudflare Quick Tunnel 临时 URL 访问的端到端版本。

## 1. 项目概览

通用科研 Agent 往往擅长一次性检索与总结，ResearchClaw 更关注真实研究中持续数周或数月的工作链：论文证据要能回到原文，导师观点要与论文事实分开，idea 与实验版本要持续演进，多轮会话后仍能找回关键约束，并能把收敛后的研究合同交给 Codex、Claude Code 等 Coding Agent 实现。

v0.6 的主要能力包括：

- **单论文深读**：围绕指定论文提取问题定义、方法、假设、误差保证、实验设置和局限，引用实际读取的论文 chunk。
- **跨论文整合**：按统一字段比较多篇论文，区分论文结论、数学推导、研究假设和导师观点。
- **实验设计**：把证据和研究约束转为数据划分、基线、指标、消融、缓存协议、重复次数与停止条件。
- **Coding Agent 交接**：生成模块边界、接口、数据 schema、测试清单、benchmark 输出与验收门槛。
- **长期研究画像**：保存初始 idea、当前 idea、重要实验设计、代表性结果和版本替代关系，支持跨会话召回。
- **长观点理解**：接收 Markdown、TXT、DOCX 和文本型 PDF，将导师长观点作为用户私有研究背景管理。
- **论文库管理**：支持 PDF 暂存、内容哈希去重、增量入库、版本回滚、标题筛选和原文回读。
- **多用户治理**：管理员与普通用户分权，提供账号状态、每日额度、令牌桶、并发告警和人工审批。
- **CPU/GPU/API 路由**：通过显式 inference profile 管理本地 CPU、小模型服务、外部 API 和冻结 GPU 接口。
- **本机公网访问**：应用与数据留在本机，通过临时 HTTPS URL 对外提供完整 Web 服务。

## 2. 系统架构与使用流程

### 系统架构

```mermaid
flowchart TB
    User[科研用户] --> Web[Vite Web 工作台]
    Web --> API[FastAPI 鉴权与会话 API]
    API --> Account[管理员 / 用户额度 / 令牌桶]
    API --> PG[(PostgreSQL 权威状态)]
    PG --> Redis[(Redis Streams + AOF)]
    Redis --> Worker[有界 Worker / 租约 / Fencing]
    Worker --> Harness[LangGraph Research Harness]
    Harness --> Memory[跨会话画像 / IDEA 与实验版本]
    Harness --> Tools[论文检索 / 原文回读 / MCP / Skills]
    Tools --> Qdrant[(Qdrant 论文索引)]
    Tools --> Retrieval[BM25 + RRF + BGE + MiniLM/Qwen]
    Harness --> Gateway[模型网关 / 容量 / Deadline / 熔断]
    Gateway --> CPU[CPU 本地模型]
    Gateway --> APIModel[外部综合模型]
    Gateway --> GPU[可选 GPU 后端]
    Harness --> Evidence[引用 / 审计 / Coding Agent 合同]
    Evidence --> Web
    Tunnel[Cloudflare Quick Tunnel] --> Web
```

PostgreSQL 保存账号、会话、消息、研究画像、运行状态、检查点和审计；Qdrant 保存共享论文库的向量与词法索引；Redis Streams 负责持久任务通知。Harness 负责证据契约、上下文预算、工具调用、恢复和结果写回，模型网关负责后端容量、队列、deadline、熔断和 profile 路由。

### 用户使用流程

```mermaid
sequenceDiagram
    actor U as 科研用户
    participant W as Web/API
    participant H as Research Harness
    participant M as 研究画像与版本
    participant R as 论文 RAG
    participant C as Coding Agent
    U->>W: 上传导师观点或提出研究问题
    W->>M: 保存会话、初始 idea 与约束
    W->>H: 选择深读 / 整合 / 实验设计模式
    H->>R: 检索论文并回读原文
    R-->>H: chunk、论文、页码与章节
    H->>M: 更新当前 idea / 实验设计版本
    H-->>U: 带引用的研究结果
    U->>H: 确认范围并生成实现合同
    H-->>C: 接口、任务、测试与验收门槛
```

## 3. 从科研问题到可核查的回答

### 理解问题，找到合适的检索方向

ResearchClaw 先读取当前 idea、导师观点、会话约束和历史版本，再把自然语言问题映射到论文术语和检索范围。单论文任务固定论文边界；跨论文任务生成对齐字段；实验设计任务先确认研究变量、证据范围和评价目标。

### 把论文变成有来源的知识

论文入库保留 `paper_id`、`chunk_id`、页码、章节、字符跨度、父子块和内容哈希。当前公开本机实例加载 204 篇时间序列论文、13,975 个 PostgreSQL chunk；主 Qdrant 集合包含 14,179 个点，dense 与 BM25 索引各包含 10,955 个点。

### 兼顾语义与关键词，优先呈现有效证据

主线采用 BM25/RRF 稳定候选召回，并提供 CPU MiniLM 重排档位。给定论文公开题协议中，BM25/RRF 的 Recall@5 / MRR@5 / nDCG@5 为 **0.5241 / 0.4594 / 0.4259**；CPU MiniLM 的 Recall@5 / nDCG@5 为 **0.6104 / 0.4450**，组合 P95 为 **0.232 秒**。

v0.5 GPU 研究线进一步完成 Qwen3-Reranker-0.6B 与 LoRA 排序训练。在统一全库候选集上，监督 LoRA 将 MRR@5 从 **0.2714 提升至 0.3266**，相对提升 **20.35%**；论文家族 bootstrap 差值区间为 `[0.0174, 0.0982]`。

### 从文献证据延伸到 idea 与实验草案

系统把论文证据、导师观点和用户研究约束作为三类独立信息组织。实验方案覆盖数据集、epsilon 扫描、压缩率、建库时间、查询 P50/P95、读取字节、解码量、峰值内存和答案误差，并将收敛后的协议转换为 Coding Agent 可以直接执行的实现合同。

### 在连续讨论中保留研究约束

跨会话画像采用 `proposed → active → superseded` 版本链，保存初始 idea、最新 idea、实验设计和代表性实验结果。长观点与论文证据分库存储，历史版本可查看、可追踪，后续会话按用户和项目隔离读取。

### 按需使用工具，保留可恢复的研究进度

每次运行记录模型调用、工具观察、来源、状态和审计事件。外部模型波动时保存证据包和检查点，恢复入口沿用原 run、session、owner 与 project 边界。A14 最终实例完成 Plato 单论文深读、Plato/PLA/NeaTS 跨论文整合、静态 P0 实验设计和 Coding Agent 交接，引用边界审计 **7/7** 通过。

## 4. 启动方式

完整使用说明见 `self-revisev0.6/ResearchClaw0.6使用与启动说明.md`。Windows 本机推荐使用已经准备好的 `.venv` 和隔离数据服务。

激活环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

启动完整本机服务：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_public_local.ps1
```

访问：

```text
http://127.0.0.1:8080
```

本地开发可分别运行后端与前端：

```powershell
python -B scripts\serve_backend.py --host 127.0.0.1 --port 8011
```

```powershell
npm.cmd --prefix frontend run dev
```

需要临时公网 URL 时，在完整本机服务启动后执行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_quick_tunnel.ps1
```

脚本输出 `https://*.trycloudflare.com` 地址。公网入口只代理 Web 端口，应用计算、论文和用户数据继续保存在本机。

## 5. 评估与架构取舍

### 论文检索与回答质量

| 代表性协议 | 结果 |
|---|---:|
| BM25/RRF 给定论文 Recall@5 | 0.5241 |
| CPU MiniLM 给定论文 Recall@5 | 0.6104 |
| CPU MiniLM 组合 P95 | 0.232 秒 |
| Qwen 监督 LoRA 全库 MRR@5 | 0.3266 |
| Qwen base 全库 MRR@5 | 0.2714 |
| 冻结公开题 direct-RAG Faithfulness | 0.9957 |
| LongMemEval 单会话 156 题准确率 | 48.1% → 86.5% |

### 增量构建效率

v0.4 从 194 份论文补入 12 份 PDF，经内容去重新增 10 份并扩展至 204 份：构建约 **101.16 秒**，新增 618 个检索片段并复用 **10,337 条向量**；BM25 刷新约 4.04 秒，无内容变化检查约 0.49 秒。

### 单会话上下文与记忆

公开 LongMemEval 全部 156 道单会话 oracle 问题，在相同模型、提示和 4096-token 预算下，问题驱动历史召回与对话锚点方案将准确率从 **48.1% 提升至 86.5%**。v0.6 在此基础上增加用户确认的跨会话画像和 IDEA/实验版本链。

### Agent 架构对照

v0.4 的 24 个科研任务对照中，LangGraph 单 Agent + 动态 DAG 的任务成功率为 **95.8%**，平均耗时 **50.45 秒**；系统据此采用集中维护科研语境的单 Agent，并将权限、状态、预算和恢复交给 Harness。

### 多用户、故障恢复与部署

持久化负载完成 **32 个用户、64 个并发 HTTP 客户端、128 次运行和 256 次跨用户隔离检查**；功能阶段吞吐 0.8608 runs/s，提交 P95 1.8601 秒。v0.6 模型治理覆盖有界队列、429 背压、deadline、熔断、half-open 恢复和显式 profile。管理员配额为普通用户的 10 倍，并通过后端角色策略保持一致。

本机公网实例经实际 URL 验证：主页 HTTP 200、就绪状态 ready、PostgreSQL/Qdrant/Redis 在线、匿名鉴权返回 401、管理员与 204 篇论文库可访问。

## 6. 代码组织

```text
src/researchclaw/             Harness、RAG、推理治理、论文与 Coding 交接
backend/src/researchclaw_api/ FastAPI、账号、会话、队列、审计与恢复
frontend/                     Vite 科研工作台
scripts/                      启停、迁移、验证、备份与模型实验入口
config/                       检索、评测和运行配置
infra/                        PostgreSQL / Qdrant / Redis 容器配置
deploy/                       public-local 与部署拓扑
skills/                       文献获取、证据检索、文档入库与研究规划
self-revisev0.5/              GPU 训练、蒸馏与 v0.5.1 CPU 评测证据
self-revisev0.6/              v0.6 规划、输入、实验、验收与备份
```

## 7. 设计定位与后续方向

ResearchClaw 的核心定位是“长期科研证据工作区”，重点能力是可核查的论文理解、跨论文信息挖掘、实验设计、跨会话研究画像和 Coding Agent 交接。它将科研内容层与运行治理层结合：上层持续积累论文、idea 和实验版本，下层提供模型路由、状态恢复、多用户隔离和访问治理。

后续开发将集中深化 RAG 关键链路：扩充独立人工证据集，优化全库候选召回、跨段证据组合、结构化解析和引用蕴含检查；在冻结公开协议上迭代 embedding、reranker 与证据充分性路由。完成主线质量提升后，再补充流式输出、研究版本可视化、备份恢复自动化和更多科研工具连接器。
