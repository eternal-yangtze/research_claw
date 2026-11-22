# ResearchClaw 0.6 开发规划

更新：2026-11-21。

## 1. 目标与非目标

v0.6 的产品目标是：在没有 GPU 的常态环境中，让本地量化小模型真正参与查询规划、证据选择和受限短答，同时保持 ResearchClaw 的证据可追溯、研究约束持续化、长任务可恢复和结果可审计。

v0.6 不以“部署一个 Qwen”作为完成标准，也不追求通用本地聊天、完全离线替代强模型、训练更大的模型或实现 GPU 推理内核。小模型必须改善可测量的科研链路环节，并且有明确失败与退化行为。

## 2. 产品主链

```text
用户问题
  -> 入口鉴权、预算、上下文和容量检查
  -> Query Planner（本地量化 Qwen；失败则规则式规划）
  -> CPU BGE + BM25 + RRF 自然召回
  -> Evidence Selector（本地量化 Qwen；失败则 RRF/MiniLM）
  -> 证据覆盖与引用身份确定性校验
  -> 简单任务：本地 Qwen 受限短答
     复杂任务：外部强模型综合/评审
  -> 带来源回答、有效路由、退化原因和推理指标
```

GPU 路径只作为显式可选 route 接入相同边界，不能成为上述主链的隐含依赖。

## 3. 固定架构决策

### 3.1 统一模型边界

新增面向业务能力而非供应商的接口，例如 `embed`、`rerank`、`complete_structured` 和 `stream`。调用结果统一携带模型身份、usage、延迟、路由、重试/回退和错误分类。现有 `OpenAICompatibleModel`、CPU BGE/MiniLM 和 GPU client 逐步接入，不在第一阶段一次性重写全部调用方。

### 3.2 路由与执行分离

路由器根据任务阶段、质量等级、隐私要求、模型健康和预算选择 backend；adapter 只执行一个明确模型调用。GPU 客户端、本地 GGUF 和外部 API adapter 不自行跨 backend 退化。

### 3.3 确定性优先

查询预算、候选范围、证据 ID、引用存在性、JSON Schema、来源归属、token 上限和实验数字来源由代码验证。LLM 只负责语义规划、相关性判断和综合，不允许用提示词绕过硬约束。该原则借鉴 Polaris，但沿用 ResearchClaw 当前工具权限、预算账本和恢复语义。

### 3.4 推理可观测性

自回归本地模型必须把 Prefill 与 Decode 分开测量，报告 TTFT、tokens/s 和 KV Cache 估算；远程 API 在供应方无法提供分段数据时明确记录 `unavailable`，不伪造指标。业务 trace 关联一次请求经过的 planner、retrieval、selector 和 generator。

### 3.5 索引与模型身份

embedding space 至少绑定 model、revision、dimension、normalization、input template 和 corpus hash。切换 embedding 模型不得在同一空间混写；采用新空间是显式操作，旧空间可回滚。该部分借鉴 Polaris 的 embedding-space 设计，但适配现有 Qdrant release/manifest。

## 4. 阶段与出口

| 阶段 | 工作 | 必须产物 | 完成出口 | 状态 |
|---|---|---|---|---|
| P0 冻结与探针 | 冻结 v0.5/v0.5.1 基线；定义本地模型 manifest；接入最小 GGUF runner；测单请求推理 | baseline manifest、model manifest、probe protocol/summary/audit | 离线加载、结构化输出、指标和失败分类均可复现 | **完成，audit 全通过** |
| P1 模型边界 | 建立统一调用结果、adapter 和阶段路由；将 CLI 探针升级为常驻本地进程；接入外部 API 与本地 Qwen | 单元测试、route trace、配置模板、进程生命周期与容量证据 | 同一业务接口可显式选择/拒绝 backend，无静默 fallback；连续请求不重复加载权重 | **完成，audit 全通过** |
| P2 Query Planner | 生成受 schema 约束的 intent、英文查询和 facets；加入规则回退 | 冻结问题集、逐题计划、召回消融 | 主要 IR 指标不劣于无规划/RRF 基线；有收益才扩大使用，且延迟可接受 | **完成，实验有效但不推广** |
| P3 Evidence Selector | 对固定自然 top-k 判断直接支持、facet 和缺口；不读取 gold | given-paper/global 对照、IR 与覆盖指标 | 相对 RRF/MiniLM 非劣且至少一个预设指标有收益；失败则停止小模型检索接入 | **完成，实验有效但不推广** |
| P4 短答与复杂路由 | 本地带引用短答；复杂问题路由强模型；确定性引用校验 | 回答质量、引用、拒答和回退评测 | 本地短答只在适用范围发布，复杂任务不因小模型降质 | **停止：P2/P3 质量门槛未通过** |
| P4T 训练闭环 | 冻结 MiniLM 神经分数，使用 train-only 监督训练 CPU relevance fusion head；保留 Qwen llama.cpp 推理证据 | 数据/模型 hash、validation/holdout、P3 迁移回归、模型文件 | 真实参数训练与推理可复现；只有跨分布非劣才进生产路由 | **完成，训练有效但不推广** |
| P5 服务治理 | 模型容量、队列、配额、超时、熔断、健康、SSE 取消和 tracing | 并发协议、开放式压测、故障注入 | 满足预设 SLO；过载有界且无重试风暴/无状态错写 | **下一任务** |
| P6 发布验收 | CPU 默认 profile、可选 GPU profile、灰度/回滚、文档 | release manifest、回滚演练、最终报告 | 无 GPU 的真实 Web/Agent 流程通过，GPU route 可插拔但非前置 | 待 P5 |

阶段必须按依赖推进。P0/P1 未完成前，不把本地 Qwen 接入用户默认回答；P2/P3 未证明收益前，不以“用了小模型”替换稳定 RRF 路径；P5 未压测前，不扩大并发。

## 5. 质量门槛

### 5.1 P0 推理探针

- 本地模型从固定路径离线加载，manifest 与文件哈希一致。
- 固定输入重复运行可得到可解析的 schema 输出；temperature 为 0 时仍记录非确定性边界。
- 同时保留成功、超上下文、超时、模型缺失和无效 JSON 用例。
- 报告模型加载、RSS/可得内存指标、prompt/generated tokens、Prefill、TTFT、Decode、tokens/s 与 KV Cache 估算。
- 探针不得修改在线检索配置、Qdrant collection 或 v0.5 文件。

### 5.2 Planner/Selector

- 评测不得把 reference answer、gold evidence 或评分信息输入模型。
- 给定论文和全库检索分开；至少报告 Recall@5、Precision@1、MRR@5、nDCG@5 和候选 Recall 上限。
- JSON/schema 有效率、超时率、fallback 率和 P50/P95 延迟必须同时报告。
- 任何默认切换都需要同题配对分析；点估计小幅提高不足以单独上线。

### 5.3 最终回答

- 引用必须映射到实际检索证据；无证据时允许明确缺口，不允许补写来源。
- 报告 faithfulness、answer relevancy、context precision/recall，并保留自动 judge 的局限和有效分母。
- 本地短答、API 综合和退化输出分臂报告，不把不同路径混成一个均值。

## 6. 风险与止损

- **CPU 延迟过高**：限制本地模型职责和输出长度；planner/selector 可独立启停，不强迫所有请求经过生成模型。
- **小模型选择证据变差**：RRF 结果保持可用，selector 是重排/选证据层而不是唯一召回源。
- **量化损失**：同模型比较 Q4/Q5/Q8，不用更大模型掩盖协议问题；无收益则保留最简单路径。
- **上下文/KV 内存失控**：限制 top-k、context 和活跃序列；容量不足在入口拒绝或排队。
- **API 与本地结果不可比**：固定同一候选、提示和输出 schema，分别记录模型身份与调用条件。
- **范围膨胀**：暂不实现插件市场、完整自主发现循环、vLLM 集群或 GPU kernel；只有真实瓶颈和验收协议后才能立项。

## 7. P0 结果：冻结基线与本地推理可行性探针

P0 于 2026-11-21 完成，唯一结果入口为 `artifacts/p0-local-inference-r1/`。使用 Qwen2.5-0.5B-Instruct GGUF Q4_K_M（491,400,032 bytes，SHA256 `74a4da8c...d7a9db`）与 llama.cpp b12602 的 CPU `llama-completion.exe`，未使用 GPU。

三次固定中文研究请求均输出相同的有效 schema。中位数：模型 load 0.254 秒、Prefill 0.254 秒、TTFT 0.772 秒、Decode 0.370 秒、端到端 1.305 秒、Decode 78.48 token/s、子进程峰值 RSS 549,056,512 bytes；60 prompt tokens + 29 generated tokens 的 KV Cache 公式估算为 1,093,632 bytes。错误哈希、0.01 秒 deadline、超上下文和未配置模型均有界失败，11 项相关测试通过，audit 9/9 检查通过。

P0 只证明小模型可真实运行并满足一个受约束 planner schema。当前每次调用创建独立 CLI 进程；尚未测试常驻服务、请求隔离、并发、取消后的资源回收、Query Planner 质量或 IR 收益。故不能在 P0 后直接切换用户默认链路。

原 P0 实施清单保留如下，作为已完成协议：

### 目标

在不改变当前在线行为的前提下，建立 v0.6 第一个可复现的 CPU 量化 Qwen 推理证据，并确定后续 P1 使用的 adapter 契约。

### 实施清单

1. 生成 `v05-baseline-manifest.json`：记录当前 Git revision/dirty 状态、v0.5 GPU 冻结 manifest、v0.5.1 CPU 报告/协议哈希、当前 CPU/GPU入口和默认配置；不复制模型权重。
2. 定义 `LocalGenerationModel` 的最小协议和统一结果字段，但只在新探针中使用，不接入 Web 默认链。
3. 增加可选依赖与配置模板：本地 GGUF 路径、线程数、上下文、batch、输出上限和并发槽位；默认禁用，缺模型时给出明确诊断。
4. 选择一个许可证允许且机器资源可承受的 Qwen 0.5B/1.5B GGUF Q4 候选，生成 `model-manifest.json`。模型下载需单独获准并记录来源/hash。
5. 编写离线探针，覆盖短文本生成、JSON schema、不同 prompt 长度、超上下文、超时/取消和重复运行。
6. 从模型 config 计算 KV Cache 估算；采集引擎能提供的 token 与时延数据，不能获得的字段写 `null + reason`。
7. 添加不依赖真实权重的 adapter 单元测试，以及有模型时才运行的 opt-in 集成测试。
8. 输出 `protocol.json`、逐例结果、`summary.json`、`audit.json` 和 `manifest.json`；根据结果决定 P1 默认候选，不直接发布用户功能。

### P0 完成定义

P0 只有在以下条件同时满足时完成：

- v0.5 GPU 历史和当前在线配置均未改变；
- 无模型环境的测试可通过，错误可诊断；
- 有模型环境至少完成一次真实 CPU 推理并留下完整指标；
- schema 验证、超时和超上下文失败均是有界、可审计的；
- 所有对外数字能由 audit/manifest 重新定位与计算。

若当前机器没有模型权重或下载权限，先完成 1-3、5、7 的实现与 fixture 测试；真实探针保持未完成状态，不以 mock 结果代替 CPU 推理成功。

## 8. P1 结果：统一模型边界与常驻本地进程

### 加入原因与目标

把 P0 的一次性 CLI 探针提升为可由 ResearchClaw 控制、但仍不进入默认科研回答的本地模型服务；统一外部 API、本地 Qwen 和后续 GPU route 的调用身份、容量、错误与指标。

加入该板块不是为了把 ResearchClaw 变成通用聊天服务，而是为了让高频、短输出、边界明确的语义任务可以在 CPU 上本地执行，降低 API/GPU 的硬依赖，并为无 GPU 时的服务退化提供真实执行层。项目总目标仍是一般科研智能体缺少的证据可追溯、研究约束持续化、长任务可恢复、实验准备受控和结果可审计；小模型只是受这些确定性边界约束的能力部件。

### 实施清单

1. 定义 `ModelRouteRequest`、`ModelRouteDecision` 和统一调用结果，阶段至少区分 `query_plan`、`evidence_select`、`short_answer` 和 `research_synthesis`。
2. 建立显式 route 配置；P1 只提供 shadow/诊断入口，不改变当前 Web、Agent 或 v0.5.1 CPU 默认路径。
3. 将固定 llama.cpp 运行时改为常驻 `llama-server` 或受控 worker，启动时校验 executable/model SHA，ready 后才接单；业务进程不直接拼接任意命令。
4. 加入单并发槽、有界等待、请求 deadline、取消、进程退出检测和重启上限；未知/部分响应不自动重放。
5. 连续执行至少 20 个结构化请求，验证权重只加载一次、请求结果不串线、RSS 不持续增长，并报告 P50/P95 TTFT 与端到端延迟。
6. 故障注入模型缺失、哈希错误、server 启动失败、请求超时、无效 JSON 和进程中途退出；每种失败产生明确 route/fallback 建议，但 P1 不自动执行 fallback。
7. 将 `OpenAICompatibleModel` 包装进同一 metadata/usage 契约；不改变其付费调用不确定状态和流式不重放原则。
8. 输出 P1 protocol、逐请求 trace、summary、audit 和 manifest；达到出口后才进入 P2 冻结 Query Planner 质量集。

### 实验结论

P1 使用固定 Qwen2.5-0.5B-Instruct Q4_K_M、llama.cpp b12602、`n_gpu_layers=0` 和单槽常驻服务完成 20 次中文研究问题的结构化 shadow 请求。20/20 成功且 schema 有效，服务保持一个 PID 和一次模型启动；RSS 从 542,908,416 增至 568,967,168 bytes，增长 26,058,752 bytes，低于 64 MiB 门槛；端到端 P50/P95 为 0.978/1.229 秒，P95 低于 1.97 秒门槛；客户端 deadline 故障在 1.035 秒内恢复为空闲槽。相关 inference/harness 测试 21/21 通过，audit 11/11 通过。

这证明常驻 CPU 推理不会因每请求重新加载模型而拖垮链路，也证明路由、超时和失败边界可审计；它不证明 planner 的语义质量。观察到部分查询存在重复或过于泛化，因此不能仅凭 schema 有效切换默认检索，这正是 P2 必须进行配对 IR 消融的原因。

### P1 完成定义（已满足）

- 本地权重在连续请求中只加载一次，进程生命周期由 ResearchClaw 管理；
- 路由是显式且可审计的，adapter 不跨 backend 静默退化；
- 容量、超时和取消均有界，故障后无残留占用或无限重启；
- 本地与外部 API 结果具有统一身份/usage/latency/error 字段；
- 相关测试及 20 请求真实 CPU 稳定性实验通过，但默认产品链仍保持 v0.5.1 行为。

证据入口：`artifacts/p1-routing-server-r1/{protocol,summary,audit,manifest}.json`，逐请求记录位于 `workspace/p1-routing-server-r1/server-stability.json`。

## 9. P2 结果：Query Planner 质量与非劣化消融

### 为什么现在加入

P1 已证明小模型“能稳定运行”，P2 必须回答它是否“对科研检索真正有用”。Query Planner 是适合 0.5B CPU 模型的第一块业务能力：输入短、输出 schema 可约束、失败可回退到原问题/规则式查询，而且不会直接撰写最终科研结论。它能扩展缩写、方法名、指标和约束条件，从而有机会提高证据召回；同时也可能因泛化、重复查询或翻译偏差损伤精度，因此必须先 shadow 消融。

### 总目标与止损原则

P2 服务于 ResearchClaw 的证据链，而不是追求 planner SOTA。默认目标是主要检索指标不差、整体性能不受明显影响；如果小模型没有稳定收益，保留 P1 推理能力用于后续更合适的受限任务，检索继续使用现有 RRF 路径，不为了展示模型而上线。

### 执行流程

1. 冻结具有意图、缩写、方法比较、指标约束和中英文表达的代表性科研问题集，given-paper 与 global-library 分臂，禁止将 gold evidence 输入 planner。
2. 固定同一索引、语料 hash、候选预算和检索配置，对比 A：原问题直接 RRF，B：确定性规则 planner，C：本地 Qwen planner；三臂只改变查询计划。
3. planner 输出固定 `intent/queries/facets` schema；代码去空、去重、限制查询数和长度。模型失败时只记录建议回退，shadow 评测不改变基线结果。
4. 报告 Recall@5、Precision@1、MRR@5、nDCG@5、candidate Recall 上限、schema 有效率、重复查询率、超时率、建议 fallback 率及 P50/P95 额外延迟。
5. 对主要指标做同题配对差值和失败案例归因。准入要求：Recall@5、MRR@5、nDCG@5 不出现实质性退化；至少一个预先指定主要指标有稳定收益，或在质量非劣时解决明确的缩写/跨语言子集问题。
6. 性能门槛沿用单槽容量边界：planner 额外 P95 不高于 P1 的 1.97 秒冻结上限；不改现有 Web/Agent 默认链，不扩大并发，不调用 GPU。
7. 若 C 不优于 A/B，则停止 planner 上线；优先尝试提示/schema/去重的一轮受控修正，不直接微调。只有可重复错误簇且数据规模、收益目标清楚时，才另立微调协议。

### P2 产物与出口

- `benchmarks/p2-query-planner-r1/`：冻结题集、标签来源、语料/索引身份和防泄漏说明；
- `artifacts/p2-query-planner-r1/`：protocol、三臂指标、配对分析、失败案例、audit 和 manifest；
- `workspace/p2-query-planner-r1/`：逐题原始计划、检索结果、路由与时延；
- 只有质量非劣、至少一个目标子集或主要指标有明确收益、额外延迟达标，才进入 opt-in canary；否则维持 shadow 或停止该用法。

### 实际执行与决策

P2 只执行一次冻结主实验，未执行纠正轮、提示搜索或微调。数据为 v0.5.1 已冻结的 32 道 QASPER 原题、16 篇论文和 863 个原始段落；given-paper 与 16 篇伴随语料 global-diagnostic 分开报告。三臂均保留原问题，扩展查询在 BM25/dense 通道内按查询数归一化 RRF 权重，候选 top40 和评价 top5 不变。given-paper baseline 的 32 个完整 top40 排名逐题精确复现 v0.5.1，说明对比没有因重建漂移失真。

64/64 本地 Qwen 计划满足 schema，P50/P95 为 0.983/1.577 秒，低于 1.97 秒门槛。质量结果如下：

| Scope | Arm | Recall@5 | MRR@5 | nDCG@5 | Candidate Recall@40 |
|---|---|---:|---:|---:|---:|
| given-paper | baseline | 0.5241 | 0.4594 | 0.4259 | 0.9762 |
| given-paper | local Qwen | 0.4824 | 0.4359 | 0.3969 | 0.9680 |
| global-diagnostic | baseline | 0.2979 | 0.2839 | 0.2548 | 0.6000 |
| global-diagnostic | local Qwen | 0.2563 | 0.2370 | 0.2134 | 0.6313 |

given-paper 的 Recall/MRR/nDCG@5 差值为 -0.0417/-0.0234/-0.0290；global-diagnostic 为 -0.0417/-0.0469/-0.0414，均未满足主要指标最大 0.02 退化门槛。nDCG 配对结果为 given-paper 4 胜/8 负/20 平，global 0 胜/3 负/29 平。global Candidate Recall@40 虽提高 0.0313，但新增候选未进入有用 top5，不能用候选池收益掩盖最终排序下降。

失败集中在近义查询重复稀释融合、短查询丢失比较约束、把 metadata 字段名当查询、含糊代词仍未被可靠解析。它们是模型语义质量问题，不是 schema/去重实现缺陷，因此不触发唯一允许的纠正轮。P2 结论是保留原问题 RRF，停止当前 planner 用法；不接默认或 opt-in 路由，不启动微调。实验 audit 的执行有效性全通过，promotion 为 false。

## 10. P3 结果：固定候选 Evidence Selector 单轮评测

### 加入原因与总目标

P2 表明 0.5B 模型不适合自由生成检索扩展，但不能直接推出它对所有受限任务都无用。Evidence Selector 的搜索空间更小：只读取现有 RRF 候选并判断直接支持程度，不改变召回、不创造来源，失败时完整保留 RRF/MiniLM。这仍服务于 ResearchClaw 的总目标，即让证据链更直接、可追溯且可退化，而不是追求通用模型 SOTA。

### 精简流程

1. 只运行一个冻结主协议，不做 prompt 搜索；最多允许一次机械性 schema/解析修正，禁止按测试指标调参。
2. 复用同一 32 题与既有 RRF top40，given-paper/global 分开；模型只能看到原问题和候选文本，不得看到 gold、reference、原排名分数或指标。
3. 为控制 CPU 成本，先对固定 top10 输出 `direct/partial/irrelevant` 与短理由，再按确定性分数排序；未选候选按原 RRF 顺序补齐，防止证据丢失。
4. 对比 RRF、CPU MiniLM 和 local Qwen selector，报告 Recall@5、Precision@1、MRR@5、nDCG@5、候选 Recall 上限、schema/超时率及逐题 P50/P95 额外时延。
5. 准入要求：两个 scope 的 Recall/MRR/nDCG@5 均不得下降超过 0.02；至少一个预设主要指标相对 RRF 或 MiniLM 提高 0.02；P95 额外时延设置在协议冻结前，并评估逐候选调用是否满足整体容量。
6. 若 selector 不达标，结束本地 0.5B 模型在检索主链的探索，保留 P1 推理服务用于诊断、离线结构化辅助或未来不同模型，不进入 P4 短答；下一优先级转向服务治理和现有 RRF/MiniLM 的可靠部署。

### 实际执行与决策

P3 使用 P2 精确复现的原问题 RRF top40，只重排 top10；Qwen 与 MiniLM 都读取相同的 `title + section + 前600源字符` 视图，top11-40 保持原顺序。送给 Qwen 的 top10 按题目 hash 确定性打乱，避免复制 RRF 排名。模型看不到 gold、reference、检索分数、评价指标或原排名号。

唯一完整主实验包含 64 次 Qwen 请求。64/64 schema 有效，但 62 次返回空选择；一题把 10 个候选全部标为 direct，一题全部标为 partial。仅两题发生排序变化，两个 scope 的汇总排名与 RRF 指标完全相同，未达到最小 0.02 收益。Qwen P50/P95 为 6.286/7.475 秒，超过冻结的 3 秒门槛。

| Scope | Arm | Recall@5 | MRR@5 | nDCG@5 | P95 选择时延 |
|---|---|---:|---:|---:|---:|
| given-paper | RRF | 0.5241 | 0.4594 | 0.4259 | 0 |
| given-paper | CPU MiniLM | 0.6104 | 0.4417 | 0.4450 | 0.232 秒（两 scope 合并） |
| given-paper | local Qwen | 0.5241 | 0.4594 | 0.4259 | 7.475 秒（两 scope 合并） |
| global-diagnostic | RRF | 0.2979 | 0.2839 | 0.2548 | 0 |
| global-diagnostic | CPU MiniLM | 0.3344 | 0.2797 | 0.2680 | 0.232 秒（两 scope 合并） |
| global-diagnostic | local Qwen | 0.2979 | 0.2839 | 0.2548 | 7.475 秒（两 scope 合并） |

MiniLM 在相同视图上提高 Recall@5 和 nDCG@5，但 given-paper/global 的 MRR@5 分别下降 0.0177/0.0042，Precision@1 也有下降，因此只维持现有可选 reranker 身份，不宣称全面优于 RRF。Qwen 同时没有收益且时延超标，失败属于模型判别能力而非 schema/解析缺陷，未使用纠正轮。

P3 结论：停止 Qwen2.5-0.5B 在检索主链的探索，不进入原 P4 本地短答；P1 常驻 CPU 推理接口保留为默认关闭的诊断/离线基础设施，未来只有新模型和新冻结协议才能重新申请业务接入。

## 11. P4T 结果：CPU 小模型训练与 LLM 推理闭环

### 为什么必须放在 P5 前

P5 要冻结容量、路由、健康和退化策略。如果在 P5 后再训练或更换模型，时延、内存和 fallback 证据必须全部重做。因此先完成训练候选裁决，再进入服务治理。P4T 不使用已暴露的 P2/P3 题训练，也不在无 GPU 环境伪称重新训练 Qwen LoRA。

### 训练与推理边界

- 小模型训练：冻结 `cross-encoder/ms-marco-MiniLM-L6-v2` backbone，用其神经相关性分数与 BM25、词项覆盖、bigram 覆盖、长度共六个特征，训练 class-balanced LogisticRegression relevance fusion head。
- 数据：QASPER train-only 构造的 148 组，family-disjoint 划分为 train100/validation24/holdout24；共 932 对、192 正例。
- 选参：固定 `C={0.1,1,10}`，validation nDCG@5 选择 `C=1`，之后 train+validation 重拟合；holdout 只评一次。
- LLM 推理：Qwen2.5-0.5B GGUF + llama.cpp 的模型身份、KV 估算、Prefill/Decode/TTFT 和常驻服务继续由 P0/P1/P3 的真实调用证据覆盖；它不读取训练标签，也不作为训练模型的隐式 fallback。

训练模型 SHA256 为 `6784c58ab5a41d39924d8af765ddc5fd469d9a44b1aa6b59dd7a95606d673c9d`，可由 joblib 重新加载。相对冻结 MiniLM：

| Split/Scope | Recall@5 差值 | MRR@5 差值 | nDCG@5 差值 | 决策 |
|---|---:|---:|---:|---|
| family-disjoint holdout | +0.0833 | +0.2958 | +0.1955 | 同分布训练收益成立 |
| P3 given-paper | -0.1823 | -0.1922 | -0.1617 | 迁移失败 |
| P3 global-diagnostic | -0.0896 | -0.1693 | -0.1345 | 迁移失败 |

P3 回归的组合 P95 为 0.233 秒，性能达标；但两个自然候选 scope 均严重退化，说明训练头学到了旧候选构造/标签分布，不能外推到线上 RRF 候选。P4T 因此是完整且有效的训练负实验：模型、代码、数据和评测均保留，但不进入 P5 生产路由。可用小模型仍为未新增训练的 CPU MiniLM；训练模型仅实验加载。未来若重新做 Qwen LoRA，需要独立 GPU 预算、自然候选 train-only 数据和至少多 seed，不复用 P2/P3 测试调参。

## 12. P4T-R2 结果：自然候选对齐与安全弃权仍未通过

P4T-R2 已在 P5 前按失败原因完成一次冻结改良。训练数据改为真实 BM25+dense→RRF 自然候选，并增加验证集选择的弃权门。选择的 `C=1`、阈值 `0.9` 在 validation 上应用 25%，nDCG@5 仅增加 0.0015；自然 holdout 上应用 26.04%，Recall/MRR/nDCG@5 分别退化 0.0313/0.0208/0.0236。P3 given-paper/global 全部弃权，质量不变但没有收益；组合 P95 0.233 秒。故该训练模型不进入生产。

这次结果排除了“仅候选构造不同”这一单一解释。自然 qrels 不完整，未标注候选不能被可靠地视为负例；直接训练逐文档重排头会学习标签缺失模式，validation 置信阈值无法跨 holdout 稳定迁移。禁止根据 holdout/P3 继续调阈值。

## 13. 下一步任务：P4G 候选池充分性与升级路由

P5 前只再执行一个精简步骤 P4G。它不改写证据排序，而是训练组级候选池充分性模型：判断当前自然候选是否包含足够支持，输出 `keep_cpu`、`expand_retrieval` 或 `escalate_generation` 的 shadow 建议及置信度。模型失败或低置信时保持现有 RRF/MiniLM，因此不会降低主链质量；其业务目标是让证据缺口、预算升级和 CPU/GPU/API 退化成为可学习且可审计的网关信号。

P4G 冻结一次 train/validation/holdout，报告缺口召回、误升级率、AUROC/AUPRC、覆盖率和 P95。只有自然 holdout 达到预先冻结门槛，且在 P3 上不改变现有结果，才进入 P5 的 opt-in 路由；否则停止训练模型上线探索并进入 P5。P5 将据此冻结实际需要治理的模型容量与回退矩阵。

## 14. P5 服务治理与显式退化

### P4G 预检后的动态调整

P4G 冻结协议执行到训练预检时停止：自然 train split 的 retained groups 均包含已知正例，train-only GPT teacher 补标后所有配置前缀也都有相关候选，目标只有一个类别，不能拟合充分性分类器。不得用 validation/holdout 训练或按 P3 调参，`promotion=false`。

进入 P5 时同时接入 append-only 学习反馈账本，但不启用在线参数更新。交互反馈依次经历 `pending -> teacher silver -> human_review accepted/rejected -> frozen snapshot -> offline training -> shadow -> canary -> promote/rollback`。原始 gold 不修改，冲突以并存事件保存。P5 网关负责记录 route、模型版本、候选身份和用户纠正，为后续 P4G-R2 收集真实检索缺口；现阶段生产模型仍是 RRF/可选 MiniLM，Qwen 推理保持显式 opt-in。

### P5 执行结果

P5 已完成网关治理核心。四个 profile 使用独立 backend 容量、队列、deadline、熔断和健康状态；网关只给出能力级退化计划，不自动跨 backend 重放。6 请求压测在单槽加 2 排队容量下仅执行 3 个，其余 3 个 `queue_full`；API 两次失败后 circuit 打开，冷却后 half-open 单探针恢复；离线短答退化为证据包而不让本地 0.5B 冒充强模型。治理及 inference/feedback 测试 18/18 通过，P5 服务治理出口通过。

P5 同时建立 4 篇论文、20 题的代表性修改式金标包，题目按论文以 6/5/5/4 连续排列。GPT-6.1 已完成 20/20 银标；14 题建议 keep_cpu、6 题建议 expand_retrieval。银标与不完整 qrels 有明显冲突，因此在人工将 `gold_review.review_status` 改为 accepted 前，不进入训练或阈值选择。

### 下一步

工程主线进入 P6：把四个 profile 接入真实 Web/Agent 入口，验证 CPU 默认、GPU 拔除、API 超时、取消和恢复，不改变现有检索指标。数据支线等待本批 20 题修改式金标完成，随后生成 hash-bound accepted snapshot；只有 snapshot 两类充分且 family-disjoint 时才启动 P4G-R2 shadow 训练，不阻塞 P6 的服务发布验收。

### P5 金标确认与 P6-A 进展

项目负责人已确认 20/20 GPT 银标无需修改，系统将确认记录为人工 accepted 事件并生成冻结 snapshot，SHA256 为 `f040e2dc6b45004c8924f1f4f57cd072282c72d2b0f0bd9f490bb17a19caab30`。但四篇论文中只有两篇含 `expand_retrieval`，无法构造三个均含两类的 paper-disjoint split，因此 snapshot 暂不训练 P4G-R2；需再补少量包含真实扩检与可回答题的论文，而不是扩大到全库。

P6-A 已把 P5 gateway 接入 Web ModelPort 和 `/health`，保留 provider 重试边界，记录有界 trace，并允许环境变量显式选择 profile。工作区临时目录下的 inference/API 集成测试 33/33 通过。下一步执行 P6-B 实际服务故障演练：API 断连/超时、SSE 取消、重启恢复和无 GPU 的 `gpu_optional` 退化；之后生成 P6 release manifest。

### P6-B 执行结果

P6-B 使用真实 PostgreSQL、Qdrant、Redis 和独立 uvicorn 进程完成 `cpu_default` 演练。真实聊天任务在 provider 调用前被 profile 拒绝，私有日志记录 `backend_not_enabled` 与 `persist_evidence_packet/resume_when_backend_available`，公共 SSE 仅暴露安全的通用失败；run 有界落为 failed。服务停止并重启后，同一 run 可按 owner/session/id 重新读取，容量状态恢复为 active=0、waiting=0。health 新增 `enabled_by_profile`，避免把“已配置但禁用”误读为可调用。P6-B 审计通过，专项/API 测试 7/7 通过。

### 当前上线矩阵

| 能力 | 上线状态 | 原因 |
|---|---|---|
| BM25/RRF | 默认上线 | 稳定基线 |
| CPU MiniLM reranker | opt-in/canary | 有真实收益和 0.232 秒 P95，但 MRR/Precision 有取舍 |
| Qwen2.5-0.5B GGUF llama.cpp 服务 | 可部署、受限接口 | 常驻、KV/TTFT/Decode/容量已验证；不代表业务质量通过 |
| Qwen Query Planner/Evidence Selector/复杂短答 | 禁止默认上线 | P2/P3 质量或延迟未过门槛 |
| P4T/P4T-R2 训练头 | 实验冻结 | 跨分布退化 |
| P4G adequacy gate | 未上线 | 当前 accepted snapshot 不足以做 paper-disjoint 三分评估 |
| v0.5 GPU 接口 | 冻结、默认关闭 | 资源到期；仅作为兼容接口 |

### 下一步任务：P6-C 发布封板

1. 生成 CPU_DEFAULT、API_ENHANCED 和 GPU_OPTIONAL 配置模板与 capability matrix；GPU_OPTIONAL 在无 GPU 时只保留 CPU 检索/MiniLM，不自动转 Qwen 综合。
2. 汇总 P0-P6 的模型、数据、代码和实验 hash，生成 release manifest。
3. 做一次 API_ENHANCED 显式 canary 调用和超时/取消演练，确认熔断不会重复计费；该调用必须单次、有限预算。
4. 做回滚演练：从 gateway-enabled 配置回到 v0.5.1 CPU RRF 路径，验证检索指标和持久状态不变。
5. 数据支线仅再选 3-5 篇可能同时含 keep/expand 的论文，先 GPT 银标、再修改式金标；满足论文级两类分布后再启动 P4G-R2，不阻塞 v0.6 服务发布。

### 为什么跳过 P4

P2/P3 已连续证明 0.5B 模型虽然能稳定生成结构化结果，但没有达到检索业务收益，Evidence Selector 还产生明显 CPU 延迟。直接继续本地短答会扩大错误与时延的影响面，不符合“不求 SOTA，但主要指标不能差、不能影响整体性能”的总目标。因此 P4 被质量门槛停止，而不是延期调参。

### 目标

把已经验证的 CPU RRF/MiniLM、外部强模型、冻结 GPU 兼容接口和默认关闭的本地 Qwen 纳入同一个显式服务治理层。网关只根据能力、健康、容量、预算和用户明确配置选择路径；任何 adapter 不自行跨 backend 重试。GPU 不可用时，检索回到 CPU RRF/MiniLM，复杂综合根据策略使用 API 或返回可审计的降级结果，本地 0.5B 不冒充强模型。

### 精简执行流程

1. 冻结当前 Web/Agent 默认调用图和 P95 基线，定义 `CPU_DEFAULT`、`GPU_OPTIONAL`、`API_ENHANCED`、`OFFLINE_DEGRADED` 四个 profile；v0.5 GPU 接口默认关闭。
2. 在网关层实现显式 route policy、每 backend 容量槽、队列上限、deadline、熔断、健康状态和结构化退化原因；不自动重放不确定的付费或流式请求。
3. GPU route 故障时只允许按能力矩阵回退：embedding/rerank 回 CPU BGE/RRF/MiniLM；复杂生成在允许 API 时转强模型，否则返回证据包和明确缺口。禁止自动转到未通过 P2/P3 的 Qwen planner/selector/短答。
4. 做小规模但准确的并发实验：单用户基线、达到容量、超过容量、客户端取消、GPU 不健康、API 超时、CPU 模型进程退出；验证无无限队列、无重试风暴、无重复计费和无状态错写。
5. 主要门槛是现有 CPU 默认链质量完全不变、正常负载 P95 不出现实质性回归、过载有界拒绝、故障退化原因可审计。达到门槛后再进入 P6 发布验收。

## P6-C 执行结果（2026-11-21）

P6-C 完成 v0.4 风格工作台的 v0.6 接口适配：页面读取 `/api/v1/health` 并展示当前 inference profile 与启用后端数量，生产构建通过。新增 CPU 默认、API 增强和 GPU 可选三套无密钥部署模板，以及进程级真实浏览器验收脚本。

真实浏览器 run 完成注册、登录、健康检查、chat admission、网关调用、持久化回答与终态，耗时 35.137 秒。该轮同时发现 Web 启动器未显式设置 CPU 检索后端，导致到期 GPU 的 `gpu_ssh` 被沿用，三次检索均未返回来源。该样本不计入 RAG 成功结果；修正是让 `scripts/serve_backend.py` 默认 `RESEARCHCLAW_NEURAL_BACKEND=local_cpu`，并仅在 `gpu_optional` 模板中显式选择 `gpu_ssh`。修正后 inference/API/chat 回归 33/33 通过。

P6-C 发布材料为《ResearchClaw0.6启动与完整演示》和《ResearchClaw0.6主线指标总表》。P6 阶段到此收口，不新增模型迭代轮次。下一步进入一次人工演示验收：按文档使用 CPU 检索完成有来源回答、上传代表性 PDF 并在二阶段确认页检查影响范围；通过后仅处理验收中发现的上线阻断问题，不扩大实验范围。

### P6-C 固定实例补充验收

人工演示前新增机器可重复的固定实例集，不再使用抽象流程占位。三道真实问题分别覆盖论文证据比较、同会话证据约束追问和单机 CPU 实验设计，修正 Windows 长路径 artifact 发布后全部完成：65.062 秒/8 来源、48.219 秒/2 来源、53.359 秒/6 来源。会话笔记持久化、真实 PDF 暂存、入库预览与拒绝、拒绝后 action 409 失效、伪 PDF 422 拒绝均通过。问题原文和人工判据写入《P6-C可复现实例与实测结果》，完整回答写入 `artifacts/p6c-demo-examples-r1/results.json`。下一步仅由项目负责人按同一实例集进行页面复测。
### P6-C 用户与流量治理补充（2026-11-21）

在不改变科研主链指标的条件下，完成管理员/普通用户分权、账号禁用、每日请求额度、PostgreSQL 持久化令牌桶和高并发告警人工审批。治理发生在 run admission 之前，不增加正常模型调用链的推理步骤；普通用户界面和科研功能不变。迁移、后端健康检查、管理员/普通用户权限边界、策略写回和前端生产构建均通过。详细设计、控制流与证据见《P6-C用户与流量治理补充》。下一步只做一次受控人工治理验收，不新增模型迭代轮次。

## 下一阶段：公网托管部署评估（仅规划，未部署）

### 可行性结论

可行，但不能把当前本地 Compose 原样暴露到公网。前端已有多阶段 Nginx 镜像和 `/api/` 反向代理，后端已有 FastAPI 镜像、`/health`、`/ready`、PostgreSQL DSN、Qdrant URL、Redis URL、JWT、管理员、额度和持久队列，因此具备容器化基础。当前仍依赖本地 workspace 文件、共享语料发布目录、上传/证据 artifact 和本地模型缓存；这些必须迁移到云持久卷或对象存储，不能依赖开发机磁盘。

### 推荐目标架构

```text
HTTPS 域名 / WAF
  -> 托管负载均衡
  -> Nginx 前端容器（同域 /api 反代）
  -> FastAPI API 实例（无状态接纳）
  -> 独立 worker 实例（Redis Streams 消费）
  -> 托管 PostgreSQL（authority/checkpoint/account/audit）
  -> 托管 Qdrant 或云 VM 持久卷上的单独 Qdrant
  -> 托管 Redis（AOF/持久化，noeviction）
  -> S3 兼容对象存储（PDF、上传、artifact、备份、发布 manifest）
  -> 外部 LLM API；CPU 检索实例常驻，GPU 仍为显式可选资源
```

### 必须先完成的工程项

1. 增加统一生产 Compose/IaC，而不是混用 `compose.yaml` 与 harness；构建并扫描固定 digest 的前后端镜像。
2. 把 workspace 文件 API 抽象为对象存储；本地路径只作临时缓存，上传使用预签名 URL 或受控流式代理。
3. 将共享 RAG corpus 的 PostgreSQL schema、Qdrant collection、发布 manifest 和模型 revision 做成可迁移 release bundle；验证冷备恢复。
4. API 与 worker 分离；请求只做 admission，长任务异步执行；验证滚动升级、租约、fencing 和显式恢复。
5. 使用云 secrets manager 注入 `RESEARCHCLAW_POSTGRES_DSN`、Redis/Qdrant 凭据、JWT 和模型密钥；禁止写入镜像或 Git。
6. 启用 TLS、`RESEARCHCLAW_SECURE_COOKIE=1`、精确 CORS 域名、CSRF/Origin 策略、上传病毒/类型检查、日志脱敏和管理员 MFA/密钥轮换。
7. 将现有令牌桶扩展为按用户 token/费用预算和全局 provider 容量；网关告警接入监控，但限制仍需管理员审批。
8. 做 staging 验收：真实域名登录、上传、RAG、SSE、取消、重启恢复、供应商超时、CPU 退化、备份恢复和至少一次滚动发布。

### 云资源边界与风险

- PostgreSQL 可直接使用托管数据库；代码已经支持 `RESEARCHCLAW_POSTGRES_DSN`。
- Qdrant 可使用托管服务或独立有持久卷的 VM；必须保持 collection/version 一致，不能在 Web 请求中重建索引。
- Redis 必须是持久化队列配置，不能使用会驱逐任务数据的普通缓存套餐。
- PDF 和 artifact 目前是文件路径语义，迁移对象存储是公网化的主要代码工作。
- CPU MiniLM 可部署在常驻 CPU worker；首次下载模型不适合生产冷启动，应在镜像或受控模型卷中固定 revision。GPU 不是上线前提。
- 本轮真实执行已观察到外部 LLM 工具后综合连续超时和熔断；公网发布前必须增加供应商 SLO、异步状态提示、超时告警和人工恢复演练，不能靠无限提高超时。
- 需要域名、云账号、预算、区域、数据合规和备份保留期等外部决策；这些未授权前不创建资源。

### 下一步顺序

先完成 A14 静态 P0 合同确认和一次本地 Coding Agent 交接验收；并行设计对象存储接口和生产 IaC。之后建立 staging 云环境，迁移共享语料快照并完成全链验收；通过后才切换正式域名和真实用户数据。当前阶段不执行公网部署。

## A14 科研整合与跨会话能力补强（2026-11-22）

本阶段将“不幻觉”落实为失败即停止的证据契约。Web/API 新增自由对话、单论文深读、跨论文整合、实验设计和 Coding Agent 交接五种模式；单论文深读、跨论文整合和实验设计不能关闭论文证据要求。长导师观点支持 Markdown/TXT、DOCX 和文本 PDF，作为用户研究背景独立存储，不进入论文证据集合；跨会话画像采用提议、人工确认、版本替代但保留历史的生命周期。

A14 三份代表性材料已完成抽取、检索、隔离、画像确认和跨会话注入验收，7/7 通过；Python 编译和前端生产构建通过。完整证据见《A14科研整合与跨会话能力验收》及 `artifacts/a14-research-profile-r1/results.json`。外部 LLM 曾超时，按供应商失败记录，不包装为在线综合成功。

下一步限定为一次 A14 精简端到端验收：三类代表论文证据分别覆盖单论文深读、跨论文整合和实验设计，做一次缺证据拒绝测试并生成静态 P0 Coding Agent 合同；随后由 Coding Agent 回传一个可复算基线结果。不开新训练轮次，不扩大到全量论文，也不在该验收通过前执行公网部署。

## 公网部署前科研能力封板（2026-11-22）

A14 精简端到端验收已完成：范围审计、Plato 单论文深读、Plato/PLA/NeaTS 跨论文整合、静态 P0 实验设计和 Coding Agent 合同均通过真实 Web/API 执行。长观点、跨会话画像和 Idea/实验版本链 9/9，综合机器审计 8/8。用户现可在“研究背景与画像”中查看 active/proposed/superseded 版本、来源方式和时间；旧版本不被覆盖。

公开指标口径同步封板：QASPER 检索继续采用 v0.6 固定结果；RAGAS 生成指标只引用 v0.5 冻结 8 题结果，并明确不是 A14 或 v0.6 新成绩。focused CPU 方案因 faithfulness/context precision 退化不晋升。完整结果和部署边界见《A14公网部署前核心能力验收》与更新后的《ResearchClaw0.6主线指标总表》。

下一阶段进入“公网部署准备”，不再增加模型训练轮次。顺序固定为：处理 embedding 512-token 边界；用当前 v0.6 复跑冻结 QASPER 小型 RAGAS；抽象对象存储并迁移本地 artifact/PDF；建立生产 IaC 与 staging；在 staging 重跑 A14、故障退化、备份恢复、安全和管理员治理。上述门槛全部通过后切换正式域名。
