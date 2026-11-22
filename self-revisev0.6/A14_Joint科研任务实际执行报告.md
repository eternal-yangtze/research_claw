# A14 / Joint 科研任务实际执行报告

执行日期：2026-11-21  
输入目录：`A14_Joint/`  
执行范围：先完成科研任务胜任度判断和真实 ResearchClaw 运行；公网部署只评估，不部署。

## 1. 输入与任务重述

已阅读：

1. `A14_Joint/00_先读_交接说明.md`；
2. `A14_Joint/A14_Joint_最终交接结论_2026-09-07.md`；
3. 用户追加任务描述：单组时间序列，采用 PLA、NeaTS 等压缩方法，在指定最大误差 epsilon 内压缩；候选系统包括流式边压缩边查询和静态更新/查询互斥；希望把 Plato 的查询误差保证迁移进来；最终优化查询时间。

已有 A14 结论不是空白 idea。它已经严格定义一般线性评分、少段低次多项式快速子族、共享残差差值证书及强基线，并明确证明“认证率提高”不能代替端到端查询时间、读取字节和解码量收益。当前真正缺口是应用合同和真实端到端瓶颈，而不是再设计一个局部误差界。

## 2. ResearchClaw 实际执行过程

### 步骤 1：建立专用四轮验证

新增 `scripts/evaluate_a14_joint_live.py`，在同一会话依次验证：

1. 任务定义与歧义审计；
2. Plato、PLA、NeaTS 和有界误差查询的论文证据；
3. 静态 P0、流式 P1 的精简实验协议；
4. 可交给 Codex/Claude Code 的实现合同。

每轮计划保存问题、完整回答、来源、run ID 和耗时到 `artifacts/a14-joint-live-r1/results.json`。脚本使用真实注册、登录、session、chat、run 轮询、sources 和显式恢复 API，不绕过 Web 主链。

### 步骤 2：第一次失败，项目归属不一致

- 现象：`404 Unknown session`。
- 原因：session 在 `default` 项目创建，chat 却使用 `a14_joint`；后端 owner+project 隔离正确阻止跨项目读取。
- 修正：创建 session 时显式提交 `project_id=a14_joint`。
- 判断：这是验证脚本错误，同时证明项目隔离有效，不是 ResearchClaw 科研能力失败。

### 步骤 3：第二次失败，受限进程不能访问 LLM

- run：`4a5f06f9782f47489126f0492fffbc87`。
- 审计：`model.started -> interrupted`。
- 原因：`URLError / WinError 10013`，沙箱启动的后端子进程无权访问外部模型套接字。
- 修正：精确停止该后端，以获准联网的进程重新启动；没有修改科研逻辑。

### 步骤 4：第三次运行，真实检索成功但综合超时

- run：`31bb9d0ad63f43e386404868c50c05e1`。
- 第一次模型推理完成。
- `search_knowledge` 真实执行成功，查询为 `Plato time series approximate query processing deterministic error guarantees compression query error`。
- 工具证据回填后的第二次模型调用约 240 秒读取超时。
- 网关返回 `model backend degraded`，保存检查点，没有自动跨后端重放。
- 首次恢复请求因脚本把 `project_id` 放在 JSON body 而非查询参数，返回 404；修正为 `?project_id=a14_joint`。
- 修正后对同一 run 显式恢复，仍在约 240 秒超时。没有重复创建 run 或重复检索。

### 步骤 5：缩短问题后的供应商复核

- run：`16a5217ed123451e8bf6ba3bf3080950`。
- 输入缩短，并明确禁止工具，只要求任务定义审计。
- 首次模型调用仍在约 240 秒读取超时。
- 同一 run 显式恢复时，网关熔断器已打开，立即返回 `circuit_open`。
- 结论：当前阻断条件是外部 LLM 供应商读取超时，不是问题长度、检索查询或 A14 材料质量。继续重试会增加等待和费用，因此停止模型重试。

### 步骤 6：执行不依赖 LLM 的共享论文库检索

新增 `scripts/retrieve_a14_joint_evidence.py`，直接调用 Web 主链使用的 `PaperLibrary`：Qdrant dense + Qdrant BM25 + RRF60 + CPU rerank + anchored projection。

第一次直接调用误用了项目私有 `HybridRetriever`，工具返回成功但结果为空；这说明“调用成功”不能当作“共享库无证据”。改用 `PaperLibrary` 后，独立进程又继承旧 `gpu_ssh` 配置并因到期 GPU 失败。按照 v0.6 退化策略显式设置 `RESEARCHCLAW_NEURAL_BACKEND=local_cpu` 后重跑成功。

最终结果：4 个查询各返回 8 条证据，总耗时约 36.3 秒。完整结果位于：

`self-revisev0.6/artifacts/a14-joint-live-r1/local-retrieval.json`

关键证据包括：

| 主题 | 实际命中 | 可支持的有限结论 |
|---|---|---|
| Plato | `Plato: Approximate Analytics over Compressed Time Series with Tight Deterministic Error Guarantees`，页 1、3、7、14 | Plato 对压缩时间序列表达式给出确定性误差保证；压缩时保存分段误差量，支持组合表达式的误差传播。 |
| 流式 PLA | `Piecewise Linear Approximation of Streaming Time Series Data with Max-error Guarantees`，页 1 | 知识库存在明确以流式时间序列和 max-error guarantee 为对象的 PLA 工作。 |
| NeaTS | NeaTS 论文片段，页 1、10、12 | 其表示使用受界残差；原文片段报告对较长 range query 的潜在优势，但尚不能外推到本任务全部查询。 |
| 压缩上查询 | Plato 页 7 的 error guarantee definition；压缩查询框架论文页 2、3 | “直接在压缩表示上查询”有论文基础，但必须按查询算子和误差合同逐项证明，不能由逐点 epsilon 自动推出全部查询误差。 |

## 3. ResearchClaw 能否胜任

结论：**方向判断、证据检索、问题收敛和实验合同准备可以胜任；当前这一次端到端 Agent 综合未完成，原因是外部 LLM 服务不可用；代码实现和真实实验不能仅靠现有科研对话产物自动完成。**

| 环节 | 本轮状态 | 判断 |
|---|---|---|
| 读取导师材料并识别已有/未有结论 | 完成 | 可胜任；A14 已有严格数学边界被保留。 |
| 发现任务歧义和不可声称内容 | 完成（人工结合材料） | ResearchClaw 原计划可做，但本轮 LLM 未返回；结论不能冒充 Agent 回答。 |
| 共享论文库检索 | 完成 | CPU 路径真实命中 Plato、PLA、NeaTS；不需要 GPU。 |
| 证据到研究结论的 LLM 综合 | 未完成 | 工具后第二次生成稳定超时，恢复仍失败。 |
| 冻结静态 P0 实验协议 | 部分完成 | 本报告给出候选合同，但导师关键选择未确认，不能冻结。 |
| 流式 P1 方案 | 尚不应开始 | 必须等待静态 P0 证明瓶颈和收益。 |
| 数据获取、实现、benchmark | 未执行 | 用户本轮要求先判断和执行科研链，不授权伪造实验；需 Coding Agent。 |
| 论文主张与 CCF-A 判断 | 仍未闭合 | 只有端到端真实收益超过强基线后才能进入主线。 |

## 4. 必须先由导师/用户确定的问题

1. `epsilon` 是否固定为逐点重构 `L-infinity`：`max_t |x_t-x'_t| <= epsilon`。这与相对误差、平均误差、查询答案误差不是同一合同。第一版建议用绝对 `L-infinity`，另报告按数据范围归一化后的 epsilon。
2. 查询负载到底是什么：SUM/MEAN、范围查询、线性加权和、Top-k/阈值、相关性，还是其他算子。没有工作负载就不能优化“查询时间”。
3. 返回近似答案和误差区间，还是要求与原数据精确答案一致并在证书不足时回退。两者系统成本完全不同。
4. 压缩指标建议至少包含压缩率、bits/value、压缩/解压吞吐和索引额外空间；不能只选一个最好看的压缩率。
5. 静态与流式不能首轮同时做。建议静态 P0 先证明真实瓶颈，再决定是否进入流式 P1。
6. 数据集、数据类型、采样是否规则、缺失值/NaN、时间戳和值的量化合同必须冻结。

## 5. 建议的最小静态 P0

研究问题：在单条静态时间序列、逐点绝对误差 `epsilon` 下，能否使用压缩表示和安全查询误差传播，相对“原始扫描”和“完整解码+批量查询”稳定降低查询 P95，同时透明报告空间、读取与解码成本？

方法：原始未压缩、完整解码+批量计算、一个标准 max-error PLA、NeaTS、Plato 兼容误差摘要、A14 轻量过滤/普通差分证书。Joint 只作为候选执行机制，不能预设有独有收益。

查询：SUM/MEAN、一个线性加权和；另选一个非线性查询作为负对照，明确标注现有线性理论不自动保证。

指标：压缩率、bits/value、建库时间、压缩/解压吞吐、查询 P50/P95、摘要/精确层读取字节、解码量、物理请求数、峰值内存、答案误差、证书不足回退率。

协议：至少三个公开数据集；按数据值域冻结 epsilon 网格；冷缓存与热缓存分开；预热不计时；每个配置至少 10 次独立计时并报告中位数/P95；所有方法使用相同输入、缓存、线程和输出合同。

停止条件：完整解码+批量查询已经足够快；普通差分复现 Joint 收益；只减少逻辑块而不减少总时间/读取；索引和建库成本抵消查询收益；或优势只在扩大模板/查询数后出现。任一成立就关闭对应主张。

## 6. 交给 Coding Agent 能否完成

**可以完成工程实现和实验执行，但不能替代导师决定研究合同，也不能自行宣称论文创新。** Codex/Claude Code 所需的最小输入是：冻结的 epsilon、查询算子、数据集、精确/近似返回语义、基线、缓存协议和验收门槛。当前《A14_Joint_Coding_Agent交接草案》可用于搭骨架和评审工作量，尚不能启动最终 benchmark。

Coding Agent 可以完成：接口、PLA/NeaTS adapter、数据加载、查询引擎、正确性测试、benchmark harness、原始结果落盘和可复现命令。ResearchClaw 后续负责读取结果、核对论文证据、区分事实/假设和收敛论文主张。导师必须决定工作负载和研究目标，并审核 bad case 与最终论断。

## 7. 本轮最终判断

该方向值得进入一个精简静态 P0，因为知识库确实覆盖 Plato、max-error streaming PLA 和 NeaTS，而且 A14 已给出严谨的线性查询边界。但它目前不是“直接编码即可完成的论文”：查询工作负载和 epsilon 语义尚未冻结，Joint 独有收益尚未成立，端到端 Agent 又被外部模型供应商阻断。

本轮没有执行压缩 benchmark，也没有生成性能数字。任何查询加速、压缩率或 CCF-A 可投结论都仍是待验证假设。

