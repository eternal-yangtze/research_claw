# ResearchClaw：面向长期科研任务的证据型 Research Agent

**v0.8 · 从研究问题、论文证据到候选实验、结果反思与人工最终审查。**

ResearchClaw（RC）是本地优先的科研智能体工作台，当前聚焦时间序列研究。它把文献阅读、idea 演进、实验规划、OpenCode 编码、独立评估、工具辅助 reflection 与长期研究记忆连接起来，让科研讨论落到真实实验，并能回到原始证据。

系统以 Python / LangGraph / FastAPI 为核心，PostgreSQL 保存权威状态，Qdrant 管理论文索引，同一套 Web 呈现对话、论文库、画像、结果与 trace。**LLM 辅助研究，研究者保留计划修改、reviewer 结果增删改与最终结论审查权。**

## 1. 项目概览

RC 关注持续数周或数月的研究：idea 会变化，材料可能缺失，实验可能失败，前一次结果需要影响下一次决策。系统保存目标、证据和版本，让下一段对话能接着研究。

- **文献证据**：单论文深读、跨论文比较、原文回读与引用。
- **研究规划**：从自然语言提出可证伪假设，拆解数据、基线、指标、消融与停止条件。
- **真实编码与实验**：对接 OpenCode，实现候选 idea，与强基线同协议比较。
- **结果驱动迭代**：LLM 分析 bad case，按需调用检索和核验工具，再修订下一轮。
- **人工最终审查**：接受、修改或否决结构化 reviewer 产物，决定继续或停止。
- **长期记忆**：画像、idea/实验版本、长观点与历史会话按用户和项目管理。
- **可追溯运行**：工具事件、源码 hash、数据协议、指标、评审与检查点。
- **本地 Web**：用户名与密码注册，无邀请码，科研数据留在本机。

## 2. 系统架构与使用流程

### 系统架构

```mermaid
flowchart TB
    User[研究者：目标确认与最终审查] --> Web[本地 Web 工作台]
    Web --> API[FastAPI：账号与项目隔离]
    API --> Harness[Research Agent：状态、上下文与有限迭代]
    Harness <--> Memory[(PostgreSQL：会话、画像、计划与检查点)]
    Harness <--> LLM[LLM：理解、规划、reflection 与工具决策]
    Harness --> Tools[论文工具 / MCP / Skills / 指标核验]
    Tools --> RAG[BGE + BM25 + RRF + 精排]
    RAG --> Corpus[(Qdrant 与原文证据)]
    Harness --> Coding[OpenCode：实现候选 idea]
    Coding --> Runner[独立实验：候选与强基线]
    Runner --> Review[结果证据与 reviewer JSON]
    Review --> LLM
    Review --> User
    User -->|确认或修改下一轮| Harness
```

### 用户使用流程

提出问题并确认约束 → 按需检索与回读 → 形成可修改计划 → 确认后执行候选与基线 → 依据结果反思并调用核验工具 → 人工审阅后有限迭代 → 保存证据与研究记忆。

这是便于理解的典型顺序；**RC 的行动由目标、状态与工具观察驱动，并非固定流水线**。它可以回到证据不足的论文段落、跳过不需要的实验，或在材料缺失时暂停，由研究者调整计划。

下图是本机实际运行界面：A14 真实历史实验已导入，回放来自保留的执行文件，没有虚构对话或模拟指标。

![实际运行的科研工作台](docs/images/research-workspace.png)

## 3. 从科研问题到可核查的回答

### 理解目标，恢复研究语境

读取确认的画像、当前 idea 与约束，区分论文事实、用户观点、历史测量和新假设。长对话按问题召回相关片段，保留近期上下文与来源锚点，避免整份超长历史挤占注意力。

### 主动寻找并核对证据

LLM 改写、扩展查询并选择工具；RC 执行论文发现、语料检索与原文回读。入库保留 paper_id、chunk_id、页码、章节和 hash，检索组合 BGE、BM25、RRF 与精排。当前本地领域库包含 204 篇时间序列论文。

### 将 idea 转为可执行、可审查的计划

围绕假设设计候选方法、数据划分、强基线、误差/空间/时延指标与停止条件，形成版本化契约。用户可以修改后确认；材料缺失时通过工具获取或请求补充，不编造数据。

### 调用 OpenCode，让 idea 与基线一起接受实验

把受约束的实现任务交给 OpenCode，保留编码回执与源码 hash，再由独立 runner 实际执行。指标来自测量；候选方法接受验证，基线提供公平比较坐标。

![真实实验回执与独立指标](docs/images/experiment-results.png)

### 依据结果 reflection，用工具补充外部观察

LLM 分析实际结果和 bad case，需要时调用本地论文检索、近期文献发现或独立指标核算，将真实返回带回同一研究语境，修订下一轮。这一过程结合 plan-and-solve、reason-and-act 与结果反思。

### 人工审查，在有限轮次内继续或停止

reviewer 输出结构化检查与建议，**研究者可以完全接受，也可以增删改后再执行**。系统执行轮次与超时约束，保存失败与检查点，达到约定条件时给出可停止信号；人工最终判断结论、创新性与论文表述。

### 保留研究记忆与可回查轨迹

明确目标、实验设计和代表性结果保存为可维护的版本链。trace 可定位工具、编码、实验与评审。SFT/DPO 相关组件围绕受限决策与偏好训练，样本需要来源核验与人工审查。

![真实历史的 trace 与来源](docs/images/trace-inspection.png)

## 4. 启动方式

完整步骤见 [ResearchClaw v0.8 启动说明](RUNNING.md)。已有本地环境直接双击：

```text
start-local-web.cmd
```

浏览器访问 http://127.0.0.1:8011 。注册只需用户名与密码，无邀请码；模型设置保存在本机，无需填写 RC 后端服务地址。

```powershell
npm.cmd --prefix frontend run build
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local_web.ps1 -NoBrowser
```

统一配置模板为 `.env.example`，可选 CPU/GPU 配置集中在 config。运行数据和凭据不随源码发布。

## 5. 评估与架构取舍

### 新 ABC：结果反馈与工具辅助决策

以公开时序压缩与查询任务进行有限多轮实验：A 为无宿主结果反馈的方案生成，B 接收真实结果并由 LLM 分析，C 在同一 LLM 分析后调用真实工具核验，再修订方案。

| 新 ABC 确认指标 | A | B | C |
| --- | ---: | ---: | ---: |
| 可行轨迹 | 9/9 | 9/9 | 9/9 |
| 确认时延比均值（越小越好） | 1.7126 | 1.6788 | 1.6810 |
| 确认时延比中位数 | 1.6836 | 1.5848 | 1.6178 |

在这组任务中，B/C 确认时延比均值相对 A 分别下降约 **1.97% / 1.84%**。ordinary/r0 配对中，C 为 **1.3902**、B 为 **1.6713**，提供了工具辅助后的具体改进实例。LLM review 能定位指标缺口、提出可检验的修改，并将分析带回下一轮真实实验。

![ABC 实际候选轨迹](self-revisev0.8/tool-abc-results/actual-trajectories.png)

### 可核查的连续决策

新 ABC 完成 90 次实际编码、27 条轨迹与 270 次独立进程确认。工具型轮次实际调用本地论文检索、近期文献发现和数值核验；计划、工具观察、代码与指标通过 hash 关联，支持回看每一步决策依据。

![ABC 空间与时延对照](self-revisev0.8/tool-abc-results/space-latency-pareto.png)

### 让 reviewer 服务于研究者

保持同一研究语境的连续分析与工具验证，帮助研究者识别证据、比较方案并决定下一次实验。**LLM reviewer 提供有用的辅助意见，人工负责最终审查与科研判断。** 协议、完整统计与当前适用范围集中在 [v0.8 系统与实验说明](docs/V08_SYSTEM.md)，便于复核和继续研究。

## 6. 代码组织

```text
src/researchclaw/             Agent harness、RAG、推理治理、科研实验与工具
backend/src/researchclaw_api/ 账号、项目、会话、任务、画像与恢复 API
frontend/                    科研 Web 工作台
scripts/                     启动、迁移、评测与维护入口
config/                      运行、检索、评测与可选 CPU/GPU 配置
infra/                       本地数据库与向量服务
skills/                      文献获取、证据检索、入库与研究规划
docs/V08_SYSTEM.md           完整系统、ABC 实验与人工职责
docs/images/                 实际运行截图
self-revisev0.8/             ABC 协议、结果与可复算证据
local-data/                  本机状态与验收，Git 忽略
```

## 7. 设计定位与后续方向

ResearchClaw 是**由研究者掌握最终判断权的长期科研智能体工作台**。LLM 提供理解、规划与反思，工具连接论文和真实实验，harness 提供状态、证据、有限迭代与恢复；研究者判断假设是否值得推进、评审是否可信、结论是否足以写入论文。

后续围绕更高信息增益的实验建议、人工审核与训练偏好衔接、可复用记忆和本地部署体验继续改进。
