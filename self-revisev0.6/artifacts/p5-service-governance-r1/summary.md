# P5 服务治理、退化与金标准备结果

## 服务治理结果

新增 `CPU_DEFAULT`、`GPU_OPTIONAL`、`API_ENHANCED`、`OFFLINE_DEGRADED` 四个显式 profile，并为每个 backend 提供独立并发槽、队列容量、排队 deadline、连续失败熔断、冷却和 half-open 单探针。网关不自动跨 backend 重放；失败只返回与任务能力对应的退化计划。

确定性故障实验使用 CPU 单槽、队列容量 2，同时提交 6 个请求：3 个实际执行，3 个立即以 `queue_full` 退化，执行次数没有超过槽位加队列容量。API 连续两次失败后 circuit 打开，下一请求未执行；冷却后单探针成功并关闭 circuit。离线 profile 禁用 API 时，短答退化为 `return_evidence_packet + mark_generation_unavailable`。所有 trace 的 `replayed=false`。治理及已有 inference/feedback 测试 18/18 通过。

## 人工金标包

只选择 4 篇代表性论文、20 道 heldout 问题，按论文连续排列为 6/5/5/4 题，没有全库金标。15 题属于原 qrels 的 top40 零正例，16 题属于 top5 无正例，集中覆盖候选缺口和不完整标签 bad case。

GPT-6.1-sol 已完成 20/20 银标，全部通过结构、候选 ID 和逐字引文验证。银标认为 14 题当前 top10 可回答并建议 `keep_cpu`，6 题不可回答并建议 `expand_retrieval`。由于其中大量题与原 qrels 的“零正例”冲突，必须人工修改确认，不能直接作为 gold 或训练数据。

人工只需编辑 `annotations/p5-retrieval-gold-r1/review.json` 中每题的 `gold_review`。检查答案、answerable、证据 ID/等级/逐字引文、route 和理由；完成后将 `review_status` 改为 `accepted`，无法判断改为 `needs_second_review`。禁止修改 `silver` 和身份字段。

## 阶段决策

P5 服务治理出口已通过，现有默认检索质量没有改变，本地 Qwen 仍为显式 opt-in，GPU/API 故障不会静默转交不等价模型。学习闭环尚未因银标自动上线：必须等人工 accepted snapshot 后才启动 P4G-R2。下一工程阶段为 P6 profile 接入和真实 Web/Agent 降级演练；标注支线为完成 20 题修改式金标并审计 snapshot。
