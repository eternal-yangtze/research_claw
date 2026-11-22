# P4G 候选充分性门：预检结论

P4G 没有产生模型。自然训练数据为了训练 reranker，只保留并挖掘了含已知正例的训练组；已有 GPT teacher 补标后，冻结的 top1/top3/top5/top10 前缀全部属于“已有相关证据”。目标只有 `keep_cpu` 一个类别，无法训练二分类 gate。validation/holdout 虽有真实缺口样本，但使用它们训练会破坏冻结评测，因此禁止。

这证明标签可以迭代，但必须补的是“自然发生的检索缺口事件”，而不是覆盖原始 gold。v0.6 已增加 append-only feedback ledger：用户反馈、teacher 判断、人审与 gold 分层记录来源、模型版本、置信度和审核状态；只有 accepted 记录能生成下一轮离线 snapshot。线上模型不读取 pending 反馈，不做请求内参数更新。

下一轮充分性训练的启动条件是收集到两类 family-disjoint 自然样本，并冻结标签 snapshot。大模型负责对困难候选补充 silver 标签和解释，人审处理 teacher/user/gold 冲突；小模型用审核后的 snapshot 训练。新模型先 shadow，再 canary，只有相对当前版本通过缺口召回、误升级率、主链非劣化、延迟和回滚门槛才能晋升。
