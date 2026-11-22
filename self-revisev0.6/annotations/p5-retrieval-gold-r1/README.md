# P5 检索缺口修改式金标说明

本批只含 4 篇论文，题目按论文连续排列。请直接修改 `review.json` 每题的 `gold_review`，不要改 `silver`、候选 ID 或论文/题目身份。

每题需要检查：

1. `answerable_from_candidates`：top10 是否足以回答。
2. `answer`：只依据候选文本给出答案；不足时保留明确缺口，不凭记忆补写。
3. `evidence`：保留真正支持答案的候选 ID、等级和逐字引文。等级为 0 无关、1 主题相关但不足、2 部分支持、3 直接支持。
4. `route`：`keep_cpu` 表示当前候选充分；`expand_retrieval` 表示需要扩大检索；`escalate_generation` 表示证据已有但综合困难。
5. `review_status`：修改完成后改成 `accepted`；无法判断改成 `needs_second_review`。
6. `reviewer_notes`：说明修正原因，尤其标出 teacher 误判、候选缺失、问题含糊或论文上下文不足。

`silver` 是 GPT-6.1 的原始银标，`gold_review` 初始复制银标，供修改式金标。原始数据集标签只用于抽样审计，不要求盲从；发现未标注但确实相关的候选时可以保留并说明。
