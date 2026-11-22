# A14 / Joint Coding Agent 交接草案

状态：未冻结；等待导师确认 epsilon、查询负载、数据集和输出语义。不得据此声称实验完成。

## 目标

实现单条静态时间序列上的误差有界压缩与查询 benchmark。第一版采用候选合同 `max_t |x_t-x_hat_t| <= epsilon`，比较原始扫描、完整解码、max-error PLA、NeaTS 和 Plato 兼容误差摘要，优化和报告端到端查询时间，不以认证率代替性能。

## 模块边界

```text
a14_joint/
  contracts.py       # Frozen config/result schemas and numerical contract
  datasets.py        # Immutable input loading, dtype/NaN/timestamp policy
  compressors/       # Raw, PLA, NeaTS adapters; no query logic
  summaries/         # Plato-compatible segment error measures
  queries/           # Raw, full-decode, summary/certificate engines
  correctness.py     # Reconstruction and answer-contract oracle
  benchmark.py       # Warm/cold runs, repeats, resource measurements
  cli.py             # prepare/run/verify/report; no hidden defaults
tests/a14_joint/
configs/a14_joint/
artifacts/a14_joint/<run_id>/
```

## 候选接口

```python
class Compressor(Protocol):
    def fit(self, values: NDArray, epsilon: float) -> CompressedSeries: ...
    def reconstruct(self, compressed: CompressedSeries) -> NDArray: ...
    def random_access(self, compressed: CompressedSeries, start: int, stop: int) -> NDArray: ...

class QueryEngine(Protocol):
    def prepare(self, compressed: CompressedSeries) -> QueryIndex: ...
    def execute(self, index: QueryIndex, query: QuerySpec) -> QueryResult: ...
```

`QueryResult` 必须包含 `answer`、`lower_bound`、`upper_bound`、`exact`、`fallback`、`bytes_read`、`decoded_points` 和分阶段耗时。无法证明时必须回退或返回有界近似，不能静默输出无保证答案。

## 输出 schema

每个原子运行写 JSONL：`run_id/dataset_hash/method/query/epsilon/seed/repetition/cache_state/build_seconds/index_bytes/compressed_bytes/query_seconds/bytes_read/decoded_points/peak_rss/answer/oracle_answer/answer_error/guarantee_passed/fallback/status/error`。汇总必须从原始 JSONL 重算，禁止手写性能表。

## 依赖顺序（最多 8 项）

1. 冻结 Pydantic 配置、结果 schema 和数值/并列/NaN 合同。
2. 实现数据 loader、哈希、不可变划分和原始扫描 oracle。
3. 实现 raw 与 full-decode 强基线及正确性测试。
4. 实现 max-error PLA adapter，逐点验证 `L-infinity`。
5. 接入或复现 NeaTS；若论文/代码许可不清，先做 adapter stub 并明确阻断，不自行改名替代。
6. 实现 Plato 兼容分段误差摘要和 SUM/MEAN/线性加权误差传播测试。
7. 实现冷热缓存 benchmark、读取/解码/内存测量和失败留档。
8. 运行冻结矩阵、生成机器可重算报告；不自动写“优于”或“创新”结论。

## 验收门槛

- 所有压缩方法逐点误差合同 100% 通过；反例测试能让错误实现失败。
- 原始和 full-decode 基线答案一致；有界近似答案必须落在报告区间。
- 相同数据、线程、缓存和查询合同；无选择性删除慢样本。
- 至少报告 P50/P95、读取字节、解码点数、峰值内存和额外索引空间。
- 任何性能主张至少跨三个数据集和 epsilon 网格稳定；否则只报告观察，不写主张。

## 人工阻断项

导师尚需确认：查询集合、epsilon 是否绝对或归一化、精确回退或近似区间、数据集、静态 P0 成功阈值。以上未冻结前，只允许搭建测试骨架，不允许跑最终实验矩阵。

