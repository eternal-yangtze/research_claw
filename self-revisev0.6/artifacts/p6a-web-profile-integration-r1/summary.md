# P6-A Web profile 接入结果

Web `create_app` 已接入 P5 inference gateway。默认兼容 profile 为 `api_enhanced`，可通过 `RESEARCHCLAW_INFERENCE_PROFILE` 显式选择；`/api/v1/health` 返回当前 profile，以及每个 backend 的 circuit、active、waiting、并发和队列容量。Web research run 的 ModelPort 由 `GovernedModelPort` 包装，每次调用经过容量、deadline 和 circuit 检查，并把 trace 写入最多 200 条的内存环形记录；包装层不改变 provider 自身重试语义，也不执行跨 backend 重放。

`CPU_DEFAULT` 下请求外部综合会明确失败并携带 `persist_evidence_packet/resume_when_backend_available` 计划，不会偷偷调用本地 Qwen。`API_ENHANCED` fixture 调用成功并产生 success trace。

首次测试因沙箱无权访问用户 Temp 目录产生 19 个 setup error，不是断言失败。使用工作区 `--basetemp` 后，inference、后端分离和 chat surface 共 33/33 通过；覆盖登录隔离、SSE、会话、上传/入库确认、下载、历史压缩和现有模型调用。P6-A 通过。

P6 尚未完成的真实演练为：启动实际 Web 服务，验证 API 断连/超时后的 SSE 终止与持久状态、客户端取消、进程重启恢复，以及无 GPU 环境下 `gpu_optional` 的拔除退化。完成后才能生成最终 release manifest。
