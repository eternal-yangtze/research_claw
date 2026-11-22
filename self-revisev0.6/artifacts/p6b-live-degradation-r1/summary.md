# P6-B 真实服务退化与重启恢复

本轮使用现有真实 PostgreSQL、Qdrant 和 Redis，独立端口启动 uvicorn Web backend，profile 为 `cpu_default`。健康接口正确显示 profile，并将已配置的 `external_api` 标记为 `enabled_by_profile=false`。

真实登录和聊天 admission 成功，run 从 queued/started 进入 model.started，随后在 provider 调用前由网关拒绝。私有日志记录 `backend_not_enabled; plan=persist_evidence_packet,resume_when_backend_available`；公共 run 和 SSE 只返回通用失败，避免泄露内部 backend 配置。run 有界落为 `failed`，没有付费调用或自动重放。

进程停止后，使用同一 workspace 和 profile 重启；重新登录可按原 run ID 读取相同 session、owner 和 failed 状态，证明 PostgreSQL authority/checkpoint 和 Web 恢复边界有效。health 的 backend 状态在重启后仍为 active=0、waiting=0，容量没有泄漏。

最终结果 SHA256 为 `07977e6a1fa07fd8abc9780a45a8febe7e5481163c5d5951f5a794bca6798bdf`。P6-B 审计六项全通过；治理和后端分离专项测试 7/7 通过。

当前上线裁决保持不变：CPU MiniLM 可作为 opt-in reranker；Qwen GGUF/llama.cpp 推理服务可部署但只开放已验证的受限接口；P2/P3 Qwen 主链、P4T/P4T-R2 训练头和未训练的 P4G 不得晋升。
