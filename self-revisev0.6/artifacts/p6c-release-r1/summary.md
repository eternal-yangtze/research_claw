# P6-C 可运行发布结果

前端生产构建通过，并保持 v0.4 科研工作台的信息架构；新增当前 inference profile 和启用模型后端数量的状态展示。v0.6 提供 CPU 默认、API 增强和 GPU 可选三套部署模板。

首轮真实浏览器 canary 发现检索仍继承 `gpu_ssh`，到期 GPU 使检索返回零来源。修正为 `local_cpu` 后，新 run 在 42.545 秒完成并返回 6 条来源，回答引用两篇真实论文；注册、登录、健康检查、chat admission、治理网关调用和回答持久化均成功。

发布修正将 Web 默认 neural backend 明确设为 `local_cpu`；GPU 只在 `gpu_optional` 配置中显式启用。修正后的推理、治理、后端分离与聊天表面测试 33/33 通过。固定检索基准、CPU 小模型推理、服务治理和 Web 链路指标已集中写入《ResearchClaw0.6主线指标总表》，完整操作顺序写入《ResearchClaw0.6启动与完整演示》。
