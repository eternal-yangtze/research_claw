# ResearchClaw v0.8 · 启动与本地数据

## 推荐入口

Windows 双击根目录 `start-local-web.cmd`，浏览器打开 **http://127.0.0.1:8011**。启动器复用已运行服务；未启动时准备 `infra/compose.yaml` 的数据库服务，再启动生产 Web。普通使用不需要填写 RC 后端地址。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local_web.ps1
# 不打开浏览器，或自选端口/本机运行目录：
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local_web.ps1 -NoBrowser
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local_web.ps1 -Port 8012 -DataDir D:\RCData
```

当前发布形态是本地 Web 源码部署。需要 Python 3.11+、项目 `.venv`、Node.js（构建时）、Docker Desktop 中的 PostgreSQL/Qdrant。另一台电脑独立部署、配置自己的模型和数据后，不依赖开发者电脑开机。本轮验证的是当前机器，不等于免依赖安装包或跨机迁移验收。

## 初次准备与账号

已有本机环境无需重装依赖。新环境按需要安装本项目 extras：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web,durable,pdf,retrieval,agent,research-review]"
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

先将 `.env.example` 复制成 `.env`，填写模型 API 地址、Key、模型标识；确认 `infra/.env` 有自己的数据库密码，再启动。模型需支持 Chat Completions 与 tool calling，模型资源与索引需要另外准备，不能仅凭空数据库健康就声称知识库已就绪。后续可在“模型与运行状态”中保存并检查模型。普通账号使用管理员配置的安装实例模型。

注册只需 **user_id 与密码**，无邀请码。首个账号为本机管理员；后续账号按项目隔离。本机既有用户继续使用自己的密码，不重置。模型密钥不回显，Windows 本地保存使用 DPAPI。

## 配置的统一入口

| 位置 | 用途与优先级 |
| --- | --- |
| 进程环境变量 | 最高优先级，供明确部署覆盖 |
| `.env` | 模型与科研 API 配置；唯一主模板是 `.env.example` |
| `config/runtime/.env.web` | 迁移保留的旧 Web 私密设置，补齐缺失项；不覆盖主配置 |
| `local-data/model-credentials.bin` | Web 保存的本机模型配置，启动器加载后生效 |
| `local-data/server-identity.json` | 启动器生成的本机 Web 身份，不需要手填共享密码 |
| `infra/.env` | Docker Compose 数据库自己的凭据，保留独立生命周期 |
| `config/cpu.env.example` | 可选 CPU/量化推理详细项，按需配置，非第二套必填项 |
| `config/gpu/.env.example` | 可选 SSH GPU 模板；current/next/previous 分别管理实例切换，不能合并成同一套地址 |

旧根目录 `.env.web` 和 GPU 文件已归位，调用方同步更新。Web/harness 的公共模板已并入 `.env.example`。不把 SSH 密码、数据库口令、模型 Key 混为同一种凭据，也不把它们写进文档或截图。

## 使用、历史与 trace

选择科研项目后可访问论文知识库、研究背景与画像、科研资产与历史、运行轨迹。论文上传走领域知识库；长对话/导师观点走私有研究背景，二者不混用。历史会话标为只读回放，防止原始聊天自动外发；继续研究请开启新对话。

运行轨迹侧栏会展示当前会话真实 debug 记录和历史来源；底层运行日志在项目的 `runs/<run_id>/trace.jsonl`。实验另保留编码输出、指标、独立验证与 reviewer 回执，详见本机专用 trace 教程（不发布到 Git）。历史回放不重新收费执行。

## 开发与检查

```powershell
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -B -m pytest tests/api/test_local_workbench.py -q -p no:cacheprovider
```

后端开发可执行 `python -B scripts/serve_backend.py --port 8011`；此入口需要有效 Web 身份配置。前端开发为 `npm.cmd --prefix frontend run dev`，日常使用优先生产同源入口。

就绪检查：http://127.0.0.1:8011/api/v1/ready 。启动错误看 `local-data/server.stderr.log`，HTTP 访问看 `server.stdout.log`。Docker 未启动属于基础设施阶段；模型失败属于供应商连接阶段，二者分别检查。未知计费状态先核对回执，不盲目重试。

## 备份、更新与安全边界

完整备份包括 PostgreSQL/Qdrant volumes、论文与数据集源文件、实验原目录、模型/索引配置及 `local-data`；只复制 local-data 不是完整备份。当前历史索引原位引用源文件，不要移动或删除已索引目录。DPAPI 配置跨 Windows 用户或机器需重新填写密钥。

更新源码不应删除用户数据，不执行 `docker volume prune`。本轮未进行完整备份恢复或升级安装器验证。服务默认监听 127.0.0.1；直接公网发布需要独立的 TLS、会话与部署安全验收。已有 Redis Streams 持久队列为可选部署，本地简化模式使用有界内存队列，进程重启的未知模型调用不会自动重放。

完整系统说明、ABC 实验与人工职责见 [V08_SYSTEM.md](docs/V08_SYSTEM.md)。
