# P0 中间诊断

更新：2026-11-21。

1. `llama-cpp-python>=0.3.16` 没有为当前 Windows/Python 3.12 环境解析到预编译 wheel。`pip` 回退下载 0.3.37 的源码包，随后在 Windows 临时目录因上游深层 Svelte 文件路径失败。虚拟环境未安装该包，P0 不继续进行本地 C++ 编译。
2. 改用固定的 llama.cpp 官方 Windows CPU 发行包 `b12602`。最初选择 `llama-cli.exe`，发现它默认启用交互 UI，并在 JSON grammar 生效前追加会话模板 token；sampler 报错但进程仍可能返回 0。
3. 最终使用同一发行包的 `llama-completion.exe`，显式 `-no-cnv`，由 ResearchClaw 构造 Qwen chat tokens。adapter 同时检查退出码和 sampler error 文本。
4. 首个自由字符串 schema 允许 0.5B 模型在 `intent` 中生成长解释并耗尽输出预算。最终 schema 将 intent 收紧为预定义枚举，并限制 queries 为 2–3 项；这是业务协议约束，不是从输出中注入正确答案。
5. 首个正式成功前的失败运行不计入最终三次重复统计。最终统计只读取 `real-probe-1.json` 至 `real-probe-3.json`。

以上诊断说明 P0 的运行时兼容与结构化输出约束来自实际失败，不代表 `llama-cli` 或自由 schema 已经通过。
