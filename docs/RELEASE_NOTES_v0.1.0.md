# Weft v0.1.0 Release Notes

## Highlights

- **One lightweight C++20 inference engine** (`weft`) with CPU, Apple Metal and CUDA backends, GGUF and HuggingFace AWQ/GPTQ support, and no Python/PyTorch/ONNX runtime dependency.
- **Three-tier heterogeneous KV (`Q8_0 + Tiered + HiRadix`)** losslessly paging block=16 KV pages across VRAM, host RAM and NVMe, with persistent cross-session prefix reuse.
- **Agent-ready serving** on OpenAI Chat (`/v1/chat/completions`), Anthropic Messages (`/v1/messages`) and OpenAI Responses (`/v1/responses`), with continuous batching, Chunked Prefill, Thinking-Aware KV, Shadow Prefill, optional lossless `--speculative ngram`, and unified `enable_thinking` / `reasoning_effort` controls.
- **Context-First joint planner** budgeting VRAM + RAM + NVMe together, supporting Dense layered offload, GGUF MoE dynamic hot experts, optional standard YaRN extension, and transparent `adjustments` receipts.
- **Weft Studio** (Tauri v2 + React) plus the embedded single-file Web UI: local profiles, workspace tools, audited shell execution, snapshots/revert and secure local storage (`0700` directories, `0600` SQLite files, `qa-harness` off by default).

## Measured results — NVIDIA GeForce RTX 3090 (24 GB)

All numbers below are measured with the repository build; no estimates are included.

| Workload | Configuration | Result |
|---|---|---|
| `Qwen3-8B-Q4_K_M` | Full GPU, `Q8_0` KV, 32K–40K context | **103.5–107 tok/s** single-stream; **~196 tok/s** on repetitive code refactors with `--speculative ngram`; 64K YaRN passes an **41,618-token** needle-in-a-haystack test with an exact hit |
| `Qwen3-8B-Q4_K_M` tiered KV / HiRadix | 8 GB VRAM budget, 6 sessions × 4.1K context | Tier-0 hit **0.06 s**; RAM refill **0.62 s** (vs **5.77 s** cold recompute, **9.3×**); NVMe refill **1.29 s** (**4.5×**); `temperature=0` output byte-identical to full VRAM |
| `Qwen3-30B-A3B-Q4_K_M` two-round agent prompt | 24 GB GPU, 40K context, ~33K-token system prompt + tools | Round 1 cold prefill TTFT **117.97 s** → round 2 reused **32,944 tokens** via HiRadix, TTFT **1.65 s** (**71.7×** speedup) |
| `Qwen3-30B-A3B-Q4_K_M` Context-First hybrid | 12 GB VRAM budget | **16K** active Q8_0 context and **2,304 / 6,144** hot experts allocated automatically |

## Install & verification

Download the archive for your platform from the release assets:

- `weft-v0.1.0-macos-arm64.tar.gz` — standalone engine for Apple Silicon (Metal)
- `weft-v0.1.0-linux-x86_64.tar.gz` — standalone engine for Linux x86_64 (CPU)
- `Weft-Studio_0.1.0_aarch64.dmg` / `Weft-Studio_0.1.0_aarch64.app.zip` — macOS Apple Silicon desktop app
- `Weft-Studio_0.1.0_amd64.AppImage` / `Weft-Studio_0.1.0_amd64.deb` — Linux desktop packages
- `SHA256SUMS.txt` — checksums for every release asset

Verify the engine archive:

```bash
sha256sum -c SHA256SUMS.txt
tar -xzf weft-v0.1.0-linux-x86_64.tar.gz
./weft --version          # weft 0.1.0
./weft serve --help
```

The server reports its version in `GET /health`:

```bash
curl -s http://localhost:8080/health | jq .version   # "0.1.0"
```

Build from source (CMake 3.22+, C++20 compiler, zlib; optional CUDA 11.8+ / Apple Metal) with `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure`. See [README.md](../README.md) for full build, `weft serve` and agent connection instructions.

## Known boundaries & roadmap

- **Platforms validated in this release:** macOS Apple Silicon (Metal) and Linux x86_64 (CUDA 11.8 / CPU). Windows native packaging is not yet part of the release artifacts.
- **Model coverage:** GGUF and HuggingFace AWQ/GPTQ checkpoints for Qwen2.5/Qwen3 families, Llama 3, Mistral and Mixtral; DeepSeek MLA and next-generation hybrid linear attention models are future work.
- **Roadmap:** `v0.1.1` adds adaptive thinking-budget handling to automatically close `</think>` when a small explicit output cap is reached; `v0.2.0` targets next-generation hybrid linear attention and Split-GGUF architecture support.
- **License:** Apache-2.0.

---

# Weft v0.1.0 发行说明（中文）

## 亮点

- **轻量 C++20 推理引擎**（`weft`）：支持 CPU、Apple Metal 与 CUDA 后端，支持 GGUF 与 HuggingFace AWQ/GPTQ 模型，运行时不依赖 Python、PyTorch 或 ONNX。
- **三级异构 KV（`Q8_0 + Tiered + HiRadix`）**：Block=16 KV 页在显存、主机内存与 NVMe 之间无损换页，支持跨会话、跨层级的持久化前缀复用。
- **面向 Agent 的三协议服务**：原生支持 OpenAI Chat（`/v1/chat/completions`）、Anthropic Messages（`/v1/messages`）与 OpenAI Responses（`/v1/responses`），内置连续批处理、Chunked Prefill、Thinking-Aware KV、Shadow Prefill、可选无损 `--speculative ngram` 以及统一的 `enable_thinking` / `reasoning_effort` 控制。
- **Context-First 联合规划器**：统一预算显存 + 内存 + NVMe，支持 Dense 分层卸载、GGUF MoE 动态热专家、可选标准 YaRN 扩展，并返回透明 `adjustments` 回执。
- **Weft Studio**（Tauri v2 + React）与嵌入式单文件 Web UI：本地服务配置、工作区工具、受审计 Shell 执行、快照/回滚与安全本地存储（目录 `0700`、SQLite 文件 `0600`、`qa-harness` 默认关闭）。

## 实测数据 — NVIDIA GeForce RTX 3090 (24 GB)

以下数字全部来自本仓库构建版本的真机实测，不含估算值。

| 场景 | 配置 | 结果 |
|---|---|---|
| `Qwen3-8B-Q4_K_M` | 全 GPU，`Q8_0` KV，32K–40K 上下文 | 单流 **103.5–107 tok/s**；高重复代码重构开启 `--speculative ngram` 可达 **~196 tok/s**；64K YaRN 在 **41,618 tokens** 大海捞针测试中准确命中 |
| `Qwen3-8B-Q4_K_M` 分层 KV / HiRadix | 8 GB 显存预算，6 会话 × 4.1K 上下文 | Tier-0 命中 **0.06 s**；RAM 回填 **0.62 s**（对比冷重算 **5.77 s**，加速 **9.3×**）；NVMe 回填 **1.29 s**（加速 **4.5×**）；`temperature=0` 输出与全显存逐字节一致 |
| `Qwen3-30B-A3B-Q4_K_M` 两轮 Agent 提示 | 24 GB GPU，40K 上下文，约 33K tokens 系统提示词 + 工具 | 第 1 轮冷 Prefill TTFT **117.97 s** → 第 2 轮经 HiRadix 命中 **32,944 tokens**，TTFT 降至 **1.65 s**（加速 **71.7×**） |
| `Qwen3-30B-A3B-Q4_K_M` Context-First 混合 | 12 GB 显存预算 | 自动分配 **16K** Q8_0 活跃上下文与 **2,304 / 6,144** 个热专家 |

## 安装与校验

从发行附件下载对应平台压缩包：

- `weft-v0.1.0-macos-arm64.tar.gz` — Apple Silicon 独立引擎（Metal）
- `weft-v0.1.0-linux-x86_64.tar.gz` — Linux x86_64 独立引擎（CPU）
- `Weft-Studio_0.1.0_aarch64.dmg` / `Weft-Studio_0.1.0_aarch64.app.zip` — macOS Apple Silicon 桌面端
- `Weft-Studio_0.1.0_amd64.AppImage` / `Weft-Studio_0.1.0_amd64.deb` — Linux 桌面安装包
- `SHA256SUMS.txt` — 所有发行附件的 SHA-256 校验和

校验并运行：

```bash
sha256sum -c SHA256SUMS.txt
tar -xzf weft-v0.1.0-linux-x86_64.tar.gz
./weft --version          # weft 0.1.0
./weft serve --help
```

服务端版本可通过 `GET /health` 查看：

```bash
curl -s http://localhost:8080/health | jq .version   # "0.1.0"
```

从源码编译（CMake 3.22+、C++20 编译器、zlib；可选 CUDA 11.8+ / Apple Metal）：`cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure`。完整编译、`weft serve` 与外部 Agent 接入说明见 [README_ZH.md](../README_ZH.md)。

## 已知边界与 Roadmap

- **本版验证平台：** macOS Apple Silicon（Metal）与 Linux x86_64（CUDA 11.8 / CPU）。Windows 原生安装包暂未纳入本轮发行产物。
- **模型覆盖：** 支持 Qwen2.5/Qwen3 系列、Llama 3、Mistral、Mixtral 的 GGUF 与 HuggingFace AWQ/GPTQ 模型；DeepSeek MLA 与新一代混合线性注意力模型属于后续工作。
- **Roadmap：** `v0.1.1` 增加自适应思考预算，在显式输出上限过小时自动闭合 `</think>`；`v0.2.0` 支持新一代混合线性注意力与 Split-GGUF 架构。
- **开源协议：** Apache-2.0。
