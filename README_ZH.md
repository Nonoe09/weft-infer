# weft-infer

[English](README.md) | [简体中文](README_ZH.md)

**面向本地与远端 LLM 工作站、轻量且零重依赖的 C++20 推理引擎与桌面工作台。**
`weft-infer` 把消费级硬件——24 GB 独立显卡、Apple Silicon 统一内存、主机内存与 NVMe SSD——变成可用于编码 Agent 和 OpenAI 兼容客户端的实用推理底座。它以单个 `weft` 二进制交付，内置原生三协议 HTTP/SSE 服务、嵌入式单文件 Web UI，以及基于 Tauri v2 的 **Weft Studio** 桌面端（服务配置、工作区与受审计的编码 Agent）。

采用 [Apache-2.0](LICENSE) 协议开源。当前版本 `0.3.0`。

---

## 架构总览

```text
+-----------------------------------------------------------------------------------+
|  Agent 与 OpenAI 兼容客户端                                                        |
|  Claude Code /v1/messages    Codex CLI /v1/responses    Cursor/Cline/WorkBuddy   |
|                                                          /v1/chat/completions     |
+----------------------------------------+------------------------------------------+
                                         | HTTP / SSE，API Key 鉴权
+----------------------------------------v------------------------------------------+
|  weft serve（单个 C++20 二进制）                                                   |
|                                                                                   |
|  1. 协议适配层：OpenAI Chat/Completions、Anthropic Messages、Responses            |
|     SSE 流式、工具调用、思考模式控制、usage 与保真度回执                            |
|                                                                                   |
|  2. 并发与前缀层：Continuous Batching、Chunked Prefill、                          |
|     Thinking-Aware KV、Delay Hit、HiRadix 前缀缓存、可选 n-gram 自投机              |
|                                                                                   |
|  3. 三级异构 KV：[VRAM Q8_0 block=16] <-> [Host RAM] <-> [NVMe SSD]               |
|                                                                                   |
|  4. Context-First 联合规划器：VRAM+RAM+NVMe 统一预算、Dense 分层卸载、             |
|     GGUF MoE 动态热专家、可选标准 YaRN、透明的 adjustments 回执                     |
+----------------------------------------+------------------------------------------+
                                         | CUDA / Metal / CPU 执行会话
+----------------------------------------v------------------------------------------+
|  后端：CUDA (sm 75/80/86/89)  |  Apple Metal  |  CPU (NEON/AVX2/AVX-512)          |
|  Weft Studio (Tauri v2 + React)   |  嵌入式单文件 Web UI（gzip <= 280 KiB）        |
+-----------------------------------------------------------------------------------+
```

`core/` 为纯 C++20 实现，不依赖平台或 GPU 头文件；`pal/` 隔离操作系统设施；`backends/` 提供 CPU、Metal 与 CUDA 执行会话。运行时不依赖 Python、PyTorch 或 ONNX。

---

## 核心技术亮点

### 三级异构 KV 栈（`Q8_0 + Tiered + HiRadix`）

- **Block=16 KV 页**与原生 `Q8_0` KV 缓存（`--kv-type q8_0`），KV 占用相比 FP16 减半。
- **三级无损换页**（`--kv-tiered`）：热 KV 块驻留显存，冷块按需换页至主机内存与 NVMe（`--kv-cache-dir`、`--ram-kv-budget`、`--kv-tier0-blocks`），无需重算提示词。
- **CUDA 上的 HiRadix 前缀缓存**：完整块进入使用全局块编号的 Radix 前缀树，可跨会话、跨存储层级恢复；共享的系统提示词与仓库上下文在 Agent 多轮与工具等待之间持续复用。
- 测试验证：分层 KV 路径下 `temperature=0` 的贪心输出与全显存基线逐字节一致。

### 面向多 Agent 的并发与思考优化

- **连续批处理 + Chunked Prefill**（`--max-concurrency`、`--prefill-chunk`）：4–16 路并发持续运行，长提示词预填充不会冻结活跃流；通过 `X-Weft-Priority` 支持 interactive / agent / background 优先级。
- **在途前缀去重（`Delay Hit`）**：新请求可短暂等待正在执行的同前缀预填充，避免重复计算。
- **Thinking-Aware KV 与 Shadow Prefill**：针对输出长 `<think>` 思考链的模型，仅推理块不驻留 Radix 缓存，同时为下一轮预填充思考结束后的可见历史。
- **可选无损 n-gram 自投机**（`--speculative ngram`）：加速高重复代码与结构化编辑；每个请求返回保真度回执（`exact` 或投机细节）。
- **全协议统一思考控制**：OpenAI Chat、Anthropic Messages、Responses 均支持请求级 `enable_thinking`、`thinking`、`reasoning_effort` 与 `chat_template_kwargs`，并支持加载期 `--thinking auto|on|off`（同时暴露在 `/v1/models/load` 与 Weft Studio 加载面板）。省略 `max_tokens` 时默认最多生成 4096 tokens；若显式极小上限截断在 `<think>` 内，也会以可见正文兜底，避免空白回复。

### 上下文优先联合规划器（Context-First Planner）

- 规划器统一预算 **VRAM + 主机内存 + NVMe**，再决定模型可获得的上下文长度、GPU 层数与专家槽位数量。
- Dense 模型自动进行 GGUF 分层卸载；稀疏 MoE GGUF 模型保留注意力层常驻，并按预算放置可配置的**动态热专家**，冷专家从主机内存流式读取。
- 规划器优先预留活跃上下文下限（例如 12 GB 预算下为 Qwen3-30B-A3B 保留 16K Q8_0 活跃上下文），而不是先用权重填满显存、只给 KV 留下极小窗口。
- 可选标准 **YaRN** 超原生上下文扩展（`--allow-extended-context --rope-scaling yarn`）；触及模型原生 RoPE 上限时明确夹紧并记录原因。
- 每次加载决策都返回透明回执：包含生效值与 `adjustments`（`field`、`requested`、`effective`、`reason_code`、`detail`）；`/health` 与 `/v1/system/telemetry` 暴露同一状态。

### 原生三协议与远端工作站闭环

- 单个服务同时提供 `/v1/chat/completions`、`/v1/messages`、`/v1/responses`（以及 `/v1/completions`、`/v1/models`、`/v1/tokenize`、`/v1/models/local`、`/v1/models/load`、`/v1/models/unload`、`/v1/system/telemetry`、`/v1/system/recommend` 与集群/下载接口）。
- API Key 鉴权（`--api-key`、`--api-key-file` 或环境变量 `WEFT_API_KEY`）通过常量时间比较保护 `/v1/*`，支持 `Authorization: Bearer` 与 `x-api-key`。
- **远端安全模型库**：`/v1/models/download` 仅接受镜像白名单（`hf`、`hf-mirror`、`modelscope`），校验仓库/文件路径，使用 `.part` 在失败与服务重启后持久化断点续传，前端对镜像/传输错误分类做中英本地化提示。
- `weft serve` 将单文件控制台嵌入二进制（运行时不依赖 Node.js 或 CDN），提供模型加载、遥测、集群拓扑、下载与推荐视图。

---

## RTX 3090 (24 GB) 实测基准

以下全部数字均来自本仓库构建版本在 **NVIDIA GeForce RTX 3090 (24 GB)** 上的真实测量，不含任何估算或插值；每行均标注测试配置。

| 模型 / 场景 | 配置 | 实测结果 |
|---|---|---|
| `Qwen3-8B-Q4_K_M` | 全 GPU，`Q8_0` KV，32K–40K 上下文 | 单流解码 **103.5–107 tok/s**；高重复代码重构场景开启 `--speculative ngram` 可达 **~196 tok/s**；64K YaRN 扩展在 **41,618 tokens** 大海捞针测试中准确命中 |
| `Qwen3-8B-Q4_K_M`（`Q8_0 + Tiered + HiRadix`） | 8 GB 显存预算，6 会话 × 4.1K 上下文 | Tier-0 前缀命中 **0.06 s**；RAM 回填 **0.62 s**，对比无 Radix 冷重算 **5.77 s** 加速 **9.3×**；NVMe 回填 **1.29 s**（加速 **4.5×**）；`temperature=0` 输出与全显存基线逐字节一致 |
| `Qwen3-30B-A3B-Q4_K_M` 两轮 Agent 对话 | 24 GB GPU，40K 上下文，约 33K tokens 系统提示词 + 工具定义 | 第 1 轮冷 Prefill TTFT **117.97 s**；第 2 轮经 HiRadix 命中 **32,944 tokens**，TTFT 降至 **1.65 s**（TTFT 加速 **71.7×**） |
| `Qwen3-30B-A3B-Q4_K_M` Context-First 混合 | 12 GB 显存预算 | 规划器自动分配 **16K** Q8_0 活跃上下文与 **2,304 / 6,144** 个热专家，其余专家从主机内存流式读取 |

> 说明：以上测量使用本仓库的 Qwen3-8B 与 Qwen3-30B-A3B GGUF 模型，在注明处启用 `--kv-type q8_0`；分层 KV 对比使用同一贪心提示词，分别跑全显存、显存/RAM 与显存/NVMe 路径。

### 双 RTX 4090 (24 GB × 2) 多卡与 `v0.3.0` 实测基准

以下结果来自 **NVIDIA GeForce RTX 4090 (24 GB)** 实机测得（双卡跨 NUMA 节点通过 `CrossDeviceLink` 启动期 4 KB 哨兵校验并运行于 **`PinnedStaging`** PCIe 链路）：

| 模型 / 场景 | 配置 | 实测结果 |
|---|---|---|
| `Qwen3.5-4B-Q4_K_M`（3:1 混合，39K） | `--gpus 0 --kv-type q8_0 --suite single`（`head_dim=256` Split-K + GDN） | **`178.8`** @ 632 / **`167.6`** @ 4.9K / **`135.9`** @ 19.6K / **`109.5 tok/s`** @ 39.2K（相对 `29.6` **提速 3.70×**） |
| `Qwen3.5-4B-Q4_K_M`（`agent-think-branch`） | `--clients 4 --agent-prefix-tokens 16384 --agent-turns 3 --kv-type q8_0` | Turn 2/3 **`99.1%–99.2%`** 命中（`19,264–19,424` tok），TTFT **26.6×–27.1×**（`2.5 s` vs `67.5 s`），**`95.4 agg tok/s`**（**20.6×**），**12/12 `sha256` 全一致** |
| `Qwen3-30B-A3B-Q4_K_M`（4K 单流） | `--gpus 0` 全显存（`q8_0`，5 核 Fused MoE + CUDA Graph + `float4` 路由核） | **`212.6–218.9 tok/s`** @ 618 tok / **`190.3–195.6 tok/s`** @ 2,392 tok（相对 `v0.2.0` `55.8 tok/s` **提速 3.9×**） |
| `Qwen3-30B-A3B-Q4_K_M`（单卡 24G 32K） | `--gpus 0 --kv-type q4_0 --max-seq-len 32768`（全显存，`cold_experts=0`） | **`207.1 tok/s`** @ 618 / **`94.7 tok/s`** @ 19K / **`69.6 tok/s`** @ 31.7K |
| `Qwen3-30B-A3B-Q4_K_M`（双卡 32K） | `--gpus 0,1 --kv-type k8v4 --max-seq-len 32768`（Split-K + GQA Prefill） | **`197.9`** @ 618 / **`89.6`** @ 19K（**10.4×**）/ **`65.4 tok/s`** @ 31.7K（**12.2×**，TTFT **4.4×**） |
| `Qwen3-30B-A3B-Q4_K_M`（4 路并发） | `--suite concurrent --clients 4`（双卡 `q8_0` / 单卡 24G `q4_0`） | **`207.9 agg tok/s`**（相对 `91.1` **2.28×**，`tpot_p95=12.6 ms`）/ **`205.2 agg tok/s`**（`tpot_p95=13.0 ms`） |
| `Qwen3-30B-A3B-Q4_K_M`（14G 混合） | `--gpus 0,1 --tensor-split 10,12 --vram-budget 14G --kv-type k8v4` | **`33.0–40.3 tok/s`**，5 轮 Agent 经 HiRadix 实现 **`3.5×–12.5×`** TTFT 加速 |
| `Qwen3-8B-Q4_K_M`（4K / 32K） | `--gpus 0` / `--gpus 0,1`（`q8_0` / `k8v4` / `q4_0`） | 单卡 **`131.0 tok/s`** / 双卡 **`125.9 tok/s`**；32K `121.2` / `114.2` / `109.2 tok/s` |

---

## 快速上手

### 环境要求

- CMake **3.22+**（macOS 无 CMake 时可用 `python3 scripts/build_m4b.py`）、C++20 编译器（Clang 15+ 或 GCC 11+）及 zlib 开发头文件。
- 可选：NVIDIA GPU 需要 **CUDA 11.8+**；macOS 使用 **Apple Metal**。
- 可选：重建 Web UI 或 Weft Studio 需要 **Node.js 22+**；构建 Weft Studio 需要 **Rust 1.77+** 与 Tauri v2 工具链。
- 使用服务端模型下载时，服务器需安装 `curl`。

### 从源码编译

**macOS（Apple Silicon / Metal）：**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DUDF_ENABLE_METAL=ON -DUDF_ENABLE_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/weft --version          # weft 0.3.0
```

macOS 主机没有 CMake 时，可使用等价编译参数的脚本：

```bash
python3 scripts/build_m4b.py -j 8
```

**Linux（NVIDIA CUDA）：**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DUDF_ENABLE_CUDA=ON -DUDF_ENABLE_METAL=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/weft --version
```

可用 `-DCMAKE_CUDA_ARCHITECTURES=86`（或目标显卡的 SM）缩短编译时间；默认架构列表为 `75;80;86;89`。已验证工具链为 CUDA 11.8 + GCC 11。

**Linux（纯 CPU）：**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DUDF_ENABLE_CUDA=OFF -DUDF_ENABLE_METAL=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 启动 `weft serve`

```bash
printf '%s\n' '<YOUR_API_KEY>' > ./weft.key
chmod 600 ./weft.key

./build/weft serve \
  --model /path/to/models/Qwen3-8B-Q4_K_M.gguf \
  --models-dir /path/to/models \
  --host 0.0.0.0 --port 8080 \
  --api-key-file ./weft.key \
  --kv-type q8_0 \
  --thinking auto \
  --speculative off
```

浏览器打开 `http://localhost:8080/` 使用内置控制台，或校验服务：

```bash
curl -s http://localhost:8080/health | jq '{status, version, model, max_seq_len, kv_quant}'
# {"status":"ok","version":"0.3.0", ...}
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--api-key-file <path>` | 从文件首个非空行读取 API Key；亦支持 `--api-key <key>` 或环境变量 `WEFT_API_KEY`。`/v1/*` 需 Bearer 或 `x-api-key`。 |
| `--models-dir <dir>` | 允许模型扫描与 `/v1/models/load` 使用的模型根目录。 |
| `--kv-type auto\|fp16\|q8_0\|k8v4\|q4_0` | KV 缓存精度：`q8_0`（较 FP16 省 50%）、非对称 `k8v4`（较 `q8_0` 再省 22.5%）、Hadamard 旋转 `q4_0`（较 `q8_0` 再省 45%）。 |
| `--thinking auto\|on\|off` | 推理模型默认思考模式；请求级设置始终优先。 |
| `--max-thinking-tokens <n>` | 思考 token 预算上限，超出后自动闭合 `</think>`（`0` 表示不限制）；三协议均支持请求级覆盖。 |
| `--speculative off\|auto\|ngram` | 可选自投机；`ngram` 为针对重复文本/代码的无损草稿模式。 |
| `--kv-tiered` | 启用三级异构 KV（显存 + 主机内存 + NVMe），CUDA 上同时启用 HiRadix。 |
| `--ram-kv-budget <size>` | 分层模式的主机内存 KV 预算（例如 `8G`）。 |
| `--kv-cache-dir <path>` | Tier-2 冷 KV 块的 NVMe/SSD 缓存目录。 |
| `--kv-tier0-blocks <n>` | Tier-0 显存 KV 块上限。 |
| `--max-concurrency <n>` | 并发序列槽位，范围 1–16。 |
| `--max-seq-len <n>` | 请求的上下文窗口；省略时根据可用内存自动规划。 |
| `--allow-extended-context --rope-scaling yarn` | 通过标准 YaRN 将上下文扩展到模型原生 RoPE 上限之外。 |
| `--vram-budget <size>` | 显存/统一内存硬上限（多卡时为所选 GPU 的聚合总预算，例如 `14G` 或 `8192MiB`）。 |
| `--gpus <auto\|0,1\|0>` | 选择 CUDA GPU（`auto` 自动剔除 `< sm_75` 或可用显存 `< 2 GiB` 的亮机卡；支持逗号分隔显式卡号）。 |
| `--tensor-split <w...>` | 与 `--gpus` 对应的正数切分权重（例如 `10,12`）。 |
| `--disable-p2p` | 强制走 `PinnedStaging` 主机内存转发链路（等价于 `WEFT_DISABLE_P2P=1`）。 |
| `--backend auto\|cpu\|metal\|cuda` | 指定或自动选择执行后端。 |

若 `--host` 绑定到非回环地址却未配置 API Key，`weft serve` 会打印警告，此时所有 `/v1/*` 接口对能访问该端口的任何人开放——共享网络下务必设置 `--api-key-file`（或 `WEFT_API_KEY`）。

---

## 接入外部 Agent

三个协议入口共享同一个已加载模型、调度器、KV 存储层级与 API Key 校验。可用 `GET /v1/models` 获取服务模型 ID（GGUF 默认使用文件名，除非指定 `--served-model-name`）。

### Claude Code（`/v1/messages`）

```bash
export ANTHROPIC_BASE_URL=http://localhost:8080
export ANTHROPIC_AUTH_TOKEN=<YOUR_API_KEY>
claude --model Qwen3-8B-Q4_K_M.gguf
```

连接远端工作站时使用 `ANTHROPIC_BASE_URL=http://<SERVER_IP>:8080`。

### Codex CLI（`/v1/responses`）

```toml
# ~/.codex/config.toml
model = "Qwen3-8B-Q4_K_M.gguf"
model_provider = "weft"

[model_providers.weft]
name = "Weft"
base_url = "http://localhost:8080/v1"
env_key = "WEFT_API_KEY"
wire_api = "responses"
```

```bash
export WEFT_API_KEY=<YOUR_API_KEY>
codex
```

### Cursor / Cline / WorkBuddy（`/v1/chat/completions`）

在客户端选择 OpenAI 兼容服务并配置：

```text
Base URL:  http://localhost:8080/v1     （远端：http://<SERVER_IP>:8080/v1）
API Key:   <YOUR_API_KEY>
Model:     GET /v1/models 返回的 id（例如 Qwen3-8B-Q4_K_M.gguf）
```

工具 Schema 在 OpenAI、Anthropic 与 Responses 之间做一致的规范化；流式响应按协议输出 `reasoning_content`、`content`、`tool_calls` 与 usage 字段。对推理模型，客户端可发送 `enable_thinking: false`、`thinking: {"type":"disabled"}` 或 `reasoning_effort: "none"`，按请求关闭思考链。

---

### Docker（Linux CUDA）与 `weft bench`

```bash
# 运行官方多阶段 CUDA 镜像（sm_75;80;86;89;90）
docker run --gpus all -p 8080:8080 \
  -v /path/to/models:/models -v /path/to/cache:/cache \
  ghcr.io/nonoe09/weft:cuda

# 标准化压测套件（single / agent / concurrent）与自动回归门禁
./build/weft bench --model /path/to/models/Qwen3-30B-A3B-Q4_K_M.gguf \
  --gpus 0 --kv-type q8_0 --max-seq-len 4096 \
  --suite all --output baseline.json
./build/weft bench --model /path/to/models/Qwen3-30B-A3B-Q4_K_M.gguf \
  --gpus 0 --kv-type q8_0 --max-seq-len 4096 \
  --suite all --compare baseline.json --require-exact-hash
```

---

## Weft Studio 桌面端

**Weft Studio** 使用 Tauri v2 + Rust 封装同一份 `web/dist/index.html` 控制台，并补充桌面能力：本地 SQLite 服务配置、工作区绑定、附件处理、带快照/回滚的受审计编码 Agent、权限模式，以及 MCP/媒体集成。

**macOS 与 Linux 版 Weft Studio 已内置 `weft` 引擎 Sidecar，开箱即用。** 切换到「本机 Weft」会自动或一键启动回环引擎（仅绑定 `127.0.0.1`），若该端口已有外部 `weft serve` 运行则直接复用，并使用与「本机」模型下载页一致的默认模型目录，应用退出时优雅终止由 Studio 拉起的子进程。本机 API Key 保存在 SQLite 并由 Rust 代理自动附带，无需手工填写密钥。

**Windows 版 Weft Studio 不内置 Linux/CUDA 引擎**，可直连运行 `weft serve` 的远程 Linux/CUDA 主机，或连接本机 **WSL2** 中的 `weft serve`；当前服务离线时，模型库页面会给出切换连接配置入口与简短提示。

安装发行版本：

- **macOS（Apple Silicon）：** 打开 `Weft-Studio_0.3.0_aarch64.dmg`，将 **Weft Studio.app** 拖入 `/Applications`；若首次启动被 Gatekeeper 拦截，执行以下命令清除隔离属性：

```bash
xattr -cr "/Applications/Weft Studio.app"
```

- **Linux x86_64：** 安装 `Weft-Studio_0.3.0_amd64.deb`，或运行 `Weft-Studio_0.3.0_amd64.AppImage`。
- **Windows x86_64：** 安装 `Weft-Studio_0.3.0_x64.msi` 或 `Weft-Studio_0.3.0_x64-setup.exe`，然后连接远程 Linux/CUDA 主机或本机 WSL2。

安全默认值：

- 数据库目录权限为 `0700`，DB/WAL/SHM 文件权限为 `0600`；API Key 仅保存在本机数据库，绝不回传到 WebView（IPC 只传递 `has_key` 布尔值）。
- 文件与 Shell 工具全部运行在绑定工作区内的沙箱化 Rust 命令中；拒绝符号链接逃逸与路径穿越，Shell 进程带超时与进程树清理。
- Cargo 的 `qa-harness` feature **默认关闭**，正式发行包不启用。
- 嵌入式 Web UI 经 gzip 压缩后控制在 `<= 280 KiB`，CI 中的 `scripts/embed_web_ui.py --check` 自动守护上限。

构建控制台与桌面包：

```bash
cd web
npm ci
npm run build
cd ..
python3 scripts/embed_web_ui.py
python3 scripts/embed_web_ui.py --check

# macOS / Linux：将编译好的引擎拷贝到 studio/src-tauri/binaries/weft-<triple>
python3 scripts/stage_sidecar.py

cd studio/src-tauri
cargo test
cargo tauri build --bundles app        # macOS 生成 .app；Linux 使用 --bundles appimage,deb
```

---

## 仓库结构

```text
core/           C++20 核心：调度器、KV 分配与分层、Radix、采样器、分词器、规划器、协议
pal/            操作系统抽象：HTTP 服务、Socket、映射文件、异步块存储、系统探针
backends/       CPU、Apple Metal、CUDA 执行会话与 Kernel
apps/weft/      `weft` CLI、serve 运行时、协议适配器、嵌入式 UI 头文件
web/            单文件 React/TypeScript 控制台（编译进引擎二进制）
studio/         Weft Studio Tauri v2 + Rust 桌面壳
tests/          C++ 单元/集成测试（macOS 22 个，Linux CUDA 25 个）
scripts/        构建、UI 嵌入与校验辅助脚本
docs/           架构 RFC、设计说明与发行说明
```

---

## Roadmap

- **v0.1.1** — macOS/Linux 内置引擎 Sidecar、统一离线模型库体验、Windows 版 Weft Studio 打包与跨平台 CI。
- **v0.2.0** — 单进程通用异构多卡显存池（`--gpus`、`--tensor-split`、含 4 KB 哨兵校验的 `CrossDeviceLink`）、多卡 MoE Hybrid + `--kv-tiered` 解禁与 Advisor/Studio 多卡联动。
- **v0.2.1** — Split-GGUF 分片加载与 `v.*` 辅助张量跳过、`--kv-type k8v4` / Hadamard `q4_0` KV、`Q2_K`/`Q3_K`/`IQ4_XS` 次 4-bit 权重核、`--max-thinking-tokens` 自动闭合，以及 RTX 4090 上 **`211.9 tok/s`** MoE 极致吞吐。
- **v0.3.0** — State-Aware HiRadix 与 `<think>` 分支回滚（99%+ 命中、TTFT **21.9×–26.5×**、`sha256` 逐字一致）、CUDA/Metal/CPU 三端原生 Gated DeltaNet、`head_dim=256` Split-K（39K **3.65×**）与 `weft bench --suite agent-think-branch`。
- **v0.2.2** — `k8v4`/`q4_0` Split-K 与 GQA Prefill（长上下文 Decode **10.4×–12.2×**、单卡 24G 32K `69.6 tok/s`）、`batch=1..8` Fused MoE + CUDA Graph（**207.9 agg tok/s**）、`weft bench`、CUDA Docker/GHCR、`docs/ARCHITECTURE.md` 与 `ModelExecutionSpec`。
- **Next** — 新一代混合线性注意力架构支持。

---

## 开源协议

[Apache License 2.0](LICENSE)。完整变更历史见 [CHANGELOG.md](CHANGELOG.md)，过往版本发行说明见 [docs/RELEASE_NOTES_v0.1.1.md](docs/RELEASE_NOTES_v0.1.1.md)（`v0.1.0` 见 [docs/RELEASE_NOTES_v0.1.0.md](docs/RELEASE_NOTES_v0.1.0.md)）。
