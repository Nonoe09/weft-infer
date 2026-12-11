# RFC-004：`weft` 单入口 CLI 收口、纯 C++20 OpenAI 服务端与动态投机解码

- **状态**：Draft（Milestone 3C-Prime 性能收口完成后起草，待确认实施顺序后启动阶段 4 编码）
- **前置依赖**：
  - [RFC-001 Auto-Profiler](rfc-001-auto-profiler.md)（硬件画像 `profile.json` 闭环）
  - [RFC-002 MVP 引擎](rfc-002-mvp-engine.md)（纯 C++20 零分配执行图 + CPU/Metal/CUDA 全套执行后端）
  - [RFC-003 异构 Arena 与冷 KV 分层](rfc-003-heterogeneous-arena-and-kv-tiering.md)（Unified VRAM Arena、双轨异构 MoE、Mode A/B 分层 KV 与 HDD 隔离）
- **阶段 4 核心目标**：
  1. **品牌与入口收口（`udf` → `weft`）**：将零散的 `udf-profiler` / `udf-run` 收口为单一静态发布二进制 **`weft`**，实现“无 profile 自动画像 → 自动规划 → 一键推理/服务”的零配置个人部署体验；
  2. **零 GIL 高吞吐服务化（`weft serve`）**：全 C++20 异步 HTTP/SSE 服务端 + 连续批处理（Continuous Batching） + 前缀树 KV 复用（Radix Cache） + 跨步 Host/GPU 重叠调度；
  3. **消费级免费吞吐倍增器（动态变长投机解码）**：原生支持 **MTP 多头预测** 与轻量 **Draft 小模型**，配合置信度动态调整步长 $K_{\text{draft}} \in [1, 6]$，在单步内把高成本权重与 Mode B SSD/NVMe 冷 KV 读取摊薄 $2\text{--}4\times$。

---

## 1. 架构守则与目录规划

继续严守 Day 1 架构纪律：`core/` 不得引入任何 OS Socket、HTTP 解析或 GPU/PAL 头文件；网络监听与事件多路复用隔离于 `pal/` 与 `apps/weft/`：

```text
core/
├── include/udf/core/
│   ├── radix_cache.hpp         # 纯 C++20 Prefix Radix Tree（Block=16 物理块引用计数 + LRU 驱逐 + 与 Tier-1/2 联动）
│   ├── scheduler.hpp           # 连续批处理调度器（Waiting/Running/Prefill-Chunk/Decode 状态机 + 动态 CUDA Bucket 对齐）
│   ├── speculative.hpp         # 置信度自适应变长投机策略 + MTP/Draft 校验状态机 + KV 回滚原语
│   └── grammar_mask.hpp        # 轻量流式 JSON Schema / 正则语法掩码状态机（Host 侧跨步预计算）
pal/
├── include/udf/pal/http_server.hpp   # 轻量非阻塞 Socket / kqueue / epoll / WSAPoll 抽象（零第三方重库依赖）
apps/
└── weft/                             # 统一单二进制入口：`weft {profile, run, serve, bench}`
    ├── main.cpp
    ├── cmd_profile.cpp
    ├── cmd_run.cpp
    ├── cmd_serve.cpp                 # OpenAI Chat/Completions + SSE 流式适配 + SPSC 无锁桥接
    └── cmd_bench.cpp                 # Roofline / 64K KV / 异构 MoE 一键压测子命令
```

---

## 2. `udf` → `weft` 单入口 CLI 收口与零配置引导

### 2.1 子命令矩阵

| 命令 | 职责 | 零配置默认行为 |
| --- | --- | --- |
| `weft profile` | 执行硬件微基准探针 | 默认写 `~/.cache/weft/profile.json`（兼容 `--output`）；探测 CUDA/Metal/CPU SIMD/RAM/磁盘策略 |
| `weft run` | 终端交互式与单次生成 | 若无 `--profile` 且缓存未命中或硬件指纹变更，自动执行 **< 2s 快速画像缓存**；`--backend auto` 自动择优 |
| `weft serve` | 启动 OpenAI 兼容 API 服务 | 默认监听 `127.0.0.1:8080`，支持 `--model` / `--vram-budget` / `--kv-cache-dir` / `--speculative` |
| `weft bench` | 标准化端到端物理指标体检 | 输出实测显存带宽利用率 $\eta_{\text{bw}}$、64K 分层 KV TPOT 与 SSD 读盘量 |

- **平滑过渡**：保留 CMake 目标软链接或薄转发包装器（可选 `-DWEFT_LEGACY_ALIAS=ON` 生成 `udf-profiler` / `udf-run` 别名），避免现有脚本与测试断链；`docs/` 与 `README.md` 全面切换至 `weft` 命令体验。
- **硬件指纹缓存校验**：`profile.json` 新增 `hardware_fingerprint`（CPU 型号 + GPU UUID/Device Name + RAM 容量 + OS 版本），启动时毫秒级比对一致即免重测，硬件插拔或换卡时自动触发增量校准。

---

## 3. 纯 C++20 `weft serve`：连续批处理、Radix 前缀树与跨步重叠

### 3.1 线程模型与无锁 SPSC 桥接

```text
[ HTTP I/O Thread (kqueue/epoll) ]
   │  解析 JSON 请求 → C++20 BPE Tokenizer 编码为 token_id[]
   ├──(SPSC RequestRing)──▶ [ Engine Scheduler Loop Thread ]
   │                              ├── Continuous Batching + Radix 前缀匹配
   │                              ├── 组装 StepBatchInput (Prefill Chunk + Decode B∈{1,2,4,8})
   │                              ├── GPU 执行 Step N  ||  Host 并行准备 Step N+1 元数据/Grammar Mask
   │◀─(SPSC TokenStreamRing)──┘
   └── UTF-8 流式边界拼接 → SSE `data: {"choices":[{"delta":{"content":...}}]}\n\n`
```

- **热路径 `0 malloc` 保障**：Scheduler 预分配最大并发槽位池（`max_seqs = 16` 或 `--max-concurrency`）；`RequestRing` / `TokenStreamRing` 采用固定槽位无锁环形队列，**禁止动态构造 JSON DOM 传输 Token**，SSE 响应头采用固定格式化缓冲区模板拼接。
- **OpenAI API 覆盖面**：
  - `POST /v1/chat/completions`（自动应用 HuggingFace `tokenizer_config.json` 中的 Jinja 子集 / Qwen ChatML 模板，支持 `stream: true/false`、`temperature`、`top_p`、`top_k`、`max_tokens`、`stop`、`response_format` JSON Schema 约束）
  - `POST /v1/completions`
  - `GET /v1/models`、`GET /health`（返回实测显存水位、Arena 状态与 KV 分层命中率指标）

### 3.2 Block=16 Radix 前缀树（打通 Arena 与冷 KV 分层）

- **结构设计**：`core::RadixPrefixTree` 按 `Block=16` 个 `token_id` 哈希切片建树（非单 Token 节点，树高降 `16×`，查表微秒级）：
  - 每个树节点映射一条 `LogicalBlockRef`：`{phys_slot_or_tier_id, refcount, last_access_step, content_hash}`；
  - 匹配共享前缀（如多轮对话历史或共同 System Prompt）时直接增加沿途节点 `refcount` 并挂载进 `logical_to_phys` / `TieredKvRuntime`，**Prefix Prefill 耗时归零**；
  - **两级退让策略**：当 Arena 需要新 KV 块或 `Tier-0` 达到水位时，仅允许驱逐 `refcount == 0` 的非活跃树叶节点——高复用热点叶节点先降级刷入 Mode A 磁盘快照（NVMe/SSD），旋转介质则自动丢弃并依托代价模型判定下次重算或顺序恢复。

### 3.3 连续批处理与跨步重叠调度（Zero-Bubble Loop）

1. **Chunked Prefill + Piggyback Decode 混部**：长 Prompt 按 `--prefill-chunk`（默认 `512`）切块，与高优先级正在生成的 Decode 请求共批执行，避免 32K Prompt 阻塞在线流式请求导致百毫秒 TTFT/TPOT 尖峰。
2. **CUDA Graph 分桶对齐**：Decode 活跃请求数 $N_{\text{active}}$ 自动向上填充至 $\{1, 2, 4, 8\}$ 最小捕获桶（空槽位 mask 置零），保证任意并发下均走已捕获 CUDA Graph。
3. **跨步 Host/GPU 重叠**：在 GPU 计算当前步 `Step t`（CUDA async launch / Metal commandBuffer commit 后未 wait 前）的空档窗口，CPU Scheduler 线程并行完成：
   - 对 `Step t-1` 采样的 Token 推入 SPSC 流式队列并推进 BPE 增量解码；
   - 若启用 `response_format: json_object/schema`，在 Host 侧计算下一步有效词表位掩码（`vocab_size / 32` 个 `uint32_t`），随 `Step t+1` 元数据下发设备端 `logits` 掩码核（避免生成完成前阻塞 GPU）；
   - 预计算 `Step t+1` 的 Compact Block Table 与异构热点计数衰减。

---

## 4. 动态变长投机解码（Dynamic Variable-Length Speculative Decoding）

### 4.1 为什么投机解码对消费级异构/分层引擎收益远大于数据中心

数据中心 TP=8 在 `B=1` 场景下算力富裕但显存带宽固定；而消费级框架除了显存带宽墙外，还面临两大额外固定开销：
1. **Milestone 3B 单机异构冷专家**：CPU RAM 就地计算 1 个专家矩阵对 $B=1$ 与 $B=4$ 仅相差激活量化耗时，权重读取完全相同（实测 Xeon AVX2 下 1 次读取可白嫖 4 个 Token 验证）；
2. **Milestone 3C Mode B 64K 长上下文**：单步 Metadata 打分、SSD 缺失页 I/O 等待（实测 `4.8–5.5 ms/tok`）与 Compact Attention 建表开销对每步执行一次，验证 $K+1=5$ 个 Token 时可将 **Mode B SSD/打分固定延迟直接摊薄至原来的 $1/3 \text{--} 1/4$**！

### 4.2 双来源统一抽象：`IDraftProposer`

- **Source A：原生 MTP（Multi-Token Prediction）头**：面向自带 `mtp_heads` 权重的模型，主干推理最后一层 Hidden State 直接连续轻量吐出 $k=1 \dots K$ 步候选 Token，零额外 KV/模型显存膨胀；
- **Source B：独立轻量 Draft 模型（如 0.5B Draft 配 7B/14B/30B-MoE Target）**：共享相同 Tokenizer 词表，`weft serve` 启动时由 `HeteroPlanner` 将 Draft 模型常驻高带宽 Tier-0 VRAM，并分配独立的轻量 Paged KV 槽位。

### 4.3 置信度自适应步长控制器（Dynamic Lookahead）

固定 `K=5` 在高熵创作段落会导致 4 次无效 Draft 开销；因此设计纯 C++20 在线 EMA 控制器：

1. **草稿阶段动态早停**：生成草稿第 $i$ 步时记录 Draft/MTP 最大概率 $p_i = \max_v \text{softmax}(z_i)_v$（或累计连乘置信度 $\Pi_{j=1}^i p_j$）。一旦累计置信度低于阈值 $\tau_{\text{stop}}$（如 `0.35`）或达到当前上限 $K_{\max}$，立即截断 Draft 并提交验证；
2. **滑动接受率驱动窗口**：维护指数滑动平均接受长度 $\bar{a}_t = 0.85 \bar{a}_{t-1} + 0.15 a_t$：
   - $\bar{a}_t > 3.2$（代码模板、JSON 结构、固定前缀）：放大 $K_{\max} \leftarrow \min(6, K_{\max} + 1)$；
   - $\bar{a}_t < 1.2$（高创造性发散文本）：收缩 $K_{\max} \leftarrow \max(1, K_{\max} - 1)$，零浪费回退至普通自回归；
3. **无损单步校验与 KV 回滚**：
   - Target 模型一次性以 `num_tokens = m + 1`（原确定 Token + $m$ 个候选 Token）跑通单次前向验证（恰好覆盖 GPU 权重单次读取）；
   - 通过独立采样 / 拒绝采样（`temperature == 0` 时严格逐位置对比 `argmax` 等价，`temperature > 0` 时严格满足标准投机无偏分布检验）；
   - 设前 $c$ 个匹配成功，立刻发出 `c + 1` 个 Token（最多 $m+1$ 个），并通过 `KvTierManager::rollback_seq_to(seq_slot, accepted_pos)` O(1) 释放尾部未命中占位 KV 块（不触发任何磁盘回写）。

---

## 5. 演进顺位建议：RFC-004 先行 vs RFC-005（局域网异构分布式）

| 评估维度 | 先行 RFC-004（CLI + `weft serve` + 投机解码） | 先行 RFC-005（RTX 3090 + Mac M3 局域网 PP） |
| --- | --- | --- |
| 对单机个人用户的立竿见影收益 | 极高：`weft serve` 直接接入 IDE/OpenClaw/本地 Agent 工作流；动态投机使 7B/64K Mode B 再倍增吞吐 | 仅对拥有多台机器的用户生效 |
| 对后续 RFC-005 工程复用度 | `weft` 统一 CLI、HTTP 入口与 Scheduler 槽位状态机正是分布式主节点（Coordinator）的控制面外壳 | 若先写分布式，还需依赖旧的 `udf-run` 命令行测试，之后仍要重构入口 |
| 工程风险 | 低：底层计算与分层存储均已在 3A/3B/3C-Prime 验证完毕，工作重心清晰集中在请求调度与校验状态机 | 中高：需同步调试 TCP/mDNS 自组网、异构激活 FP8 量化压缩及断线降级状态机 |

**建议路线**：按原生路线图 **优先实施 Milestone 4A（`weft` CLI 收口 + `weft serve` + Radix 前缀树）→ Milestone 4B（动态投机解码 + 64K 投机联动实测）**，随后顺滑衔接 **RFC-005（Stage 5 局域网 RTX 3090 + Apple M3 Heterogeneous PP）**。若用户当前更迫切希望先验证“RTX 3090 + Apple M3 跨机拼机跑大模型”，亦可直接跳过 4A/4B 先切入 `RFC-005`（`pal::ITransport` 底座已在 Stage 1 预置完成）。
