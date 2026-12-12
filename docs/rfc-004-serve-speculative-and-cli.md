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
│   ├── radix_cache.hpp         # 纯 C++20 Prefix Radix Tree（Block=16 不可变满块引用计数 + LRU 驱逐 + 与 Tier-1/2 联动）
│   ├── scheduler.hpp           # Decode 优先交错分块连续批处理调度器（Waiting/PrefillChunk/RunningDecode + CUDA Bucket 对齐）
│   └── speculative.hpp         # [4B] 置信度自适应变长投机策略 + Draft/MTP 校验状态机 + KV 回滚原语
pal/
├── include/udf/pal/http_server.hpp   # 轻量非阻塞 Socket / kqueue / epoll / WSAPoll HTTP/1.1 + SSE Reactor 抽象
apps/
└── weft/                             # 统一单二进制入口：`weft {profile, run, serve, bench}`
    ├── main.cpp
    ├── cmd_profile.cpp
    ├── cmd_run.cpp
    ├── cmd_serve.cpp                 # OpenAI Chat/Completions + SSE 流式适配 + SPSC 无锁桥接
    └── cmd_bench.cpp                 # Roofline / 64K KV / 异构 MoE 一键压测子命令

> 说明：`grammar_mask.hpp`（JSON Schema / 正则约束解码）与通用 Jinja 引擎延后至 **Post-4B**，避免阻塞 4A 主线落地。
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
[ HTTP I/O Thread (kqueue/epoll/WSAPoll) ]
   │  解析 JSON 请求 → C++20 BPE Tokenizer 编码为 token_id[]
   ├──(SPSC RequestRing)──▶ [ Engine Scheduler Loop Thread ]
   │                              ├── Decode 优先交错分块调度 + Block=16 满块 Radix 匹配
   │                              ├── 纯 PrefillChunk (B=chunk) 或 纯 Decode 批 (B∈{1,2,4,8})
   │                              ├── GPU 执行 Step N  ||  Host 并行编码/推进 Step N-1 SSE 增量输出
   │◀─(SPSC TokenStreamRing)──┘
   └── UTF-8 流式边界拼接 → SSE `data: {"choices":[{"delta":{"content":...}}]}\n\n`
```

- **热路径 `0 malloc` 保障**：Scheduler 预分配最大并发槽位池（`max_seqs = 16` 或 `--max-concurrency`）；`RequestRing` / `TokenStreamRing` 采用固定槽位无锁环形队列，**禁止动态构造 JSON DOM 传输 Token**，SSE 响应头采用固定格式化缓冲区模板拼接。
- **OpenAI API 覆盖面（4A 聚焦核心路径，拒绝范围膨胀）**：
  - `POST /v1/chat/completions`（4A 直接内置标准 **Qwen ChatML** 模板 `<|im_start|>{role}\n{content}<|im_end|>\n` 格式化，通用 Jinja 引擎延后至 Post-4B；支持 `stream: true/false`、`temperature`、`top_p`、`top_k`、`max_tokens`、`stop` 截断、客户端断开自动中止并释放 KV 槽位）
  - `POST /v1/completions`
  - `GET /v1/models`、`GET /health`（返回实测显存水位、Arena 状态、Radix 命中与 KV 分层遥测）

### 3.2 Block=16 Radix 前缀树：不可变满块纪律

- **严格不可变满块纪律（零 Copy-on-Write）**：`core::RadixPrefixTree` **仅对已填满 `Block=16` 个 Token 的不可变整块建树共享**。尾部未满 16 个 Token 的残块（`partial tail block`）严格由单个活跃序列独占、继续追加写入；当某序列把尾部残块填满第 16 个 Token 时，再即时计算该 16-token 切片的内容哈希，晋升并去重归入前缀树（若树中已存在相同哈希路径则安全释放当前冗余物理槽位并改挂共享只读块），彻底杜绝跨并发写脏与 CoW 锁开销。
- **结构设计**：以 `16` 个 `token_id` 为边的基数树节点映射 `{phys_slot_or_tier_id, refcount, last_access_step, content_hash}`；新请求匹配共享满块前缀时递增沿途节点 `refcount` 并直接挂载进序列的 `block_table`，**跳过已缓存满块的 Prefill 计算**。
- **两级退让策略**：当 Arena 需要新 KV 块或 `Tier-0` 达到水位时，仅允许驱逐 `refcount == 0` 的非活跃树叶节点；未命中并发保护且支持与 Mode A/B 磁盘快照联动。

### 3.3 Decode 优先的交错分块连续批处理（Interleaved Chunked Prefill）

1. **取消 Ragged 混部，采用纯批交错调度**：取消“同一步内将 Prefill Chunk 与 Decode 混排（Ragged Batch）”的设计，改为 **Decode 优先的交错分块调度（Interleaved Chunked Prefill）**：
   - 当存在待推进的 `RunningDecode` 序列时，优先组装纯 Decode 批（每序列 1 个 Token，`num_tokens = B`）；
   - 长 Prompt 按 `--prefill-chunk`（默认 `512`）切块，调度器以“数步 Decode → 1 步纯 Prefill Chunk → 数步 Decode”交错推进，既避免大 Prompt 阻塞在线流式请求尾延迟，又保证 **三端现有 `paged_attention` 核零重写**。
2. **CUDA Graph 分桶 100% 命中**：所有纯 Decode 步将活跃请求数 $N_{\text{active}}$ 向上对齐填充至 $\{1, 2, 4, 8\}$ 最小捕获桶（padding 槽位仅占位不推进真实序列长度），确保所有并发 Decode 步 100% 命中已捕获 CUDA Graph。
3. **跨步 Host/GPU 重叠**：在 GPU 执行当前步的异步窗口内，Host 侧调度线程并行完成上一步采样 Token 推入 SPSC 流式队列、BPE 增量解码、stop 词检测与下一步交错槽位表组装；`grammar_mask` 延后至 Post-4B。

---

## 4. 动态变长投机解码（Dynamic Variable-Length Speculative Decoding）

### 4.1 为什么投机解码对消费级异构/分层引擎收益远大于数据中心

数据中心 TP=8 在 `B=1` 场景下算力富裕但显存带宽固定；而消费级框架除了显存带宽墙外，还面临两大额外固定开销：
1. **Milestone 3B 单机异构冷专家**：CPU RAM 就地计算 1 个专家矩阵对 $B=1$ 与 $B=4$ 仅相差激活量化耗时，权重读取完全相同（实测 Xeon AVX2 下 1 次读取可白嫖 4 个 Token 验证）；
2. **Milestone 3C Mode B 64K 长上下文**：单步 Metadata 打分、SSD 缺失页 I/O 等待（实测 `4.8–5.5 ms/tok`）与 Compact Attention 建表开销对每步执行一次，验证 $K+1=5$ 个 Token 时可将 **Mode B SSD/打分固定延迟直接摊薄至原来的 $1/3 \text{--} 1/4$**！

### 4.2 双来源统一抽象：`IDraftProposer`（4B 优先落地 Source B）

- **Source B（4B 优先落地）：独立轻量 Draft 模型**：例如以本框架实测 745 tok/s（RTX 3090）/ 116+ tok/s（Apple M3）的 `Qwen2.5-0.5B-AWQ` 搭配 `7B/14B/30B-MoE` Target；共享相同 Tokenizer 词表，启动时由 `HeteroPlanner` 将 Draft 常驻高带宽 Tier-0 VRAM，并分配独立轻量 Paged KV 槽位，零侵入验证投机收益闭环。
- **Source A（同步预留接口）：原生 MTP（Multi-Token Prediction）头**：在 `IDraftProposer` 与模型配置中预留 `mtp_heads` 挂载接口，供后续支持 DeepSeek/Qwen3-MTP 架构平滑接入。

### 4.3 Target 校验契约、多 Token 因果掩码与置信度自适应步长

1. **后端校验契约（`return_all_logits` + 因果掩码）**：
   - Target 模型单步验证 `num_tokens = m + 1`（原确定 Token + $m$ 个候选 Token）时，执行器需扩展支持 `return_all_logits = true`（输出全部 $m + 1$ 个位点的 Logits，而非当前 `last_token_indices` 仅取最后一位），并确保 CUDA/Metal/CPU 端多 Token 并行注意力核（`paged_attention`）在单序列连续多位置查询下严格执行因果掩码（`pos_k <= pos_q`）。
2. **草稿阶段动态早停**：生成草稿第 $i$ 步时记录 Draft/MTP 最大概率 $p_i = \max_v \text{softmax}(z_i)_v$（或累计连乘置信度 $\Pi_{j=1}^i p_j$）。一旦累计置信度低于阈值 $\tau_{\text{stop}}$（如 `0.35`）或达到当前上限 $K_{\max}$，立即截断 Draft 并提交验证。
3. **滑动接受率驱动窗口**：维护指数滑动平均接受长度 $\bar{a}_t = 0.85 \bar{a}_{t-1} + 0.15 a_t$：
   - $\bar{a}_t > 3.2$（代码模板、JSON 结构、固定前缀）：放大 $K_{\max} \leftarrow \min(6, K_{\max} + 1)$；
   - $\bar{a}_t < 1.2$（高创造性发散文本）：收缩 $K_{\max} \leftarrow \max(1, K_{\max} - 1)$，零浪费回退至普通自回归；
4. **无损校验与 KV 回滚**：
   - `temperature == 0` 时逐位对比 `argmax` 等价，`temperature > 0` 时按标准投机拒绝采样保证无偏分布；
   - 设前 $c$ 个匹配成功，立刻发出 `c + 1` 个 Token（最多 $m+1$ 个），并通过 `KvTierManager::rollback_seq_to(seq_slot, accepted_pos)` O(1) 释放尾部未命中占位 KV 块（不触发任何磁盘回写）。


### 4.4 Milestone 4B 实测结果与实现约束（2026-12）

**4B-Prime 单轮剖析（7B + 0.5B，退化提示，k 自动收敛到 1.31）**：`per_round 12.07 ms = draft 2.07 + verify 9.78 + catchup 0.22 + rollback 0.00`。验证段（M≈2.3）已高于满血 AR 单步 6.55 ms，是当前主要瓶颈；同配置 `graph_replays=0`，说明 CUDA Graph 未真正重放，验证仍走 eager 启动路径。

**已实测（`Qwen2.5-0.5B-Instruct-AWQ` 真实权重，Draft 与 Target 同模型）**

| 平台 | 设置 | 接受长度 | 接受率 | 与自回归一致性 | `speedup_vs_ar` |
| --- | --- | --- | --- | --- | --- |
| Apple M3 / Metal | `k=1` | 1.00 | 1.00 | 64 Token 逐字一致 | 0.53 |
| Apple M3 / Metal | `k=6` | 5.40 | 1.00 | 64 Token 逐字一致 | 0.40 |
| RTX 3090 / CUDA | `k=1` | 1.00 | 1.00 | 64 Token 逐字一致 | 0.87 |
| RTX 3090 / CUDA | `k=6` | 5.40 | 1.00 | 64 Token 逐字一致 | 0.76 |

**真实 7B Target（`Qwen2.5-7B-Instruct-AWQ`，28L，vocab 152064）+ 0.5B Draft（vocab 151936）**

| 场景（64 Token，`temp=0`，两侧均关闭 CUDA Graph） | AR | 投机 | 接受长度 | 接受率 | 加速比 |
| --- | --- | --- | --- | --- | --- |
| 中文问答 | 146.87 tok/s（6.81 ms/tok） | 120.32 tok/s | 0.79 | 0.42 | 0.82× |
| 代码生成 | 147.92 tok/s（6.76 ms/tok） | 134.71 tok/s | 2.71 | 0.59 | 0.91× |
| 退化提示（`bench` 16×same token） | 151.94 tok/s（6.58 ms/tok，684.78 GB/s，η_bw 86.38%；该配置 `graph_replays=0`，实际等价 eager） | — | 0.42 | 0.32 | 0.77× |

`bench` 内置的“投机输出 == 自回归输出”断言在该 7B 运行中通过（64 步贪心、含补齐词表差异），说明 **零损失一致性成立**。但加速仍 < 1×，原因已定位为结构性开销而非算法错误：
1. 每轮需要 `k` 次 0.5B 自回归 Draft 前向（约 `1.5 ms × 6`）+ 1 次 7 行 7B 验证（约 8–12 ms）+ 1 次 Draft 两 Token 追平（约 3 ms），实测每轮约 28 ms；中文接受长度 0.79 时几乎无法摊薄。
2. 启用投机时 Target CUDA Graph 被关闭（见约束 5），而 AR 基线默认开图；本文表格已统一为“双方都关图”。
3. 验证行数 `M=k+1` 不在 `{1,2,4,8}` 捕获桶内，即使重新开图也需为 `M∈{2..8}` 单独建桶。

**结论**：0.5B→7B 的接受率符合预期（代码 0.59），但当前每轮固定开销吃掉了收益；要真正 >1×，需先做「验证批次的 CUDA Graph 分桶」与「消除每轮 Draft 两 Token 追平的全量前向」，再谈扩到 14B/30B。

> **为什么同尺寸 Draft 必然 < 1×**：Draft 与 Target 参数相同，每轮成本 ≈ `k` 次 Draft 前向 + 1 次验证 + 1 次追平，而产出仅 `k+1` 个 Token。该机制的目标形态是 **小 Draft + 大 Target**（如 0.5B Draft / 7B Target）；同尺寸配对只用于证明“零损失一致性”，不能用于宣称加速。

**关键实现约束**
1. **单/多行核必须同源**：验证行与原自回归单 Token 解码必须使用**同一个编译内核与归约顺序**，否则贪心 Argmax 会在长序列上偶发分歧（实测第 21 个 Token 起）。现已统一 1–8 行解码核（Metal `udf_linear_w4a16_decode_mb`，CUDA `linear_w4a16_decode_v4_kernel<...,false>`）。
2. **置信度必须并行**：全词表 `exp` 求和在单线程上每提案约 45 ms（3090）/ 46 ms（M3），是最大的伪开销。现 Metal 用四段分块归约，CUDA 用 `launch_spec_greedy_distribution`；修复后每提案降至 ~1.5–2 ms。
3. **Mode B 压紧表因果**：压紧 KV 表下可见长度必须按“真实后缀”折算，不能用绝对 `q_pos`，否则较早的验证行会读到本轮后续候选 Token。
4. **补齐词表**：Draft 与 Target 的 `vocab_size` 可不同（例如 0.5B=151936、7B=152064），以分词器有效 ID 上限作为 `SamplingParams::vocab_limit`，物理 LM 行跨度保持各自补齐宽度；归一化与比较只用有效词表。
5. **CUDA Graph × 投机**：当前验证会复用 body/head 捕获边界，跨投机头的图捕获在 3090 上会返回 `operation not permitted when stream is capturing`。因此**启用投机时自动关闭 Target CUDA Graph**；普通解码仍保留图捕获（由 `test_cuda_execution` 覆盖）。后续需把验证头纳入同一捕获图。
6. **Radix 晋升**：仅在**启用投机**时以“已验证 Token 长度”限制满块晋升；非投机路径沿用 4A 规则，避免调度一致性回归。

---

## 5. 演进顺位建议：RFC-004 先行 vs RFC-005（局域网异构分布式）

| 评估维度 | 先行 RFC-004（CLI + `weft serve` + 投机解码） | 先行 RFC-005（RTX 3090 + Mac M3 局域网 PP） |
| --- | --- | --- |
| 对单机个人用户的立竿见影收益 | 极高：`weft serve` 直接接入 IDE/OpenClaw/本地 Agent 工作流；动态投机使 7B/64K Mode B 再倍增吞吐 | 仅对拥有多台机器的用户生效 |
| 对后续 RFC-005 工程复用度 | `weft` 统一 CLI、HTTP 入口与 Scheduler 槽位状态机正是分布式主节点（Coordinator）的控制面外壳 | 若先写分布式，还需依赖旧的 `udf-run` 命令行测试，之后仍要重构入口 |
| 工程风险 | 低：底层计算与分层存储均已在 3A/3B/3C-Prime 验证完毕，工作重心清晰集中在请求调度与校验状态机 | 中高：需同步调试 TCP/mDNS 自组网、异构激活 FP8 量化压缩及断线降级状态机 |

**建议路线**：按原生路线图 **优先实施 Milestone 4A（`weft` CLI 收口 + `weft serve` + Radix 前缀树）→ Milestone 4B（动态投机解码 + 64K 投机联动实测）**，随后顺滑衔接 **RFC-005（Stage 5 局域网 RTX 3090 + Apple M3 Heterogeneous PP）**。若用户当前更迫切希望先验证“RTX 3090 + Apple M3 跨机拼机跑大模型”，亦可直接跳过 4A/4B 先切入 `RFC-005`（`pal::ITransport` 底座已在 Stage 1 预置完成）。

### 4B-Prime 收口结论（Tensor Core 验证核）

实测 `mma.sync.aligned.m16n8k16` + 确定性 split-K 已消除 M 维线性退化（M=2→8 仅 +2.4 ms，原朴素核同区间 +17 ms），但固定开销停在 ~19.9 ms（3.0× 单步 AR），未达 1.25× 门禁，故默认关闭（`WEFT_TC_VERIFY=1` 才启用）。

根因：手写核被迫适配 `core/` 与 CPU 共享的行主序 `[N, K/2]` 打包布局，逐 tile 反量化 + block 同步的常数成本无法摊薄。后续不再从零手写：纯 GPU 常驻路径将直接集成开源 Marlin 瓦片核（Marlin 的 `[K/16, N]` 交错布局 + 异步拷贝流水），布局转换在加载期一次性完成。
