# RFC-003：阶段 3 分层异构显存竞技场、双轨计算重叠与 NVMe 冷 KV 引擎

- **状态**：Draft（待评审确认后启动 Milestone 3A/3B/3C 编码；本文档不修改 `core/`，仅定义接口与系统状态机）
- **前置依赖**：
  - [RFC-001 Auto-Profiler](rfc-001-auto-profiler.md)（已完成 Apple M3 + RTX 3090 校准，含 WMMA Tensor Core 峰值算力与 AVX2 非临时写 STREAM 带宽）
  - [RFC-002 MVP 单机全驻留引擎](rfc-002-mvp-engine.md)（已完成 `core/` 纯 C++20 图与 CPU/Metal/CUDA 全套零分配执行闭环）
- **实测基线锚点**：
  - **Apple M3（Unified Memory，`profile.json`）**：L1/L2 共享 `24 GiB`（Wired 上限 `17.76 GiB`），Metal `72.18 GB/s` / `3.203 TFLOPS`（脊点 `44.37`），CPU `arm64_w4a8_sdot` 全核 `62.95 GB/s`（P 核 `53.21 GB/s`）/ STREAM `63.93 GB/s`（256 MiB 工作集），APFS NVMe `16 KiB` 随机读 `1,091.54 MB/s`、`64 KiB` `2,228.99 MB/s`；`Qwen2.5-0.5B-AWQ` Metal Decode 达 `116.28–118.82 tok/s`。
  - **RTX 3090 + Xeon E5-2680 v4（Discrete GPU，`ciccy002` 实测）**：VRAM `24627511296 B`（`840.21 GB/s` / WMMA `111.594 TFLOPS` / 脊点 `132.82`）；`28L Qwen2.5-7B-AWQ` 真实 `CudaExecutionSession + MvpEngine + CUDA Graph` 端到端 Decode 达 **`164.83 tok/s`（`6.067 ms/tok`，`743.63 GB/s`，$\eta_{\text{bw}} = 88.51\%$）**，`0.5B` 达 `768.74–824.69 tok/s`；Host STREAM `17.03 GB/s`、`x86_w4a8_avx2_maddubs` `17.40 GB/s`，PCIe Pinned `H2D 12.23 GB/s` / `D2H 13.19 GB/s`（RTT `6.14 us`），**实测 `crossover_batch_size = 4`**（`B=1`: CPU `0.3783 ms` vs PCIe H2D+GPU `1.1377 ms`；`B=4`: `1.5238 ms` vs `1.2820 ms`）。
- **阶段 3 核心目标**：在保持单机全驻留 $\eta_{\text{bw}} \ge 80\%$ 无回退、且 `core/` 严守 **0 OS/GPU 头文件依赖与热路径 `0 malloc`** 的前提下，解锁三大能力：
  1. **小显存跑大模型**：以 `--vram-budget` 显式水线硬约束 + **Unified VRAM Arena** 弹性共享热专家与 KV 物理页池；
  2. **真 CPU/GPU 异构并发**：基于实测 `crossover_batch_size` 动态分轨，实现 `B < B_cross` 冷专家 CPU RAM 就地计算 + GPU 并行重叠，`B >= B_cross` 走 Pinned 双缓冲 DMA 流式预取；
  3. **长上下文（64K–128K）不崩溃**：通过 `IAsyncBlockStore`（`16–64 KiB` 页粒度完美对齐实测 SSD 吞吐甜点）实现无损 Prefix Swap、单请求超限 Top-K 页级稀疏异步预取，以及 HDD 旋转介质的连续前缀快照自动隔离。

---

## 1. 阶段 3 总体边界与 `profile.json` 路由约束

阶段 3 的所有运行时调度严格由 `profile.json` 的硬件画像自动驱动，严禁手写平台分支逻辑侵入推理主循环：

| 画像字段 | `discrete` 独显节点（如 RTX 3090） | `unified` 统一内存节点（如 Apple M3） |
| --- | --- | --- |
| 显存硬上限 | `min(safe_working_set_bytes, --vram-budget)` | `min(unified_wired_limit_bytes, --vram-budget)` |
| 弹性 Arena 用途 | 共享 **Hot Expert Cache** 与 **Paged KV (`Block=16`)** | **跳过冷热专家拆分**（权重均在统一内存），Arena 专注管理 **Wired KV vs NVMe Offload** |
| CPU 冷专家就地计算 | `cpu_cold_expert_offload_enabled = true`，当 `B < crossover_batch_size` 激活 | `false`（L1/L2 同片物理内存，PCIe 搬运开销为 `0`，统一由 Metal/CPU 最优核执行） |
| 存储热路径权限 | 根据 `storage_devices[].tier_policy`（`hot_kv_allowed` vs `sequential_snapshot_only`）动态授权 | 同左 |

### 1.1 目录与模块扩展规划（保持 `core/` 零污染）

```text
core/
├── include/udf/core/
│   ├── vram_arena.hpp           # 纯 C++20 统一物理页池状态机（Hot Expert 槽位 <-> KV Block 双向借还、LRU-K）
│   ├── hetero_planner.hpp       # 基于 DeviceProfile + crossover_batch_size 的层内/层间异构任务拆解与代价判定
│   ├── kv_tier_manager.hpp      # 分层 KV 状态机（VRAM <-> RAM Pinned Cache <-> NVMe BlockStore），含 Page Metadata 索引
│   └── block_store_iface.hpp    # 纯抽象异步块接口与介质策略枚举（由 pal/ 提供 io_uring / F_NOCACHE / IOCP 实现）
pal/
├── src/{linux,macos,windows}/   # 阶段 1 已建 IAsyncBlockStore 异步块引擎扩展批量提交（Batch Submit/Poll）与 Pinned Pool
backends/
├── src/cuda/                    # 双流重叠（compute_stream + xfer_stream）、CudaEvent 跨流门控、Split-Batch MoE
└── src/cpu/                     # 稀疏冷专家 Slot 直算内核（直接读 RAM Resident 权重 + Pinned Activation 环）
```

---

## 2. 核心设计一：Unified VRAM Arena（统一弹性页池）

### 2.1 常驻区 vs 弹性页池划分

引擎初始化加载阶段不再把整个模型静态锁死在 VRAM 中，而是将显存预算 $M_{\text{budget}} = \min(\text{safe\_working\_set\_bytes}, \text{--vram-budget})$ 切分为两块连续预分配区域：

1. **静态常驻区（Resident Anchors，$M_{\text{res}}$）**：
   - `ActivationScratchpadPlan`（层间复用激活值）、`Cuda/Metal` 图与采样元数据环；
   - Attention 全部 `QKV/O/Norm` 权重、MoE `Router` 权重、可选 `Shared Expert`、Dense 模型高频基础层、以及 `embed_tokens` / `lm_head`（按带宽收益，优先保住每步必读 100% 命中的共享层）。
   - 若连 `M_res` 亦超出 `M_budget`（极端低显存场景，如 4–6 GB 卡跑 7B+ 稠密层），Planner 按层自尾端向首端将部分稠密 FFN/Attention 层标记为 `ResidentTier::HostRamPinned`，进入后续双流预取队列。
2. **Unified VRAM Arena（弹性物理页池，$M_{\text{arena}} = M_{\text{budget}} - M_{\text{res}} - M_{\text{reserve}}$）**：
   - 彻底消除外部碎片：取消“单专家占 3 个连续 2 MiB Slab”的拼接设计，统一采用**单一大页等分粒度**：
     - **开启 MoE 热专家缓存时**：Arena 统一页大小锁定为 **`P_arena = align_up(S_expert, 256 KiB)`**（确保 **1 个专家严格 = 1 个 Arena Page**，不存在多页连续查找或外部碎片，例如 `Qwen3-30B-A3B` 单专家直接对应 1 页）。当 KV 池从 Arena 借用 1 个物理页时，在其内部线性切分为 **`floor(P_arena / kv_block_bytes)`** 个 `Block=16` KV 块（如 `P_arena = 5 MiB`、`kv_block_bytes = 32 KiB` 时线性切分出 `160` 个 KV 块），并在页元数据内维护 **`active_kv_blocks`** 引用计数；一旦该页内所有 KV 块释放使 `active_kv_blocks == 0`，该页即刻在 0 微秒内整页归还 Arena 供热专家重新抢占。
     - **稠密模型或 `unified` 统一内存节点**：无需热专家页表切分，Arena 页大小默认锁定为 **`2 MiB`**（对齐 RTX 3090 画像 `vmm_granularity_bytes = 2097152`），专职托管 Paged KV 物理页分配与回收。
   - **零碎片硬件保证**：初始化一次性向 CUDA/Metal 申请整块 `Arena` 连续基址，运行期只修改 `core/vram_arena.hpp` 中的整型位图与 O(1) 链表数组，**绝对不调用 `cudaMalloc` / `cudaFree` / `MTLBuffer` 动态分配**。

### 2.2 动态借还状态机与 LRU-K 热点替换

```text
                短上下文 / 空闲 KV 阶段                    长上下文涌入 / KV 水位告警
   [ 几乎全部 Arena Slab 归 Hot Expert Cache ]  ───▶  [ 驱逐最冷 Expert Slot (Dirty=0 直接回收) ]
                     ▲                                              │
                     │  会话结束 KV 释放后                            ▼
                     └───────── [ 回补 Hot Expert Prefetch ] ◀─ [ 分配给 Paged KV Block Pool ]
```

- **零写回逐出（Zero-Writeback Eviction）**：专家权重是只读张量，Host RAM 中始终保有完整母本；当长上下文请求需要新 KV Block 时，Arena 选择一个 `LRU-K`（$K=2$）得分最低且当前步骤无在途 DMA 引用的 Expert Slot，直接将其元数据标记为 `ResidentTier::HostRam`，**耗时 0 微秒**即可立刻移交给 KV Pool。
- **反抖动（Scan Resistance & Pinning）**：
  - 使用 **LRU-2（记录最近两次访问的 Step 戳 `last_access_step[2]`）** + 指数衰减频次，防止单次 Prefill 或冷门 token 偶然命中的一次性专家把高频热点专家冲出显存；
  - 处于当前 Layer 执行流引用的专家槽设置 `pin_refcount > 0`，正在异步 H2D 晋升中的槽设置 `STATE_PROMOTING`，禁止在其 `Event` 完成前被 KV 抢占。
- **显存预算仿真开关（`--vram-budget`）**：
  - 为 `udf-run` 与 Session Options 新增 `--vram-budget <bytes|MiB|GiB>`。在 RTX 3090（24 GB）上指定 `--vram-budget 6144MiB` 即可真实复现 6 GB 入门卡运行 Qwen1.5-MoE-A2.7B / Qwen2.5-7B 时的显存争抢、LRU-2 逐出、CPU 冷专家卸载与 KV 换出闭环，所有验收测试均可单卡自动化覆盖。

---

## 3. 核心设计二：基于 PCIe Crossover Point 的 CPU/GPU 双轨执行

在 RTX 3090 实测画像中，Host `x86_w4a8_avx2_maddubs` 为 `17.40 GB/s`，而 PCIe Gen3 x16 实测 H2D 为 `12.23 GB/s`（`6.14 us` 同步延迟）。对于一个 3 矩阵专家（`12.98 MB`），经 PCIe 传进 GPU 需要 `1.1377 ms`（`B=1`），而 CPU RAM 就地计算仅需 **`0.3783 ms`**（**快 3.0x**）；直到 `B = 4` 时，`gpu_with_h2d_ms = 1.2820 ms` 才首次反超 `cpu_in_place_ms = 1.5238 ms`。由此，阶段 3 在 `discrete` 模式下严格分轨：

### 3.1 轨道 A：Decode 与小批量（$B < B_{\text{cross}}$）—— 冷专家严禁过 PCIe

当某一层触发 `moe_router_topk` 后，在 `stream_compute` 上先计算共享层再结合 `stream_xfer` 执行严格的**无竞态跨流发射顺序**（**严禁在 `cudaEventRecord(ev_cpu_done, stream_xfer)` 发射之前提前在 `stream_compute` 上调用 `cudaStreamWaitEvent(stream_compute, ev_cpu_done)`**，避免 CUDA 流事件尚未录制时形成死锁或读到旧信号）：

1. **前置路由与 D2H**：`stream_compute` 发射 `RMSNorm + RouterTopK + SharedExpert`；紧随路由输出通过 `stream_xfer`（等待 `ev_router_ready`）异步 D2H 拷贝极小的 `x_norm[0..B-1, H]`（`~4 KB`）与 `topk_ids/weights`（`~64 B`）并同步等待极小 `topk` 到达 Host。
2. **Host 分流 + 先发 GPU Hot**：Host 在微秒内查表 `expert_slot_table[layer][exp_id]` 划分 `Hot Experts` 与 `Cold Experts`：
   - **第一步（立即非阻塞）**：先由 Host 向 `stream_compute` 异步发射所有 **Hot Experts**（`moe_linear_indirect_w4a16_kernel`），保持 GPU 不空等；
   - **第二步（真并发执行）**：随即并发唤醒 Stage-1 绑核 CPU `PersistentTeam`，直接在 Host RAM 上对 `Cold Experts` 执行 `prepare_w4a8_activations` + `group_int4_w4a8` + 加权累加到 Pinned Buffer `cpu_cold_accum[B, H]`；
   - **第三步（事件录制与门控汇合）**：待 CPU 计算完成后，Host 在 `stream_xfer` 发射 `H2D(cpu_cold_accum)` 与 **`cudaEventRecord(ev_cpu_done, stream_xfer)`**；**最后**才向 `stream_compute` 发射 **`cudaStreamWaitEvent(stream_compute, ev_cpu_done)`** 与 `moe_weighted_reduce_f16`（汇总 `gpu_hot_out + shared_out + cpu_cold_accum`）。

```text
GPU stream_compute : [Norm+Router+Shared] ─▶ [Async Launch Hot Experts] ───────────▶ [Wait ev_cpu_done] ─▶ [Weighted Reduce]
GPU stream_xfer    :       └─(Wait ev_router ─▶ D2H topk/x_norm 4KB)               [H2D cold_out 4KB + Record ev_cpu_done]
Host CPU Team      :                                  └─▶ [Wait topk ─▶ W4A8 In-Place Cold Experts in RAM] ──┘
```

### 3.2 两条关键工程纪律

- **CUDA Graph 兼容性**：为了不因动态 Cold/Hot 数量破坏阶段 2 建立的 CUDA Graph，引入**双图分段捕获 + 纯 GPU 快路径**：
  - 若当前步骤 Router 全命中 VRAM（无冷专家），直接重放完整单步 CUDA Graph；
  - 若处于异构混合推理模式（存在 Cold Experts）：每层共享相同的设备侧固定指针，Attention + Norm + Router 阶段可静态复用轻量图或直发；更务实的做法是按“Layer Attention 图 + Layer Reduce 图”或保持无动态分配的轻量化双流异步发射（单次异构 Cold CPU 耗时在 `0.2–0.8 ms` 量级，远大于 `~3 us` 核发射延迟）。
- **权重双副本与布局解耦**：阶段 2 已解耦磁盘 loader 与运行时布局。开启异构模式时，加载器根据预估冷热或 `vram_budget`：
  - 将全部权重保留在 **Host RAM（CPU SIMD `W4A8` 缓存行对齐格式）** 作为冷备份母本；
  - 仅把高频/预热槽位顺手重排一份进 GPU Arena（Marlin/W4A16 布局）。两份布局各自处于对应设备的最优计算排布，消除任何运行期现场转码开销。

### 3.3 轨道 B：Prefill 与大批量（$B \ge B_{\text{cross}}$）—— 双缓冲流式 DMA

在 Prefill 阶段或高并发批量下（实测 RTX 3090 $B \ge 4$），Token 数 $M \gg 4$，单个专家权重的算术强度跃升，经 PCIe 传进 GPU 跑 Tensor Core GEMM（`linear_w4a16_prefill_kernel`）显著反超 CPU：

- 在显存之外的 Host Pinned Staging Pool 与 GPU Arena Staging区各开辟 **2 个专家组双缓冲槽（Buffer A / Buffer B，单组大小约 15–30 MB）**：
  - `stream_xfer` 将下一专家组（或下一稀疏激活专家列表按 Expert ID 排序批处理）以 `cudaMemcpyAsync H2D` 送入 `Buffer[p ^ 1]` 并置位 `ev_h2d_done[p ^ 1]`；
  - `stream_compute` 等待 `ev_h2d_done[p]` 后直接在 GPU 上消费 `Buffer[p]` 执行大 M 分块 `WMMA` Prefill，同时释放信号 `ev_compute_done[p]` 允许 `stream_xfer` 覆盖下一组。
- **热点动态晋升（Hysteresis Promotion）**：Prefill 期间流式传进 GPU 临时 Buffer 的高频专家（命中阈值 e.g. 连续 3 步访问且 LRU-2 得分高于当前 Arena 最冷槽），直接就地写入 Arena 空闲/置换槽，避免多余重复搬运。

---

## 4. 核心设计三：NVMe 异步冷 KV 分层与双模态持久化存储

### 4.1 物理页粒度为何天然锁定 `16–64 KiB`

结合两台机器实测 `storage_devices[].random_reads` 曲线与阶段 2 固定的 `Paged KV Block = 16 Token`：

- 典型主流模型单个 `Block=16` KV 页在 **FP16** 下的单层大小：
  - `Qwen2.5-0.5B`（`2 KVH, D=64`）：`16 * 2 * 2 * 64 * 2 B = 8 KiB`（FP16）/ `4 KiB`（INT8）；
  - `Qwen2.5-7B / Qwen3-8B`（`4 KVH, D=128`）：`16 * 2 * 4 * 128 * 2 B = 32 KiB`（FP16）/ `16 KiB`（INT8）；
  - `Qwen3-30B-A3B`（`4 KVH, D=128`）：同样为 `32 KiB`（FP16）/ **`16 KiB`（INT8/FP8）**。
- 对照阶段 1 实测盘吞吐甜点：
  - Apple M3 NVMe：`4 KiB QD32` 仅 `108.31 MB/s`，但 **`16 KiB QD32` 跃升 10 倍至 `1,091.54 MB/s`（66,622 IOPS, P99 287 us）**，**`64 KiB QD32` 达 `2,228.99 MB/s`**；
  - `ciccy002` SATA SSD：`4 KiB QD32` 为 `222.37 MB/s`，**`16 KiB` 达 `429.13 MB/s`，`64 KiB` 达 `524.42 MB/s`**。
- **核心结论**：`Block=16` 的单个或双层合并 KV 块（`16–64 KiB`，全部严格满足 `4 KiB` `O_DIRECT` / `F_NOCACHE` 对齐）无需额外折中，直接命中消费级 NVMe/SSD 的最高 IOPS/带宽甜点区！

### 4.2 双模态持久化架构（底层无损原语 + 上层稀疏加速）

`pal::IAsyncBlockStore` 在接口语义上严格只提供**`4 KiB` 页对齐无损块读写原语（`submit_read / submit_write / poll_completions`）**：

```text
[ 上层 KV Tier Manager ]
   ├── Tier-0 (VRAM Arena): 活跃窗口页 + 高频热点页
   ├── Tier-1 (Host RAM Pinned Ring): 异步换出缓冲池 + 前瞻预取 Staging + Prefix Cache
   └── Tier-2 (Disk via pal::IAsyncBlockStore):
          ├── tier_policy == "hot_kv_allowed" (NVMe / SATA SSD)
          │      ├── 模式 A [默认无损]: 多会话 Prefix Swap / 换出页全精度异步换回
          │      └── 模式 B [显式开启]: 单请求 KV 突破 VRAM+RAM 物理上限 -> FP8/INT8 压缩写盘
          │                           + 常驻 1%–2% Page Metadata 驱动 Top-K 页级稀疏异步预取
          └── tier_policy == "sequential_snapshot_only" (HDD / NAS)
                 └── 彻底禁用随机热读与冷 KV 分页，仅开放 >= 4 MiB 连续前缀快照归档
```

#### 模式 A：默认无损 Prefix Swap & 跨层异步预取（Lossless Tiering）

1. 多会话切换或系统前缀树（Radix Prefix Tree）溢出 RAM 时，将完整 KV Block 异步直写 `NVMe`。
2. **跨层近似预取隐藏延迟**：在执行第 $L$ 层（$0 \le L < N_{\text{layers}}$）Decode Attention 与 MLP 期间，`IAsyncBlockStore` 在后台线程/环形队列提前提交第 $L+1$ 层（或 $L+2$ 层）所需冷 KV 块读取请求（`QD=16..32` 批量提交以吃满 NVMe 并行通道）。在 7B 模型上，单层计算耗时 `~220 us`，与 M3 NVMe `16 KiB` QD32 `88 us (P50)` / `287 us (P99)` 同量级，可隐藏绝大部分 I/O 延迟。

#### 模式 B：单请求突破 VRAM+RAM 上限时的有损稀疏加速（Opt-in Lossy Sparse KV）

当单条 64K–128K 超长上下文请求（例如多轮长文档分析）物理内存（VRAM + RAM）都已装不下全部 KV 时，若全量从 NVMe 顺序读盘恢复（128K 7B FP16 KV = `28 * 2 * 4 * 128 * 128K * 2B = 14 GiB`；即便 3 GB/s NVMe 每 Token 扫一次也要 **4.6 秒**！），Decode 将彻底退化到不可用。此时允许用户通过显式配置 `--kv-sparse-offload fp8|int8` 启用**上层稀疏索引加速路径**：

1. **存储压缩**：冷 KV Block 在 CPU/GPU 端先量化为 **INT8（per-head-group）或 FP8 E4M3** 再通过 `IAsyncBlockStore` 写盘（体积减半，`16 KiB` 刚好对齐 M3 NVMe 66K IOPS 峰值）。
2. **常驻轻量 Page Metadata（体积占原 KV 的 1%–2%）**：每个换出到盘上的 `Block=16`（共 16 个 Key 向量），在 RAM 中仅常驻一对包围盒向量：
   $$\mathbf{k}_{\min}[b, h] = \min_{t \in b} K_{t,h}, \quad \mathbf{k}_{\max}[b, h] = \max_{t \in b} K_{t,h} \quad (\text{FP16，体积占 } \frac{2}{16} \text{ 但仅按 KV Head 存储})$$
   或轻量均值质心 $\bar{\mathbf{k}}[b,h]$ + 半径 $r_{b,h}$（**占原 FP16 KV 的 1.56%–3.1%，128K 上下文仅需 ~200–400 MB RAM**，全部常驻内存/VRAM）。
3. **Top-K 页级跨层推测预取 + 按需精确补读**：
   - **避免第 $L$ 层算出 $\mathbf{q}_L$ 后同步死等读盘**：在执行第 $L$ 层 Attention 与 MLP 期间，后台异步根据**上一步（Step $t-1$）第 $L+1$ 层的 Top-K 命中页表**，提前向 `IAsyncBlockStore` 发起第 $L+1$ 层的**推测预取**（相邻 Decode 步间稀疏注意力页重合率通常达 `85%–95%`），用第 $L$ 层的计算时间掩盖 `~185–379 us` NVMe 延迟；
   - 进入第 $L+1$ 层算出精确 $\mathbf{q}_{L+1}$ 后，立即对冷页 Metadata 计算真实上界得分 $S_{\text{upper}}(b) = \sum_d \max(q_d k_{\min,d}, q_d k_{\max,d})$，识别精确 Top-$K_{\text{blocks}}$（如 `Top-64..128` 块，仅 `1–4 MB`）与滑动窗口页：命中的推测预取页零等待直接消费，仅需向 `IAsyncBlockStore` **按需补读少量（5%–15%）新晋缺失页**并解压至 VRAM KV 临时槽；
   - **吞吐收益**：单步 NVMe 读盘量从 **14 GiB（4600 ms）** 锐减至 **1–2 MiB** 且绝大部分 I/O 延迟被跨层掩盖，长上下文退化曲线平稳、不崩溃、不雪崩。

### 4.3 机械硬盘（HDD）与 NAS 的隔离及代价判定模型

当探针发现挂载路径 `rotational == true`（Linux `/sys/block/*/queue/rotational == 1` 或 Windows/macOS 识别为 `hdd`）时，`profile.storage_devices[].tier_policy` 自动设为 `sequential_snapshot_only`：

- **热路径禁行**：任何基于 `Block=16` 的活跃换页与权重流式卸载**禁止落盘 HDD**（随机读 ~100 IOPS 将导致单步卡死 >100 ms）；若无其他 SSD/RAM 余量，直接返回明确的容量不足或触发上层请求排队背压。
- **连续前缀快照（Sequential Prefix Snapshot）**：仅允许对超过一定长度（如 $N_{\text{prefix}} \ge 2048$ Tokens）的共享系统提示词/静态代码库前缀，打包为 $\ge 4\text{ MiB}$ 的连续对齐归档块写入 HDD，恢复时严格遵循 Roofline 代价比较：
  $$T_{\text{restore}} = \frac{S_{\text{prefix\_kv}}}{BW_{\text{seq\_read}}^{\text{measured}}} + T_{\text{h2d}}(S_{\text{prefix\_kv}}) + T_{\text{open\_latency}}$$
  $$T_{\text{recompute}} = \frac{2 \cdot N_{\text{prefix}} \cdot W_{\text{active\_per\_layer}} \cdot L \text{（简化估算）}}{\text{Peak\_Compute}_{\text{eff}}}$$
  更精确地使用 Phase-1 测得的设备实测 Prefill 吞吐（tokens/s）：
  仅当 $T_{\text{restore}} < 0.8 \cdot \frac{N_{\text{prefix}}}{\text{Prefill\_TPS}_{\text{measured}}}$ 时才从 HDD 恢复快照；否则直接丢弃磁盘快照重新触发一次 GPU `WMMA` Prefill（例如在 `111.6 TFLOPS` 的 RTX 3090 上重算 2K Tokens 7B Prefill 不到 `0.25 s`，而从 120 MB/s 机械硬盘读取相同 2K FP16 KV 需 `~0.95 s` + 寻道延迟，代价模型会自动选择**重新计算**而非盲目读慢盘）。

---

## 5. 阶段 3 分步落地里程碑与量化验收门槛

| Milestone | 核心交付内容 | 硬件验证环境与量化验收指标 |
| --- | --- | --- |
| **3A: Unified VRAM Arena + `--vram-budget`** | `core/vram_arena.hpp/cpp`（`P_arena` 大页状态机、KV 页 `active_kv_blocks` 线性子块管理、`LRU-2`/`pin_refcount`/`STATE_PROMOTING`、预算解析 `BudgetPlan`）、CUDA/Metal Paged KV 接入统一 Arena 基址、`udf-run --vram-budget` | `test_vram_arena` 10 万次 Expert↔KV 借还 / LRU-2 抗扫描 / Pin 保护全过且 `0 malloc`、零外部碎片；`--vram-budget` 严格限制显存水线（超预算清晰报错或约束容量）；RTX 3090 7B CUDA 全驻留模式 $\eta_{\text{bw}} \ge 86\%$（相对 `88.51%` 退化 $< 2\%$） |
| **3B: CPU/GPU 异构双轨执行** | `hetero_planner.hpp`、无竞态双流异步协议（`stream_compute` + `stream_xfer`）、CPU RAM 冷母本就地直算、Prefill 双缓冲 DMA | RTX 3090 使用 `--vram-budget` 将显存压缩至 MoE 模型 60% 运行端到端推理保持 **0 OOM**；`B=1` 冷专家全部 CPU 就地算（0 权重经 PCIe H2D），Output Logits 与全 GPU Oracle 保持数值一致，且显存受限下较“纯 GPU 经 PCIe 搬运”方案提速 $\ge 2.0\times$；`B >= 4` 自动切回双缓冲 H2D 流水线 |
| **3C: NVMe 分层与双模态 KV 存储** | `pal::IAsyncBlockStore` 批量异步升级、`kv_tier_manager.hpp`（Prefix Swap + 跨层推测预取 + 可选 FP8/INT8 稀疏 Top-K Metadata + HDD 策略隔离） | M3 Mac & Linux SSD 验证 64K–128K 长上下文不触发 OOM 且稳态 TPOT 无锯齿毛刺；模拟 HDD（`rotational=1`）时自动禁绝分页热路径并正确输出代价判定结果 |
