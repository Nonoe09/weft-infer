# RFC-002：阶段 2 最小可行单机推理引擎（MVP）技术设计

- **状态**：Draft（待评审确认后进入实现）
- **前置依赖**：[RFC-001 Auto-Profiler](rfc-001-auto-profiler.md)（已完成实测底座验证：Apple M3 P 核 W4A8 `SDOT` 达 `54.89 GB/s`、全核 `70.04 GB/s`，占 STREAM `70.94 GB/s` 的 `77.4%–98.7%`）
- **目标**：在不破坏 `core/` 纯 C++20 边界的前提下，跑通 **1 个稠密模型 + 1 个稀疏 MoE 模型** 的单设备全驻留端到端推理闭环，实现 **Decode 有效显存带宽利用率 $\ge 80\%$**。

---

## 1. 阶段 2 范围界定与目标模型锁定

为避免过早引入跨设备状态复杂性，阶段 2 严格聚焦**单设备全驻留（Single-Device Resident）**基线；显存不足时的 CPU/NVMe 分层卸载与跨机 PP 分别留待阶段 3 与阶段 5 解锁。

### 1.1 目标模型矩阵

| 模型类别 | 锁定参考架构 | 量化格式（MVP 唯一输入） | 覆盖算子与本地联调说明 |
| --- | --- | --- | --- |
| **稠密模型** | **Qwen2.5-7B / Qwen3-8B** | Safetensors AWQ / GPTQ INT4 (`group_size=128`) | RMSNorm、GQA、可选 QK-Norm（Qwen3）、QKV Bias（Qwen2.5）、RoPE、SwiGLU、词表 `151,936` |
| **稀疏 MoE 正式验收模型** | **Qwen3-30B-A3B**（约 17.5 GB INT4） | Safetensors AWQ / GPTQ INT4 (`group_size=128`) | 128 细粒度专家、Top-8 路由、QK-Norm，面向 24 GB+ 独显或 32 GB+ 统一内存完整验收 |
| **稀疏 MoE 本机联调模型** | **Qwen1.5-MoE-A2.7B**（约 8.5 GB INT4）+ 2–4 层合成 Dense/MoE Fixture | Safetensors AWQ / GPTQ INT4 (`group_size=128`) | 确保在 **24 GB Mac（16.08 GiB Wired 水位）** 本地即可完成全套 MoE 逻辑与数值闭环联调 |

### 1.2 边界与非目标（Non-Goals）

- **单机内暂不启用冷专家 CPU 卸载与 NVMe 分页**：模型权重 + MVP 静态 KV 池须完全装入 `profile.gpu_devices[i].safe_working_set_bytes`（`discrete` CUDA）或 `host_memory.unified_wired_limit_bytes`（`unified` Apple Silicon / CPU）。
- **暂不引入 GGUF 解析**：待 Safetensors + Marlin / W4A8 基线稳固达标 $\ge 80\%$ 带宽后再接入 GGUF Loader。

---

## 2. 架构分层与扩展接口（保持 `core/` 零 OS/GPU 依赖）

```text
core/
├── include/udf/core/
│   ├── model_config.hpp        # 纯 C++20 模型超参（层数、head_dim、num_experts、top_k、rope_theta）
│   ├── scratchpad.hpp          # 基于生命周期分析的零分配偏移规划器（ActivationScratchpadPlan）
│   ├── paged_kv_layout.hpp     # 固定 Block=16 Token 的逻辑页表与 Slot 映射（纯索引计算）
│   ├── sampler.hpp             # 采样参数（Temp/Top-K/Top-P/Repetition）与 SPSC 无锁 Token 环形队列
│   └── forward_graph.hpp       # 后端无关的模型前向拓扑描述与步进调度状态机
pal/
├── include/udf/pal/
│   ├── mapped_file.hpp         # 只读零拷贝文件映射（POSIX mmap+madvise / Win32 MapViewOfFile）
│   └── http_server.hpp         # 轻量 C++20 HTTP/1.1 + SSE 流式服务端接口（OpenAI /v1/chat/completions）
backends/
├── include/udf/backends/
│   └── execution_context.hpp   # DeviceBuffer、ComputeStream、Event、GraphCapture 及阶段 2 核心算子接口
```

### 2.1 `core/` 静态激活值复用规划（`ActivationScratchpadPlan`）

`core/` 在引擎初始化阶段对单步前向所有中间张量做**生命周期不重叠别名分析（Liveness Aliasing）**，算出一块单一连续内存的精确总字节数与各中间张量偏移量：

| 阶段区间 | 活跃张量（复用同一片 Scratchpad） | 说明 |
| --- | --- | --- |
| Attention 块 | `norm_out`、`qkv_buf`、`attn_out`、`o_proj_out` | `qkv_buf` 与随后的 `mlp_gate_up` 生命周期完全互斥，直接复用相同基址偏移 |
| Dense MLP 块 | `norm_out`、`gate_up_buf`、`swiglu_out` | 复用 Attention 之后释放的偏移空间 |
| Sparse MoE 块 | `router_logits`、`topk_ids`、`topk_weights`、`permuted_tokens`、`expert_out` | 按 `max_batch * top_k` 上界在初始化期静态封顶 |
| 终段输出 | `final_norm_out`、`lm_logits`（仅活跃行 `[B, vocab]`）、`sampled_ids` | `sampled_ids` 仅 `B * 4 Bytes` |

**硬性不变量**：`Engine::step()` 热路径内严禁出现任何 `malloc`、`new`、`std::vector::resize`、`cudaMalloc` 或 `cudaFree`。

---

## 3. Safetensors `mmap` 加载与布局重排流水线

```mermaid
flowchart LR
    Disk["model.safetensors (disk)"] -->|"IMappedFile (mmap + MADV_WILLNEED)"| Loader["SafetensorsWeightLoader (Header 解析)"]
    Loader -->|"LogicalTensorDescriptor + 64 MiB Pinned Ring"| Repack["IRuntimeLayoutRepacker"]
    Repack -->|"CUDA 后端"| Marlin["CudaMarlinInt4G128 瓦片布局 -> VRAM"]
    Repack -->|"CPU 后端"| CpuPack["CpuNeon/Avx2/Avx512 W4A8 缓存行布局"]
    Repack -->|"Metal 后端"| MetalPack["MetalMpsInt4Packed (Shared Wired Buffer)"]
    Repack -.->|"可选本地缓存"| Cache["~/.cache/undifine/repack/<model_sha>/<isa>/"]
```

### 3.1 Safetensors 零拷贝解析（`SafetensorsWeightLoader`）

1. 读取前 8 字节小端 `uint64_t header_len`（校验 `header_len <= 64 MiB` 防畸形文件）。
2. 在**纯 C++20** 内零依赖解析 JSON Header，提取每个张量的 `dtype`（`I32` / `F16` / `BF16`）、`shape` 与 `[data_begin, data_end]` 偏移（实际文件偏移为 `8 + header_len + data_begin`）。
3. **分片（Sharded）支持**：识别 `model.safetensors.index.json` 中的 `weight_map`，按张量映射打开多个只读 `IMappedFile` 句柄。
4. **引擎 Token 化边界**：
   - `core/` 的前向图与步进调度接口（`StepBatchInput` / `StepBatchOutput`）**严格以 `token_id` 序列为输入输出**，彻底与分词逻辑解耦。
   - **AWQ 与 GPTQ 零点语义归一化（`QuantZeroMode`）**：
     - 显式区分 `QuantZeroMode::Symmetric8`（无零点或对称 GPTQ，`zp = 8`）与 `QuantZeroMode::AsymmetricPerGroup`（AWQ 非对称 per-group `qzeros[g]`，反量化公式 $w = (u - z_g) \cdot s_g$，GPTQ 若带 `qzeros` 须按 `+1` 规范化后接入）。
     - **AWQ**：`INT32` 内部 Nibble 顺序为交错排列 `[0, 2, 4, 6, 1, 3, 5, 7]`，出口统一还原线性序；`qzeros` 按 `AsymmetricPerGroup` 提取为 `uint8_t[out, groups]`。
     - **GPTQ**：`INT32` 内部为线性顺序 `[0..7]`（可选 `g_idx` 还原行序），对称配置映射为 `Symmetric8`。

### 3.2 流式有界重排与后端瓦片布局（`IRuntimeLayoutRepacker`）

为防止加载 30B 模型时在主机 RAM 中产生双倍权重内存峰值，重排严格走 **有界双缓冲流水线（Bounded 64 MiB Staging Ring）**：

1. **逐层/逐张量切片读取**：每次从 `mmap` 视图取单个张量（仅几十 MB），在 Host 64 MiB 固定锁页环（`Pinned Staging Buffer`）中就地执行重排，随后通过 `cudaMemcpyAsync` 写入目标设备槽位并即时释放源页（`madvise(..., MADV_DONTNEED)` 归还 OS Page Cache）。
2. **三大目标 `RuntimeTensorLayout` 规范**：
   - **`CudaMarlinInt4G128`（NVIDIA GPU）**：明确区分 **`Symmetric8`（GPTQ-Marlin）** 与 **`AsymmetricInt4`（AWQ-Marlin，携带分组 `qzeros` 瓦片）**；将 `[K, N]` 权重按 Marlin Tensor Core 指令要求重排为 `(K / 16) × (N / 64)` 交错 16×64 瓦片格式，保证全局内存读取 128B 合并且无 Shared Memory Bank Conflict。
   - **`CpuNeonInt4G128Packed` / `CpuAvx2Int4G128Packed` / `CpuAvx512Int4G128Packed`（CPU / 统一内存回退）**：按行主序 `[N, K/2]` 打包，每行按 `cache_line_bytes`（x86 64 B / Apple Silicon 128 B）对齐；**严禁在 W4A8 内核内硬编码 `-8 * sum(q_x)`**——`prepare_w4a8_activations` 须预计算每组 `sum_q_x[g]`，内核在组末按 `QuantZeroMode` 分别应用 `-8 * sum_q_x[g]`（对称）或 `-qzeros[r, g] * sum_q_x[g]`（AWQ 非对称），**直接对接阶段 1 实测达 `70.04 GB/s` 的 W4A8 `SDOT` / `vpdpbusd` / `vpmaddubsw` 内核**。
   - **`MetalMpsInt4Packed`（Apple Silicon 统一内存）**：直接分配于 `MTLStorageModeShared` / `Private` 受 `unified_wired_limit_bytes` 约束的持久化缓冲区，配合 32B/128B 对齐以适配 Apple GPU `simdgroup_matrix` 访存。
3. **二次启动加速缓存（Repack Cache）**：对重排产物支持可选写入 `~/.cache/undifine/repack/<model_hash>/<layout_id>.bin`，下次启动直接 `mmap` + 顺序加载，跳过 CPU 端位重排计算。

---

## 4. 零拷贝前向执行图与算子融合设计

### 4.1 后端执行抽象（`backends/include/udf/backends/execution_context.hpp`）

在 `backends/` 新增极薄算子接口 `IExecutionSession`，不暴露任何 CUDA/Metal 类型到 `core/`：

- **显存/内存管理**：`alloc_device(bytes, align)`、`alloc_pinned(bytes)`、`copy_h2d_async`、`copy_d2h_async`
- **基础融合算子**：
  - `rmsnorm_residual_f16(x, residual, weight, out, eps, rows, hidden)`（残差相加 + RMSNorm 单次访存融合，减少 1 次全局读写）
  - `linear_w4a16(x, packed_w, scales, qzeros, zero_mode, bias, out, M, N, K)`（明确区分 `Symmetric8` GPTQ 与 `AsymmetricInt4` AWQ-Marlin 路径；Prefill 走 Marlin GEMM，Decode $M \le 8$ 走 Marlin/专用低批量 GEMV 路径）
  - `qk_norm_rope_and_append_kv_f16(q, k, v, q_norm_w, k_norm_w, k_cache, v_cache, block_table, seq_lens, batch_pos, ...)`（接收可选 `q_norm_w` / `k_norm_w`，为空则跳过；在寄存器内一次完成 Qwen3 Head RMSNorm + RoPE 旋转 + Block=16 Paged KV 写入，避免每层多 2 次 Kernel 启动）
  - `paged_attention_f16(q, k_cache, v_cache, block_table, seq_lens, out, ...)`（CUDA 侧接入 FlashInfer / FlashAttention Paged Kernel；支持 GQA 分组广播）
  - `swiglu_f16(gate, up, out, rows, inter_dim)`（融合门控与 SiLU）
- **稀疏 MoE 算子链**：
  1. `moe_router_topk(hidden, router_w, topk_ids, topk_weights, num_experts, top_k)`（单内核完成线性投影 + Softmax + Top-K 归一化）
  2. `moe_permute_tokens(x, topk_ids, sorted_token_ids, expert_offsets)`（Prefill 阶段将 Token 按专家 ID 重排为连续分组输入；Decode $B=1$ 时跳过重排直接按 `topk_ids[0..7]` 索引激活专家）
  3. `moe_grouped_w4a16(x_or_permuted, expert_weights_ptrs, topk_ids, expert_offsets, out)`（Decode 分桶 CUDA Graph $B \in \{1, 2, 4, 8\}$ 内**必须采用固定 Grid（按 $B \times K_{\text{top}}$ 绑定）的设备端间接寻址核**，由每个 CTA 直接读取设备侧 `topk_ids` / `expert_offsets` 索引对应专家指针，**严禁将 `expert_offsets` 回传 Host 动态决定 Grid**）
  4. `moe_unpermute_weighted_add(expert_out, topk_weights, residual, out)`

### 4.2 CUDA Graph 分桶捕捉（消除 Host 启动气泡）

对于 Decode 阶段（单层约 12–18 个算子，60 层近 1,000 次 Launch）：
- 若不开启 CUDA Graph，Host 侧 Launch 开销（约 5–15 µs/次）将累计 **5–15 ms/token**，直接毁掉带宽利用率。
- **阶段 2 方案**：初始化时针对标准桶大小 $B \in \{1, 2, 4, 8\}$ 各捕捉一张**整模型前向 + MoE 固定 Grid 设备端间接发射 + GPU 采样 CUDA Graph**：
  - 所有变化标量（`seq_lens`、`block_table`、`slot_mapping`）全部存放在固定地址的 Device 缓冲区，每步仅通过 1 次微型 `cudaMemcpyAsync` 更新元数据后调用 `cudaGraphLaunch()`。
  - 若遇到非桶批大小或超长 Prefill 分块（Chunked Prefill），直接走普通异步 Stream，无图回退成本。

---

## 5. 纯 C++20 异步采样循环与流式输出骨架

### 5.1 避免词表 Logits 跨 PCIe 回传的 GPU 端采样

Qwen2.5 / Qwen3 词表高达 `151,936`。以 FP16 计算单 Token 的 Logits 约 `304 KiB`（$B=8$ 时达 `2.4 MiB`），每步回传 Host 再采样会平白增加 PCIe 延迟与 CPU 排序开销。

因此阶段 2 强制执行 **设备端采样（Device-Side Sampling）**：
1. LM Head 仅对每个序列的**最后一个有效 Token** 计算 Logits `[B, vocab_size]`（Prefill 丢弃非末位隐藏状态，节省绝大部分 LM Head 算力）。
2. 当 `temperature == 0`（Greedy）：直接在设备端执行分段 Warp/Block Argmax。
3. 当采样随机模式（Top-K / Top-P / Repetition Penalty）：在设备端就地应用历史惩罚掩码后执行 Radix/Warp Top-K 过滤与 Gumbel-Max / Philox RNG 采样。
4. 通过 `cudaMemcpyAsync` 仅回传 **`B × 4 Bytes` 的 `token_id`** 至锁页环形区，通过 SPSC 无锁队列唤醒 Detokenizer 与 HTTP SSE 推流线程。

### 5.2 两级步间重叠循环（Zero-Bubble Step Loop）

```text
GPU Stream : [ Step t Forward + GPU Sample ] ──(Event t)──▶ [ Step t+1 Forward + GPU Sample ]
Host Thread:   (准备 Step t+1 block_table/seq_lens)        [ 读 Step t 4B token_id -> Detokenize + SSE flush ]
```

Host 侧在 Step $t$ 的 GPU 图执行期间提前填好 Step $t+1$ 的请求槽位与页表（`cudaEventQuery` / `Event::synchronize` 仅在获取上一步 `token_id` 前检查），做到 **Host 零同步气泡**。

### 5.3 HTTP 服务与无 `std::regex` 的 BPE 分词器边界

- `core/` 推理引擎严格只接收与输出 `token_id` 序列（与自然语言编解码完全解耦）。
- 新增 `apps/serve/`（`udf-serve` 可执行目标，属于后续 Milestone 2B）：
  - 基于纯 C++20 无阻塞 Socket/Reactor（复用 `pal/` 网络原语）实现轻量 OpenAI 兼容端点：
    - `GET /health`
    - `POST /v1/chat/completions`（支持 `stream: true` SSE 增量输出）
  - 内置最小化 **BPE Tokenizer（读取 HuggingFace `tokenizer.json`）**，消除对 Python 运行时的任何依赖，单二进制直接发布。
  - **预分词器实现约束**：严禁使用 C++ 标准库 `std::regex`（其 ECMAScript 语法不支持 `\p{L}` / `\p{N}` 等 Unicode 属性分类，且存在回溯性能灾难），必须使用**轻量 UTF-8 码点分类状态机**（手写字母/数字/空白/标点类别判定与 GPT-2/Qwen2.5 字节级 BPE 切分规则），并在测试集中加入与 HuggingFace `AutoTokenizer` 对齐的专项 Token 一致性测试。

---

## 6. 阶段 2 验收标准与 $\ge 80\%$ 带宽利用率验证方法

### 6.1 实测带宽利用率公式

基于阶段 1 Auto-Profiler 测得的真实物理带宽 $\text{BW}_{\text{eff}}$（`effective_vram_bw_gbps` 或 Apple Metal 统一内存实测带宽），阶段 2 端到端 Decode 有效带宽利用率定义为：

$$\eta_{\text{bw}} = \frac{\left( W_{\text{active\_per\_step}} + \text{KV}_{\text{read\_per\_step}} \right) / \text{TPOT}_{\text{measured}}}{\text{BW}_{\text{eff}}}$$

其中：
- **稠密模型** $W_{\text{active\_per\_step}}$ 为整模型量化权重 + 非量化 Norm/LM Head/Embedding 字节数；
- **稀疏 MoE 模型** $W_{\text{active\_per\_step}}$ 为共享骨架权重 + 单步实际激活的 $K_{\text{top}}$ 个专家权重字节数（按去重后的激活专家数精确统计）。

### 6.2 验收门禁（Exit Gate）

| 验收项 | 验收指标 |
| --- | --- |
| **正确性** | Qwen2.5/Qwen3 Dense、Qwen1.5-MoE-A2.7B（本机联调）与 Qwen3-30B-A3B（24 GB+ 正式验收）及合成 AWQ/GPTQ Fixture 贪心解码（`temp=0`）输出与参考实现（FP32 参考前向 / Transformers）一致性校验通过；BPE 预分词状态机与 HF `AutoTokenizer` 对齐 |
| **内存零碎片** | 运行 1,000 步连续批处理，通过 Hook 计数验证前向热路径内部 `malloc` / `cudaMalloc` 次数 **严格为 0** |
| **带宽利用率** | 单并发（$B=1$）与短上下文（512 Tokens）Decode 下，CUDA 独显与 Apple Silicon 统一内存的 $\eta_{\text{bw}} \ge 80\%$ |
| **端到端体验** | `udf-serve --model <dir>` 读取阶段 1 `profile.json`（或开机 2 秒快速自检）零手动调参启动，提供流式 SSE 输出与实时 `achieved_bw_gbps` 遥测日志 |
