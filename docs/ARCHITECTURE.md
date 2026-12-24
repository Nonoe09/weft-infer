# `weft-infer` Architecture Blueprint

> 本文档是 `weft-infer` 自 `v0.2.2` 起的正式架构规范与 PR 审查准绳。核心原则：**通用底座优先、单向依赖、严禁在规划器与执行路径中散落模型名特判（如 `if (arch == "qwen4")`）**。

---

## 1. 四层单向依赖边界

依赖方向严格自上而下：`4. Serving Plane → 3. Backend Executors → 2. Memory & Cache Fabric → 1. Model Recipe`。

| 层级 | 核心组件 | 职责范围 | 绝对禁区 |
|---|---|---|---|
| **1. Model Recipe** | GGUF / Safetensors Loader、`ModelConfig`、`ModelExecutionSpec`（`execution_spec.hpp/.cpp`） | 解析文件元数据、张量布局与分词器；无损翻译为静态执行契约 `ModelExecutionSpec`（逐层注意力类型、KV 生产/消费关系、固定状态槽位、查表段描述符）。 | 禁止包含 CUDA/Metal/OS 头文件；禁止分配 GPU 显存；禁止发起 HTTP/I/O 调度。 |
| **2. Memory & Cache Fabric** | `MultiGpuContextPlanner`、`PagedKvLayout` / `PagedKvPool`、`RecurrentStatePool`、`HiRadix`、`HostLookupTier` | 依据 `ModelExecutionSpec` 统一求解 Tier-0 VRAM、Tier-1 Host RAM、Tier-2 NVMe 预算；管理页式 KV、固定并发递归状态槽位、前缀树快照与跨层拓扑约束。 | 禁止硬编码具体模型名称；禁止在规划阶段执行前向算子；禁止静默跨 Stage 拆分共享 `kv_group_id`。 |
| **3. Backend Executors** | `SessionCore`、`AttnExecutor`（Full / LinearRecurrent / Sparse）、`FfnExecutor`（Dense / MoE）、`LookupExecutor`（CPU/Metal/CUDA） | 实现各算子核、异步 DMA 双缓冲预取、Per-Stage CUDA Graph 捕获/重放，以及多卡 `CrossDeviceLink` 通信。 | 禁止在 Decode 热路径做动态 `malloc`/`cudaMalloc`、虚函数派发或非必要 D2H 同步；禁止感知 HTTP 协议与 Chat 模板。 |
| **4. Serving Plane** | `ContinuousScheduler`、Chunked Prefill、Delay Hit、Thinking Budget、三协议适配器、`weft bench` | 请求调度、多并发槽位分配、流式 SSE 协议转换、思考预算闭合与基准压测。 | 禁止直接操作底层显存指针或绕过 `ModelExecutionSpec` / Planner 估算资源。 |

---

## 2. 五条系统级硬不变量

1. **不变量 1（HiRadix 混合最小安全截断）**
   含 `LinearRecurrent` 层的混合模型，前缀复用长度严格取：
   `reused_tokens = min(kv_block_match, deepest_valid_state_snapshot)`。
   任何情况下不得仅恢复 KV 而丢弃/错配对应的 `RecurrentState`。

2. **不变量 2（Thinking-Aware 与不可逆 State 协同）**
   由于递归状态不可逆回退：
   - 长 Prefill 每 **`512` tokens**（默认 `state_snapshot_stride = 512`）周期性拍快照；
   - Turn 结束强制拍快照；
   - 进入 `<think>` 前强制保留入口快照（便于后续轮次跳过思考块复用可见前缀）；
   - 所有快照统一纳入 Tier-1 Host RAM LRU 管理。

3. **不变量 3（跨层 KV 共享拓扑约束）**
   共享同一 `kv_group_id` 的 `ProduceAndConsume` 与 `ConsumeOnly` 层默认**不得静默切分到不同 GPU Stage**。
   `MultiGpuContextPlanner` 必须优先调整 Stage 切点将整个共享组保持在同一 Stage；若单卡物理显存无法容纳整组，必须返回明确诊断错误而非生成非法跨卡 KV 引用。

4. **不变量 4（三级统一预算求解顺序）**
   - **Tier-0 VRAM**：固定运行时开销 + 并发 `RecurrentState` 槽位 → 最小 KV 底线（**仅计 `KvRole::ProduceAndConsume` 层**）→ Dense / Shared 必驻权重 → MoE 热专家槽位 → 剩余空间反哺 KV。
   - **Tier-1 Host RAM**（默认 85% 安全水位）：MoE 冷专家 → `HostLookup` 常驻表（**CPU 端反量化 + 双缓冲 `dma_stream` 前瞻传 `FP16`**）→ HiRadix Tier-1 统一池（KV + State 快照）。
   - **Tier-2 NVMe**：Full-Block 聚合 I/O + 溢出且允许落盘的 `HostLookup` 表（`allow_nvme_backing == true`）。

5. **不变量 5（CUDA Graph 固定地址与固定步长不变量）**
   `LinearRecurrent` 状态原地更新、`SparseAttention` 选块使用固定上限缓冲、热路径零虚函数与零步内动态分配，确保纯 GPU 全显存 Decode (`num_tokens == 1`) 下稳定命中 Per-Stage CUDA Graph 并保持 `temp=0` 确定性。

---

## 3. `cuda_execution_session.cpp` 零回归 5 模块拆分蓝图（Step 3 目标）

为保持可维护性并避免单文件持续膨胀，Step 3 将按**零虚函数 `namespace detail` 共享状态**原则拆分为 5 个文件（不引入任何额外虚调用或动态分发）：

| 文件 | 职责边界 |
|---|---|
| `cuda_session_state.hpp` | 定义 `CudaSessionState` 与 `namespace detail` 共享辅助函数声明（零虚函数，仅持有既有 POD/RAII 成员）。 |
| `cuda_weight_loader.cpp` | GGUF / Safetensors 权重上传、MoE 扁平指针表构建、混合热槽位预热与 `HostLookup` 双缓冲初始化。 |
| `cuda_attn_executor.cpp` | `rmsnorm_residual`、`qk_norm_rope_and_append_kv`、`paged_attention`（及后续 `LinearRecurrent` / `SparseAttention`）。 |
| `cuda_ffn_executor.cpp` | Dense `linear_quant`、MoE Router + 5 核 Fused Grouped MoE Decode、混合 2-barrier CPU 冷专家池与滞回异步迁移。 |
| `cuda_execution_session.cpp` | `IExecutionSession` 薄门面层：生命周期、Stage 调度、CUDA Graph 捕获/重放与遥测导出。 |

### Step 3 零回归验收红线（双 RTX 4090）
- `Qwen3-30B-A3B-Q4_K_M` 全显存单卡（`--gpus 0`）：**`≥ 205 tok/s`**
- `Qwen3-30B-A3B-Q4_K_M` 全显存双卡（`--gpus 0,1`）：**`≥ 200 tok/s`**
- `Qwen3-30B-A3B-Q4_K_M` 14G 混合双卡（`--kv-type k8v4`）：**`≥ 33 tok/s`**
- `temp=0` 连续输出：`DETERMINISM_EXACT_MATCH`

---

## 4. `v0.3.0` 通用混合架构三阶段路线摘要

已拍板的两项核心工程决策：
- **PLE / Engram 查表策略**：统一 **CPU 端反量化 + 双缓冲 `dma_stream` 异步前瞻传 `FP16`**（最小化 CUDA 核复杂度并完全隐藏 PCIe 延迟）。
- **State 快照粒度**：默认 **`state_snapshot_stride = 512` tokens** + Turn 结束与进入 `<think>` 前强制拍快照。

| 阶段 | 核心交付 | Go / No-Go 标准 |
|---|---|---|
| **Phase 1** | `LayerAttnKind` / `ModelExecutionSpec` 全链路接入 + `qwen4` GGUF 映射 + `RecurrentStatePool` + Gated DeltaNet CPU/Metal/CUDA 算子 + `shared_expert` | 三端 `-Werror` 零警告；`zcp` 上与 `llama.cpp` 逐 token 对齐贪心输出与 logits。 |
| **Phase 2** | `SparseAttention`（QSA 4-token 块 Indexer）+ `paged_attention_sparse` + 全显存混合层 CUDA Graph | `32K–128K` 大海捞针 100% 命中；`temp=0` `DETERMINISM_EXACT_MATCH`。 |
| **Phase 3** | `HostLookupTier`（PLE/Engram 常驻 RAM / NVMe 溢出 + 前瞻 DMA）+ HiRadix State 快照/回滚 + 4–8 路并发压测 | 单/双卡稳定运行完整 `Qwen4-35B-A3B`；长前缀 2 轮 TTFT 降 **≥ 10×**；`Qwen3-30B-A3B` / `Qwen3-8B` 零回归。 |
