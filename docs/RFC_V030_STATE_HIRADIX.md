# RFC-v0.3.0: State-Aware HiRadix, `StateSnapshotStore` & `<think>` Rollback

> 状态：Phase 1A 定稿（纯 `core/` 通用底座，模型无关，版本号保持 `0.2.2`）
> 上位约束：[ARCHITECTURE.md](ARCHITECTURE.md) 不变量 1、2、4、5。

---

## 1. 现有模块审计摘要

| 模块 | 路径 | 现有契约与关键事实 |
|---|---|---|
| `RadixPrefixTree` | `core/include/udf/core/radix_cache.hpp`, `core/src/radix_cache.cpp` | 预分配节点池，严格 `kKvBlockTokens = 16` 全块不可变共享；`Node` 持有 `parent`, `phys_block`, `active_seq_refcount`, `child_count`, `serial`, `protect_until_step`, `in_lru`；仅叶子且 `active_seq_refcount == 0` 可 LRU 淘汰。 |
| `PagedKvBlockAllocator` / `KvTierManager` | `core/include/udf/core/paged_kv_layout.hpp`, `core/include/udf/core/kv_tier_manager.hpp` | `block=16` 页式 KV 块表；尾块（`< 16` tokens）归活跃序列独占，永不进前缀树，消除 CoW 竞态；Tier-1 Host RAM 槽位按 `ram_kv_budget_bytes` 预分配。 |
| `MultiGpuContextPlanner` | `core/include/udf/core/multi_gpu_planner.hpp`, `core/src/multi_gpu_planner.cpp` | 按不变量 4 计算 `host_kv_tier_budget_bytes`（扣除 `cold_expert_bytes` 与 `host_lookup_resident_bytes` 后的 `hiradix_tier1` 统一 RAM 预算）。 |
| `ContinuousScheduler` | `core/include/udf/core/scheduler.hpp`, `core/src/scheduler.cpp` | 已有 `enable_delay_hit` / `waiting_should_delay()`、`enable_thinking_kv` 与 `sl.promotion_block_cap = pos / kKvBlockTokens`（在首个生成 `<think>` token 处截断可晋升块上限）。 |
| `ModelExecutionSpec` | `core/include/udf/core/execution_spec.hpp`, `core/src/execution_spec.cpp` | 已提供 `LayerAttnKind::LinearRecurrent`、`state_slot_idx`、`state_bytes_per_seq`、`num_linear_recurrent_layers()`、`total_state_bytes_per_seq()` 与 `state_snapshot_stride = 512`。 |

---

## 2. 三项核心设计拍板

### 2.1 非 `block=16` 对齐的 Turn / `<think>` 入口位置

| 方案 | 复杂度 | 命中率与尾块开销 | 并发安全性 |
|---|---|---|---|
| **A. 向下截断至最近 16 对齐块（拍板）** | 低：直接复用 `RadixPrefixTree` 既有全块节点，零新增数据结构 | 单次 Turn 边界最多重算 `<= 15` tokens（4K 上下文下 `< 0.4%`，32K 下 `< 0.05%`） | 天然零 CoW：全块严格不可变，与现有 `promotion_block_cap = pos / kKvBlockTokens` 完全一致 |
| B. 节点记录精确 `snapshot_token_pos` + 尾块 CoW | 高：需引入部分块引用计数、分叉 CoW 拷贝与双键匹配 | 省去 `<= 15` tokens 重算，收益微弱 | 并发分叉下易引入尾块 CoW 竞态与显存碎片 |

**拍板结论**：采用 **方案 A（向下取整到最近 `block=16` 边界）**。
- 当 Turn 结束或检测到 `<think>` 入口位于 `pos` 时，有效快照挂载点为 `aligned_pos = (pos / kKvBlockTokens) * kKvBlockTokens`（严格位于 `<think>` 之前，保证零污染）。
- `RadixPrefixTree::Node` 仅需增加一个字段 `std::uint64_t state_snapshot_id = 0;`（纯 Transformer 下恒为 `0`，零额外路径开销）。
- `StateSnapshotStore::store(bytes, size, token_pos)` 仍显式保存 `token_pos` 供校验与诊断。

### 2.2 `StateSnapshotStore` 共享 `hiradix_tier1` RAM 预算与安全淘汰

- `MultiGpuContextPlanner` 算出的 `host_kv_tier_budget_bytes` 作为 Tier-1 统一预算池，同时约束 KV 块缓存与 `StateSnapshotStore`。
- `StateSnapshotStore` 设计：
  - 不可变句柄 `StateSnapshotId`（`uint64_t`，`0` 为空/无效）；
  - 可插拔 `SnapshotAllocator`（默认 `std::malloc`/`std::free`；CUDA 后端可注入 `cudaHostAlloc` Pinned RAM 分配器用于异步 DMA）；
  - 按字节计账（`used_bytes_ <= budget_bytes_`），维护双向链表 LRU 顺序与 `pin_count` 引用计数；
  - `evict_lru_until(free_bytes)` 仅跳过 `pin_count > 0` 的快照（正在被异步 H2D 恢复或被并发分支引用的快照**绝不被淘汰**），其余按 LRU 顺序回收并返回被淘汰 ID 列表（供上层同步清理节点引用）。
- **防悬空双保险**：
  1. 淘汰通知可清理 `RadixPrefixTree` 节点上的 `state_snapshot_id`；
  2. `match_prefix_hybrid()` 在沿树匹配时对候选 `state_snapshot_id` **原子执行 `snapshot_store->pin(id)`**：若快照已失效/被淘汰，`pin` 返回 `false`，遍历自动忽略该陈旧 ID 并回退至更浅的有效快照（若无则 `L_reuse = 0`），绝不返回悬空句柄。

### 2.3 `Delay Hit` 与多并发分叉协调时序

假设请求 A 正在 `PrefillChunk` 计算前缀 `[0..2048)`，B/C/D 并发到达且共享该前缀：

```text
Step t0: A 开始 Prefill [0..2048)
         B/C/D 进入 waiting_pool_，waiting_should_delay() 检测到共享前缀且 A 尚未完成晋升 -> 暂缓准入

Step t1: A 每完成 16 tokens 晋升 KV 块；在 SnapshotTriggerPolicy 触发点（512 / Turn / <think>）
         拍取不可变 State 快照 -> store() -> set_node_state_snapshot(node_2048, snap_id)

Step t2: A 晋升完成（或 B/C/D 达到 delay_hit_timeout_steps），B/C/D 出队准入
         各自调用 match_prefix_hybrid(tokens, require_state_snapshot=true, &store):
           - 命中 KV 块 [0..2048) 并 pin KV 引用链
           - 原子 pin(snap_id)（pin_count: 0 -> 1 -> 2 -> 3 -> 4）
           - 返回 out_snapshot_id = snap_id, out_reused_tokens = 2048

Step t3: B/C/D 各自从 RecurrentStateSlotPool::acquire_slot() 获取独立 slot_id (0/1/2/3)
         并行将只读快照拷贝/DMA H2D 到各自固定地址 slot_id 显存，完成后各自 unpin(snap_id)
         之后 A/B/C/D 各自原地推进不同后缀状态，互不踩踏
```

---

## 3. 新增与扩展接口清单（Phase 1A）

1. **`core/include/udf/core/recurrent_state.hpp` & `core/src/recurrent_state.cpp`**
   - `RecurrentStateLayout`：由 `ModelExecutionSpec` 派生每线性层 `conv_state` / `ssm_state` 字节偏移、对齐与 `total_bytes_per_seq`；
   - `RecurrentStateSlotPool`：固定 `max_concurrency` 逻辑槽位池（`acquire_slot` / `release_slot` / `active_count`）；
   - `SnapshotAllocator`、`StateSnapshotStore`（`store` / `pin` / `unpin` / `get` / `evict_lru_until` / `used_bytes` / `budget_bytes`）。
2. **`core/include/udf/core/radix_cache.hpp` & `core/src/radix_cache.cpp`**
   - `Node` 增加 `std::uint64_t state_snapshot_id = 0`；
   - 新增 `set_node_state_snapshot(node_idx, snapshot_id)`、`node_state_snapshot(node_idx)`；
   - 新增 `HybridPrefixMatch` 与 `match_prefix_hybrid(tokens, num_tokens, out_phys_blocks, max_out_blocks, require_state_snapshot, snapshot_store)`：
     - `require_state_snapshot == false`：完全等价原 `match_prefix`；
     - `require_state_snapshot == true`：严格执行不变量 1，$L_{\text{reuse}} = \min(L_{\text{kv}}, P_{\text{deepest\_valid\_state\_snapshot}})$，回滚多余 KV 节点的 `active_seq_refcount` 并原子 `pin` 命中快照。
   - 新增 `SnapshotTriggerPolicy`（纯状态机，默认 `stride = 512`）：封装周期步长、Turn 边界、`<think>` 入口边界判定及思考段禁写持久快照标记。

---

## 4. Phase 1B 补充契约：末块预切分（Prefill Tail Split）

核查 `core/src/scheduler.cpp` 发现：当前 `run_prefill_chunk()` 直接按 `chunk = min(remaining, limit)` 推进至非 16 对齐的 `prompt_len`（如 `4101`）。由于线性递归状态**不可逆**，单次前向一旦跨过 `4096`，实时状态即被 `[4096..4101)` 污染，无法回退拍取 `4096` 快照。

**契约要求（Phase 1B 落地至 `scheduler.cpp`）**：
- 仅当 `num_linear_recurrent_layers() > 0`（纯 Transformer 零改动）：
  - 若当前 chunk 范围 `[prefill_cursor, new_end)` 跨过 `aligned_end = (new_end / kKvBlockTokens) * kKvBlockTokens` 且 `prefill_cursor < aligned_end < new_end`（或跨越 `SnapshotTriggerPolicy` 触发点）：
  - **先将本次 chunk 截断到 `aligned_end`**，执行前向并拍取精确的 `aligned_end` 不可变快照；
  - 下一拍再执行剩余 `1..15` 个尾 token，保证快照状态与 `block=16` KV 边界逐 token 严格一致。

---

## 5. `Qwen3.5-4B-Q4_K_M.gguf` 实测规范与 `llama.cpp` 数学契约

> 验证靶机：`zcp:/home/shared1/weft-e2e-models/Qwen3.5-4B-Q4_K_M.gguf`（2.6 GiB，`unsloth/Qwen3.5-4B-GGUF`，GGUF v3，`426` tensors，`46` KV）
> 参考实现：`zcp:/home/shared1/tools/llama.cpp`（`b1-0376b39`，CPU 版 `build-cpu/bin/llama-cli`）

### 5.1 核心元数据键
| 键名 | 实测值 |
|---|---|
| `general.architecture` | `qwen35` |
| `qwen35.block_count` / `embedding_length` / `feed_forward_length` | `32` / `2560` / `9216` |
| `qwen35.context_length` | `262144` |
| `qwen35.attention.head_count` / `head_count_kv` / `key_length` / `value_length` | `16` / `4` / `256` / `256` |
| `qwen35.attention.layer_norm_rms_epsilon` | `1e-6` |
| `qwen35.rope.freq_base` / `rope.dimension_count` / `rope.dimension_sections` | `10000000.0` / `64` / `[11, 11, 10, 0]` |
| `qwen35.full_attention_interval` | `4`（`blk.0,1,2` Linear，`blk.3` Full Attn） |
| `qwen35.ssm.conv_kernel` / `state_size` / `group_count` / `time_step_rank` / `inner_size` | `4` / `128` / `16` / `32` / `4096` |
| `tokenizer.ggml.model` / `eos_token_id` | `gpt2` / `248046` |

### 5.2 张量布局要点（`blk.0..2` vs `blk.3`）
- **注意**：`ffn_norm` 在真实 GGUF 中命名为 **`post_attention_norm.weight`**（`gguf_names.cpp` 需新增映射）。
- **Linear 层 (`blk.0..2`)**：分离式 `ssm_alpha.weight` `[2560, 32] Q8_0`、`ssm_beta.weight` `[2560, 32] Q8_0`、`attn_qkv.weight` `[2560, 8192] Q5_K`、`attn_gate.weight` `[2560, 4096] Q4_K`、`ssm_conv1d.weight` `[4, 8192] F32`、`ssm_a` `[32] F32`、`ssm_dt.bias` `[32] F32`、`ssm_norm.weight` `[128] F32`、`ssm_out.weight` `[4096, 2560] Q5_K`。
- **Full Attention 层 (`blk.3`)**：`attn_q.weight` `[2560, 8192] Q4_K`（**`8192 = 2 * 16 * 256`，按 head 交错拼接 Q 与 sigmoid gate**）、`attn_k.weight` `[2560, 1024] Q4_K`、`attn_v.weight` `[2560, 1024] Q6_K`、`attn_output.weight` `[4096, 2560] Q4_K`、`attn_q_norm.weight` `[256] F32`、`attn_k_norm.weight` `[256] F32`。

### 5.3 六项数学契约（直读 `llama.cpp` 源码与 GGUF 实测统计）
1. **门控参数**：分离式 `ssm_alpha` / `ssm_beta`（无融合 `ssm_ba`）。
   - `beta = sigmoid(alpha_proj_beta)`
   - `ssm_a` 实测全负（`blk.0: [-0.3810, -0.0147]`，已预计算为 `-exp(A_log)`）
   - `g = softplus(alpha + ssm_dt.bias) * ssm_a`（严格 `< 0`，衰减系数 `exp(g) in (0, 1)`）
2. **因果短卷积与激活**：`conv_input = concat(conv_state[K-1, C], qkv_mixed[T, C])` → `ggml_ssm_conv(conv_input, ssm_conv1d)` → **`SiLU`** 后再切分 `Q [128, 16]`、`K [128, 16]`、`V [128, 32]`。
3. **L2 Norm 与 Q 缩放**：
   - `build_gdn_l2_norm(x, eps)`: `rms_norm(x, eps / n) * (1 / sqrt(n))`，等价于 `x / sqrt(sum(x^2) + eps)`（`eps = 1e-6`）；
   - DeltaNet 内 `scale = 1 / sqrt(S_v) = 1 / sqrt(128)`。
4. **DeltaNet 状态更新与输出门控 RMSNorm**：
   - 每步：`S *= exp(g)` → `delta = (v - S^T k) * beta` → `S += k * delta^T` → `o = (S^T q) * (1/sqrt(S_v))`（H_v=32 对 H_k=16 循环映射 `iq1 = iv1 % neq1`）；
   - 输出门控：`build_norm_gated`: `RMSNorm(o, ssm_norm, eps=1e-6) * SiLU(z)`，按 `head_v_dim = 128` 归一化。
5. **Full Attention 细节**：
   - `attn_q` 按 head 交错切分（stride `2 * 256`）：偏移 `0` 为 `Q`，偏移 `256` 为 `gate`，输出 `attn_out * sigmoid(gate)`；
   - `Q/K` 经 `RMSNorm`（`eps=1e-6`）后应用 **Partial IMROPE**（`LLAMA_ROPE_TYPE_IMROPE`，`rope.dimension_count = 64` / `head_dim = 256`，`rope.dimension_sections = [11, 11, 10, 0]`，`freq_base = 1e7`）。
6. **RMSNorm 偏移（实测 float32 均值验证）**：**全部 6 类 Norm 权重均已烘焙 `+1`，运行时直接乘 `w`（不加 `+1`）**：
   - `output_norm.weight`: `mean=3.1954`
   - `blk.0.attn_norm.weight`: `mean=1.1386`
   - `blk.0.post_attention_norm.weight`: `mean=0.9500`
   - `blk.0.ssm_norm.weight`: `mean=0.9223`
   - `blk.3.attn_q_norm.weight`: `mean=1.3567`
   - `blk.3.attn_k_norm.weight`: `mean=1.3434`

### 5.4 `llama-cli` 黄金基线（`--temp 0 --seed 0`）
> 注：`llama-cli` 默认套用对话模板；Phase 1B-1 做 CPU 逐 token 与 logits 对齐时，将直接对比同一输入 token 序列的贪心输出。
- **Prompt 1**（`"The capital of France is"`, `-n 32`, Prefill 54.7 t/s, Gen 10.2 t/s）：
  `[Start thinking]\n\nThinking Process:\n\n1.  **Analyze the Request:** The user is asking for the capital of France.\n2.  **Retrieve Knowledge:** Access`
- **Prompt 2**（`"<|im_start|>user\nWrite a C++20 function to compute factorial recursively.<|im_end|>\n<|im_start|>assistant\n<think>\n"`, `-n 64`, Prefill 80.5 t/s, Gen 9.9 t/s）：
  `<think>\n\n</think>\n\nHere is a C++20 function to compute the factorial recursively.\n\nWhile C++20 introduced \`std::ranges\` and \`std::execution\` policies, the core logic for a simple recursive factorial remains the same as in previous versions. However, I will include a note about **stack`

