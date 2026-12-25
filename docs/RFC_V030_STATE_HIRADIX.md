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
