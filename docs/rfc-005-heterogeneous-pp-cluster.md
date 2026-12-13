# RFC-005：局域网零配置异构不均匀流水线（RTX 3090 + Apple M3）

- **状态**：Draft（Milestone 4B 投机解码闭环后起草，待评审后启动阶段 5 编码）
- **前置依赖**：
  - [RFC-001 Auto-Profiler](rfc-001-auto-profiler.md)（`profile.json` 与 `network_probe` 载荷曲线）
  - [RFC-002 MVP 引擎](rfc-002-mvp-engine.md)（零分配执行图、三端 `IExecutionSession`）
  - [RFC-003 异构 Arena 与冷 KV 分层](rfc-003-heterogeneous-arena-and-kv-tiering.md)（Roofline 规划、Arena、Tier-0/1/2）
  - [RFC-004 Serve / 投机解码 / CLI](rfc-004-serve-speculative-and-cli.md)（`ContinuousScheduler`、Radix、`weft` 单入口）
- **阶段 5 目标**：把“单机分层”扩展为“**跨机不均匀流水线并行（PP）**”，在现有两台真实机器上做到：
  1. 局域网**零配置发现与显式配对**后自动组队；
  2. 由 Roofline 按**实测算力/显存/链路**切层（`capacity` 优先装得下，`balanced` 优先最慢级最短）；
  3. 阶段间激活可选 **FP16 / INT8 / FP8-E4M3** 压缩传输，默认 FP16 且必须可回退；
  4. 节点断线时**只丢未提交工作**，已提交 Token 不重复、不丢失，能降级或给出明确错误。

> **证据边界（必须如实标注）**：机器事实来自 `profile.json`（Apple M3：8 核 4P+4E、24 GiB 统一内存、Metal 安全工作集约 17.7–18.2 GiB、近期实测 Metal 带宽约 68.7–72.2 GB/s、host STREAM 约 76.2 GB/s（不同测量批次有波动））与 RFC-003 记录的 RTX 3090 历史实测（24 GB、H2D 12.23 GB/s、CPU GEMV 17.40 GB/s）。**当前 profile 的 `network_probe.executed=false`，`payload_curves` 为空**——链路 RTT/带宽尚未测量；RTX 3090 主机 `192.168.1.102` 在本轮实施期间 SSH 多次连接超时，其现状清单未复核。因此下文任何链路数字只能由 5A 实测补齐，不得预先写入验收结论。

---

## 1. 架构守则（与 Day 1 一致）

```text
core/                     纯 C++20：协议值类型与校验、层切规划、编解码 CPU 参考实现、分布式状态机
pal/                      Socket / mDNS / TLS / 时钟 / 文件系统等 OS 设施（core 不可见）
backends/                 设备拷贝、事件、编解码 Kernel（CUDA / Metal / CPU）
apps/weft/                discover / pair / join / status 命令与凭据持久化
```

- `core/` **不得**出现 `<dns_sd.h>`、`<avahi-client/…>`、`<winsock2.h>`、`<sys/socket.h>`、`<openssl/…>`、CUDA/Metal 头文件；跨机协议在 `core/` 只以 POD + `Status` 表达，I/O 由 `pal::ITransport` 注入。
- 现有 `pal/include/udf/pal/transport.hpp` 只是**阻塞字节流**（`listen/accept/connect/send_bytes/recv_bytes/close`），无帧格式、无读写超时、无取消；`TcpTransport` 绑定 `INADDR_ANY` IPv4，`supports_remote_ep=false`。阶段 5 先补 PAL 能力，不把语义塞进 core。

## 2. 发现、配对与身份（发现 ≠ 授权）

1. **发现**：可选 mDNS 服务 `_weft._tcp.local`（macOS 用 Bonjour/DNS-SD，Linux 用 Avahi，Windows 用 DNS-SD API），仅广播 `protocol_version`、`node_id`、`port`、**能力摘要哈希**（模型/分词器/量化布局/后端/编解码集合）。也可用显式 `host:port` 手工加入。TTL 过期只代表“不可达”，**绝不构成执行授权**。
2. **配对**：首次连接必须由用户显式确认，使用一次性口令或对端身份指纹核对；之后固定（pin）对端长期身份公钥。会话用 **TLS 1.3 / mTLS / PSK** 等标准库实现（由 PAL 封装），禁止自研密码学。控制面与激活数据都必须完整性保护；TCP 校验和不算认证。
3. **准入校验（只对齐逻辑模型契约，不校验后端私有布局）**：在分配任何阶段前校验
   `model_digest + quant_method/bits/group_size + tokenizer_digest + wire_codec`，以及层数、KV 布局与协议版本。
   **严禁**把各后端私有的 `RuntimeTensorLayout`（CUDA 的 fused QKV 行拼接、Metal 的 buffer 偏移等）纳入准入比较——否则 CUDA 节点与 Metal 节点会互相误拒。物理布局由各后端在加载时自行重排，跨机只传逻辑张量。
4. **资源保护**：未认证握手限速、限长度、带截止时间；所有帧有上限，避免半开连接耗尽内存。

## 3. 协议与 PAL 扩展

### 3.1 帧格式（版本化、可校验、可重放检测）

```text
WeftFrame {
  magic, version,
  session_epoch,            // 重连/降级即递增，旧 epoch 一律丢弃
  plan_digest, model_digest,
  request_id, seq_generation,
  microbatch_id,
  token_range_begin, token_range_end,
  stage_begin, stage_end,
  dtype, shape[], codec, codec_scale_meta,
  payload_bytes,
  crc/认证标签
}
```

- **控制面**与**数据面**分离处理：心跳、ACK、credit、abort 不得被大块激活传输饿死。
- 语义校验：epoch 过期、重复帧、乱序、超范围 Token 一律丢弃并上报；EOF/半帧必须可恢复为明确错误。
- **信用（credit）流控**：每个方向按“字节数 + 微批槽位”发放 credit；无 credit 不发送，保证有界内存。

### 3.2 PAL 新增接口（示意）

```cpp
class IAsyncTransport {           // 非阻塞、带截止时间、可取消
  virtual Status connect(Endpoint, Deadline) = 0;
  virtual Status send_frame(const FrameView&, Deadline) = 0;
  virtual Status recv_frame(FrameBuffer&, Deadline) = 0;   // 超时/取消/EOF 都有明确 Status
  virtual void   cancel(uint64_t op_id) noexcept = 0;
};
```

补齐 POSIX/Windows 的 connect 超时差异（现状 Windows 忽略 connect 超时）、部分读写、断线检测与优雅关闭。

## 4. 不均匀层切规划（Roofline 扩展）

复用 `core/include/udf/core/roofline.hpp` 的 `PpNodeSpec` / `PpStageAssignment` / `plan_heterogeneous_pp_layers`，但**成本模型必须细于当前“每层同字节 + 标量每层耗时”**：

1. **内存可行性**（每级独立核算，M3 统一内存只算一次）：
   `weights(layer∈[b,e)) + KV(max_context × 并发) + scratch + 编解码缓冲 + embed/head + 运行时余量 ≤ 可用预算`。
   必须把**头尾非对称成本**单独建模：
   - `embed_tokens` 是一次查表，成本近似 0，但必须与第一段同机；
   - `lm_head` 权重 1.09 GB（7B，vocab 152064×3584 FP16），在 RTX 3090 上约 **1.2 ms**，在 Apple M3 上约 **16 ms**（带宽差一个数量级）。
   因此规划器要允许**任意节点排列顺序**（不只按算力排序）：例如 `Stage 0 = M3`（便宜地放 embed + 前若干层）、`Stage 1 = RTX 3090`（承担 `lm_head` 与大部分层），由穷举切点 Oracle 在“层切 × 两种节点顺序”上联合搜索；不得把 `lm_head` 默认留在首节点。
2. **时间模型**：
   `T_stage = Σ layer_cost(phase, batch, context) + 设备拷贝 + 编解码`；
   `T_link = RTT(p50/p99) + bytes / measured_bandwidth + 两端拷贝`。
   注意：**单请求 Decode 的延迟 ≈ Σ 各级服务时间 + Σ 链路延迟**，PP 不会让单条流变快；PP 提升的是**总吞吐/容量**。
3. **策略**：
   - `capacity`：先保证装得下（每级预算硬约束），再在可行解中选总时间最短；允许单机方案胜出时直接退回单机。
   - `balanced`：最小化最慢级的预测服务时间（含链路），避免“快机等慢机”。
   - 两台机器时可用**穷举切点**作为最优性 Oracle，与启发式结果对比（5B 验收项）。
4. **测量驱动**：用 5A 的 `payload_curves`（8/16/32/64 KiB 与 MiB 级 Prefill）标定；规划器预测与实测偏差目标 **≤20%**（校准后）。

## 5. 阶段执行接口（不破坏现有引擎）

- 现有 `MvpEngine::step` 执行**完整模型**。阶段 5 新增窄接口：

```cpp
class IStageExecutor {
  virtual Status run_stage(range<layer>, const StageInput&, StageOutput&) = 0; // 输入输出均是残差激活
};
```

- 单机时用 `LocalStageAdapter` 包装现有 `MvpEngine`，行为不变；跨机时由协调节点保留**统一的准入、采样与有序输出**，其他节点只算各自层段与本地 KV。
- `ContinuousScheduler` 现在直接持有 `MvpEngine*`：改为持有窄执行接口，保留其 Decode 优先交错分块、Radix 与桶对齐逻辑。
- **流水线填充**：多请求微批 + 有界队列；单条自回归流无法填满流水线（除非叠加投机解码，推迟到 PP 稳定之后）。

## 6. 激活压缩（FP16 基线，INT8/FP8 可选）

1. **默认 FP16**，必须可无损回退；压缩只有在“编码 + 解码 + 更小线上字节”的总成本确实更优时才启用。
2. **INT8**：对称、按 Token 或按组量化，显式定义 scale 格式（fp16 或 fp32）与舍入规则；CPU 参考实现 + Metal/CUDA Kernel 必须逐字节一致。
3. **FP8-E4M3**：软件定义编码（RTX 3090 无原生 FP8 Tensor Core，**支持编解码 ≠ 原生 FP8 算力**）；解码后转回后端原生激活类型计算。需定义 NaN/Inf/饱和/舍入规则，并有质量门（如相对困惑度回退 ≤1%）。
4. **协商**：取两端“编码器 ∩ 解码器”的交集，只在约定的微批边界切换 codec；小载荷（如单 Token 解码）通常 FP16 更划算。

## 7. 断线与降级（只丢未提交）

1. **提交点**：协调节点保存 `prompt + 已提交输出 Token + RNG/采样计数 + 请求代号 + 计划 epoch + 已提交位置`。
   ⚠️ 现有调度器在“采样出 Token”后、下一步才把该 Token 的 KV 写入，因此**“已发出 Token”与“已处理 KV 前缀”不是同一概念**，不能用 `generated_count` 当 KV 长度。
2. **失败处理**：检测到超时/断线 → 递增 epoch、停止新准入、取消未提交阶段工作、回收 credit；
   - 重建可行计划（可能降级为单机），把**已提交转录**在新计划上 teacher-forcing 重放以重建 KV；
   - 从下一个未提交 Token 继续（RNG 可复现）；
   - 幸存节点内存/后端不足时，明确返回“无法降级”的结构化错误或可重连暂停，**不得假装无缝**。
3. `MvpEngine::rollback_sequence` 只能回滚本地尾部 KV，**不能凭空合成失败节点的 KV**；重连必须重新握手与计划校验，不得仅凭 `seq_id` 复用旧 KV。
4. 故障注入点必须覆盖：Prefill 中、采样后未发出、发出后未写 KV、半帧、ACK 丢失。

## 8. 里程碑与验收

### 5A 传输 + 显式配对 + 帧完整性 + 链路标定（收窄范围）
- **本期只做**：`IAsyncTransport`（非阻塞、截止时间、取消、部分读写）、显式 `host:port` 配对（一次性口令/指纹确认）、**零第三方依赖的 PSK/HMAC-SHA256 帧完整性认证**；TLS 1.3/mTLS 作为**可选构建项**（有则用，无则退回 HMAC）。
- **OS 专属 mDNS（Bonjour/Avahi/Win32 DNS-SD）移至 5E 的体验优化**，不作为 5A 的验收前置。
- 回环与两台真机握手；畸形/超长/重放/版本不符/指纹不符全部拒绝；超时与内存有上界。
- `profile.json` 写入 `network_probe.executed=true` 与 `payload_curves`（双向 p50/p99、带宽）。
- 验收：**在此步骤之前，本 RFC 不写任何链路性能结论**。

### 5B FP16 阶段执行 + 不均匀规划
- **按层切片加载**：为 `HfModelLoader` 增加
  `load_layer_range(stage_begin, stage_end, load_embed, load_lm_head)`，只实例化本阶段的权重（含可选的 embed / lm_head），使 5E 的“单机装不下的大模型”不会在**加载阶段**就 OOM；未加载层在段内访问必须返回明确错误而不是越界。
- 所有层恰好执行一次、连续、非空、无预算溢出；
- 两节点穷举切点与启发式 `capacity/balanced` 对比（最优性 Oracle）；
- CPU/Metal/CUDA 分层切分 logits 在声明的后端容差内一致；贪心基线逐字可复现。

### 5C 有界微批 + INT8（移除软件 FP8）
- **压缩范围收敛为 FP16（默认）+ INT8（可选）**；删除软件 FP8-E4M3——RTX 3090 无原生 FP8 算力，纯软件编解码在实测中只会增加 CPU/GPU 转换开销，不列入本期。
- 10k 微批压力下队列深度不超过配置 credit，稳态**零堆分配**、不 OOM；
- 数值/困惑度门通过（如 ≤1% 相对回退）才允许压缩模式上线；
- 只有实测净收益为正才启用压缩。

### 5D 断线 / 重规划 / KV 重放
- 每个故障边界注入：**已提交 Token 索引零重复、零跳过**，已提交前缀逐字节一致；
- 恢复时间受“检测时间 + 实测权重加载/重放成本”约束，或返回明确的“无容量”错误。

### 5E 真机验收（M3 + RTX 3090）
- 归档真实机器清单与载荷曲线（当前 3090 未复核，必须先补）；
- **容量测试**：两个节点各自单独装不下、合起来装得下的模型/上下文；
- 两种策略都报告；在并发 1/4/8 下报告 TTFT/TPOT 的 p50/p99 与聚合 tok/s，与各自可行的**单机基线**对比；
- 规划器预测 vs 实测 ≤20% 偏差；
- **不承诺“局域网一定更快”**：PP 只承诺容量与聚合吞吐，并如实报告单流延迟可能变差。

## 9. 风险与开放问题

| 风险 | 说明 | 缓解 |
| --- | --- | --- |
| 链路未实测 | 当前 `network_probe` 为空，3090 主机本轮不可达 | 5A 先测；未测不得调参与宣称 |
| M3 统一内存预算 | 24 GiB 共享，不能与显存相加 | 每级单独核算，M3 只算一次 |
| 头尾非对称 | `lm_head` 在 M3 上约 16 ms，放错节点会吞掉全部收益 | 规划器联合搜索层切与节点顺序，`lm_head` 优先放 3090 |
| 无原生 FP8 | 软件 FP8 只有转换开销 | 本期只做 FP16/INT8，FP8 不进范围 |
| PP 单流延迟 | 级间串行 + 链路 RTT | 明确指标边界；用微批提升总吞吐 |
| 单流填不满流水线 | 自回归逐 Token | 先多请求微批，投机叠加延后 |
| 断线一致性 | 发出 ≠ KV 已写 | 以“已提交转录”为准，重放重建 |

## 10. 下一步

1. 补齐 PAL：有界帧、读写超时、取消、Windows connect 超时、mDNS 适配器；
2. 5A 在两台机器上跑通配对与链路标定，把真实曲线写回 `profile.json`；
3. 5B 引入 `IStageExecutor` 与穷举切点 Oracle，先做 FP16 正确性；
4. 之后才评估 INT8/FP8 压缩与断线降级的收益。

## Milestone 5A 实测：M3 ↔ RTX 3090 真实局域网链路标定

命令：Linux 侧 `weft profile --net-listen 47500 --psk ...`，macOS M3 侧 `weft profile --net-peer 192.168.1.102:47500 --psk ...`。
单条已认证 TCP 长连接（PSK/HMAC-SHA256 握手），Data 帧 + 32B Control ACK，`TCP_NODELAY`。

### M3 → 3090
| payload | n | p50 ms | p99 ms | MB/s | seal_ms/f | seal% |
|---|---|---|---|---|---|---|
| 8 KiB | 100 | 5.54 | 24.64 | 1.4 | 0.120 | 2.2% |
| 16 KiB | 100 | 5.28 | 91.74 | 3.0 | 0.250 | 4.7% |
| 32 KiB | 100 | 6.68 | 16.97 | 4.7 | 0.440 | 6.6% |
| 64 KiB | 100 | 8.23 | 92.61 | 7.6 | 0.894 | 10.9% |
| 256 KiB | 24 | 19.72 | 103.53 | 12.7 | 3.609 | 18.3% |
| 1 MiB | 16 | 52.81 | 120.74 | 18.9 | 10.312 | 19.5% |
| 4 MiB | 16 | 232.18 | 269.87 | 17.2 | 29.683 | 12.8% |

### 3090 → M3
| payload | n | p50 ms | p99 ms | MB/s | seal_ms/f | seal% |
|---|---|---|---|---|---|---|
| 8 KiB | 100 | 6.66 | 17.48 | 1.2 | 0.125 | 1.9% |
| 16 KiB | 100 | 8.41 | 95.24 | 1.9 | 0.245 | 2.9% |
| 32 KiB | 100 | 8.31 | 91.95 | 3.8 | 0.497 | 6.0% |
| 64 KiB | 100 | 9.03 | 96.46 | 6.9 | 0.988 | 10.9% |
| 256 KiB | 24 | 19.93 | 126.63 | 12.5 | 3.914 | 19.6% |
| 1 MiB | 16 | 54.80 | 132.53 | 18.2 | 13.595 | 24.8% |
| 4 MiB | 16 | 210.31 | 325.23 | 19.0 | 41.629 | 19.8% |

### 结论
1. 有效带宽在 1–4 MiB 大帧上饱和于 **17–19 MB/s（≈140–155 Mbps）**，双向对称；说明这条链路是百兆级（或弱 Wi-Fi），不是千兆。
2. p99 抖动极大（8–325 ms），小帧尤为明显 → **Stage 5 必须按「大帧 + 少往返」设计**：Decode 步（微批 KV/激活）走 256 KiB–1 MiB 聚合帧，避免逐 token 小帧 RTT。
3. 软件 HMAC 占比随帧增大升到 **13–25%**，Xeon 侧（无 SHA-NI）更明显；4 MiB 帧在 3090 上 seal 41.6 ms，已超过链路本身的一半耗时 → **5C 的 INT8 压缩确有价值**（减半字节数即减半 HMAC 与链路时间），且应在 TLS/认证层之上考虑「会话级整段 MAC + 分段校验」降低每帧哈希成本。
4. 单次 4 MiB 往返 210–232 ms 意味着 PP 不能按「每层一次往返」切分；5B 的切点规划器必须把**每 token 往返次数**压到个位数（例如 2 段切分、每 token 1 次跨节点往返）。

## Milestone 5B-2 实测：M3 Metal head ↔ RTX 3090 CUDA tail 真机 PP

模型 `Qwen2.5-0.5B-Instruct-AWQ`（tie=true，24 层，hidden 896，vocab 151936），两端目录的
`config.json` / `tokenizer.json` 及权重首尾 1 MiB SHA-256 完全一致；切点 `--split 12`。

```bash
# 3090（tail：layers [12,24) + final norm + lm_head + sampling，CUDA）
./build/apps/weft/weft pp --role tail --model models/Qwen2.5-0.5B-Instruct-AWQ \
    --split 12 --backend cuda --port 47812 --psk ... --max-seq-len 512 --max-batch-tokens 128

# M3（head：tokenizer + embed + layers [0,12)，Metal）
./build/m4b/weft pp --role head --model models/Qwen2.5-0.5B-Instruct-AWQ \
    --split 12 --backend metal --peer 192.168.1.102:47812 --psk ... \
    --prompt 'Explain in three sentences why the sky is blue.' --max-tokens 32 --temp 0
```

链路：WFT1 Data 帧（HMAC-SHA256），head → tail 每步一帧激活，tail → head 一帧
`{int32 token, f32 tail_step_ms}`；握手阶段交换 `StageContract` 并校验
model/tokenizer digest、量化参数、codec、总层数与切点（两端的 `contract=89131538` 一致）。

### 实测（temp=0，贪心）

| 指标 | 32 tokens | 64 tokens |
|---|---|---|
| TTFT ms | 80.61 | 90.09 |
| TPOT mean / p50 / p95 ms | 10.93 / 8.63 / 11.12 | 14.66 / 10.32 / 16.65 |
| head 计算 ms/step | 5.48 | 6.59 |
| 网络 send+recv ms/step | 5.44（49.8%） | 8.05（54.9%） |
| tail 计算 ms/step | 1.27（11.6%） | 1.16（7.9%） |
| seal / open HMAC ms | 0.018 / 0.007 | 0.020 / 0.008 |
| prefill 激活 | 19,712 B（11×896×2） | 19,712 B |
| decode 激活/step | 1,792 B | 1,792 B |
| tail 收到总字节 | 75,264 | 132,608 |

对照：同 prompt 单机 M3 Metal 全量 24 层 → TTFT 111.2 ms，TPOT 8.89 ms，112.4 tok/s。
同机 CPU head ↔ CPU tail 回环生成结果与单机 CPU **逐 token 完全相同**
（` Paris. The city is located in the`），证明拼接本身不改变语义；跨机输出也连贯。

### 结论与下一步

1. **正确性闭环**：切片契约、帧协议、CUDA tail 的 step 生命周期（`begin_step` + host
   scratch 绑定）都已真机验证；tail 单步 1.09–1.12 ms 极其稳定。
2. **0.5B 上 PP 不划算**：TPOT 由单机 8.89 ms 退化到 10.9–14.7 ms，因为百兆链路 RTT
   （≈5.4 ms，p95 更高）主导，3090 在一个 token 的步里只有 8–12% 时间在算。
   切分只在「模型放不进单机」或「prefill 占主导」时才值得。
3. **下一步**：把 7B（28 层）按显存切分（M3 侧只放前若干层 + 3090 放剩余 + lm_head），
   再把小帧替换为多 micro-batch 聚合/流水，减少每 token 往返；5C 的
   `payload < 64 KiB → FP16 / ≥ 64 KiB → INT8` 策略只在 prefill 大帧上有收益，
   decode 的 1.8 KiB 帧继续走无损 FP16。

## Milestone 5C 实测：自动切层 + Credit 微批流水 + 阈值自适应 INT8（M3 Metal ↔ 3090 CUDA）

模型 `Qwen2.5-7B-Instruct-AWQ`（28 层，hidden 3584，vocab 152064，双分片），两端权重与分词器逐字节一致
（config/tokenizer 与两分片首尾 1 MiB SHA-256 校验）。

### 1. 自动切层（`--split auto --policy capacity|balanced`）

握手控制帧交换 `PpNodeProfile`（可用内存/预算、带宽推导的 layer/lm_head 耗时、并发、codec 位图）与
5A `PpLinkProfile`（decode RTT / 字节 / 带宽、prefill 带宽、embed 代价），双方各自跑 5B-1 穷举 Oracle 并要求切点一致。

容量受限验证（M3 单机预算 3000 MiB）：

| 场景 | 结果 |
|---|---|
| 单机 `weft run --vram-budget 3000MiB` 全量 7B | **失败**：`Quant linear exceeds wired budget: model.layers.7.mlp.down_proj`（全量 footprint 5.57 GB） |
| 双机 `weft pp --split auto --policy capacity --vram-budget 3000MiB` | **成功**：自动切点 `split=1`，head 1.21 GB / tail 4.36 GB，0 OOM，输出 `The capital of France is Paris.` |

`capacity` 沿用了 5B-1 的语义（在可行域内最小化 decode 时间），因此把慢速 M3 压到最少层数；
预算约束确实在 Oracle 与 session 加载两处同时生效。`--split <k>` 仍可手动覆盖，且不再被 Oracle 的节点顺序翻转否决。

### 2. Credit 有界微批流水（`--concurrency 1|4|8`）

head 以 `PpMicrobatchLedger`（字节 + 槽位双 credit、per-request 单调 microbatch id）调度多条独立序列，
请求号即 KV slot，回复按 `request_id/microbatch_id` 精确回收；tail 侧校验乱序并拒绝重复。10k 微批单测
（8 请求轮转、重复/越界/乱序拒绝、窗口不溢出、**0 次堆分配**）见 CTest `pp_stage_execution`。

7B、split=13、chat、每序列 16 token：

| concurrency | TTFT mean/p95 ms | TPOT mean/p50/p95 ms | 聚合 tok/s | 网络 ms/step |
|---|---|---|---|---|
| 1 | 488 / 488 | 36.6 / 36.7 / 36.9 | 10.75 | 12.64 |
| 4 | 1605 / 1619 | 107.1 / 112.7 / 113.4 | 13.56 | 0.27 |
| 8 | 3064 / 3135 | 216.2 / 227.8 / 245.0 | 13.96 | 0.18 |

- 4 路并发把聚合吞吐提高 26%，8 路仅再 +3%：head（M3 上 13 层）在 ~14 tok/s 饱和；尾节点 CUDA 仅 4.3 ms/步。
- 网络 RTT 被完全隐藏在其余请求的计算之后（12.6 → 0.18 ms/step）；代价是单请求 TPOT 随并发线性变长。
- 规划器预测 decode 40.0 ms/token，实测单路 TPOT 36.6 ms，**偏差 +9.4%**（预测偏保守）。

### 3. 阈值自适应 INT8（仅大帧）

`core/activation_codec` 定义对称 per-token INT8：行格式 `[u16 FP16 scale][int8 × hidden]`，
`scale = fp16(max_abs/127)`（RNE），`q = clamp(rint_rne(v/scale), -127, 127)`，`v' = q*scale`。
CPU 参考实现与 CUDA/Metal 设备内核逐元素对齐：单测用 CPU 参考编码器编码同一批设备 FP16 行，要求
`cpu_wire == device_wire` **逐字节相同**（行最大值在任意归约顺序下都是精确的，除以 127 再 RNE 到 FP16 也是
IEEE 确定的），再叠加核解码器的余弦/误差界双重门禁。
路由：`fp16_payload < 64 KiB` 强制 FP16；`≥ 64 KiB` 且双方支持时 INT8；`--wire-codec auto|fp16|int8` 可强制。

7B、split=13、贪心、`--max-tokens 1` 只看 prefill：

| prompt | codec | wire bytes | seal ms | net ms | TTFT ms |
|---|---|---|---|---|---|
| 517 tok | FP16 | 3,705,856 | 11.08 | 329.2 | 6678.1 |
| 517 tok | INT8 | 1,853,962 | 5.42 | 275.8 | 6584.1 |
| 1044 tok | FP16 | 7,483,392 | 23.01 | 626.9 | 13813.8 |
| 1044 tok | INT8 | 3,743,784 | 11.23 | 447.2 | 13544.5 |

- 线字节精确减半；seal 减半；1044 tok 的「编码+传输+HMAC+解码」路径总耗时下降 ≈ **193 ms（27%）**，TTFT −2.0%；
  head 计算（13 层 Metal）占 TTFT 95%，因此端到端提升有限，符合 Amdahl。
- 质量门禁：两端 logits 余弦 **512 tok 0.99853 / 1024 tok 0.99834**（≥0.995）；chat 提示下 INT8 prefill + FP16 decode
  输出与单机一致（`The capital of France is Paris.`）。
- decode 的 1792–7168 B 小帧保持无损 FP16，INT8 只作用于 prefill/大微批。

### 4. 过程中修掉的真实缺陷

1. **prefill 位置偏移**：新调度器把 `next_pos` 初始化为 prompt 长度，prefill 帧却沿用了它，导致 head 用 0..N-1、
   tail 用 N..2N-1 的 RoPE 位置，切点越靠后失真越大（曾表现为 7B 小 head 切分输出退化）。现 prefill 固定 `token_begin=0`。
2. **计时被对端加载污染**：head 在 tail 仍在上传权重时开始发送，TTFT/网络时间里混入数十秒加载。新增 tail 加载完成后的
   Control `ready` 帧，head 收到后才开始计时。
3. **空 stage**：穷举 Oracle 曾接受 `stage0=0 层` 的"切分"（等价于单机 + 额外帧开销）。现在两侧都必须至少 1 层。
4. **手动切点被 Oracle 顺序否决**：`--split k` 现在直接做容量校验，不再要求 Oracle 也选出同序。
5. **CUDA INT8 标量字节存储丢失**：scale 头写成两个 `unsigned char` 存储时，sm_86 上低字节被丢弃（0x3725 → 0x3700），
   导致解码侧 scale 偏小、还原值被钳位；改为一次 16-bit 小端存储后与 CPU 参考编码**逐字节一致**。
   同步把导出侧 `cudaMemcpy` 换成同流 `cudaMemcpyAsync` + `cudaStreamSynchronize`，消除量化内核与 D2H 拷贝的竞态。

### 5. 结论与后续

- 7B 在 M3+3090 上跑通「自动切层 / 预算受限 / 1,4,8 路流水 / 大帧 INT8」，双端 `ctest 14/14`、macOS 13 个测试二进制全绿。
- 百兆链路下，7B 的 head 计算是瓶颈（≈14 tok/s 饱和）；下一步应把更多层放到 3090 或引入 head 侧多线程/更快的 Metal
  prefill，而不是继续加并发。
- `capacity` 策略目前按时间最优而非"填满预算"，若目标是最大化单机利用率，需要新的内存填充目标函数。
- 帧封包已改为 `seal_frame_into`（预分配缓冲，steady-state 0 分配）；接收侧复用 `std::vector` 容量，首次增长后同样不再分配。

## Milestone 5D 实测：断线检测、epoch 递增重规划与已提交转录 KV 重放

### 1. 恢复状态机（`core/pp_recovery`）

严格区分两个量（RFC-005 §7.1）：

- **`committed_tokens`**：已经发给调用方、不可撤回的 Token 数（转录）；
- **`kv_written_len`**：本地 KV 中真实存在的行数（含 prompt），故障时可能落后于转录。

每个请求维护 `PpCommitRecord{prompt_len, committed_tokens, kv_written_len, sampler_step, rng_state,
request_id, session_epoch, last_microbatch}`。故障分类为 `Timeout / Closed / Truncated / Malformed`
（`classify_signal` 映射 PAL 的 `IoStatus`，`classify_frame_reject` 映射帧层拒绝；`StaleEpoch/ReplayedFrame`
不算传输故障）。故障处理顺序固定：

1. `PpRecoveryState::trip()` **只递增一次** `session_epoch`，并进入"停止准入"状态；`
   accepts_epoch()` 在新握手 `reattach()` 之前对**新旧 epoch 全部返回 false**，旧残留帧直接丢弃；
2. `PpMicrobatchLedger::reset()` 把字节与槽位 credit 全部归还，在途标记清空；
3. 规划器按 `required_full_model_bytes` 与 `usable_bytes` 决策：
   - `DegradeLocal`（本机装得下 / 无显式上限）；
   - `AwaitReconnect`（装不下但 `--pp-allow-reconnect` 且对端可重连）；
   - `FailInsufficientCapacity`（其余情况，返回结构化错误）。

### 2. 降级重放

`DegradeLocal` 时 head 用同一份权重重新 `open` 完整模型（`StageMode::Full`），把
**prompt + committed_tokens** 一次性 teacher-forcing 前向：这一步既重建全部 KV（包含最后一个已提交
Token 自己的行），又直接产出"下一个未提交 Token"，因此 **0 重复、0 跳过**。采样器状态从 tail 回复帧
携带的 `rng_state` 恢复（tail 每步回 `{int32 token, f32 tail_ms, u64 rng_state}`），贪心与
温度采样都能无缝续接；`sampler_step` 记录已消费的抽样次数。

`AwaitReconnect` 时 head 在 `--reconnect-wait-ms`（默认 60 s）内重试连接，成功后**必须**重新完成 PSK +
契约握手与切点一致性校验，随后在新 epoch 上重放整条转录；切点若变化则拒绝复用已加载分片。tail 侧
`--pp-allow-reconnect` 会重建监听、重新握手并重新加载分片，绝不复用旧 `seq_id` 的 KV。

### 3. 第 15 项 CTest：`pp_fault_recovery`

用真实 CPU head/tail/full 引擎（无假缓冲）覆盖四类边界：

| 场景 | 断言 |
|---|---|
| prefill 中途断线（committed=0，tail 已写 KV） | 重放 prompt 后输出与无故障基准逐 Token 相同 |
| tail 已采样但回复丢失（committed=0） | 同上 |
| Token 已提交、KV 行未写（committed=1,3） | 重放 prompt+committed 后逐 Token 相同，`kv_behind()` 为真 |
| 半帧截断 + 旧 epoch 迟到帧 | 截断被分类为 `Truncated`（帧层 `ShortFrame`）；`accepts_epoch(旧)` 为 false |

另外断言：容量不足精确返回 `FailInsufficientCapacity`；credit 在 `reset()` 后全部归还且可重新从
microbatch 0 准入；teacher-forced 重放步骤 `0` 次堆分配；`core/` 无 OS/Socket/GPU 头文件。

### 4. 真机故障演练（M3 Metal head ↔ RTX 3090 CUDA tail）

**演练一：0.5B，`kill -9` 远端 tail，降级本地重放**

prompt `Explain in three sentences why the sky is blue.`（11 tok），`--max-tokens 200`，贪心，split=12。

| 指标 | 无故障 | kill -9（第 61 个 Token 后） |
|---|---|---|
| 故障类型 / 新 epoch | — | `closed` / **2** |
| 重放行数 | — | **72**（prompt 11 + committed 61） |
| 生成 Token 数 | 200 | **200** |
| 输出文本 | `The sky is blue because …` | **逐字节相同**（`diff` 为空） |
| `recovery_ms`（检测→恢复首字） | — | **618.0 ms**（含 Metal 全量 0.5B 加载） |
| 恢复后 tok/s | 53.67 | 62.82 |
| TPOT p50 / p95 ms | 13.9 / 26.0 | 10.0 / 13.9 |

**演练二：7B，`--vram-budget 3000MiB`，`kill -9` 远端 tail**

split=13，chat prompt（27 tok），生成 5 个 Token 后 tail 被杀：

```
[pp] fault=closed epoch=2 committed=5
[pp] insufficient capacity for local degradation:
     5851242496 bytes required, 3145728000 usable; committed prefix kept (5 tokens)
[pp] json={"role":"head","error":"insufficient_capacity","fault":"closed",
     "action":"fail-insufficient-capacity","prompt_tokens":27,"committed_tokens":5,
     "required_bytes":5851242496,"usable_bytes":3145728000,"split":13}
```

退出码 **3**，无崩溃、无挂死；已提交前缀（`The ocean covers approximately`）保留在转录中并随结构化
错误一起报告。

### 5. 结论与边界

- 双端 `ctest 15/15` 全绿（新增 `pp_fault_recovery`），macOS 15 个测试二进制全部 exit 0，Linux
  `grep -c warning:` = 0。
- 恢复语义是"重建 KV"而不是"续用 KV"：最坏情况重放 `prompt + committed` 个 Token；0.5B 实测 72 行
  重放 + 全量加载合计 618 ms，远快于重新生成。
- **已知边界**：Metal 作为 **tail** 仍不可用（`host_scratch_base_` 只在 `embedding_lookup` 中绑定，
  tail 不走 embedding，导入激活直接报 `Invalid Metal split import args`）。这是 5C 之前就存在的实现缺口，
  不在 5D 范围内；支持的头/尾组合仍是 Metal/CUDA head ↔ CUDA/CPU tail。
- `--pp-allow-reconnect` 的双侧逻辑已实现（head 重连 + tail 重建监听），但本轮没有在真实链路做
  "tail 重启后重连"演练，仅由单测覆盖 epoch/握手/重放约束。
