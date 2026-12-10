# RFC-001：阶段 1 Auto-Profiler 硬件探针与全平台工程脚手架设计

- **状态**：Draft → Implementing (Phase 1)
- **适用平台**：Linux (x86_64 / ARM64)、macOS (Apple Silicon / Intel)、Windows (x86_64)
- **标准要求**：C++20 (`-std=c++20` / `/std:c++20`)，`core/` 零 OS 与 GPU 厂商头文件污染

---

## 1. 设计目标与隔离原则

Auto-Profiler 是整个推理引擎的**前置硬件画像器与 Roofline 校准器**。它在写第一行推理模型执行代码前，实测物理硬件边界，并作为后续运行时开机 2 秒自动自检的核心组件。

### 1.1 绝对目录与依赖隔离红线

| 目录 | 职责 | 允许依赖 | 严禁出现 |
| --- | --- | --- | --- |
| `core/` | 画像 Schema、JSON 序列化、Roofline 求解、权重布局描述符、后续 Arena/PP 规划逻辑 | C++20 STL ONLY | `<cuda_runtime.h>`, `<cuda.h>`, `<linux/io_uring.h>`, `<windows.h>`, `<sys/sysctl.h>`, `<Metal/Metal.h>`, `<vulkan/vulkan.h>` |
| `pal/` | OS 拓扑探测 (`ISysProbe`)、异步直读块存储 (`IAsyncBlockStore`)、网络传输 (`ITransport`) | `core/` + 当前 OS 原生 API | GPU 计算内核逻辑、模型推理算子 |
| `backends/` | 硬件计算探测与算子执行 (`IComputeBackend`：CPU / CUDA / Metal / Vulkan) | `core/` + `pal/` + 对应后端 SDK | 跨后端头文件互相渗透 |
| `apps/profiler/` | CLI 入口 (`udf-profiler`)，编排探针流程并输出标准 JSON 画像 | `core/` + `pal/` + `backends/` | 平台专属宏分支逻辑 |
| `tests/` | 纯单元测试（无需联网下载外部测试框架） | `core/` + `pal/` + `backends/` | — |

---

## 2. 工程目录树与跨平台 CMake 设计

### 2.1 目录树

```text
undifine/
├── CMakeLists.txt                     # 顶层工程、跨平台选项、警告级别与隔离约束
├── CMakePresets.json                  # Linux / macOS / Windows 预设构建配置
├── .gitignore
├── README.md
├── docs/
│   └── rfc-001-auto-profiler.md       # 本文档
├── core/
│   ├── CMakeLists.txt                 # STATIC 库 udf_core（纯 C++20）
│   ├── include/udf/core/
│   │   ├── status.hpp                 # Status / Result<T> 零异常错误处理
│   │   ├── json_writer.hpp            # 零外部依赖确定性 JSON 输出器
│   │   ├── profile_schema.hpp         # 完整硬件画像数据结构与 JSON 映射
│   │   ├── roofline.hpp               # Roofline 脊点、交叉点与策略求解器
│   │   └── tensor_layout.hpp          # WeightLoader 与 RuntimeTensorLayout 解耦接口
│   └── src/
│       ├── json_writer.cpp
│       ├── profile_schema.cpp
│       └── roofline.cpp
├── pal/
│   ├── CMakeLists.txt                 # STATIC 库 udf_pal（按 OS 条件编译）
│   ├── include/udf/pal/
│   │   ├── sys_probe.hpp              # ISysProbe 抽象接口
│   │   ├── async_block_store.hpp      # IAsyncBlockStore 无损异步块存储接口
│   │   └── transport.hpp              # ITransport 抽象接口（LAN 探针与 PP 预留）
│   └── src/
│       ├── common/
│       │   ├── pal_factory.cpp
│       │   └── tcp_transport.cpp      # 跨平台 TCP_NODELAY 基准传输实现
│       ├── linux/
│       │   ├── linux_sys_probe.cpp    # sysfs CPU/NUMA + /sys/block/slaves + CPUID
│       │   └── linux_io_uring_store.cpp # io_uring + O_DIRECT（含无 liburing 降级分支）
│       ├── macos/
│       │   ├── macos_sys_probe.cpp    # sysctl + IOKit + P/E 核与 ARM64 ISA 探测
│       │   └── macos_block_store.cpp  # F_NOCACHE + 4 KiB/16 KiB 对齐异步块池
│       └── windows/
│           ├── windows_sys_probe.cpp  # GetLogicalProcessorInformationEx + CPUID + IOCTL
│           └── windows_iocp_store.cpp # IOCP + FILE_FLAG_NO_BUFFERING
├── backends/
│   ├── CMakeLists.txt                 # STATIC 库 udf_backends（按后端开关编译）
│   ├── include/udf/backends/
│   │   └── compute_backend.hpp        # IComputeBackend 统一抽象
│   └── src/
│       ├── common/
│       │   └── backend_registry.cpp
│       ├── cpu/
│       │   └── cpu_backend.cpp        # AVX2/VNNI/AVX-512/AMX/NEON 分组 INT4 GEMV 探针
│       ├── cuda/
│       │   ├── cuda_backend.cpp       # CUDA 探测 + Windows WDDM 安全水位 + PCIe 曲线
│       │   └── cuda_probes.cu         # VRAM 带宽、FP16/INT4 峰值、Pinned H2D/D2H 核
│       ├── metal/
│       │   └── metal_backend.mm       # Apple 统一内存容量/recommendedMaxWorkingSetSize/带宽
│       └── vulkan/
│           └── vulkan_backend.cpp     # Stage 1 探测桩（预留接口）
├── apps/
│   └── profiler/
│       ├── CMakeLists.txt             # 可执行文件 udf-profiler
│       └── main.cpp
└── tests/
    ├── CMakeLists.txt                 # CTest 单元测试
    ├── test_core_schema_roofline.cpp
    └── test_pal_and_cpu_probe.cpp
```

### 2.2 CMake 条件编译矩阵

顶层 `CMakeLists.txt` 强制开启 `CMAKE_CXX_STANDARD 20`、`CMAKE_CXX_EXTENSIONS OFF` 与严格编译警告，通过如下开关控制后端装配：

| Option | 默认值策略 | 行为说明 |
| --- | --- | --- |
| `UDF_ENABLE_CUDA` | `AUTO`（检测到 `CUDAToolkit` 且非 Apple 时 `ON`） | 编译 `cuda_backend.cpp` + `cuda_probes.cu`；Windows 下同时链接 `dxgi` 以读取 WDDM 显存预算 |
| `UDF_ENABLE_METAL` | `AUTO`（`APPLE` 下 `ON`） | 编译 `metal_backend.mm` 并链接 `-framework Metal -framework Foundation` |
| `UDF_ENABLE_VULKAN` | `OFF`（阶段 1 为接口桩） | 始终链接 `vulkan_backend.cpp` 接口桩；开启且找到 Vulkan SDK 时扩展设备枚举 |
| `UDF_ENABLE_IO_URING` | `AUTO`（Linux 下检测 `liburing`） | Linux 优先启用 `io_uring` + `O_DIRECT`；若构建机缺少 `liburing-dev` 则自动切至基于 `O_DIRECT` + 异步线程池的无损后备路径并在报告中诚实标注 `direct_io_mechanism` |
| `UDF_BUILD_TESTS` | `ON` | 注册 CTest 单元测试 |

`udf_core` 不链接任何外部库且不挂载平台目录；`CMAKE_CXX_FLAGS` 针对 x86_64 CPU 核文件（仅对单编译单元或通过 `target_compile_options` / GCC `__attribute__((target(...)))` 多版本分派）启用 AVX2/AVX-512 编译属性，避免主机全局生成非法指令导致旧 CPU `SIGILL`。

---

## 3. 核心 C++20 抽象接口定义

### 3.1 `core/` 布局解耦接口（`udf/core/tensor_layout.hpp`）

严格隔离磁盘权重格式（Safetensors / 后续 GGUF）与内存运行时排布（Marlin 瓦片 / CPU 缓存行块）：

```cpp
namespace udf::core {

enum class SourceQuantFormat {
    Unknown,
    SafetensorsFp16,
    SafetensorsBf16,
    SafetensorsAwqInt4G128,
    SafetensorsGptqInt4G128,
    GgufQ4_0,
    GgufQ8_0,
    GgufQ4_K_M,
};

enum class RuntimeLayoutKind {
    RowMajorFp16,
    CudaMarlinInt4G128,      // 阶段 2 GPU 瓦片排布
    CpuAvx2Int4G128Packed,   // 缓存行对齐分组 INT4
    CpuAvx512Int4G128Packed,
    CpuNeonInt4G128Packed,
    MetalMpsInt4Packed,
};

struct LogicalTensorDescriptor {
    std::string name;
    std::vector<std::uint64_t> shape;
    SourceQuantFormat source_format = SourceQuantFormat::Unknown;
    std::uint32_t group_size = 128;
    std::uint64_t byte_offset = 0;
    std::uint64_t byte_size = 0;
};

class IWeightLoader {
public:
    virtual ~IWeightLoader() = default;
    virtual Status open(const std::string& model_path) = 0;
    virtual std::vector<LogicalTensorDescriptor> list_tensors() const = 0;
    virtual Status read_raw_tensor(const LogicalTensorDescriptor& desc,
                                   void* dst_host_buffer,
                                   std::size_t dst_bytes) = 0;
};

class IRuntimeLayoutRepacker {
public:
    virtual ~IRuntimeLayoutRepacker() = default;
    virtual RuntimeLayoutKind target_layout() const = 0;
    virtual std::size_t packed_byte_size(const LogicalTensorDescriptor& desc) const = 0;
    virtual Status repack(const LogicalTensorDescriptor& desc,
                          const void* src_raw,
                          void* dst_packed,
                          std::size_t dst_bytes) const = 0;
};

} // namespace udf::core
```

### 3.2 `pal/` 系统探针接口（`udf/pal/sys_probe.hpp`）

```cpp
namespace udf::pal {

struct ThreadPinRequest {
    std::vector<std::uint32_t> logical_cpu_ids;
    bool prefer_performance_cores = true;
};

class ISysProbe {
public:
    virtual ~ISysProbe() = default;

    virtual core::Result<core::CpuTopology> probe_cpu_topology() = 0;
    virtual core::Result<core::HostMemoryInfo> probe_host_memory() = 0;
    virtual core::Result<std::vector<core::StorageDeviceDescriptor>>
    discover_storage_targets(const std::vector<std::string>& probe_paths) = 0;

    virtual core::Status pin_current_thread(const ThreadPinRequest& req) = 0;
    virtual core::Result<std::uint64_t> query_process_memlock_limit_bytes() = 0;
};

std::unique_ptr<ISysProbe> create_sys_probe();

} // namespace udf::pal
```

### 3.3 `pal/` 无损异步块存储接口（`udf/pal/async_block_store.hpp`）

底层只提供 **4 KiB 扇区对齐、零损耗块读写**，不包含任何稀疏/有损逻辑：

```cpp
namespace udf::pal {

enum class BlockIoOp : std::uint8_t { Read = 0, Write = 1 };

struct BlockIoRequest {
    std::uint64_t request_id = 0;
    BlockIoOp op = BlockIoOp::Read;
    std::uint64_t file_offset = 0; // 必须 4 KiB 对齐
    std::size_t length = 0;        // 必须 4 KiB 对齐
    void* aligned_buffer = nullptr; // 必须页/4 KiB 对齐
};

struct BlockIoCompletion {
    std::uint64_t request_id = 0;
    std::size_t bytes_transferred = 0;
    std::uint64_t latency_ns = 0;
    core::Status status;
};

struct BlockStoreConfig {
    std::string target_file_path;
    bool require_direct_io = true;
    std::uint32_t queue_depth = 64;
    std::size_t alignment_bytes = 4096;
};

class IAsyncBlockStore {
public:
    virtual ~IAsyncBlockStore() = default;

    virtual core::Status open(const BlockStoreConfig& config) = 0;
    virtual void close() = 0;
    virtual bool is_direct_io_active() const = 0;
    virtual std::string mechanism_name() const = 0;

    virtual core::Status register_fixed_buffers(
        const std::vector<std::pair<void*, std::size_t>>& buffers) = 0;
    virtual core::Status submit_batch(const std::vector<BlockIoRequest>& requests) = 0;
    virtual core::Result<std::vector<BlockIoCompletion>> poll_completions(
        std::size_t min_completed, std::uint32_t timeout_ms) = 0;
};

std::unique_ptr<IAsyncBlockStore> create_async_block_store();

} // namespace udf::pal
```

### 3.4 `pal/` 传输层抽象（`udf/pal/transport.hpp`）

```cpp
namespace udf::pal {

struct TransportEndpoint {
    std::string host;
    std::uint16_t port = 0;
};

class ITransport {
public:
    virtual ~ITransport() = default;
    virtual std::string transport_name() const = 0; // "tcp", future "rdma_roce", "tb_ipoib"
    virtual bool supports_remote_ep() const = 0;    // 普通 TCP 恒为 false

    virtual core::Status listen(std::uint16_t port) = 0;
    virtual core::Status accept_once(std::uint32_t timeout_ms) = 0;
    virtual core::Status connect(const TransportEndpoint& peer, std::uint32_t timeout_ms) = 0;
    virtual core::Status send_bytes(const void* data, std::size_t size) = 0;
    virtual core::Status recv_bytes(void* data, std::size_t size) = 0;
    virtual void close() = 0;
};

std::unique_ptr<ITransport> create_tcp_transport();

} // namespace udf::pal
```

### 3.5 `backends/` 计算后端统一接口（`udf/backends/compute_backend.hpp`）

```cpp
namespace udf::backends {

struct ExpertMatrixSpec {
    std::uint32_t hidden_dim = 4096;
    std::uint32_t intermediate_dim = 2048;
    std::uint32_t group_size = 128;
    std::uint32_t num_matrices = 3; // gate + up + down
};

struct CpuBenchOptions {
    bool performance_cores_only = true;
    std::uint32_t thread_count = 0; // 0 = 自动依据拓扑选择
};

class IComputeBackend {
public:
    virtual ~IComputeBackend() = default;
    virtual core::BackendKind kind() const = 0;
    virtual std::string name() const = 0;

    virtual core::Result<std::vector<core::ComputeDeviceInfo>> discover_devices() = 0;
    virtual core::Result<core::GpuComputeBench> benchmark_device(std::uint32_t device_index) = 0;
    virtual core::Result<core::PcieTransferBench> benchmark_pcie_transfers(
        std::uint32_t device_index) = 0;
    virtual core::Result<double> benchmark_expert_latency_ms(
        std::uint32_t device_index,
        const ExpertMatrixSpec& spec,
        std::uint32_t batch_size,
        bool include_h2d_weight_stream) = 0;

    // CPU 专用分组 INT4 探针（GPU 后端返回 NotSupported）
    virtual core::Result<core::CpuComputeBench> benchmark_cpu_group_int4(
        const core::CpuTopology& topo,
        const ExpertMatrixSpec& spec,
        const CpuBenchOptions& opts) = 0;
};

} // namespace udf::backends
```

---

## 4. 微基准测量方法论（关键避坑规范）

为确保 Auto-Profiler 测出的是物理真实上限而非缓存伪影或同步气泡，各探针必须遵守以下方法论：

1. **DRAM 与 VRAM 有效带宽探针**：
   - 工作集尺寸必须大于末级缓存（CPU 侧 $\ge 4 \times L3$，最低 $256\text{ MiB}$；GPU 侧 $\ge 4 \times L2$，最低 $256\text{ MiB}$），使用双缓冲流式只读或 Triad 内核消除 Cache 命中假象；预热 3 轮后取中位数与 P95。
2. **CPU 分组 INT4 GEMV 探针**：
   - 矩阵权重采用 `group_size=128`、4-bit 打包 + FP16 Scale 布局，总权重缓冲超过 L3 容量，使用多组权重轮转防止热权重驻留 L3；分别在 **“仅绑 P 核（Performance Cores Only）”** 与 **“全核（All Cores）”** 下运行（当检测到异构大小核时），自动验证 E 核是否拖慢栅栏。
   - **x86 消费端指令集基线**：优先使用 `AVX2 + FMA` / `AVX-VNNI`，在检测到 AMD Zen 4/5 或 Xeon AVX-512 时切换 512-bit 路径；ARM64 使用 NEON + `SDOT`/`UDOT` (`FEAT_DotProd`)。
3. **CUDA 探针与 Windows WDDM 安全水位**：
   - Linux/Windows 共享同一份 `cuda_probes.cu`。
   - Windows 下检测到非 TCC 驱动（即 WDDM）时，通过 DXGI 查询当前进程可用 Budget，按 `min(available_budget * 0.85, total_vram - wddm_safety_margin)` 设定 `safe_working_set_bytes`，防止推理后期被 WDDM 静默换出至系统内存导致速度暴跌 10 倍。
   - 探测 `cuMemGetAllocationGranularity` 验证 CUDA VMM 2 MiB 物理页分配能力。
4. **PCIe 与异构盈亏平衡点探针（仅 `discrete` 模式）**：
   - 固定典型微专家规格（`hidden=4096, intermediate=2048, num_matrices=3, INT4 group=128`，权重体积约 13.5 MiB）。
   - 在 `batch_size ∈ {1, 2, 4, 8, 16, 32, 64}` 上分别测量：
     - `cpu_in_place_ms`：CPU 绑核就地分组 INT4 算子耗时；
     - `gpu_with_h2d_ms`：Pinned RAM 异步 H2D 流式送入权重 + GPU 核计算 + 激活回传同步耗时；
     - `gpu_resident_ms`：权重已常驻 VRAM 时的纯计算耗时。
   - 自动求解首个满足 `gpu_with_h2d_ms < cpu_in_place_ms` 的 `crossover_batch_size`。
   - **当 `memory_architecture == "unified"`（如 Apple Silicon）时**：直接标记 `pcie_crossover.applicable = false`，不产生伪交叉曲线。
5. **存储介质分级与 `io_uring` / `F_NOCACHE` / `IOCP` 探测**：
   - 必须**在用户指定缓存目录下创建临时测试文件**（支持大小自动缩放到可用磁盘空间的合理范围，默认 256 MiB 文件，写后刷新落盘并驱逐缓存），实测 `4 KiB / 16 KiB / 64 KiB / 256 KiB` 随机读（QD=1 与 QD=32）和 `4 MiB` 顺序读。
   - 自动决策 `tier_policy`：只有当 `direct_io_supported == true`、`media_type` 为 NVMe/SATA SSD 且 `64 KiB` 随机读 P99 $< 2\text{ ms}$ 时才授予 `hot_kv_allowed`；一旦识别为 HDD、网络盘、或随机延迟超标，自动降级为 `sequential_snapshot_only`。
6. **网络基线探针（可选参数 `--net-listen` / `--net-peer`）**：
   - 在局域网两台机器间针对 `8 KiB / 16 KiB / 32 KiB / 64 KiB` 模拟激活张量分别做 200 次 Ping-Pong 往返测出 `rtt_p50_us`、`rtt_p99_us` 与有效吞吐，并判定 `remote_ep_eligible`（仅超低延迟链路如 `< 50 µs` 才允许考虑 Remote EP，普通以太网固定为 `false`，仅开放 Heterogeneous PP）。

---

## 5. Auto-Profiler 标准 JSON 画像 Schema (`v1.0`)

```json
{
  "schema_version": "1.0.0",
  "generated_at_utc": "2026-12-10T07:00:00Z",
  "host": {
    "hostname": "workstation",
    "os": "linux | macos | windows",
    "arch": "x86_64 | arm64",
    "memory_architecture": "discrete | unified"
  },
  "cpu_topology": {
    "model_name": "string",
    "physical_cores": 8,
    "logical_cores": 8,
    "performance_cores": 4,
    "efficiency_cores": 4,
    "ccd_or_package_count": 1,
    "l1d_cache_bytes": 65536,
    "l2_cache_bytes": 4194304,
    "l3_cache_bytes": 0,
    "cache_line_bytes": 128,
    "isa": {
      "avx2": false,
      "avx_vnni": false,
      "avx512f": false,
      "avx512_vnni": false,
      "amx_tile": false,
      "amx_int8": false,
      "neon": true,
      "arm_dotprod": true,
      "arm_i8mm": true,
      "arm_bf16": true
    },
    "numa_nodes": [
      { "node_id": 0, "memory_bytes": 25769803776, "cpu_ids": [0, 1, 2, 3, 4, 5, 6, 7] }
    ]
  },
  "host_memory": {
    "total_ram_bytes": 25769803776,
    "available_ram_bytes": 14000000000,
    "page_size_bytes": 16384,
    "memlock_limit_bytes": 0,
    "unified_wired_limit_bytes": 17179869184,
    "effective_stream_bw_gbps": 82.4
  },
  "cpu_compute": {
    "probe_status": "measured",
    "active_isa_kernel": "arm64_neon_dotprod | x86_avx2_vnni | x86_avx512 | scalar_fallback",
    "group_size": 128,
    "p_core_only_gemv_bw_gbps": 68.5,
    "all_core_gemv_bw_gbps": 71.2,
    "recommended_threads": 4,
    "recommended_p_core_only": true
  },
  "gpu_devices": [
    {
      "device_index": 0,
      "backend": "cuda | metal | vulkan",
      "name": "string",
      "probe_status": "measured | stub | unavailable",
      "status_note": "string",
      "memory_architecture": "discrete | unified",
      "total_vram_bytes": 25769803776,
      "safe_working_set_bytes": 17179869184,
      "wddm_managed": false,
      "wddm_headroom_bytes": 0,
      "vmm_granularity_bytes": 2097152,
      "pcie_bus_id": "0000:01:00.0",
      "numa_node": 0,
      "supports_p2p": false,
      "effective_vram_bw_gbps": 0.0,
      "peak_fp16_tflops": 0.0,
      "peak_int4_tops": 0.0,
      "roofline_ridge_fp16_flop_per_byte": 0.0,
      "roofline_ridge_int4_op_per_byte": 0.0
    }
  ],
  "pcie_crossover": {
    "applicable": true,
    "skip_reason": "",
    "h2d_pinned_gbps": 0.0,
    "d2h_pinned_gbps": 0.0,
    "h2d_sync_latency_us": 0.0,
    "expert_spec": {
      "hidden_dim": 4096,
      "intermediate_dim": 2048,
      "group_size": 128,
      "num_matrices": 3,
      "weight_bytes": 14155776
    },
    "crossover_batch_size": 8,
    "batch_curve": [
      {
        "batch_size": 1,
        "cpu_in_place_ms": 0.22,
        "gpu_with_h2d_ms": 0.65,
        "gpu_resident_ms": 0.04,
        "recommended_placement": "cpu_inplace"
      }
    ]
  },
  "storage_devices": [
    {
      "probe_path": "/path",
      "device_path": "/dev/disk3s1",
      "filesystem": "apfs",
      "media_type": "nvme | sata_ssd | hdd | nas_or_virtual | unknown",
      "rotational": false,
      "direct_io_supported": true,
      "direct_io_mechanism": "F_NOCACHE | io_uring+O_DIRECT | IOCP+NO_BUFFERING | posix_fallback",
      "tier_policy": "hot_kv_allowed | sequential_snapshot_only",
      "random_reads": [
        {
          "block_bytes": 4096,
          "queue_depth": 32,
          "throughput_mbps": 0.0,
          "iops": 0.0,
          "p50_latency_us": 0.0,
          "p99_latency_us": 0.0
        }
      ],
      "sequential_read_4mib": {
        "block_bytes": 4194304,
        "queue_depth": 4,
        "throughput_mbps": 0.0,
        "p50_latency_us": 0.0,
        "p99_latency_us": 0.0
      }
    }
  ],
  "network_probe": {
    "executed": false,
    "peer_endpoint": "",
    "transport": "tcp",
    "remote_ep_eligible": false,
    "recommended_pp_activation_mode": "bf16_small_batch_fp8_prefill",
    "payload_curves": []
  },
  "roofline_summary": {
    "recommended_single_node_mode": "unified_gpu_resident | discrete_hybrid_arena",
    "cpu_cold_expert_offload_enabled": false,
    "default_pp_policy_hint": "capacity | balanced"
  }
}
```

---

## 6. 阶段 1 验收标准

1. `core/` 下所有文件可仅依赖标准 C++20 编译通过，不含任何系统/GPU 头文件（并由构建脚本/测试验证）。
2. CMake 工程可在 Linux、macOS、Windows 三个平台的条件分支下配置与编译（阶段 1 优先落地全平台 CPU/内存/磁盘探针与 CUDA 探针，Metal 完成统一内存容量/带宽探测，Vulkan 提供接口桩）。
3. 本机运行 `./udf-profiler --output profile.json` 能端到端执行真实 CPU 拓扑探测、流式内存带宽与分组 INT4 GEMV 基准、存储异步直读基准与设备能力探测，并输出合法、可复现的 `schema_version = 1.0.0` JSON 报告。
