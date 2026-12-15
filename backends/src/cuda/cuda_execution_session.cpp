#include "cuda_kernels.cuh"
#include "cuda_vision_kernels.cuh"
#include "cuda_gguf_kernels.cuh"
#include "cuda_gguf_hybrid.hpp"
#include "../cpu/cpu_thread_team.hpp"
#include "udf/pal/sys_probe.hpp"
#include "udf/backends/compute_backend.hpp"
#include "udf/backends/cpu_kernels.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/backends/kv_tier_helper.hpp"
#include "udf/backends/speculative_distribution.hpp"
#include "udf/core/hetero_planner.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/gguf_quant.hpp"
#include "udf/core/paged_kv_layout.hpp"
#include "udf/core/safetensors.hpp"
#include "udf/core/scratchpad.hpp"
#include "udf/core/vram_arena.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <vector>

namespace udf::backends {


namespace {

constexpr std::size_t align_up(std::size_t val, std::size_t align) noexcept {
    return (val + align - 1ULL) & ~(align - 1ULL);
}

std::uint16_t f32_to_fp16(float f) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000U;
    std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t mant = bits & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mant = (mant | 0x800000U) >> (1 - exp);
        return static_cast<std::uint16_t>(sign | ((mant + 0x1000U) >> 13));
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) |
                                      ((mant + 0x1000U) >> 13));
}

float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000U)) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    std::uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            std::uint32_t m = mant;
            std::uint32_t e = 127 - 14;
            while ((m & 0x0400U) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            f_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000U | (mant << 13);
    } else {
        f_bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

float bf16_to_f32(std::uint16_t b) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

core::Status unpack_gptq_qzeros_to_rowmajor(const std::int32_t* qzeros,
                                            std::uint32_t num_groups,
                                            std::uint32_t out_features,
                                            std::uint8_t* dst_rowmajor,
                                            std::size_t dst_row_stride_elems) {
    if (!qzeros || !dst_rowmajor || (out_features % 8U) != 0U) {
        return core::Status::InvalidArgument("Invalid GPTQ qzeros unpack arguments");
    }
    const std::uint32_t packed_cols = out_features / 8U;
    for (std::uint32_t g = 0; g < num_groups; ++g) {
        for (std::uint32_t n_blk = 0; n_blk < packed_cols; ++n_blk) {
            const std::uint32_t word = static_cast<std::uint32_t>(qzeros[g * packed_cols + n_blk]);
            for (std::uint32_t sub = 0; sub < 8U; ++sub) {
                const std::uint32_t raw_z = (word >> (sub * 4U)) & 0x0FU;
                const std::uint8_t z = static_cast<std::uint8_t>(std::min<std::uint32_t>(raw_z + 1U, 15U));
                const std::uint32_t n = n_blk * 8U + sub;
                dst_rowmajor[static_cast<std::size_t>(n) * dst_row_stride_elems + g] = z;
            }
        }
    }
    return core::Status::Ok();
}

std::string read_profile_text(const std::string& explicit_path) {
    std::array<std::string, 3> candidates = {explicit_path, "profile.json", "build/profile.json"};
    for (const auto& path : candidates) {
        if (path.empty()) {
            continue;
        }
        std::ifstream ifs(path);
        if (!ifs) {
            continue;
        }
        return std::string((std::istreambuf_iterator<char>(ifs)),
                           std::istreambuf_iterator<char>());
    }
    return {};
}

std::uint64_t extract_cuda_working_set_from_profile(const std::string& json_text,
                                                    std::uint32_t device_index) {
    if (json_text.empty()) {
        return 0;
    }
    // Find GPU section for "backend": "cuda" and matching "device_index".
    std::size_t search_pos = 0;
    while (search_pos < json_text.size()) {
        const std::size_t b_pos = json_text.find("\"backend\"", search_pos);
        if (b_pos == std::string::npos) {
            break;
        }
        const std::size_t cuda_pos = json_text.find("\"cuda\"", b_pos);
        if (cuda_pos == std::string::npos || cuda_pos - b_pos > 24) {
            search_pos = b_pos + 9;
            continue;
        }
        // Look backward for device_index within ~200 chars, forward for safe_working_set_bytes.
        const std::size_t win_start = (b_pos > 160) ? (b_pos - 160) : 0;
        const std::size_t win_end = std::min(json_text.size(), b_pos + 600);
        const std::string_view win(json_text.data() + win_start, win_end - win_start);

        auto parse_u64 = [&](const char* key) -> std::uint64_t {
            const std::size_t kp = win.find(key);
            if (kp == std::string_view::npos) {
                return 0;
            }
            std::size_t cur = win.find(':', kp);
            if (cur == std::string_view::npos) {
                return 0;
            }
            ++cur;
            while (cur < win.size() &&
                   (win[cur] == ' ' || win[cur] == '\t' || win[cur] == '\n')) {
                ++cur;
            }
            return static_cast<std::uint64_t>(
                std::strtoull(std::string(win.substr(cur, 32)).c_str(), nullptr, 10));
        };

        const std::uint64_t idx = parse_u64("\"device_index\"");
        if (idx == device_index) {
            const std::uint64_t ws = parse_u64("\"safe_working_set_bytes\"");
            if (ws > 0) {
                return ws;
            }
        }
        search_pos = cuda_pos + 6;
    }
    return 0;
}

std::uint32_t extract_cuda_crossover_from_profile(const std::string& json_text) {
    if (json_text.empty()) {
        return 4U;
    }
    const std::size_t cp = json_text.find("\"pcie_crossover\"");
    if (cp == std::string::npos) {
        return 4U;
    }
    const std::size_t win_end = std::min(json_text.size(), cp + 600);
    const std::string_view win(json_text.data() + cp, win_end - cp);
    const std::size_t kp = win.find("\"crossover_batch_size\"");
    if (kp == std::string_view::npos) {
        return 4U;
    }
    std::size_t cur = win.find(':', kp);
    if (cur == std::string_view::npos) {
        return 4U;
    }
    ++cur;
    while (cur < win.size() &&
           (win[cur] == ' ' || win[cur] == '\t' || win[cur] == '\n')) {
        ++cur;
    }
    const unsigned long val = std::strtoul(std::string(win.substr(cur, 16)).c_str(), nullptr, 10);
    return (val > 0UL) ? static_cast<std::uint32_t>(val) : 4U;
}

bool is_decode_bucket(std::uint32_t tokens) noexcept {
    return tokens >= 1U && tokens <= 8U;
}

bool graph_debug_enabled() noexcept {
    static const bool enabled = std::getenv("WEFT_GRAPH_DEBUG") != nullptr;
    return enabled;
}

// -----------------------------------------------------------------------------
// 64 MiB Pinned Staging Ring (4 x 16 MiB) for Asynchronous H2D Weight Uploads
// -----------------------------------------------------------------------------
class PinnedStagingRing {
public:
    static constexpr std::size_t kSlotBytes = 16ULL * 1024ULL * 1024ULL;
    static constexpr std::size_t kNumSlots = 4;
    static constexpr std::size_t kTotalBytes = kSlotBytes * kNumSlots; // 64 MiB

    PinnedStagingRing() = default;
    ~PinnedStagingRing() { destroy(); }

    PinnedStagingRing(const PinnedStagingRing&) = delete;
    PinnedStagingRing& operator=(const PinnedStagingRing&) = delete;

    core::Status init() {
        if (base_ptr_) {
            return core::Status::Ok();
        }
        if (cudaStreamCreateWithFlags(&upload_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            return core::Status::InternalError("Failed to create CUDA upload stream");
        }
        if (cudaHostAlloc(&base_ptr_, kTotalBytes, cudaHostAllocDefault) != cudaSuccess) {
            destroy();
            return core::Status::InternalError("Failed to allocate 64 MiB CUDA pinned staging ring");
        }
        for (std::size_t i = 0; i < kNumSlots; ++i) {
            if (cudaEventCreateWithFlags(&events_[i], cudaEventDisableTiming) != cudaSuccess) {
                destroy();
                return core::Status::InternalError("Failed to create CUDA staging event");
            }
            event_armed_[i] = false;
        }
        next_slot_ = 0;
        return core::Status::Ok();
    }

    void destroy() noexcept {
        if (upload_stream_) {
            cudaStreamSynchronize(upload_stream_);
        }
        for (std::size_t i = 0; i < kNumSlots; ++i) {
            if (events_[i]) {
                cudaEventDestroy(events_[i]);
                events_[i] = nullptr;
            }
            event_armed_[i] = false;
        }
        if (base_ptr_) {
            cudaFreeHost(base_ptr_);
            base_ptr_ = nullptr;
        }
        if (upload_stream_) {
            cudaStreamDestroy(upload_stream_);
            upload_stream_ = nullptr;
        }
    }

    std::uint8_t* acquire_slot(std::size_t needed_bytes) {
        if (needed_bytes > kSlotBytes || !base_ptr_) {
            return nullptr;
        }
        if (event_armed_[next_slot_]) {
            cudaEventSynchronize(events_[next_slot_]);
            event_armed_[next_slot_] = false;
        }
        return static_cast<std::uint8_t*>(base_ptr_) + next_slot_ * kSlotBytes;
    }

    core::Status submit_slot_async(void* d_dst, std::size_t bytes) {
        if (bytes == 0) {
            return core::Status::Ok();
        }
        if (bytes > kSlotBytes || !base_ptr_ || !upload_stream_) {
            return core::Status::InvalidArgument("Invalid staging slot upload size");
        }
        const std::uint8_t* src =
            static_cast<const std::uint8_t*>(base_ptr_) + next_slot_ * kSlotBytes;
        if (cudaMemcpyAsync(d_dst, src, bytes, cudaMemcpyHostToDevice, upload_stream_) !=
            cudaSuccess) {
            return core::Status::InternalError("cudaMemcpyAsync H2D failed during weight upload");
        }
        if (cudaEventRecord(events_[next_slot_], upload_stream_) != cudaSuccess) {
            return core::Status::InternalError("cudaEventRecord failed in staging ring");
        }
        event_armed_[next_slot_] = true;
        next_slot_ = (next_slot_ + 1) % kNumSlots;
        return core::Status::Ok();
    }

    core::Status upload_host_span_chunked(void* d_dst, const void* h_src, std::size_t total_bytes) {
        const auto* src_u8 = static_cast<const std::uint8_t*>(h_src);
        auto* dst_u8 = static_cast<std::uint8_t*>(d_dst);
        std::size_t off = 0;
        while (off < total_bytes) {
            const std::size_t chunk = std::min(kSlotBytes, total_bytes - off);
            std::uint8_t* slot = acquire_slot(chunk);
            if (!slot) {
                return core::Status::InternalError("Failed to acquire staging slot");
            }
            std::memcpy(slot, src_u8 + off, chunk);
            if (auto st = submit_slot_async(dst_u8 + off, chunk); !st.ok()) {
                return st;
            }
            off += chunk;
        }
        return core::Status::Ok();
    }

    core::Status drain() const {
        if (!upload_stream_) {
            return core::Status::Ok();
        }
        if (cudaStreamSynchronize(upload_stream_) != cudaSuccess) {
            return core::Status::InternalError("CUDA upload stream sync failed");
        }
        return core::Status::Ok();
    }

private:
    void* base_ptr_ = nullptr;
    cudaStream_t upload_stream_ = nullptr;
    std::array<cudaEvent_t, kNumSlots> events_{};
    std::array<bool, kNumSlots> event_armed_{};
    std::size_t next_slot_ = 0;
};

struct CudaQuantLinearWeight {
    std::uint32_t in_features = 0;
    std::uint32_t out_features = 0;
    std::uint32_t group_size = 128;
    core::QuantZeroMode zero_mode = core::QuantZeroMode::Symmetric8;
    bool has_bias = false;

    std::uint32_t* d_w_u32 = nullptr;
    std::uint16_t* d_scales_f16 = nullptr;
    std::uint8_t* d_qzeros_u8 = nullptr;
    float* d_bias_f32 = nullptr;

    // Optional row-concatenation fusion metadata (set on head: q_proj or gate_proj).
    const CudaQuantLinearWeight* fused_p1 = nullptr;
    const CudaQuantLinearWeight* fused_p2 = nullptr;
    std::uint32_t fused_total_out = 0;

    // MoE contiguous expert array strides & global expert index (-1 for dense/non-MoE).
    std::uint32_t w_stride_words = 0;
    std::uint32_t sz_stride_elems = 0;
    std::int32_t expert_key = -1;
};

struct CudaGgufLinearWeight {
    core::GgmlType type = core::GgmlType::F16;
    std::uint32_t in_features = 0;
    std::uint32_t out_features = 0;
    std::uint32_t block_elems = 1;
    std::uint32_t block_bytes = 2;
    std::size_t row_stride_bytes = 0;
    bool has_bias = false;
    void* d_w = nullptr;
    float* d_bias = nullptr;
};

struct CudaGgufTensor {
    core::GgmlType type = core::GgmlType::F16;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    std::uint32_t block_elems = 1;
    std::uint32_t block_bytes = 2;
    std::size_t row_stride_bytes = 0;
    void* d_data = nullptr;
};

struct GgufMoeProjMeta {
    core::GgmlType type = core::GgmlType::F16;
    std::uint32_t in_features = 0;
    std::uint32_t out_features = 0;
    std::uint32_t block_elems = 1;
    std::uint32_t block_bytes = 2;
    std::size_t row_stride_bytes = 0;
    std::size_t slice_bytes = 0;
    const std::uint8_t* host_base = nullptr;
};

struct GgufMoeLayerMeta {
    std::uint32_t layer = 0;
    GgufMoeProjMeta gate;
    GgufMoeProjMeta up;
    GgufMoeProjMeta down;
};

struct GgufMoeHotSlot {
    std::int32_t exp_key = -1;
    std::uint64_t last_used_step = 0;
    std::uint64_t pin_step = ~0ULL;
    bool pending = false;
    bool ready = false;
    cudaEvent_t ev = nullptr;
};

struct GgufMoePair {
    std::uint32_t expert = 0;
    std::uint32_t token = 0;
    std::uint32_t ordinal = 0;
    float weight = 0.0f;
};

struct GgufMoeColdGroup {
    std::uint32_t start = 0;
    std::uint32_t count = 0;
    std::uint32_t expert = 0;
};

struct CudaHeteroSwapLayout {
    std::size_t x_bytes = 0;
    std::size_t topk_ids_bytes = 0;
    std::size_t topk_w_bytes = 0;

    // Offsets inside d_hetero_swap_
    std::size_t cold_accum_off = 0;
    std::size_t hot_off256_off = 0;
    std::size_t gather_toks_off = 0;
    std::size_t gather_w_off = 0;
    std::size_t gather_x_off = 0;
    std::size_t dev_total_bytes = 0;

    // Offsets inside h_pinned_hetero_swap_
    std::size_t h_x_off = 0;
    std::size_t h_topk_ids_off = 0;
    std::size_t h_topk_w_off = 0;
    std::size_t h_cold_accum_off = 0;
    std::size_t h_hot_off256_off = 0;
    std::size_t h_gather_toks_off = 0;
    std::size_t h_gather_w_off = 0;
    std::size_t host_total_bytes = 0;
};

struct ColdSlotItem {
    std::uint32_t tok_idx = 0;
    float weight = 0.0f;
    std::int32_t exp_id = -1;
    std::int32_t exp_key = -1;
};

struct CudaMetaLayout {
    std::size_t token_ids_off = 0;
    std::size_t positions_off = 0;
    std::size_t positions_t_off = 0;
    std::size_t positions_h_off = 0;
    std::size_t positions_w_off = 0;
    std::size_t token_seq_slots_off = 0;
    std::size_t last_token_indices_off = 0;
    std::size_t block_table_off = 0;
    std::size_t seq_lens_off = 0;
    std::size_t out_tokens_off = 0;
    std::size_t rng_states_off = 0;
    std::size_t sample_dyn_off = 0;
    std::size_t rep_history_lens_off = 0;
    std::size_t rep_history_off = 0;
    std::uint32_t rep_history_cap_ints = 0;
    std::size_t arena_kv_off256_off = 0;
    std::size_t compact_block_table_off = 0;
    std::size_t compact_seq_lens_off = 0;
    std::size_t total_bytes = 0;
};

} // namespace

class CudaExecutionSession final : public IExecutionSession {
public:
    explicit CudaExecutionSession(const CudaSessionOptions& opts) : opts_(opts) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0 ||
            opts_.device_index >= static_cast<std::uint32_t>(count)) {
            init_error_ = "No usable CUDA device available";
            return;
        }
        if (cudaSetDevice(static_cast<int>(opts_.device_index)) != cudaSuccess) {
            init_error_ = "cudaSetDevice failed";
            return;
        }
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
            init_error_ = "Failed to create CUDA execution stream";
            return;
        }

        const std::string prof_txt = read_profile_text(opts_.profile_path);
        vram_budget_bytes_ =
            extract_cuda_working_set_from_profile(prof_txt, opts_.device_index);
        crossover_batch_size_ = extract_cuda_crossover_from_profile(prof_txt);

        if (vram_budget_bytes_ == 0) {
            auto backend = create_cuda_backend();
            if (backend) {
                auto devs = backend->discover_devices();
                if (devs.ok() && opts_.device_index < devs.value().size()) {
                    vram_budget_bytes_ = devs.value()[opts_.device_index].safe_working_set_bytes;
                }
            }
        }
        if (vram_budget_bytes_ == 0) {
            std::size_t free_b = 0;
            std::size_t total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const std::uint64_t reserve =
                    std::min<std::uint64_t>(512ULL * 1024ULL * 1024ULL, total_b / 10ULL);
                vram_budget_bytes_ =
                    (free_b > reserve) ? (free_b - reserve) : (free_b * 85ULL) / 100ULL;
            }
        }
        // Always clamp against the real free VRAM at session construction time. After a
        // previous runtime has been synchronously released this is the true capacity.
        {
            std::size_t free_b = 0;
            std::size_t total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const std::uint64_t reserve =
                    std::min<std::uint64_t>(512ULL * 1024ULL * 1024ULL, total_b / 10ULL);
                const std::uint64_t live_safe =
                    (free_b > reserve) ? (free_b - reserve) : (free_b * 85ULL) / 100ULL;
                if (vram_budget_bytes_ == 0 || live_safe < vram_budget_bytes_) {
                    vram_budget_bytes_ = live_safe;
                }
            }
        }
        if (opts_.vram_budget_bytes > 0 && vram_budget_bytes_ > 0) {
            vram_budget_bytes_ = std::min(vram_budget_bytes_, opts_.vram_budget_bytes);
        } else if (opts_.vram_budget_bytes > 0) {
            vram_budget_bytes_ = opts_.vram_budget_bytes;
        }
        int cc_major = 0;
        if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor,
                                   static_cast<int>(opts_.device_index)) == cudaSuccess) {
            // Experimental tensor-core verify path: opt-in only until it beats the
            // scalar kernels on real prompts (see Milestone 4B-Prime notes).
            tc_ok_ = cc_major >= 8 && std::getenv("WEFT_TC_VERIFY") != nullptr;
        }
        if (tc_ok_) {
            // Preallocate the split-K partial buffer: it must exist before the first
            // CUDA Graph capture, since cudaMalloc is illegal while capturing.
            (void)ensure_tc_partial(static_cast<std::size_t>(8U) * 8U * 40960U);
        }
        device_ready_ = true;
    }

    ~CudaExecutionSession() override { reset_allocations(); }

    void set_progress_callback(std::function<void(int)> cb) override {
        progress_cb_ = std::move(cb);
    }

    std::string backend_name() const override { return "cuda"; }
    std::uint64_t wired_budget_bytes() const noexcept override { return vram_budget_bytes_; }
    std::uint64_t allocated_device_bytes() const noexcept override { return allocated_vram_bytes_; }
    ArenaTelemetry arena_telemetry() const noexcept override {
        const auto s = arena_.stats();
        ArenaTelemetry t;
        t.page_bytes = s.page_bytes;
        t.total_pages = s.total_pages;
        t.budget_total_pages = hetero_plan_.budget_total_pages;
        t.kv_blocks_per_page = s.kv_blocks_per_page;
        t.kv_slab_pages = s.kv_slab_pages;
        t.peak_kv_slab_pages = s.peak_kv_slab_pages;
        t.active_kv_blocks = s.active_kv_blocks;
        t.peak_kv_blocks = s.peak_active_kv_blocks;
        t.hot_expert_capacity_slots = hetero_plan_.hot_expert_slots;
        t.hot_expert_hits = hetero_hot_hits_;
        t.hot_expert_misses = hetero_hot_misses_;
        t.arena_evictions = s.evictions;
        t.cpu_cold_expert_evals = hetero_cpu_cold_evals_;
        t.pcie_cold_weight_h2d_bytes = hetero_pcie_cold_h2d_bytes_;
        t.hetero_mode = hetero_plan_.effective_policy;
        t.hetero_offload_active = hetero_offload_active_;
        tiered_kv_.fill_telemetry(t);
        return t;
    }
    OffloadTelemetry offload_telemetry() const noexcept override {
        OffloadTelemetry o = offload_info_;
        if (gguf_moe_) {
            o.total_experts = gguf_moe_total_experts_;
            if (gguf_moe_hybrid_) {
                o.moe_hybrid = true;
                // Report the allocated hot-expert capacity so load-time telemetry aligns
                // with the planner's hot_experts budget; live hit/migration counters
                // capture how many of those slots are actually populated during inference.
                o.gpu_experts = gguf_moe_hot_slots_;
                o.hot_migrations = moe_migrations_;
                o.ram_expert_mb =
                    static_cast<double>(gguf_moe_host_bytes_) / (1024.0 * 1024.0);
                o.ram_weights_mb = o.ram_expert_mb;
                o.active = true;
                o.hot_hit_rate = moe_total_evals_ > 0
                                     ? static_cast<double>(moe_hot_evals_) /
                                           static_cast<double>(moe_total_evals_)
                                     : 0.0;
            } else {
                o.gpu_experts = gguf_moe_total_experts_;
                o.hot_hit_rate = 1.0;
            }
        }
        return o;
    }
    std::uint64_t graph_replay_count() const noexcept override { return graph_replays_; }
    core::Status synchronize() override {
        if (!stream_) return core::Status::Ok();
        const cudaError_t err = cudaStreamSynchronize(stream_);
        if (err != cudaSuccess) {
            return core::Status::InternalError(std::string("CUDA synchronize failed: ") +
                                               cudaGetErrorString(err));
        }
        return core::Status::Ok();
    }
    void hint_decode_step(std::uint32_t num_tokens) noexcept override {
        if (graph_debug_enabled())
            std::fprintf(stderr, "[gdbg] hint tok=%u\n", num_tokens);
        decode_hint_tokens_ = num_tokens;
    }
    std::size_t activation_elem_bytes() const noexcept override { return sizeof(std::uint16_t); }
    bool manages_own_kv_pool() const noexcept override { return true; }

    /// Stages the scaled RoPE table on the device the first time this host pointer
    /// is seen; the engine reuses one table for the whole run.
    const float* upload_rope_inv_freq(const float* host, std::uint32_t head_dim) {
        if (!host || head_dim < 2U) return nullptr;
        const std::size_t floats = head_dim / 2U;
        if (!d_rope_inv_freq_) {
            void* p = alloc_device_bytes(64U * sizeof(float));
            if (!p) {
                d_rope_inv_freq_ = nullptr;
                return nullptr;
            }
            d_rope_inv_freq_ = static_cast<float*>(p);
            cached_rope_inv_host_ = nullptr;
        }
        if (cached_rope_inv_host_ != host || cached_rope_inv_floats_ != floats) {
            if (cudaMemcpyAsync(d_rope_inv_freq_, host, floats * sizeof(float),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                return nullptr;
            }
            cached_rope_inv_host_ = host;
            cached_rope_inv_floats_ = floats;
        }
        return d_rope_inv_freq_;
    }

    /// Opens a step for a tail stage, which never calls embedding_lookup.
    core::Status begin_step(std::uint32_t num_tokens, const void* host_scratch) override {
        if (!device_ready_ || !d_scratch_) {
            return core::Status::NotSupported("CudaExecutionSession not initialized");
        }
        if (num_tokens == 0 || num_tokens > scratch_plan_.max_tokens) {
            return core::Status::InvalidArgument("num_tokens exceeds CUDA scratchpad capacity");
        }
        abort_active_step();
        if (host_scratch) host_scratch_base_ = static_cast<const std::uint8_t*>(host_scratch);
        step_active_ = true;
        ++hetero_step_id_;
        if (tiered_kv_.active) {
            ++tiered_kv_.step_id;
        }
        step_num_tokens_ = num_tokens;
        // Activations are injected directly, so there is no embedding to mirror.
        pending_embed_residual_mirror_ = false;
        cur_layer_idx_ = 0;
        kv_meta_copied_this_step_ = false;
        pending_fuse_.reset();
        return core::Status::Ok();
    }

    void bind_host_scratch(const void* base) noexcept override {
        if (base) host_scratch_base_ = static_cast<const std::uint8_t*>(base);
    }

    core::Status swap_out_kv_blocks(std::uint32_t seq_slot,
                                    std::uint32_t start_block,
                                    std::uint32_t end_block) override {
        if (!tiered_kv_.active) {
            return core::Status::NotSupported("CUDA KV tiering not active (use --kv-cache-dir or --vram-budget)");
        }
        if (seq_slot >= tiered_kv_.cfg.max_seqs || end_block > tiered_kv_.cfg.max_blocks_per_seq) {
            return core::Status::InvalidArgument("Invalid swap_out_kv_blocks range");
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return core::Status::InternalError("CUDA sync before KV swap-out failed");
        }
        const std::size_t row =
            static_cast<std::size_t>(seq_slot) * tiered_kv_.cfg.max_blocks_per_seq;
        for (std::uint32_t lb = start_block; lb < end_block; ++lb) {
            const std::int32_t phys = tiered_kv_.logical_to_phys[row + lb];
            if (phys < 0) {
                continue;
            }
            if (auto st = offload_phys_block_to_kv_tier(seq_slot, lb, phys); !st.ok()) {
                return st;
            }
            free_phys_block_arena_handles(phys);
            tiered_kv_.logical_to_phys[row + lb] = -1;
            tiered_kv_.append_block_table[row + lb] = -1;
            tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] = phys;
        }
        return core::Status::Ok();
    }

    [[nodiscard]] std::uint32_t kv_layers() const noexcept {
        return hybrid_active_ ? hybrid_gpu_layers_ : cfg_.num_hidden_layers;
    }

    core::Status prepare_runtime(const core::ModelConfig& cfg, std::uint32_t max_batch_tokens) {
        cfg_ = cfg;
        stats_ = WeightMemoryStats{};
        handles_ = core::ModelWeightHandles{};
        handles_.layers.resize(cfg.num_hidden_layers);
        hybrid_gpu_head_ = hybrid_active_ && hybrid_gpu_layers_ > 0U;

        // Verification evaluates up to eight rows even for a single live sequence.
        max_batch_tokens = std::max<std::uint32_t>(8U, max_batch_tokens);
        const std::uint32_t head_capacity = std::max<std::uint32_t>(8U, opts_.max_seqs);
        // 1. Pre-allocate activation scratchpad, Paged KV pools, step metadata, and sample buffer.
        const std::uint32_t max_seqs = std::max<std::uint32_t>(1U, opts_.max_seqs);
        const std::uint32_t max_seq_len =
            std::max<std::uint32_t>(opts_.max_seq_len, max_batch_tokens + 64U);

        auto sp_res = core::ActivationScratchpadPlan::build(
            cfg_, max_batch_tokens, head_capacity, sizeof(std::uint16_t));
        if (!sp_res.ok()) {
            return sp_res.status();
        }
        scratch_plan_ = sp_res.value();

        auto kv_res = core::PagedKvPoolPlan::build(
            cfg_, max_seq_len, max_seqs, 0, sizeof(std::uint16_t), opts_.kv_quant);
        if (!kv_res.ok()) {
            return kv_res.status();
        }
        kv_plan_ = kv_res.value();

        if (hybrid_active_ && hybrid_gpu_layers_ == 0U) {
            // Pure CPU suffix: zero CUDA tensor allocations, CPU sampling/logits.
            d_scratch_bytes_ = 0;
            return core::Status::Ok();
        }
        if (auto st = staging_ring_.init(); !st.ok()) {
            return st;
        }

        std::size_t scratch_alloc_bytes = scratch_plan_.total_bytes;
        if (hybrid_active_) {
            const std::size_t elem2 = sizeof(std::uint16_t);
            const std::size_t t = static_cast<std::size_t>(max_batch_tokens);
            const std::size_t h = cfg_.hidden_size;
            const std::size_t end_a =
                scratch_plan_.o_proj_out + t * h * elem2;
            const std::size_t end_b =
                scratch_plan_.mlp_down + t * h * elem2;
            scratch_alloc_bytes = align_up(std::max(end_a, end_b), 256ULL);
            if (hybrid_gpu_head_) {
                scratch_alloc_bytes = std::max(scratch_alloc_bytes, scratch_plan_.total_bytes);
            }
        }
        d_scratch_bytes_ = scratch_alloc_bytes;
        d_scratch_ = static_cast<std::uint8_t*>(alloc_device_bytes(scratch_alloc_bytes));
        if (!d_scratch_) {
            return core::Status::NotSupported(
                "CUDA scratchpad allocation exceeds --vram-budget / safe_working_set_bytes");
        }
        cudaMemsetAsync(d_scratch_, 0, scratch_alloc_bytes, stream_);
        if (hybrid_active_) {
            const std::size_t bridge_bytes =
                static_cast<std::size_t>(max_batch_tokens) * cfg_.hidden_size *
                sizeof(std::uint16_t);
            if (cudaHostAlloc(&h_hybrid_bridge_, bridge_bytes, cudaHostAllocDefault) !=
                cudaSuccess) {
                return core::Status::InternalError(
                    "Failed to allocate pinned hybrid activation bridge");
            }
            h_hybrid_bridge_bytes_ = bridge_bytes;
        }

        {
            const std::uint32_t xq_rows = std::max(max_batch_tokens, head_capacity);
            std::uint64_t max_in = cfg.hidden_size;
            max_in = std::max<std::uint64_t>(max_in, cfg.intermediate_size);
            max_in = std::max<std::uint64_t>(max_in, cfg.moe_intermediate_size);
            max_in = std::max<std::uint64_t>(max_in, cfg.shared_expert_intermediate_size);
            if (max_in >= 32ULL) {
                const std::size_t xq_bytes =
                    static_cast<std::size_t>(xq_rows) *
                    static_cast<std::size_t>(max_in / 32ULL) *
                    sizeof(cuda_kernels::CudaQ8Block);
                d_xq_ = static_cast<cuda_kernels::CudaQ8Block*>(alloc_device_bytes(xq_bytes));
                d_xq_bytes_ = d_xq_ ? xq_bytes : 0U;
            }
        }

        {
            const std::size_t attn_partial_bytes =
                16ULL * static_cast<std::size_t>(cfg_.num_attention_heads) * 8ULL *
                (static_cast<std::size_t>(cfg_.head_dim) + 2ULL) * sizeof(float);
            d_attn_partial_ = static_cast<float*>(alloc_device_bytes(attn_partial_bytes));
            d_attn_partial_bytes_ = d_attn_partial_ ? attn_partial_bytes : 0U;
        }

        // Threshold-adaptive INT8 wire staging: one FP16 scale + `hidden` int8 per
        // row, capped by the same batch capacity as the FP16 activation scratch.
        if (!hybrid_active_) {
            d_int8_wire_ = static_cast<std::uint8_t*>(alloc_device_bytes(
                static_cast<std::size_t>(max_batch_tokens) * (cfg.hidden_size + 2U)));
            if (!d_int8_wire_) {
                return core::Status::NotSupported(
                    "CUDA INT8 wire staging exceeds --vram-budget / safe_working_set_bytes");
            }
        }

        std::size_t cur = 0;
        auto alloc_meta = [&](std::size_t bytes) {
            cur = align_up(cur, 256);
            const std::size_t off = cur;
            cur += bytes;
            return off;
        };
        meta_layout_.token_ids_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        meta_layout_.positions_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        meta_layout_.positions_t_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        meta_layout_.positions_h_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        meta_layout_.positions_w_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        meta_layout_.token_seq_slots_off = alloc_meta(max_batch_tokens * sizeof(std::int32_t));
        meta_layout_.last_token_indices_off = alloc_meta(head_capacity * sizeof(std::int32_t));
        meta_layout_.block_table_off =
            alloc_meta(static_cast<std::size_t>(max_seqs) * kv_plan_.max_blocks_per_seq *
                       sizeof(std::int32_t));
        meta_layout_.seq_lens_off = alloc_meta(max_seqs * sizeof(std::int32_t));
        meta_layout_.out_tokens_off = alloc_meta(head_capacity * sizeof(std::int32_t));
        meta_layout_.rng_states_off = alloc_meta(head_capacity * sizeof(std::uint64_t));
        meta_layout_.sample_dyn_off =
            alloc_meta(sizeof(cuda_kernels::CudaSampleDynamicMeta));
        meta_layout_.rep_history_lens_off = alloc_meta(head_capacity * sizeof(std::uint32_t));
        meta_layout_.rep_history_cap_ints = max_seq_len + 64U;
        meta_layout_.rep_history_off =
            alloc_meta(static_cast<std::size_t>(head_capacity) * meta_layout_.rep_history_cap_ints *
                       sizeof(std::int32_t));
        const std::uint32_t meta_stage_extra =
            2U * std::min(kv_plan_.max_blocks_per_seq,
                          std::max<std::uint32_t>(opts_.kv_tier.kv_sparse_topk, 256U));
        meta_layout_.arena_kv_off256_off =
            alloc_meta(static_cast<std::size_t>(cfg_.num_hidden_layers) *
                       (kv_plan_.num_blocks + meta_stage_extra) * sizeof(std::uint32_t));
        const std::uint32_t compact_bt_stride = std::max(
            kv_plan_.max_blocks_per_seq,
            opts_.kv_tier.sink_blocks + opts_.kv_tier.recent_window_blocks +
                std::min(kv_plan_.max_blocks_per_seq,
                         std::max<std::uint32_t>(opts_.kv_tier.kv_sparse_topk, 256U)) +
                4U);
        meta_layout_.compact_block_table_off =
            alloc_meta(static_cast<std::size_t>(cfg_.num_hidden_layers) * max_seqs *
                       compact_bt_stride * sizeof(std::int32_t));
        meta_layout_.compact_seq_lens_off =
            alloc_meta(static_cast<std::size_t>(cfg_.num_hidden_layers) * max_seqs *
                       sizeof(std::int32_t));
        meta_layout_.total_bytes = align_up(cur, 256);

        if (cudaHostAlloc(&h_meta_pinned_, meta_layout_.total_bytes, cudaHostAllocDefault) !=
            cudaSuccess) {
            return core::Status::InternalError("Failed to allocate pinned step metadata");
        }
        std::memset(h_meta_pinned_, 0, meta_layout_.total_bytes);
        d_meta_ = static_cast<std::uint8_t*>(alloc_device_bytes(meta_layout_.total_bytes));

        if (!hybrid_active_ || hybrid_gpu_head_) {
            const std::size_t partials_bytes =
                static_cast<std::size_t>(head_capacity) * kMaxSampleStages * 128ULL *
                sizeof(cuda_kernels::CudaSampleCandidate);
            d_sample_partials_ = static_cast<cuda_kernels::CudaSampleCandidate*>(
                alloc_device_bytes(partials_bytes));
            if (!d_meta_ || !d_sample_partials_) {
                return core::Status::NotSupported(
                    "CUDA metadata/sampling buffer exceeds VRAM budget");
            }

            // Six draft snapshots and eight target rows stay resident for the entire session.
            const std::size_t row_bytes =
                static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float);
            d_spec_probabilities_ =
                static_cast<float*>(alloc_device_bytes((6U + head_capacity) * row_bytes));
            d_spec_workspace_.keys_in = static_cast<float*>(alloc_device_bytes(row_bytes));
            const std::size_t partial_row_bytes = std::max(row_bytes,
                static_cast<std::size_t>(head_capacity) *
                    ((cfg_.vocab_size + 255U) / 256U) * sizeof(float));
            d_spec_workspace_.keys_out =
                static_cast<float*>(alloc_device_bytes(partial_row_bytes));
            d_spec_workspace_.ids_in =
                static_cast<std::int32_t*>(alloc_device_bytes(row_bytes));
            d_spec_workspace_.ids_out =
                static_cast<std::int32_t*>(alloc_device_bytes(partial_row_bytes));
            d_spec_workspace_.conf_sums =
                static_cast<float*>(alloc_device_bytes(partial_row_bytes));
            d_spec_workspace_.sort_bytes =
                cuda_kernels::speculative_sort_scratch_bytes(cfg_.vocab_size);
            d_spec_workspace_.sort_temp = alloc_device_bytes(d_spec_workspace_.sort_bytes);
            d_spec_drafts_ =
                static_cast<const float**>(alloc_device_bytes(6U * sizeof(float*)));
            d_spec_ids_ =
                static_cast<std::int32_t*>(alloc_device_bytes(6U * sizeof(std::int32_t)));
            d_spec_result_ = static_cast<cuda_kernels::CudaSpecResult*>(
                alloc_device_bytes(sizeof(cuda_kernels::CudaSpecResult)));
            if (!d_spec_probabilities_ || !d_spec_workspace_.keys_in ||
                !d_spec_workspace_.keys_out || !d_spec_workspace_.ids_in ||
                !d_spec_workspace_.ids_out || !d_spec_workspace_.conf_sums ||
                !d_spec_workspace_.sort_temp || !d_spec_drafts_ || !d_spec_ids_ ||
                !d_spec_result_) {
                return core::Status::NotSupported("CUDA speculative scratch exceeds VRAM budget");
            }
            for (std::uint32_t i = 0; i < spec_snapshots_.size(); ++i) {
                auto& descriptor = spec_snapshots_[i];
                descriptor.backend = SpeculativeDistribution::Cuda;
                descriptor.vocab = cfg_.vocab_size;
                descriptor.probabilities =
                    d_spec_probabilities_ + static_cast<std::size_t>(i) * cfg_.vocab_size;
                descriptor.device = reinterpret_cast<void*>(
                    static_cast<std::uintptr_t>(opts_.device_index) + 1U);
            }
        } else if (!d_meta_) {
            return core::Status::NotSupported("CUDA metadata buffer exceeds VRAM budget");
        }

        return core::Status::Ok();
    }

    core::Status finalize_runtime(const core::ModelConfig& cfg, std::uint32_t max_seqs,
                                  std::uint32_t max_batch_tokens) {
        (void)cfg;
        if (hybrid_active_ && hybrid_gpu_layers_ == 0U) {
            hetero_plan_ = core::HeteroPlan{};
            hetero_offload_active_ = false;
            // Keep bookkeeping vectors sized so sequence release/rollback stay safe without GPU KV.
            slot_bound_highwater_.assign(max_seqs, 0U);
            slot_bound_blocks_.assign(
                static_cast<std::size_t>(max_seqs) * kv_plan_.max_blocks_per_seq, -1);
            phys_blk_refcnt_.assign(kv_plan_.num_blocks, 0);
            return core::Status::Ok();
        }
        // 4. Plan Unified VRAM Arena + CPU/GPU Heterogeneous Dual-Track policy after exact
        // resident skeleton footprint is measured.
        const std::uint64_t kv_block_bytes = 2ULL * kv_plan_.k_or_v_block_bytes;
        CudaHeteroSwapLayout swap_layout{};
        if (cfg_.arch == core::ModelArchKind::SparseMoE && cfg_.num_experts > 0 &&
            active_gguf_loader_ == nullptr) {
            expert_blob_layout_ = core::ExpertBlobLayout::compute(
                cfg_.hidden_size, cfg_.moe_intermediate_size, cfg_.group_size,
                cfg_.quant_zero_mode);
            std::size_t sc = 0;
            auto alloc_s = [&](std::size_t bytes) {
                sc = align_up(sc, 256);
                const std::size_t off = sc;
                sc += bytes;
                return off;
            };
            const std::size_t s_max =
                static_cast<std::size_t>(max_batch_tokens) * cfg_.num_experts_per_tok;
            swap_layout.x_bytes =
                static_cast<std::size_t>(max_batch_tokens) * cfg_.hidden_size *
                sizeof(std::uint16_t);
            swap_layout.topk_ids_bytes = s_max * sizeof(std::int32_t);
            swap_layout.topk_w_bytes = s_max * sizeof(float);
            swap_layout.cold_accum_off = alloc_s(swap_layout.x_bytes);
            swap_layout.hot_off256_off = alloc_s(s_max * sizeof(std::uint32_t));
            swap_layout.gather_toks_off = alloc_s(s_max * sizeof(std::int32_t));
            swap_layout.gather_w_off = alloc_s(s_max * sizeof(float));
            swap_layout.gather_x_off = alloc_s(swap_layout.x_bytes);
            swap_layout.dev_total_bytes = align_up(sc, 256);

            std::size_t hc = 0;
            auto alloc_h = [&](std::size_t bytes) {
                hc = align_up(hc, 256);
                const std::size_t off = hc;
                hc += bytes;
                return off;
            };
            swap_layout.h_x_off = alloc_h(swap_layout.x_bytes);
            swap_layout.h_topk_ids_off = alloc_h(swap_layout.topk_ids_bytes);
            swap_layout.h_topk_w_off = alloc_h(swap_layout.topk_w_bytes);
            swap_layout.h_cold_accum_off = alloc_h(swap_layout.x_bytes);
            swap_layout.h_hot_off256_off = alloc_h(s_max * sizeof(std::uint32_t));
            swap_layout.h_gather_toks_off = alloc_h(s_max * sizeof(std::int32_t));
            swap_layout.h_gather_w_off = alloc_h(s_max * sizeof(float));
            swap_layout.host_total_bytes = align_up(hc, 256);
        }

        const bool explicit_kv_tier =
            !opts_.kv_tier.kv_cache_dir.empty() || opts_.kv_tier.ram_kv_budget_bytes > 0 ||
            opts_.kv_tier.kv_sparse_offload != core::KvSparseOffloadMode::Off ||
            opts_.kv_tier.tier0_kv_blocks_cap > 0 || opts_.kv_tier.disk_policy_override >= 0;
        const std::uint64_t approx_static_bytes =
            allocated_vram_bytes_ + align_up(swap_layout.dev_total_bytes, 256ULL);
        // The requested budget can be slightly optimistic compared to the real free VRAM:
        // cudaMalloc rounds every weight tensor and the driver/CUDA context uses fixed
        // memory outside allocated_vram_bytes_. For large dense models this can be ~1 GiB,
        // so plan the KV arena against the measured cudaMemGetInfo free headroom with a
        // safety reserve rather than failing the final arena cudaMalloc.
        std::uint64_t effective_budget_bytes = vram_budget_bytes_;
        if (device_ready_) {
            std::size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > 0) {
                constexpr std::uint64_t kReserveBytes = 256ULL * 1024ULL * 1024ULL;
                effective_budget_bytes = core::effective_budget_with_live_free(
                    vram_budget_bytes_, allocated_vram_bytes_,
                    static_cast<std::uint64_t>(free_b), kReserveBytes);
            }
        }
        if (gguf_moe_hybrid_ && explicit_kv_tier) {
            return core::Status::NotSupported(
                "Hybrid GGUF MoE offload does not support tiered KV; disable kv_tiered / kv_cache_dir");
        }
        const std::uint64_t hybrid_kv_bytes =
            static_cast<std::uint64_t>(kv_layers()) * kv_plan_.num_blocks * kv_block_bytes;
        const bool kv_overflows_budget =
            !hybrid_active_ && (effective_budget_bytes > 0) &&
            (approx_static_bytes + kv_plan_.total_kv_bytes > effective_budget_bytes);
        const bool enable_kv_tier =
            !gguf_moe_hybrid_ && (explicit_kv_tier || (!hybrid_active_ && kv_overflows_budget));
        const bool use_hiradix =
            enable_kv_tier && (opts_.kv_tier.radix_prefix_cache || hybrid_active_);
        if (use_hiradix && opts_.kv_tier.kv_sparse_offload != core::KvSparseOffloadMode::Off) {
            return core::Status::NotSupported(
                "Mode B INT8 KV sparsity cannot be combined with HiRadix tiering");
        }
        if (opts_.kv_quant == core::KvCacheQuant::Q8_0 &&
            opts_.kv_tier.kv_sparse_offload != core::KvSparseOffloadMode::Off) {
            return core::Status::NotSupported(
                "Q8_0 KV tiering cannot be combined with Mode B INT8 sparsity");
        }

        core::HeteroPlannerInput hpi;
        hpi.memory_arch = core::MemoryArchitecture::Discrete;
        hpi.model_arch =
            active_gguf_loader_ != nullptr ? core::ModelArchKind::Dense : cfg_.arch;
        hpi.policy = opts_.hetero_mode;
        hpi.effective_vram_budget_bytes = effective_budget_bytes;
        hpi.resident_skeleton_bytes = approx_static_bytes;

        if (enable_kv_tier) {
            const std::uint64_t per_logical_blk_bytes =
                static_cast<std::uint64_t>(kv_layers()) * kv_block_bytes;
            const std::uint32_t min_pinned = std::min(
                kv_plan_.num_blocks,
                opts_.kv_tier.sink_blocks + opts_.kv_tier.recent_window_blocks + 1U);
            const std::uint32_t est_stage =
                use_hiradix
                    ? 0U
                    : 2U * std::max<std::uint32_t>(
                               1U,
                               (opts_.kv_tier.kv_sparse_offload ==
                                core::KvSparseOffloadMode::Int8)
                                   ? std::min(opts_.kv_tier.kv_sparse_topk,
                                              kv_plan_.max_blocks_per_seq)
                                   : std::min<std::uint32_t>(
                                         kv_plan_.max_blocks_per_seq, 256U));
            std::uint32_t req_cap = kv_plan_.num_blocks;
            if (opts_.kv_tier.tier0_kv_blocks_cap > 0U) {
                req_cap = std::min(kv_plan_.num_blocks, opts_.kv_tier.tier0_kv_blocks_cap);
            } else if (effective_budget_bytes > approx_static_bytes && per_logical_blk_bytes > 0) {
                const std::uint64_t fit_total =
                    (effective_budget_bytes - approx_static_bytes) / per_logical_blk_bytes;
                const std::uint64_t fit_t0 =
                    (fit_total > est_stage) ? (fit_total - est_stage) : min_pinned;
                req_cap = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
                    fit_t0, min_pinned, kv_plan_.num_blocks));
            }
            if (auto st = tiered_kv_.initialize(
                    opts_.kv_tier, kv_layers(), cfg.num_key_value_heads,
                    cfg.num_attention_heads, cfg.head_dim, kv_plan_.block_size, max_seqs,
                    kv_plan_.max_blocks_per_seq, sizeof(std::uint16_t), req_cap,
                    opts_.kv_quant, use_hiradix);
                !st.ok()) {
                return st;
            }
            hiradix_active_ = use_hiradix && tiered_kv_.active;
            hpi.required_kv_bytes =
                static_cast<std::uint64_t>(tiered_kv_.total_phys_slots) * per_logical_blk_bytes;
        } else if (hybrid_active_) {
            hpi.required_kv_bytes = hybrid_kv_bytes;
        } else {
            hpi.required_kv_bytes = kv_plan_.total_kv_bytes;
        }
        hpi.kv_block_bytes = kv_block_bytes;
        hpi.expert_slot_bytes =
            active_gguf_loader_ != nullptr ? 0ULL : expert_blob_layout_.total_bytes;
        hpi.total_moe_experts =
            (active_gguf_loader_ == nullptr && cfg_.arch == core::ModelArchKind::SparseMoE)
                ? (cfg_.num_hidden_layers * cfg_.num_experts)
                : 0U;
        hpi.crossover_batch_size = crossover_batch_size_;

        auto hp_res = core::HeteroPlan::build(hpi);
        if (!hp_res.ok()) {
            return hp_res.status();
        }
        hetero_plan_ = hp_res.value();
        hetero_offload_active_ = hetero_plan_.cpu_cold_expert_offload;

        if (cfg_.arch == core::ModelArchKind::SparseMoE && cfg_.num_experts > 0 &&
            active_loader_ != nullptr) {
            if (!hetero_offload_active_) {
                // All experts + KV fit inside effective VRAM budget: load all experts statically
                // so bucketed CUDA Graph fast paths run with zero hetero overhead.
                for (std::uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
                    const std::string lp = "model.layers." + std::to_string(l);
                    std::uint64_t ex_active = 0;
                    if (auto st = load_moe_experts_layer(lp, l, handles_.layers[l].experts,
                                                         ex_active);
                        !st.ok()) {
                        return st;
                    }
                    stats_.active_decode_weight_bytes +=
                        static_cast<std::uint64_t>(cfg_.num_experts_per_tok) * ex_active;
                }
                if (auto st = staging_ring_.drain(); !st.ok()) {
                    return st;
                }
            } else {
                // Single-copy Host RAM cold experts + bounded Arena Hot Expert Cache + dual streams.
                if (auto st = setup_hetero_moe_resources(max_batch_tokens, swap_layout); !st.ok()) {
                    return st;
                }
            }
        }

        if (auto st = arena_.initialize(hetero_plan_.arena_pages, hetero_plan_.arena_page_bytes,
                                        kv_block_bytes);
            !st.ok()) {
            return st;
        }
        const std::uint64_t arena_bytes = hetero_plan_.arena_bytes();
        const std::uint64_t pre_arena_allocated = allocated_vram_bytes_;
        d_arena_ = static_cast<std::uint8_t*>(alloc_device_bytes(arena_bytes));
        if (!d_arena_) {
            std::size_t free_b = 0, total_b = 0;
            (void)cudaMemGetInfo(&free_b, &total_b);
            std::ostringstream oss;
            oss << "Unified VRAM Arena allocation exceeds --vram-budget / safe_working_set_bytes"
                << " (arena=" << (arena_bytes / (1024ULL * 1024ULL)) << " MiB, allocated="
                << (pre_arena_allocated / (1024ULL * 1024ULL)) << " MiB, budget="
                << (vram_budget_bytes_ / (1024ULL * 1024ULL)) << " MiB, free="
                << (free_b / (1024ULL * 1024ULL)) << " MiB, total="
                << (total_b / (1024ULL * 1024ULL)) << " MiB, budget_exceeded="
                << ((pre_arena_allocated + arena_bytes > vram_budget_bytes_) ? 1 : 0) << ")";
            return core::Status::NotSupported(oss.str());
        }
        // KV slots are always written before they are read; skipping the full-arena
        // memset avoids gigabytes of unnecessary H2D-independent write traffic at load.
        arena_kv_slots_per_layer_ =
            tiered_kv_.active ? tiered_kv_.total_phys_slots : kv_plan_.num_blocks;
        arena_kv_handles_.assign(
            static_cast<std::size_t>(kv_layers()) * arena_kv_slots_per_layer_, -1);
        phys_blk_refcnt_.assign(arena_kv_slots_per_layer_, 0);
        slot_bound_highwater_.assign(max_seqs, 0U);
        slot_bound_blocks_.assign(
            static_cast<std::size_t>(max_seqs) * kv_plan_.max_blocks_per_seq, -1);
        if (hiradix_active_) {
            phys_to_slot_.assign(kv_plan_.num_blocks, -1);
            slot_to_phys_.assign(tiered_kv_.tier0_pool_slots, -1);
            phys_last_step_.assign(kv_plan_.num_blocks, 0ULL);
            hiradix_pinned_tmp_.assign(kv_plan_.num_blocks, 0U);
            hiradix_max_lb_tmp_.assign(max_seqs, -1);
            hiradix_pending_phys_.clear();
            hiradix_pending_slot_.clear();
            hiradix_pending_copy_.clear();
            hiradix_pending_phys_.reserve(kv_plan_.num_blocks);
            hiradix_pending_slot_.reserve(kv_plan_.num_blocks);
            hiradix_pending_copy_.reserve(kv_plan_.num_blocks);
        }

        if (tiered_kv_.active) {
            const std::size_t q_read_b =
                static_cast<std::size_t>(max_batch_tokens) * cfg_.num_attention_heads *
                cfg_.head_dim * sizeof(std::uint16_t);
            const std::size_t meta_offload_b =
                (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8)
                    ? (static_cast<std::size_t>(kv_layers()) *
                       tiered_kv_.mgr.page_meta_bytes_per_block())
                    : 0ULL;
            const std::size_t bounce_slot_mult =
                hiradix_active_
                    ? static_cast<std::size_t>(core::KvTierManager::kGlobalRestoreBatchBlocks)
                    : 1ULL;
            const std::size_t bounce_kv_b =
                bounce_slot_mult *
                static_cast<std::size_t>(std::max<std::uint32_t>(
                    kv_layers(), tiered_kv_.stage_slots_total)) *
                kv_block_bytes;
            h_kv_bounce_bytes_ = align_up(bounce_kv_b, 256ULL) + align_up(q_read_b, 256ULL) +
                                 align_up(meta_offload_b, 256ULL);
            if (cudaHostAlloc(&h_kv_bounce_pinned_, h_kv_bounce_bytes_, cudaHostAllocDefault) !=
                cudaSuccess) {
                return core::Status::InternalError(
                    "Failed to allocate CUDA pinned KV tier bounce buffer");
            }
            h_q_readback_offset_ = align_up(bounce_kv_b, 256ULL);
            h_meta_offload_offset_ = h_q_readback_offset_ + align_up(q_read_b, 256ULL);

            if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8) {
                const std::size_t scores_cap = kv_plan_.max_blocks_per_seq;
                const std::size_t scores_b = scores_cap * sizeof(float);
                d_meta_scores_ = static_cast<float*>(alloc_device_bytes(scores_b));
                if (d_meta_scores_ &&
                    cudaHostAlloc(&h_meta_scores_pinned_, scores_b, cudaHostAllocDefault) ==
                        cudaSuccess) {
                    h_meta_scores_cap_floats_ = scores_cap;
                    d_page_meta_stride_ = tiered_kv_.mgr.page_meta_bytes_per_block();
                    d_page_meta_total_uids_ = tiered_kv_.mgr.total_uids();
                    const std::size_t total_meta_b =
                        static_cast<std::size_t>(kv_layers()) *
                        d_page_meta_total_uids_ * d_page_meta_stride_;
                    if (total_meta_b > 0ULL) {
                        d_page_meta_ = static_cast<std::uint8_t*>(alloc_device_bytes(total_meta_b));
                        if (d_page_meta_) {
                            d_page_meta_bytes_ = total_meta_b;
                            cudaMemsetAsync(d_page_meta_, 0, total_meta_b, stream_);
                        }
                    }
                }
            }

            // Bind stage physical slots in Arena once at load so Mode A/B restore never OOMs.
            auto* off_ptr = reinterpret_cast<std::uint32_t*>(
                meta_host_ptr(meta_layout_.arena_kv_off256_off));
            for (std::uint32_t s = 0; s < tiered_kv_.stage_slots_total; ++s) {
                const std::int32_t phys = tiered_kv_.stage_phys_slots[s];
                for (std::uint32_t l = 0; l < kv_layers(); ++l) {
                    auto bres = arena_.alloc_kv_block();
                    if (!bres.ok()) {
                        return bres.status();
                    }
                    const std::size_t idx =
                        static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ +
                        static_cast<std::uint32_t>(phys);
                    arena_kv_handles_[idx] = static_cast<std::int32_t>(bres.value());
                    off_ptr[idx] =
                        static_cast<std::uint32_t>(arena_.kv_block_offset_bytes(bres.value()) >> 8);
                }
            }
            cudaMemcpyAsync(d_meta_ + meta_layout_.arena_kv_off256_off,
                            meta_host_ptr(meta_layout_.arena_kv_off256_off),
                            arena_kv_handles_.size() * sizeof(std::uint32_t),
                            cudaMemcpyHostToDevice, stream_);
        }

        if (hetero_offload_active_ && hetero_plan_.hot_expert_slots > 0) {
            const std::uint32_t total_exp = cfg_.num_hidden_layers * cfg_.num_experts;
            const std::uint32_t preload_n = std::min(hetero_plan_.hot_expert_slots, total_exp);
            for (std::uint32_t k = 0; k < preload_n; ++k) {
                bool hit = false;
                auto slot_res = arena_.acquire_expert_slot(static_cast<std::int32_t>(k), 0ULL, hit);
                if (!slot_res.ok()) {
                    return slot_res.status();
                }
                const std::uint32_t pid = slot_res.value();
                const std::uint8_t* src_blob =
                    host_cold_base_ + static_cast<std::size_t>(k) * expert_blob_layout_.total_bytes;
                if (auto st = staging_ring_.upload_host_span_chunked(
                        d_arena_ + arena_.page_offset_bytes(pid), src_blob,
                        expert_blob_layout_.total_bytes);
                    !st.ok()) {
                    return st;
                }
                arena_.set_promoting(pid, false);
                stats_.total_resident_weight_bytes += expert_blob_layout_.total_bytes;
            }
            if (auto st = staging_ring_.drain(); !st.ok()) {
                return st;
            }
        }

        return core::Status::Ok();
    }

    core::Status load_from_safetensors(const core::ModelConfig& cfg,
                                       const core::SafetensorsWeightLoader& loader,
                                       std::uint32_t max_batch_tokens) override {
        if (!device_ready_) {
            return core::Status::NotSupported(init_error_.empty() ? "CUDA unavailable" : init_error_);
        }
        if (auto st = core::validate_model_config(cfg); !st.ok()) {
            return st;
        }
        if (cudaSetDevice(static_cast<int>(opts_.device_index)) != cudaSuccess) {
            return core::Status::InternalError("cudaSetDevice failed");
        }

        reset_device_resources_only();
        active_loader_ = &loader;
        if (progress_cb_) progress_cb_(0);
        if (auto st = prepare_runtime(cfg, max_batch_tokens); !st.ok()) {
            return st;
        }
        const std::uint32_t max_seqs = std::max<std::uint32_t>(1U, opts_.max_seqs);

        // 2. Upload embeddings / tied lm_head and final norm via 64 MiB pinned staging ring.
        // A head stage owns no final norm / lm_head and a tail stage owns no
        // embedding table; skipping them here keeps the sliced VRAM footprint
        // strictly below the whole model instead of reserving foreign weights.
        if (loader.wants_embed()) {
            if (auto st = load_fp16_slice(loader, "model.embed_tokens.weight", handles_.embed_tokens);
                !st.ok()) {
                return st;
            }
        }
        if (loader.wants_lm_head()) {
            if (auto st = load_f32_slice("model.norm.weight", handles_.final_norm_w); !st.ok()) {
                return st;
            }
            if (loader.find_tensor("lm_head.weight") != nullptr) {
                // An explicit head always wins, even on a model flagged tied.
                if (auto st = load_fp16_slice(loader, "lm_head.weight", handles_.lm_head_w); !st.ok()) {
                    return st;
                }
            } else if (cfg.tie_word_embeddings) {
                if (!handles_.embed_tokens.ptr) {
                    return core::Status::NotFound("Tied lm_head needs model.embed_tokens.weight");
                }
                handles_.lm_head_w = handles_.embed_tokens;
            } else {
                return core::Status::NotFound(
                    "Untied model is missing lm_head.weight; refusing to alias embeddings");
            }
        }

        stats_.active_decode_weight_bytes =
            static_cast<std::uint64_t>(cfg.hidden_size) * sizeof(std::uint16_t) +
            handles_.final_norm_w.byte_size + handles_.lm_head_w.byte_size;
        if (progress_cb_) progress_cb_(5);

        const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
        const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        // 3. Upload layer weights with optional Q/K/V and Gate/Up row concatenation fusion.
        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            auto& lw = handles_.layers[l];

            if (auto st = load_f32_slice(lp + ".input_layernorm.weight", lw.input_layernorm_w);
                !st.ok()) {
                return st;
            }

            std::uint64_t b_qkv = 0;
            if (auto st = load_qkv_projections(lp, cfg.hidden_size, q_dim, kv_dim,
                                               cfg.use_qkv_bias, lw.q_proj, lw.k_proj, lw.v_proj,
                                               b_qkv);
                !st.ok()) {
                return st;
            }

            if (cfg.use_qk_norm) {
                if (auto st = load_f32_slice(lp + ".self_attn.q_norm.weight", lw.q_norm_w);
                    !st.ok()) {
                    return st;
                }
                if (auto st = load_f32_slice(lp + ".self_attn.k_norm.weight", lw.k_norm_w);
                    !st.ok()) {
                    return st;
                }
            }

            std::uint64_t b_o = 0;
            if (auto st = load_quant_linear(
                    lp + ".self_attn.o_proj", q_dim, cfg.hidden_size, false, lw.o_proj, b_o);
                !st.ok()) {
                return st;
            }
            if (auto st = load_f32_slice(
                    lp + ".post_attention_layernorm.weight", lw.post_attn_layernorm_w);
                !st.ok()) {
                return st;
            }

            stats_.active_decode_weight_bytes +=
                lw.input_layernorm_w.byte_size + lw.post_attn_layernorm_w.byte_size +
                lw.q_norm_w.byte_size + lw.k_norm_w.byte_size + b_qkv + b_o;

            if (cfg.arch == core::ModelArchKind::Dense) {
                std::uint64_t b_gu = 0;
                std::uint64_t b_d = 0;
                if (auto st = load_gate_up_projections(
                        lp + ".mlp", cfg.hidden_size, cfg.intermediate_size, lw.gate_proj,
                        lw.up_proj, b_gu);
                    !st.ok()) {
                    return st;
                }
                if (auto st = load_quant_linear(
                        lp + ".mlp.down_proj", cfg.intermediate_size, cfg.hidden_size, false,
                        lw.down_proj, b_d);
                    !st.ok()) {
                    return st;
                }
                stats_.active_decode_weight_bytes += b_gu + b_d;
            } else {
                if (auto st = load_f32_slice(lp + ".mlp.gate.weight", lw.moe_router_w); !st.ok()) {
                    return st;
                }
                stats_.active_decode_weight_bytes += lw.moe_router_w.byte_size;

                if (cfg.shared_expert_intermediate_size > 0) {
                    std::uint64_t sgu = 0;
                    std::uint64_t sd = 0;
                    const std::string sp = lp + ".mlp.shared_expert";
                    if (auto st = load_gate_up_projections(
                            sp, cfg.hidden_size, cfg.shared_expert_intermediate_size,
                            lw.shared_expert.gate_proj, lw.shared_expert.up_proj, sgu);
                        !st.ok()) {
                        return st;
                    }
                    if (auto st = load_quant_linear(
                            sp + ".down_proj", cfg.shared_expert_intermediate_size,
                            cfg.hidden_size, false, lw.shared_expert.down_proj, sd);
                        !st.ok()) {
                        return st;
                    }
                    stats_.active_decode_weight_bytes += sgu + sd;
                    if (loader.find_tensor(lp + ".mlp.shared_expert_gate.weight") != nullptr) {
                        if (auto st = load_f32_slice(lp + ".mlp.shared_expert_gate.weight",
                                                     lw.shared_expert_gate_w);
                            !st.ok()) {
                            return st;
                        }
                        stats_.active_decode_weight_bytes += lw.shared_expert_gate_w.byte_size;
                    }
                }
            }
            if (progress_cb_) {
                const std::uint32_t layers = std::max<std::uint32_t>(1U, cfg.num_hidden_layers);
                progress_cb_(5 + static_cast<int>(((l + 1U) * 90ULL) / layers));
            }
        }

        if (auto st = staging_ring_.drain(); !st.ok()) {
            return st;
        }

        if (auto st = finalize_runtime(cfg, max_seqs, max_batch_tokens); !st.ok()) {
            return st;
        }
        if (progress_cb_) progress_cb_(100);

        // Release upload staging temporary host scratch buffers, keep staging ring cleanly drained,
        // or free ring if no longer needed (keep ring alive only if streaming later; here all weights loaded).
        tmp_f16_.clear();
        tmp_f16_.shrink_to_fit();
        tmp_u8_.clear();
        tmp_u8_.shrink_to_fit();
        tmp_f32_.clear();
        tmp_f32_.shrink_to_fit();
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return core::Status::InternalError("CUDA init memset stream sync failed");
        }
        offload_info_.active = false;
        offload_info_.gpu_layers = cfg.num_hidden_layers;
        offload_info_.total_layers = cfg.num_hidden_layers;
        offload_info_.ram_weights_mb = 0.0;
        return core::Status::Ok();
    }

    core::Status load_from_gguf(const core::ModelConfig& cfg,
                                const core::GgufModelLoader& loader,
                                std::uint32_t max_batch_tokens) override {
        if (!device_ready_) {
            return core::Status::NotSupported(init_error_.empty() ? "CUDA unavailable" : init_error_);
        }
        if (auto st = core::validate_model_config(cfg); !st.ok()) return st;
        if (cudaSetDevice(static_cast<int>(opts_.device_index)) != cudaSuccess)
            return core::Status::InternalError("cudaSetDevice failed");

        reset_device_resources_only();
        active_loader_ = nullptr;
        active_gguf_loader_ = &loader;
        hybrid_gpu_layers_ = cfg.num_hidden_layers;
        hybrid_active_ = false;
        gguf_moe_ = cfg.arch == core::ModelArchKind::SparseMoE && cfg.num_experts > 0U;
        gguf_moe_hybrid_ = gguf_moe_ && opts_.gguf_moe_hybrid;
        if (opts_.gpu_layers >= 0 && !gguf_moe_hybrid_) {
            hybrid_gpu_layers_ = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(opts_.gpu_layers), cfg.num_hidden_layers);
            hybrid_active_ = hybrid_gpu_layers_ < cfg.num_hidden_layers;
        }
        if (hybrid_active_ && (!loader.loads_embed() || !loader.loads_lm_head())) {
            active_gguf_loader_ = nullptr;
            return core::Status::NotSupported(
                "Hybrid GGUF offload requires a full model with embeddings and LM head");
        }
        if (progress_cb_) progress_cb_(0);
        if (auto st = prepare_runtime(cfg, max_batch_tokens); !st.ok()) {
            active_gguf_loader_ = nullptr;
            return st;
        }
        if (gguf_moe_) {
            if (auto st = prepare_gguf_moe(cfg, loader); !st.ok()) {
                active_gguf_loader_ = nullptr;
                return st;
            }
        }
        if (hybrid_active_) {
            hybrid_ = std::make_unique<CudaGgufHybridWorker>();
            if (auto st = hybrid_->prepare(cfg, hybrid_gpu_layers_, max_batch_tokens,
                                           opts_.max_seqs, scratch_plan_.total_bytes,
                                           scratch_plan_, kv_plan_,
                                           opts_.cpu_threads_override);
                !st.ok()) {
                active_gguf_loader_ = nullptr;
                return st;
            }
        } else {
            allocate_gemm_staging(cfg);
        }
        if (hybrid_active_ && hybrid_gpu_layers_ > 0U) {
            allocate_gemm_staging(cfg);
        }
        std::size_t load_total_bytes = 0;
        for (const auto& t : loader.reader().tensors()) load_total_bytes += t.byte_size;
        if (load_total_bytes == 0) load_total_bytes = 1;
        std::size_t load_done_bytes = 0;
        int last_progress = -1;
        auto report_weight_progress = [&](std::size_t delta) {
            load_done_bytes += delta;
            if (!progress_cb_) return;
            const int pct = static_cast<int>(
                std::min<std::uint64_t>(100ULL, (load_done_bytes * 100ULL) / load_total_bytes));
            if (pct != last_progress) {
                last_progress = pct;
                progress_cb_(pct);
            }
        };

        auto layout = [](core::GgmlType t, std::uint32_t& elems, std::uint32_t& bytes) {
            elems = core::ggml_type_block_elems(t);
            bytes = core::ggml_type_block_bytes(t);
            return elems != 0 && bytes != 0;
        };

        auto load_raw = [&](const std::string& name, std::uint32_t cols, core::GgmlType& type,
                            std::uint32_t& block_elems, std::uint32_t& block_bytes,
                            std::size_t& row_stride, void*& d_ptr) -> core::Status {
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) return res.status();
            if (info.n_dims != 2 || info.dims[0] != cols) {
                return core::Status::InvalidArgument("GGUF tensor shape mismatch: " + name);
            }
            if (!layout(info.type, block_elems, block_bytes)) {
                return core::Status::NotSupported(std::string("Unsupported GGUF type ") +
                                                  core::ggml_type_name(info.type));
            }
            row_stride = core::gguf_row_bytes(info.type, cols);
            if (row_stride == 0) return core::Status::InvalidArgument("GGUF row alignment");
            type = info.type;
            d_ptr = alloc_device_bytes(static_cast<std::size_t>(info.byte_size));
            if (!d_ptr) return core::Status::NotSupported("GGUF weight exceeds VRAM budget: " + name);
            if (auto st = staging_ring_.upload_host_span_chunked(
                    d_ptr, res.value(), static_cast<std::size_t>(info.byte_size));
                !st.ok()) {
                return st;
            }
            stats_.total_resident_weight_bytes += info.byte_size;
            report_weight_progress(static_cast<std::size_t>(info.byte_size));
            return core::Status::Ok();
        };

        auto load_f32 = [&](const std::string& name, core::DeviceSlice& out) -> core::Status {
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) return res.status();
            if (core::ggml_type_is_quantized(info.type))
                return core::Status::InvalidArgument("Expected dense GGUF tensor: " + name);
            const std::size_t elems = static_cast<std::size_t>(info.element_count);
            std::vector<float> host(elems);
            if (!core::dequantize_row(info.type, res.value(), host.data(), elems))
                return core::Status::InvalidArgument("Cannot convert GGUF tensor: " + name);
            void* d = alloc_device_bytes(elems * sizeof(float));
            if (!d) return core::Status::NotSupported("GGUF float slice exceeds VRAM budget");
            if (cudaMemcpyAsync(d, host.data(), elems * sizeof(float), cudaMemcpyHostToDevice,
                                stream_) != cudaSuccess) {
                return core::Status::InternalError("GGUF float upload failed");
            }
            out.ptr = d;
            out.byte_size = elems * sizeof(float);
            stats_.total_resident_weight_bytes += out.byte_size;
            report_weight_progress(out.byte_size);
            return core::Status::Ok();
        };

        auto load_linear = [&](const std::string& prefix, std::uint32_t in_f,
                               std::uint32_t out_f, bool opt_bias,
                               core::QuantLinearHandle& handle,
                               std::uint64_t& out_bytes) -> core::Status {
            auto w = std::make_unique<CudaGgufLinearWeight>();
            if (auto st = load_raw(prefix + ".weight", in_f, w->type, w->block_elems,
                                   w->block_bytes, w->row_stride_bytes, w->d_w); !st.ok()) {
                return st;
            }
            w->in_features = in_f;
            w->out_features = out_f;
            out_bytes = static_cast<std::uint64_t>(w->row_stride_bytes) * out_f;
            if (opt_bias && loader.find_tensor(prefix + ".bias") != nullptr) {
                core::GgufTensorInfo bi;
                auto bres = loader.tensor_view(prefix + ".bias", &bi);
                if (!bres.ok()) return bres.status();
                std::vector<float> host(static_cast<std::size_t>(bi.element_count));
                if (!core::dequantize_row(bi.type, bres.value(), host.data(), host.size()))
                    return core::Status::InvalidArgument("Cannot convert GGUF bias");
                if (host.size() != out_f) return core::Status::InvalidArgument("GGUF bias size");
                w->d_bias = static_cast<float*>(alloc_device_bytes(host.size() * sizeof(float)));
                if (!w->d_bias) return core::Status::NotSupported("GGUF bias exceeds VRAM budget");
                if (cudaMemcpyAsync(w->d_bias, host.data(), host.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                    return core::Status::InternalError("GGUF bias upload failed");
                w->has_bias = true;
                out_bytes += host.size() * sizeof(float);
                report_weight_progress(host.size() * sizeof(float));
            }
            handle.impl = w.get();
            handle.in_features = in_f;
            handle.out_features = out_f;
            handle.has_bias = w->has_bias;
            handle.layout = core::QuantLinearLayout::GgufBlocks;
            gguf_linear_weights_.push_back(std::move(w));
            return core::Status::Ok();
        };

        auto load_tensor = [&](const std::string& name, std::uint32_t cols,
                               std::unique_ptr<CudaGgufTensor>& out) -> core::Status {
            auto t = std::make_unique<CudaGgufTensor>();
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) return res.status();
            if (info.n_dims != 2 || info.dims[0] != cols)
                return core::Status::InvalidArgument("GGUF tensor shape mismatch: " + name);
            if (!layout(info.type, t->block_elems, t->block_bytes))
                return core::Status::NotSupported("Unsupported GGUF embedding type");
            t->type = info.type;
            t->rows = static_cast<std::uint32_t>(info.dims[1]);
            t->cols = cols;
            t->row_stride_bytes = core::gguf_row_bytes(info.type, cols);
            if (t->row_stride_bytes == 0) return core::Status::InvalidArgument("GGUF embed row");
            t->d_data = alloc_device_bytes(static_cast<std::size_t>(info.byte_size));
            if (!t->d_data) return core::Status::NotSupported("GGUF embedding exceeds VRAM budget");
            if (auto st = staging_ring_.upload_host_span_chunked(
                    t->d_data, res.value(), static_cast<std::size_t>(info.byte_size));
                !st.ok()) {
                return st;
            }
            stats_.total_resident_weight_bytes += info.byte_size;
            report_weight_progress(static_cast<std::size_t>(info.byte_size));
            out = std::move(t);
            return core::Status::Ok();
        };

        if (loader.loads_embed()) {
            if (hybrid_active_ && hybrid_gpu_layers_ == 0U) {
                if (auto st = hybrid_->load_embed(cfg, loader, handles_.embed_tokens); !st.ok())
                    return st;
            } else {
                if (auto st =
                        load_tensor("model.embed_tokens.weight", cfg.hidden_size, gguf_embed_);
                    !st.ok()) return st;
                if (gguf_embed_->rows != cfg.vocab_size)
                    return core::Status::InvalidArgument("GGUF embedding vocab mismatch");
                handles_.embed_tokens.ptr = gguf_embed_->d_data;
                handles_.embed_tokens.byte_size =
                    static_cast<std::size_t>(gguf_embed_->row_stride_bytes) * gguf_embed_->rows;
            }
        }
        if (loader.loads_lm_head()) {
            if (hybrid_active_ && !hybrid_gpu_head_) {
                std::uint64_t head_bytes = 0;
                if (auto st = hybrid_->load_head(cfg, loader, handles_, head_bytes); !st.ok())
                    return st;
                stats_.total_resident_weight_bytes += head_bytes;
                stats_.active_decode_weight_bytes += head_bytes;
                report_weight_progress(static_cast<std::size_t>(head_bytes));
            } else {
                if (auto st = load_f32("model.norm.weight", handles_.final_norm_w); !st.ok())
                    return st;
                if (loader.find_tensor("lm_head.weight") != nullptr) {
                    auto w = std::make_unique<CudaGgufLinearWeight>();
                    if (auto st = load_raw("lm_head.weight", cfg.hidden_size, w->type,
                                           w->block_elems, w->block_bytes, w->row_stride_bytes,
                                           w->d_w); !st.ok()) return st;
                    w->in_features = cfg.hidden_size;
                    w->out_features = cfg.vocab_size;
                    handles_.lm_head_w.ptr = w->d_w;
                    handles_.lm_head_w.byte_size =
                        static_cast<std::size_t>(w->row_stride_bytes) * w->out_features;
                    gguf_lm_head_ = std::move(w);
                } else if (cfg.tie_word_embeddings) {
                    if (!gguf_embed_)
                        return core::Status::NotFound("Tied lm_head needs embedding");
                    auto w = std::make_unique<CudaGgufLinearWeight>();
                    w->type = gguf_embed_->type;
                    w->in_features = cfg.hidden_size;
                    w->out_features = cfg.vocab_size;
                    w->block_elems = gguf_embed_->block_elems;
                    w->block_bytes = gguf_embed_->block_bytes;
                    w->row_stride_bytes = gguf_embed_->row_stride_bytes;
                    w->d_w = gguf_embed_->d_data;
                    handles_.lm_head_w.ptr = w->d_w;
                    handles_.lm_head_w.byte_size = handles_.embed_tokens.byte_size;
                    gguf_lm_head_ = std::move(w);
                } else {
                    return core::Status::NotFound("Untied GGUF is missing output.weight");
                }
                stats_.active_decode_weight_bytes =
                    static_cast<std::uint64_t>(cfg.hidden_size) * sizeof(std::uint16_t) +
                    handles_.final_norm_w.byte_size + handles_.lm_head_w.byte_size;
            }
        }

        const std::uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
        const std::uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            auto& lw = handles_.layers[l];
            if (hybrid_active_ && l >= hybrid_gpu_layers_) {
                std::uint64_t host_bytes = 0;
                if (auto st = hybrid_->load_layer(l, cfg, loader, lw, host_bytes); !st.ok())
                    return st;
                stats_.total_resident_weight_bytes += host_bytes;
                stats_.active_decode_weight_bytes += host_bytes;
                report_weight_progress(static_cast<std::size_t>(host_bytes));
                continue;
            }
            std::uint64_t b_q = 0, b_k = 0, b_v = 0, b_o = 0;
            if (auto st = load_f32(lp + ".input_layernorm.weight", lw.input_layernorm_w);
                !st.ok()) return st;
            if (auto st = load_linear(lp + ".self_attn.q_proj", cfg.hidden_size, q_dim,
                                      cfg.use_qkv_bias, lw.q_proj, b_q); !st.ok()) return st;
            if (auto st = load_linear(lp + ".self_attn.k_proj", cfg.hidden_size, kv_dim,
                                      cfg.use_qkv_bias, lw.k_proj, b_k); !st.ok()) return st;
            if (auto st = load_linear(lp + ".self_attn.v_proj", cfg.hidden_size, kv_dim,
                                      cfg.use_qkv_bias, lw.v_proj, b_v); !st.ok()) return st;
            if (cfg.use_qk_norm) {
                if (auto st = load_f32(lp + ".self_attn.q_norm.weight", lw.q_norm_w); !st.ok()) return st;
                if (auto st = load_f32(lp + ".self_attn.k_norm.weight", lw.k_norm_w); !st.ok()) return st;
            }
            if (auto st = load_linear(lp + ".self_attn.o_proj", q_dim, cfg.hidden_size,
                                      false, lw.o_proj, b_o); !st.ok()) return st;
            if (auto st = load_f32(lp + ".post_attention_layernorm.weight",
                                   lw.post_attn_layernorm_w); !st.ok()) return st;
            stats_.active_decode_weight_bytes += lw.input_layernorm_w.byte_size +
                lw.post_attn_layernorm_w.byte_size + lw.q_norm_w.byte_size +
                lw.k_norm_w.byte_size + b_q + b_k + b_v + b_o;
            if (cfg.arch == core::ModelArchKind::Dense) {
                std::uint64_t b_g = 0, b_u = 0, b_d = 0;
                if (auto st = load_linear(lp + ".mlp.gate_proj", cfg.hidden_size,
                                          cfg.intermediate_size, false, lw.gate_proj, b_g); !st.ok()) return st;
                if (auto st = load_linear(lp + ".mlp.up_proj", cfg.hidden_size,
                                          cfg.intermediate_size, false, lw.up_proj, b_u); !st.ok()) return st;
                if (auto st = load_linear(lp + ".mlp.down_proj", cfg.intermediate_size,
                                          cfg.hidden_size, false, lw.down_proj, b_d); !st.ok()) return st;
                stats_.active_decode_weight_bytes += b_g + b_u + b_d;
            } else {
                if (auto st = load_f32(lp + ".mlp.gate.weight", lw.moe_router_w); !st.ok()) return st;
                if (gguf_moe_hybrid_) {
                    auto& meta = *gguf_moe_layers_[l];
                    lw.experts.resize(1U);
                    lw.experts[0].gate_proj.impl = &meta;
                    lw.experts[0].gate_proj.layout = core::QuantLinearLayout::GgufBlocks;
                    lw.experts[0].gate_proj.in_features = cfg.hidden_size;
                    lw.experts[0].gate_proj.out_features = cfg.moe_intermediate_size;
                    lw.experts[0].up_proj.impl = &meta;
                    lw.experts[0].up_proj.layout = core::QuantLinearLayout::GgufBlocks;
                    lw.experts[0].down_proj.impl = &meta;
                    lw.experts[0].down_proj.layout = core::QuantLinearLayout::GgufBlocks;
                    stats_.active_decode_weight_bytes +=
                        static_cast<std::uint64_t>(
                            meta.gate.slice_bytes + meta.up.slice_bytes + meta.down.slice_bytes) *
                        cfg.num_experts_per_tok;
                } else {
                    // Full-GPU MoE: upload each packed 3-D expert tensor once and hand
                    // out per-expert device views.  Per-expert cudaMalloc used to issue
                    // thousands of tiny allocations whose driver rounding could exhaust
                    // a 24 GB card even when the checkpoint itself fit.
                    auto& meta = *gguf_moe_layers_[l];
                    lw.experts.resize(cfg.num_experts);
                    auto upload_proj = [&](const GgufMoeProjMeta& p, int which) -> core::Status {
                        const std::size_t total =
                            p.slice_bytes * static_cast<std::size_t>(cfg.num_experts);
                        void* d = alloc_device_bytes(total);
                        if (!d) {
                            return core::Status::NotSupported(
                                "GGUF MoE packed expert tensor exceeds VRAM budget");
                        }
                        if (auto st = staging_ring_.upload_host_span_chunked(
                                d, p.host_base, total);
                            !st.ok()) {
                            return st;
                        }
                        stats_.total_resident_weight_bytes += total;
                        report_weight_progress(total);
                        for (std::uint32_t e = 0; e < cfg.num_experts; ++e) {
                            auto w = std::make_unique<CudaGgufLinearWeight>();
                            w->type = p.type;
                            w->in_features = p.in_features;
                            w->out_features = p.out_features;
                            w->block_elems = p.block_elems;
                            w->block_bytes = p.block_bytes;
                            w->row_stride_bytes = p.row_stride_bytes;
                            w->d_w = static_cast<std::uint8_t*>(d) +
                                     static_cast<std::size_t>(e) * p.slice_bytes;
                            core::QuantLinearHandle& h =
                                which == 0   ? lw.experts[e].gate_proj
                                : which == 1 ? lw.experts[e].up_proj
                                             : lw.experts[e].down_proj;
                            h.impl = w.get();
                            h.in_features = p.in_features;
                            h.out_features = p.out_features;
                            h.has_bias = false;
                            h.layout = core::QuantLinearLayout::GgufBlocks;
                            gguf_linear_weights_.push_back(std::move(w));
                        }
                        return core::Status::Ok();
                    };
                    if (auto st = upload_proj(meta.gate, 0); !st.ok()) return st;
                    if (auto st = upload_proj(meta.up, 1); !st.ok()) return st;
                    if (auto st = upload_proj(meta.down, 2); !st.ok()) return st;
                    const std::uint64_t per_expert =
                        static_cast<std::uint64_t>(meta.gate.slice_bytes) +
                        static_cast<std::uint64_t>(meta.up.slice_bytes) +
                        static_cast<std::uint64_t>(meta.down.slice_bytes);
                    stats_.active_decode_weight_bytes += per_expert * cfg.num_experts_per_tok;
                }
                if (cfg.shared_expert_intermediate_size > 0) {
                    const std::string sp = lp + ".mlp.shared_expert";
                    std::uint64_t sg = 0, su = 0, sd = 0;
                    if (auto st = load_linear(sp + ".gate_proj", cfg.hidden_size,
                                              cfg.shared_expert_intermediate_size, false,
                                              lw.shared_expert.gate_proj, sg); !st.ok()) return st;
                    if (auto st = load_linear(sp + ".up_proj", cfg.hidden_size,
                                              cfg.shared_expert_intermediate_size, false,
                                              lw.shared_expert.up_proj, su); !st.ok()) return st;
                    if (auto st = load_linear(sp + ".down_proj",
                                              cfg.shared_expert_intermediate_size,
                                              cfg.hidden_size, false,
                                              lw.shared_expert.down_proj, sd); !st.ok()) return st;
                    stats_.active_decode_weight_bytes += sg + su + sd;
                    if (loader.find_tensor(lp + ".mlp.shared_expert_gate.weight") != nullptr) {
                        if (auto st = load_f32(lp + ".mlp.shared_expert_gate.weight",
                                               lw.shared_expert_gate_w); !st.ok()) return st;
                        stats_.active_decode_weight_bytes += lw.shared_expert_gate_w.byte_size;
                    }
                }
            }
        }
        const std::uint32_t max_seqs = std::max<std::uint32_t>(1U, opts_.max_seqs);
        if (auto st = staging_ring_.drain(); !st.ok()) {
            active_gguf_loader_ = nullptr;
            return st;
        }
        if (auto st = finalize_runtime(cfg, max_seqs, max_batch_tokens); !st.ok()) {
            active_gguf_loader_ = nullptr;
            return st;
        }
        if (progress_cb_) progress_cb_(100);
        if (cudaStreamSynchronize(stream_) != cudaSuccess)
            return core::Status::InternalError("CUDA GGUF upload sync failed");
        offload_info_.active = hybrid_active_ && hybrid_gpu_layers_ > 0U;
        offload_info_.gpu_layers = hybrid_active_ ? hybrid_gpu_layers_ : cfg.num_hidden_layers;
        offload_info_.total_layers = cfg.num_hidden_layers;
        offload_info_.ram_weights_mb = hybrid_ ? hybrid_->ram_weights_mb() : 0.0;
        active_gguf_loader_ = nullptr;
        return core::Status::Ok();
    }

    const core::ModelWeightHandles& model_weights() const noexcept override { return handles_; }
    WeightMemoryStats weight_stats() const noexcept override { return stats_; }

    core::Status copy_last_step_logits(float* dst, std::size_t num_floats) const override {
        if (hybrid_active_ && !hybrid_gpu_head_phase_) {
            if (!dst || !hybrid_last_logits_host_ || num_floats == 0 ||
                hybrid_last_logits_floats_ < num_floats) {
                return core::Status::InvalidArgument(
                    "No valid hybrid logits snapshot available");
            }
            std::memcpy(dst, hybrid_last_logits_host_, num_floats * sizeof(float));
            return core::Status::Ok();
        }
        if (!dst || !d_scratch_ || num_floats == 0 ||
            last_lm_logits_floats_ < num_floats ||
            last_lm_logits_off_ + num_floats * sizeof(float) > d_scratch_bytes_) {
            return core::Status::InvalidArgument("No valid CUDA logits snapshot available");
        }
        if (cudaMemcpy(dst, d_scratch_ + last_lm_logits_off_, num_floats * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            return core::Status::InternalError("cudaMemcpy D2H logits snapshot failed");
        }
        return core::Status::Ok();
    }

    // -------------------------------------------------------------------------
    // IKernelExecutor Step Pipeline (Pinned Metadata + Fused Linear + Bucketed CUDA Graph)
    // -------------------------------------------------------------------------
    core::Status embedding_lookup(const core::DeviceSlice& embed_table,
                                  const std::int32_t* token_ids,
                                  void* out_hidden,
                                  std::uint32_t num_tokens,
                                  std::uint32_t hidden_size) override {
        if (!device_ready_) {
            return core::Status::NotSupported("CudaExecutionSession not initialized");
        }
        if (num_tokens == 0 || num_tokens > scratch_plan_.max_tokens) {
            return core::Status::InvalidArgument("num_tokens exceeds CUDA scratchpad capacity");
        }
        if (hybrid_active_ && hybrid_gpu_layers_ == 0U) {
            abort_active_step();
            host_scratch_base_ = static_cast<const std::uint8_t*>(out_hidden);
            step_active_ = true;
            ++hetero_step_id_;
            if (tiered_kv_.active) ++tiered_kv_.step_id;
            step_num_tokens_ = num_tokens;
            cur_layer_idx_ = 0;
            pending_embed_residual_mirror_ = false;
            kv_meta_copied_this_step_ = false;
            pending_fuse_.reset();
            if (auto st = hybrid_->cpu_embed(token_ids, num_tokens, hidden_size); !st.ok()) {
                return abort_with(st);
            }
            hybrid_cpu_phase_ = true;
            hybrid_final_stage_ = false;
            hybrid_cur_layer_ = 0;
            return core::Status::Ok();
        }
        if (!d_scratch_) {
            return core::Status::NotSupported("CudaExecutionSession not initialized");
        }
        if (!embed_table.ptr) {
            return core::Status::InvalidArgument("Null embed_tokens DeviceSlice");
        }

        abort_active_step();
        host_scratch_base_ = static_cast<const std::uint8_t*>(out_hidden);
        step_active_ = true;
        ++hetero_step_id_;
        if (tiered_kv_.active) {
            ++tiered_kv_.step_id;
        }
        step_num_tokens_ = num_tokens;
        pending_embed_residual_mirror_ = true;
        cur_layer_idx_ = 0;
        xq_valid_ = false;
        kv_meta_copied_this_step_ = false;
        if (hybrid_active_) {
            hybrid_cpu_phase_ = false;
            hybrid_final_stage_ = false;
            hybrid_gpu_head_phase_ = false;
            hybrid_cur_layer_ = hybrid_gpu_layers_;
        }
        if (!host_kv_latched_) {
            // Will be latched by ensure_arena_kv_for_step on layer 0.
        }
        pending_fuse_.reset();

        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t);
        std::memcpy(meta_host_ptr(meta_layout_.token_ids_off), token_ids, bytes);

        if (graph_debug_enabled())
            std::fprintf(stderr, "[gdbg] embed tok=%u hint=%u\n", num_tokens, decode_hint_tokens_);
        const bool graph_bucket = decode_hint_tokens_ == num_tokens &&
                                  !tiered_kv_.active && !partial_stage_ &&
                                  !hybrid_active_ && !gguf_moe_ &&
                                  hetero_plan_.full_gpu_resident &&
                                  opts_.enable_cuda_graphs && is_decode_bucket(num_tokens);
        step_decode_shape_ = graph_bucket;
        decode_hint_tokens_ = 0;
        if (graph_debug_enabled()) {
            std::fprintf(stderr,
                         "[gdbg] body tok=%u bucket=%d graph_bucket=%d\n",
                         num_tokens, static_cast<int>(is_decode_bucket(num_tokens)),
                         static_cast<int>(graph_bucket));
        }
        if (graph_bucket && graph_body_[num_tokens] != nullptr) {
            replaying_body_ = true;
            body_bucket_ = num_tokens;
            return core::Status::Ok();
        }
        if (graph_bucket) {
            const cudaError_t bb = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
            if (bb == cudaSuccess) {
                capturing_body_ = true;
                body_bucket_ = num_tokens;
            } else {
                if (graph_debug_enabled())
                    std::fprintf(stderr, "[gdbg] body BeginCapture failed: %s\n",
                                 cudaGetErrorString(bb));
                (void)cudaGetLastError();
            }
        }

        cudaMemcpyAsync(d_meta_ + meta_layout_.token_ids_off,
                        meta_host_ptr(meta_layout_.token_ids_off), bytes,
                        cudaMemcpyHostToDevice, stream_);
        if (gguf_embed_ && embed_table.ptr == gguf_embed_->d_data) {
            cuda_kernels::CudaGgufEmbedParams p{num_tokens, hidden_size, cfg_.vocab_size,
                static_cast<std::uint32_t>(gguf_embed_->type),
                static_cast<std::uint32_t>(gguf_embed_->row_stride_bytes),
                gguf_embed_->block_elems, gguf_embed_->block_bytes, 0};
            cuda_kernels::launch_embed_gguf(
                gguf_embed_->d_data,
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.token_ids_off),
                d_scratch_, p, stream_);
        } else {
            cuda_kernels::launch_embed_tokens_f16(
                embed_table.ptr,
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.token_ids_off),
                d_scratch_, num_tokens, hidden_size, cfg_.vocab_size, stream_);
        }
        return core::Status::Ok();
    }


    core::Status export_residual_f16(const void* residual_ptr, void* dst_host,
                                     std::uint32_t num_tokens,
                                     std::uint32_t hidden_size) override {
        std::size_t off = 0;
        if (!dst_host || !resolve_scratch_offset(residual_ptr, off)) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA split export args"));
        }
        // Partial-stage runs bypass graph capture; a full stream sync here is the
        // only ordering guarantee we need before handing rows to the host.
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return abort_with(core::Status::InternalError("CUDA split export sync failed"));
        }
        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * hidden_size *
                                  sizeof(std::uint16_t);
        const cudaError_t copied = cudaMemcpy(dst_host, d_scratch_ + off, bytes,
                                              cudaMemcpyDeviceToHost);
        if (copied != cudaSuccess) {
            return abort_with(core::Status::InternalError(
                std::string("CUDA split export copy failed: ") + cudaGetErrorString(copied)));
        }
        return core::Status::Ok();
    }

    core::Status import_residual_f16(const void* src_host, void* hidden_ptr, void* residual_ptr,
                                     std::uint32_t num_tokens,
                                     std::uint32_t hidden_size) override {
        std::size_t h_off = 0;
        std::size_t r_off = 0;
        if (!src_host || !resolve_scratch_offset(hidden_ptr, h_off) ||
            !resolve_scratch_offset(residual_ptr, r_off)) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA split import args"));
        }
        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * hidden_size *
                                  sizeof(std::uint16_t);
        // Both entry points receive the same rows so layer 0's pre-attention norm and
        // its residual add start from the embedding-equivalent state exactly once.
        for (std::size_t off : {h_off, r_off}) {
            const cudaError_t st = cudaMemcpyAsync(d_scratch_ + off, src_host, bytes,
                                                   cudaMemcpyHostToDevice, stream_);
            if (st != cudaSuccess) {
                return abort_with(core::Status::InternalError(
                    std::string("CUDA split import copy failed: ") + cudaGetErrorString(st)));
            }
        }
        return core::Status::Ok();
    }

    bool supports_int8_codec() const noexcept override { return true; }

    void set_partial_stage(bool partial) noexcept override { partial_stage_ = partial; }

    core::Status export_residual_int8(const void* residual_ptr, void* dst_wire,
                                      std::uint32_t num_tokens,
                                      std::uint32_t hidden_size) override {
        std::size_t off = 0;
        if (!dst_wire || num_tokens == 0U || hidden_size == 0U ||
            num_tokens > scratch_plan_.max_tokens ||
            !resolve_scratch_offset(residual_ptr, off) || !d_int8_wire_) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA INT8 split export args"));
        }
        // Partial stages bypass graph capture; one full sync is all we need before
        // the quantize kernel reads the finished residual rows.
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return abort_with(core::Status::InternalError("CUDA INT8 export sync failed"));
        }
        cuda_kernels::launch_quantize_int8_per_token(d_scratch_ + off, d_int8_wire_, num_tokens,
                                                     hidden_size, stream_);
        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * (hidden_size + 2U);
        // The quantize kernel runs on stream_; the copy must observe it, so keep
        // both on the same stream and drain before returning the host buffer.
        if (cudaMemcpyAsync(dst_wire, d_int8_wire_, bytes, cudaMemcpyDeviceToHost, stream_) !=
                cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess) {
            return abort_with(core::Status::InternalError("CUDA INT8 export copy failed"));
        }
        return core::Status::Ok();
    }

    core::Status import_residual_int8(const void* src_wire, void* hidden_ptr,
                                      void* residual_ptr, std::uint32_t num_tokens,
                                      std::uint32_t hidden_size) override {
        std::size_t h_off = 0;
        std::size_t r_off = 0;
        if (!src_wire || num_tokens == 0U || hidden_size == 0U ||
            num_tokens > scratch_plan_.max_tokens || !d_int8_wire_ ||
            !resolve_scratch_offset(hidden_ptr, h_off) ||
            !resolve_scratch_offset(residual_ptr, r_off)) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA INT8 split import args"));
        }
        const std::size_t bytes = static_cast<std::size_t>(num_tokens) * (hidden_size + 2U);
        const cudaError_t st = cudaMemcpyAsync(d_int8_wire_, src_wire, bytes,
                                               cudaMemcpyHostToDevice, stream_);
        if (st != cudaSuccess) {
            return abort_with(core::Status::InternalError(
                std::string("CUDA INT8 import copy failed: ") + cudaGetErrorString(st)));
        }
        cuda_kernels::launch_dequantize_int8_per_token(d_int8_wire_, d_scratch_ + h_off,
                                                       d_scratch_ + r_off, num_tokens,
                                                       hidden_size, stream_);
        return core::Status::Ok();
    }

    core::Status rmsnorm_residual(const void* x_ptr,
                                    void* residual_io_ptr,
                                    const core::DeviceSlice& weight,
                                    void* out_ptr,
                                    float eps,
                                    std::uint32_t rows,
                                    std::uint32_t hidden_size) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone rmsnorm outside MvpEngine::step");
        }
        if (hybrid_active_) {
            if (!hybrid_cpu_phase_ &&
                cur_layer_idx_ == hybrid_gpu_layers_ && residual_io_ptr == nullptr) {
                const std::size_t bytes =
                    static_cast<std::size_t>(rows) * hidden_size * sizeof(std::uint16_t);
                if (!h_hybrid_bridge_ || bytes > h_hybrid_bridge_bytes_ || !d_scratch_) {
                    return abort_with(core::Status::InternalError(
                        "Hybrid activation bridge buffer unavailable"));
                }
                if (cudaStreamSynchronize(stream_) != cudaSuccess ||
                    cudaMemcpy(h_hybrid_bridge_, d_scratch_ + scratch_plan_.residual, bytes,
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                    return abort_with(core::Status::InternalError(
                        "Hybrid GPU->CPU residual bridge copy failed"));
                }
                if (auto st = hybrid_->load_residual_f16(
                        static_cast<const std::uint16_t*>(h_hybrid_bridge_), rows, hidden_size);
                    !st.ok()) {
                    return abort_with(st);
                }
                hybrid_cpu_phase_ = true;
                hybrid_final_stage_ = false;
                hybrid_cur_layer_ = hybrid_gpu_layers_;
            }
            if (hybrid_cpu_phase_) {
                if (!weight.ptr) {
                    return abort_with(core::Status::InvalidArgument(
                        "Null hybrid RMSNorm weight"));
                }
                if (hybrid_final_stage_ && hybrid_gpu_head_) {
                    const std::size_t bytes =
                        static_cast<std::size_t>(rows) * hidden_size * sizeof(std::uint16_t);
                    if (!h_hybrid_bridge_ || bytes > h_hybrid_bridge_bytes_ || !d_scratch_) {
                        return abort_with(core::Status::InternalError(
                            "Hybrid GPU head bridge buffer unavailable"));
                    }
                    if (auto st = hybrid_->export_last_hidden_f16(
                            static_cast<std::uint16_t*>(h_hybrid_bridge_), rows, hidden_size);
                        !st.ok()) {
                        return abort_with(st);
                    }
                    const std::size_t lh_off = scratch_plan_.last_hidden;
                    std::size_t out_off = 0;
                    if (!resolve_scratch_offset(out_ptr, out_off)) {
                        return abort_with(core::Status::InvalidArgument(
                            "Out-of-bounds hybrid final norm out_ptr"));
                    }
                    cudaMemcpyAsync(d_scratch_ + lh_off, h_hybrid_bridge_, bytes,
                                    cudaMemcpyHostToDevice, stream_);
                    cuda_kernels::launch_rmsnorm_residual_f16(
                        d_scratch_ + lh_off, d_scratch_ + lh_off,
                        static_cast<const float*>(weight.ptr), d_scratch_ + out_off, rows,
                        hidden_size, eps, 0U, stream_);
                    hybrid_gpu_head_phase_ = true;
                    return core::Status::Ok();
                }
                const auto* w = static_cast<const float*>(weight.ptr);
                core::Status st = core::Status::Ok();
                if (hybrid_final_stage_) {
                    st = hybrid_->cpu_rmsnorm_final(rows, hidden_size, w, eps);
                } else if (residual_io_ptr != nullptr) {
                    st = hybrid_->cpu_rmsnorm_post(rows, hidden_size, w, eps);
                } else {
                    st = hybrid_->cpu_rmsnorm_input(rows, hidden_size, w, eps);
                }
                return st.ok() ? st : abort_with(st);
            }
        }
        if (replaying_body_ || replaying_head_) {
            return core::Status::Ok();
        }
        xq_valid_ = false;
        flush_pending_fuse();

        std::size_t out_off = 0;
        if (!resolve_scratch_offset(out_ptr, out_off) || !weight.ptr) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA rmsnorm arguments"));
        }
        std::size_t x_off = 0;
        std::size_t res_off = 0;
        std::uint32_t mode = 0U;
        if (residual_io_ptr != nullptr) {
            if (!resolve_scratch_offset(x_ptr, x_off) ||
                !resolve_scratch_offset(residual_io_ptr, res_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds rmsnorm pointers"));
            }
            mode = 1U;
        } else if (pending_embed_residual_mirror_) {
            if (!resolve_scratch_offset(x_ptr, res_off)) {
                return abort_with(core::Status::InvalidArgument("Invalid residual target ptr"));
            }
            x_off = 0;
            mode = 2U;
            pending_embed_residual_mirror_ = false;
        } else {
            if (!resolve_scratch_offset(x_ptr, x_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds rmsnorm x_ptr"));
            }
            res_off = x_off;
            mode = 0U;
        }

        cuda_kernels::launch_rmsnorm_residual_f16(
            d_scratch_ + x_off, d_scratch_ + res_off, static_cast<const float*>(weight.ptr),
            d_scratch_ + out_off, rows, hidden_size, eps, mode, stream_);
        return core::Status::Ok();
    }

    core::Status linear_quant(const void* x_ptr,
                              const core::QuantLinearHandle& weight,
                              void* out_ptr,
                              std::uint32_t batch_rows) override {
        if (hybrid_ && hybrid_->owns_linear(weight.impl)) {
            if (!hybrid_cpu_phase_) {
                return abort_with(core::Status::InvalidArgument(
                    "Hybrid CPU linear invoked before GPU->CPU layer transition"));
            }
            const auto* entry = hybrid_->find_linear(weight.impl);
            if (!entry) {
                return abort_with(core::Status::InvalidArgument("Unknown hybrid linear weight"));
            }
            (void)x_ptr;
            (void)out_ptr;
            if (auto st = hybrid_->cpu_linear(*entry, batch_rows); !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        if (weight.layout == core::QuantLinearLayout::GgufBlocks) {
            const auto* gw = static_cast<const CudaGgufLinearWeight*>(weight.impl);
            if (!gw || !gw->d_w) {
                return abort_with(core::Status::InvalidArgument("Null CudaGgufLinearWeight handle"));
            }
            cuda_kernels::CudaGgufLinearParams p{gw->in_features, gw->out_features, batch_rows,
                static_cast<std::uint32_t>(gw->type), gw->has_bias ? 1U : 0U,
                static_cast<std::uint32_t>(gw->row_stride_bytes), gw->block_elems,
                gw->block_bytes};
            if (step_active_) {
                if (replaying_body_ || replaying_head_) return core::Status::Ok();
                std::size_t x_off = 0, out_off = 0;
                if (!resolve_scratch_offset(x_ptr, x_off) ||
                    !resolve_scratch_offset(out_ptr, out_off)) {
                    return abort_with(core::Status::InvalidArgument("Out-of-bounds GGUF linear ptr"));
                }
                const bool can_gemm =
                    batch_rows > 16U && !capturing_body_ && !capturing_head_ &&
                    cublas_ != nullptr && d_gemm_weight_f16_ != nullptr &&
                    gguf_gemm_supported(gw->type);
                if (can_gemm) {
                    const std::size_t need = static_cast<std::size_t>(gw->out_features) *
                                             gw->in_features * sizeof(std::uint16_t);
                    if (need <= gemm_staging_bytes_ || gw->type == core::GgmlType::F16) {
                        if (auto st = run_gguf_gemm(*gw, d_scratch_ + x_off,
                                                    d_scratch_ + out_off, batch_rows);
                            !st.ok()) {
                            return abort_with(st);
                        }
                        return core::Status::Ok();
                    }
                }
                const bool q8_ok =
                    d_xq_ != nullptr && d_xq_bytes_ > 0U &&
                    cuda_kernels::gguf_mmvq_supported(p.type) &&
                    (gw->block_elems == 256U || gw->block_elems == 32U) &&
                    (gw->in_features % 32U) == 0U &&
                    static_cast<std::size_t>(batch_rows) *
                            static_cast<std::size_t>(gw->in_features / 32U) *
                            sizeof(cuda_kernels::CudaQ8Block) <= d_xq_bytes_;
                if (q8_ok) {
                    if (!(xq_valid_ && xq_cached_x_off_ == x_off &&
                          xq_cached_rows_ == batch_rows &&
                          xq_cached_in_ == gw->in_features)) {
                        cuda_kernels::launch_quantize_x_q8(
                            d_scratch_ + x_off, d_xq_, batch_rows, gw->in_features, stream_);
                        xq_valid_ = true;
                        xq_cached_x_off_ = x_off;
                        xq_cached_rows_ = batch_rows;
                        xq_cached_in_ = gw->in_features;
                    }
                    cuda_kernels::launch_linear_gguf_q8(
                        gw->d_w, gw->d_bias, d_xq_, d_scratch_ + out_off, p, stream_);
                    return core::Status::Ok();
                }
                cuda_kernels::launch_linear_gguf(gw->d_w, gw->d_bias,
                    d_scratch_ + x_off, d_scratch_ + out_off, p, stream_);
                return core::Status::Ok();
            }
            const std::size_t in_b =
                static_cast<std::size_t>(batch_rows) * gw->in_features * sizeof(std::uint16_t);
            const std::size_t out_b =
                static_cast<std::size_t>(batch_rows) * gw->out_features * sizeof(std::uint16_t);
            void* d_x = nullptr;
            void* d_y = nullptr;
            if (cudaMalloc(&d_x, in_b) != cudaSuccess || cudaMalloc(&d_y, out_b) != cudaSuccess) {
                cudaFree(d_x);
                cudaFree(d_y);
                return core::Status::InternalError("GGUF standalone CUDA alloc failed");
            }
            cudaMemcpyAsync(d_x, x_ptr, in_b, cudaMemcpyHostToDevice, stream_);
            const bool can_gemm =
                batch_rows > 16U && cublas_ != nullptr && d_gemm_weight_f16_ != nullptr &&
                gguf_gemm_supported(gw->type);
            if (can_gemm) {
                const std::size_t need = static_cast<std::size_t>(gw->out_features) *
                                         gw->in_features * sizeof(std::uint16_t);
                if (need <= gemm_staging_bytes_ || gw->type == core::GgmlType::F16) {
                    if (auto gm = run_gguf_gemm(*gw, d_x, d_y, batch_rows); gm.ok()) {
                        cudaMemcpyAsync(out_ptr, d_y, out_b, cudaMemcpyDeviceToHost, stream_);
                        const cudaError_t synced = cudaStreamSynchronize(stream_);
                        cudaFree(d_x);
                        cudaFree(d_y);
                        if (synced != cudaSuccess) {
                            return core::Status::InternalError("GGUF standalone linear failed");
                        }
                        return core::Status::Ok();
                    }
                }
            }
            const bool q8_ok =
                cuda_kernels::gguf_mmvq_supported(p.type) &&
                (gw->block_elems == 256U || gw->block_elems == 32U) &&
                (gw->in_features % 32U) == 0U;
            if (q8_ok) {
                const std::size_t xq_b = static_cast<std::size_t>(batch_rows) *
                                         static_cast<std::size_t>(gw->in_features / 32U) *
                                         sizeof(cuda_kernels::CudaQ8Block);
                cuda_kernels::CudaQ8Block* d_xq = nullptr;
                if (cudaMalloc(&d_xq, xq_b) == cudaSuccess) {
                    cuda_kernels::launch_quantize_x_q8(d_x, d_xq, batch_rows, gw->in_features,
                                                       stream_);
                    cuda_kernels::launch_linear_gguf_q8(gw->d_w, gw->d_bias, d_xq, d_y, p,
                                                        stream_);
                    cudaMemcpyAsync(out_ptr, d_y, out_b, cudaMemcpyDeviceToHost, stream_);
                    const cudaError_t synced = cudaStreamSynchronize(stream_);
                    cudaFree(d_xq);
                    cudaFree(d_x);
                    cudaFree(d_y);
                    if (synced != cudaSuccess) {
                        return core::Status::InternalError("GGUF standalone q8 linear failed");
                    }
                    return core::Status::Ok();
                }
            }
            cuda_kernels::launch_linear_gguf(gw->d_w, gw->d_bias, d_x, d_y, p, stream_);
            cudaMemcpyAsync(out_ptr, d_y, out_b, cudaMemcpyDeviceToHost, stream_);
            const cudaError_t synced = cudaStreamSynchronize(stream_);
            cudaFree(d_x);
            cudaFree(d_y);
            if (synced != cudaSuccess) {
                return core::Status::InternalError("GGUF standalone linear failed");
            }
            return core::Status::Ok();
        }
        const auto* cw = static_cast<const CudaQuantLinearWeight*>(weight.impl);
        if (!cw) {
            return abort_with(core::Status::InvalidArgument("Null CudaQuantLinearWeight handle"));
        }

        if (step_active_) {
            if (replaying_body_ || replaying_head_) {
                return core::Status::Ok();
            }
            std::size_t x_off = 0;
            std::size_t out_off = 0;
            if (!resolve_scratch_offset(x_ptr, x_off) || !resolve_scratch_offset(out_ptr, out_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds linear_quant ptr"));
            }

            // Multi-row windows (2..8) go through the tensor-core path: one weight
            // read/dequant feeds every query row. Row-concatenated QKV/GateUp fusion
            // is unnecessary there (a single mma covers 8 tokens), so components are
            // dispatched individually with identical per-row arithmetic.
            if (tc_ok_ && batch_rows >= 2U && batch_rows <= 8U && tc_eligible(cw)) {
                if (pending_fuse_.active) {
                    const auto* held = pending_fuse_.head;
                    bool held_done = false;
                    if (held && tc_eligible(held)) {
                        held_done = launch_tc_linear(held, d_scratch_ + pending_fuse_.x_off,
                                                    d_scratch_ + pending_fuse_.y0_off,
                                                    pending_fuse_.batch_rows);
                    }
                    if (!held_done) flush_pending_fuse();
                    pending_fuse_.reset();
                }
                if (launch_tc_linear(cw, d_scratch_ + x_off, d_scratch_ + out_off, batch_rows)) {
                    return core::Status::Ok();
                }
                // fall through to the scalar kernels when the TC scratch is unavailable
            }

            // Try Q/K/V or Gate/Up row-concatenation fusion transparently.
            if (pending_fuse_.active) {
                if (pending_fuse_.x_off == x_off && pending_fuse_.batch_rows == batch_rows) {
                    if (pending_fuse_.count == 1 && pending_fuse_.head->fused_p1 == cw) {
                        pending_fuse_.y1_off = out_off;
                        pending_fuse_.w1 = cw;
                        pending_fuse_.count = 2;
                        if (pending_fuse_.head->fused_p2 == nullptr) {
                            // 2-way Gate+Up ready to dispatch as a single kernel!
                            const auto* h = pending_fuse_.head;
                            launch_fused_multi_w4a16(h, d_scratch_ + x_off, d_scratch_ + pending_fuse_.y0_off,
                                                     d_scratch_ + pending_fuse_.y1_off, nullptr,
                                                     batch_rows);
                            pending_fuse_.reset();
                        }
                        return core::Status::Ok();
                    }
                    if (pending_fuse_.count == 2 && pending_fuse_.head->fused_p2 == cw) {
                        // 3-way Q/K/V ready to dispatch as a single kernel!
                        const auto* h = pending_fuse_.head;
                        launch_fused_multi_w4a16(h, d_scratch_ + x_off, d_scratch_ + pending_fuse_.y0_off,
                                                 d_scratch_ + pending_fuse_.y1_off,
                                                 d_scratch_ + out_off, batch_rows);
                        pending_fuse_.reset();
                        return core::Status::Ok();
                    }
                }
                flush_pending_fuse();
            }

            if (cw->fused_p1 != nullptr) {
                pending_fuse_.active = true;
                pending_fuse_.head = cw;
                pending_fuse_.x_off = x_off;
                pending_fuse_.y0_off = out_off;
                pending_fuse_.batch_rows = batch_rows;
                pending_fuse_.count = 1;
                return core::Status::Ok();
            }

            launch_single_linear(cw, d_scratch_ + x_off, d_scratch_ + out_off, batch_rows, stream_);
            return core::Status::Ok();
        }

        // Standalone synchronous fallback for unit tests (!step_active_, expects FP16 IO).
        const std::size_t in_bytes =
            static_cast<std::size_t>(batch_rows) * cw->in_features * sizeof(std::uint16_t);
        const std::size_t out_bytes =
            static_cast<std::size_t>(batch_rows) * cw->out_features * sizeof(std::uint16_t);
        void* d_x = nullptr;
        void* d_y = nullptr;
        if (cudaMalloc(&d_x, in_bytes) != cudaSuccess ||
            cudaMalloc(&d_y, out_bytes) != cudaSuccess) {
            cudaFree(d_x);
            cudaFree(d_y);
            return core::Status::InternalError("Standalone CUDA linear_quant alloc failed");
        }
        cudaMemcpyAsync(d_x, x_ptr, in_bytes, cudaMemcpyHostToDevice, stream_);
        launch_single_linear(cw, d_x, d_y, batch_rows, stream_);
        cudaMemcpyAsync(out_ptr, d_y, out_bytes, cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        cudaFree(d_y);
        cudaFree(d_x);
        return core::Status::Ok();
    }

    core::Status qk_norm_rope_and_append_kv(void* q_buf_ptr,
                                            void* k_buf_ptr,
                                            const void* v_buf_ptr,
                                            const core::DeviceSlice& q_norm_w,
                                            const core::DeviceSlice& k_norm_w,
                                            void* kv_cache_k_ptr,
                                            void* kv_cache_v_ptr,
                                            const std::int32_t* block_table,
                                            const std::int32_t* positions,
                                            const std::int32_t* token_seq_slots,
                                            std::uint32_t num_tokens,
                                            std::uint32_t num_q_heads,
                                            std::uint32_t num_kv_heads,
                                            std::uint32_t head_dim,
                                            std::uint32_t block_size,
                                            std::uint32_t max_blocks_per_seq,
                                            float rope_theta,
                                            float rms_eps,
                                            const float* rope_inv_freq = nullptr) override {
        if (hybrid_active_ && hybrid_cpu_phase_) {
            if (hybrid_cur_layer_ < hybrid_gpu_layers_) {
                return abort_with(core::Status::InvalidArgument(
                    "Hybrid CPU RoPE layer index out of range"));
            }
            if (auto st = hybrid_->cpu_qk_norm_rope(
                    q_norm_w, k_norm_w, block_table, positions, token_seq_slots, num_tokens,
                    num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                    rope_theta, rms_eps, rope_inv_freq,
                    hybrid_cur_layer_ - hybrid_gpu_layers_);
                !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        if (!step_active_) {
            return core::Status::NotSupported("Standalone qk_norm_rope outside step");
        }

        if (!kv_meta_copied_this_step_) {
            if (max_blocks_per_seq > kv_plan_.max_blocks_per_seq) {
                return abort_with(core::Status::InvalidArgument(
                    "MvpEngine max_blocks_per_seq exceeds CudaSessionOptions::max_seq_len"));
            }
            std::uint32_t max_slot = 0;
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                if (token_seq_slots[t] < 0 ||
                    static_cast<std::uint32_t>(token_seq_slots[t]) >= kv_plan_.max_seqs) {
                    return abort_with(core::Status::InvalidArgument("seq_slot out of CUDA bounds"));
                }
                max_slot = std::max(max_slot, static_cast<std::uint32_t>(token_seq_slots[t]));
            }
            const std::size_t pos_b = static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t);
            const std::size_t bt_rows = capturing_body_ ? kv_plan_.max_seqs : (max_slot + 1U);
            const std::size_t bt_b =
                bt_rows * static_cast<std::size_t>(max_blocks_per_seq) * sizeof(std::int32_t);
            std::memcpy(meta_host_ptr(meta_layout_.positions_off), positions, pos_b);
            std::memcpy(meta_host_ptr(meta_layout_.token_seq_slots_off), token_seq_slots, pos_b);

            bool arena_kv_dirty = false;
            if (auto st = ensure_arena_kv_for_step(kv_cache_k_ptr, kv_cache_v_ptr, positions,
                                                   token_seq_slots, block_table, num_tokens,
                                                   block_size, max_blocks_per_seq, arena_kv_dirty);
                !st.ok()) {
                return abort_with(st);
            }

            if (tiered_kv_.active) {
                std::memcpy(meta_host_ptr(meta_layout_.block_table_off),
                            tiered_kv_.append_block_table.data(), bt_b);
            } else {
                std::memcpy(meta_host_ptr(meta_layout_.block_table_off), block_table, bt_b);
            }

            if (!replaying_body_) {
                cudaMemcpyAsync(d_meta_ + meta_layout_.positions_off,
                                meta_host_ptr(meta_layout_.positions_off), pos_b,
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_meta_ + meta_layout_.token_seq_slots_off,
                                meta_host_ptr(meta_layout_.token_seq_slots_off), pos_b,
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_meta_ + meta_layout_.block_table_off,
                                meta_host_ptr(meta_layout_.block_table_off), bt_b,
                                cudaMemcpyHostToDevice, stream_);
                if (arena_kv_dirty || capturing_body_) {
                    cudaMemcpyAsync(
                        d_meta_ + meta_layout_.arena_kv_off256_off,
                        meta_host_ptr(meta_layout_.arena_kv_off256_off),
                        arena_kv_handles_.size() * sizeof(std::uint32_t),
                        cudaMemcpyHostToDevice, stream_);
                }
            }
            kv_max_seq_slots_this_step_ = max_slot + 1U;
            kv_meta_copied_this_step_ = true;
        }

        if (replaying_body_) {
            return core::Status::Ok();
        }
        flush_pending_fuse();

        std::size_t q_off = 0, k_off = 0, v_off = 0;
        if (!resolve_scratch_offset(q_buf_ptr, q_off) ||
            !resolve_scratch_offset(k_buf_ptr, k_off) ||
            !resolve_scratch_offset(v_buf_ptr, v_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds q/k/v scratch ptr"));
        }
        std::size_t kv_k_off = 0, kv_v_off = 0;
        if (!resolve_kv_offsets(kv_cache_k_ptr, kv_cache_v_ptr, kv_k_off, kv_v_off)) {
            return abort_with(core::Status::InvalidArgument("KV cache offset exceeds CUDA pool"));
        }

        const auto* layer_kv_off256 =
            reinterpret_cast<const std::uint32_t*>(d_meta_ + meta_layout_.arena_kv_off256_off) +
            static_cast<std::size_t>(cur_layer_idx_) * arena_kv_slots_per_layer_;
        if (opts_.kv_quant == core::KvCacheQuant::Q8_0) {
            cuda_kernels::launch_qk_norm_rope_and_append_kv_q8(
                d_scratch_ + q_off, d_scratch_ + k_off, d_scratch_ + v_off,
                static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
                d_arena_,
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_off),
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.token_seq_slots_off),
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.block_table_off),
                num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps, stream_,
                layer_kv_off256, static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes),
                static_cast<std::uint32_t>(
                    core::kv_q8_scale_region_bytes(block_size, num_kv_heads)),
                upload_rope_inv_freq(rope_inv_freq, head_dim));
            return core::Status::Ok();
        }
        const std::uint32_t v_half_elems =
            static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes >> 1);
        cuda_kernels::launch_qk_norm_rope_and_append_kv_f16(
            d_scratch_ + q_off, d_scratch_ + k_off, d_scratch_ + v_off,
            static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
            d_arena_, d_arena_,
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_off),
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.token_seq_slots_off),
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.block_table_off),
            num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
            q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps, stream_,
            layer_kv_off256, v_half_elems, upload_rope_inv_freq(rope_inv_freq, head_dim));
        return core::Status::Ok();
    }

    core::Status inject_token_embeddings(const float* features,
                                         const std::int32_t* rows,
                                         std::uint32_t num_rows,
                                         void* hidden,
                                         std::uint32_t hidden_size) override {
        if (hybrid_active_ && hybrid_gpu_layers_ == 0U) {
            if (!step_active_ || !features || !rows || num_rows == 0 || hidden_size == 0) {
                return abort_with(core::Status::InvalidArgument(
                    "Invalid CUDA embedding injection args"));
            }
            if (auto st = hybrid_->cpu_inject_vision(features, rows, num_rows, hidden_size);
                !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        if (!step_active_ || !d_scratch_ || !features || !rows || num_rows == 0 ||
            hidden_size == 0) {
            return abort_with(core::Status::InvalidArgument("Invalid CUDA embedding injection args"));
        }
        if (capturing_body_ || replaying_body_ || capturing_head_ || replaying_head_) {
            return abort_with(core::Status::NotSupported("Vision injection inside captured graph"));
        }
        std::size_t hidden_off = 0;
        if (!resolve_scratch_offset(hidden, hidden_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds CUDA hidden ptr"));
        }
        const std::size_t fbytes = static_cast<std::size_t>(num_rows) * hidden_size * sizeof(float);
        const std::size_t rbytes = static_cast<std::size_t>(num_rows) * sizeof(std::int32_t);
        float* d_feat = nullptr;
        std::int32_t* d_rows = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_feat), fbytes) != cudaSuccess) {
            return abort_with(core::Status::InternalError("CUDA vision feature malloc failed"));
        }
        if (cudaMalloc(reinterpret_cast<void**>(&d_rows), rbytes) != cudaSuccess) {
            cudaFree(d_feat);
            return abort_with(core::Status::InternalError("CUDA vision row malloc failed"));
        }
        cudaMemcpyAsync(d_feat, features, fbytes, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_rows, rows, rbytes, cudaMemcpyHostToDevice, stream_);
        cuda_kernels::launch_inject_token_embeddings_f32_to_f16(
            d_feat, d_rows, num_rows, d_scratch_ + hidden_off, hidden_size, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            cudaFree(d_feat);
            cudaFree(d_rows);
            return abort_with(core::Status::InternalError("CUDA vision injection failed"));
        }
        cudaFree(d_feat);
        cudaFree(d_rows);
        return core::Status::Ok();
    }

    core::Status qk_norm_rope_and_append_kv_mrope(
        void* q_buf_ptr, void* k_buf_ptr, const void* v_buf_ptr, const core::DeviceSlice& q_norm_w,
        const core::DeviceSlice& k_norm_w, void* kv_cache_k_ptr, void* kv_cache_v_ptr,
        const std::int32_t* block_table, const std::int32_t* positions,
        const std::int32_t* token_seq_slots, std::uint32_t num_tokens,
        std::uint32_t num_q_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
        std::uint32_t block_size, std::uint32_t max_blocks_per_seq, float rope_theta,
        float rms_eps, const float* rope_inv_freq, const std::int32_t* positions_t,
        const std::int32_t* positions_h, const std::int32_t* positions_w,
        std::uint32_t mrope_s0, std::uint32_t mrope_s1) override {
        if (hybrid_active_ && hybrid_cpu_phase_ && positions_t && positions_h && positions_w) {
            if (hybrid_cur_layer_ < hybrid_gpu_layers_) {
                return abort_with(core::Status::InvalidArgument(
                    "Hybrid CPU M-RoPE layer index out of range"));
            }
            if (auto st = hybrid_->cpu_qk_norm_rope(
                    q_norm_w, k_norm_w, block_table, positions, token_seq_slots, num_tokens,
                    num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                    rope_theta, rms_eps, rope_inv_freq,
                    hybrid_cur_layer_ - hybrid_gpu_layers_, positions_t, positions_h,
                    positions_w, mrope_s0, mrope_s1);
                !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        if (!positions_t || !positions_h || !positions_w) {
            return qk_norm_rope_and_append_kv(
                q_buf_ptr, k_buf_ptr, v_buf_ptr, q_norm_w, k_norm_w, kv_cache_k_ptr, kv_cache_v_ptr,
                block_table, positions, token_seq_slots, num_tokens, num_q_heads, num_kv_heads,
                head_dim, block_size, max_blocks_per_seq, rope_theta, rms_eps, rope_inv_freq);
        }
        if (!step_active_) {
            return core::Status::NotSupported("Standalone qk_norm_rope outside step");
        }
        if (!kv_meta_copied_this_step_) {
            if (max_blocks_per_seq > kv_plan_.max_blocks_per_seq) {
                return abort_with(core::Status::InvalidArgument(
                    "MvpEngine max_blocks_per_seq exceeds CudaSessionOptions::max_seq_len"));
            }
            std::uint32_t max_slot = 0;
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                if (token_seq_slots[t] < 0 ||
                    static_cast<std::uint32_t>(token_seq_slots[t]) >= kv_plan_.max_seqs) {
                    return abort_with(core::Status::InvalidArgument("seq_slot out of CUDA bounds"));
                }
                max_slot = std::max(max_slot, static_cast<std::uint32_t>(token_seq_slots[t]));
            }
            const std::size_t pos_b = static_cast<std::size_t>(num_tokens) * sizeof(std::int32_t);
            const std::size_t bt_rows = capturing_body_ ? kv_plan_.max_seqs : (max_slot + 1U);
            const std::size_t bt_b =
                bt_rows * static_cast<std::size_t>(max_blocks_per_seq) * sizeof(std::int32_t);
            std::memcpy(meta_host_ptr(meta_layout_.positions_off), positions, pos_b);
            std::memcpy(meta_host_ptr(meta_layout_.positions_t_off), positions_t, pos_b);
            std::memcpy(meta_host_ptr(meta_layout_.positions_h_off), positions_h, pos_b);
            std::memcpy(meta_host_ptr(meta_layout_.positions_w_off), positions_w, pos_b);
            std::memcpy(meta_host_ptr(meta_layout_.token_seq_slots_off), token_seq_slots, pos_b);
            bool arena_kv_dirty = false;
            if (auto st = ensure_arena_kv_for_step(kv_cache_k_ptr, kv_cache_v_ptr, positions,
                                                   token_seq_slots, block_table, num_tokens,
                                                   block_size, max_blocks_per_seq, arena_kv_dirty);
                !st.ok()) {
                return abort_with(st);
            }
            if (tiered_kv_.active) {
                std::memcpy(meta_host_ptr(meta_layout_.block_table_off),
                            tiered_kv_.append_block_table.data(), bt_b);
            } else {
                std::memcpy(meta_host_ptr(meta_layout_.block_table_off), block_table, bt_b);
            }
            if (!replaying_body_) {
                cudaMemcpyAsync(d_meta_ + meta_layout_.positions_off,
                                meta_host_ptr(meta_layout_.positions_off), pos_b,
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_meta_ + meta_layout_.positions_t_off,
                                meta_host_ptr(meta_layout_.positions_t_off), pos_b,
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_meta_ + meta_layout_.positions_h_off,
                                meta_host_ptr(meta_layout_.positions_h_off), pos_b,
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_meta_ + meta_layout_.positions_w_off,
                                meta_host_ptr(meta_layout_.positions_w_off), pos_b,
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_meta_ + meta_layout_.token_seq_slots_off,
                                meta_host_ptr(meta_layout_.token_seq_slots_off), pos_b,
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_meta_ + meta_layout_.block_table_off,
                                meta_host_ptr(meta_layout_.block_table_off), bt_b,
                                cudaMemcpyHostToDevice, stream_);
                if (arena_kv_dirty || capturing_body_) {
                    cudaMemcpyAsync(d_meta_ + meta_layout_.arena_kv_off256_off,
                                    meta_host_ptr(meta_layout_.arena_kv_off256_off),
                                    arena_kv_handles_.size() * sizeof(std::uint32_t),
                                    cudaMemcpyHostToDevice, stream_);
                }
            }
            kv_max_seq_slots_this_step_ = max_slot + 1U;
            kv_meta_copied_this_step_ = true;
        }
        if (replaying_body_) return core::Status::Ok();
        flush_pending_fuse();
        std::size_t q_off = 0, k_off = 0, v_off = 0;
        if (!resolve_scratch_offset(q_buf_ptr, q_off) ||
            !resolve_scratch_offset(k_buf_ptr, k_off) ||
            !resolve_scratch_offset(v_buf_ptr, v_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds q/k/v scratch ptr"));
        }
        std::size_t kv_k_off = 0, kv_v_off = 0;
        if (!resolve_kv_offsets(kv_cache_k_ptr, kv_cache_v_ptr, kv_k_off, kv_v_off)) {
            return abort_with(core::Status::InvalidArgument("KV cache offset exceeds CUDA pool"));
        }
        const auto* layer_kv_off256 =
            reinterpret_cast<const std::uint32_t*>(d_meta_ + meta_layout_.arena_kv_off256_off) +
            static_cast<std::size_t>(cur_layer_idx_) * arena_kv_slots_per_layer_;
        if (opts_.kv_quant == core::KvCacheQuant::Q8_0) {
            cuda_kernels::launch_qk_norm_rope_and_append_kv_q8(
                d_scratch_ + q_off, d_scratch_ + k_off, d_scratch_ + v_off,
                static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
                d_arena_,
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_off),
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.token_seq_slots_off),
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.block_table_off),
                num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps, stream_,
                layer_kv_off256, static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes),
                static_cast<std::uint32_t>(
                    core::kv_q8_scale_region_bytes(block_size, num_kv_heads)),
                upload_rope_inv_freq(rope_inv_freq, head_dim),
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_t_off),
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_h_off),
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_w_off),
                mrope_s0, mrope_s1);
            return core::Status::Ok();
        }
        const std::uint32_t v_half_elems =
            static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes >> 1);
        cuda_kernels::launch_qk_norm_rope_and_append_kv_mrope_f16(
            d_scratch_ + q_off, d_scratch_ + k_off, d_scratch_ + v_off,
            static_cast<const float*>(q_norm_w.ptr), static_cast<const float*>(k_norm_w.ptr),
            d_arena_, d_arena_,
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_off),
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.token_seq_slots_off),
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.block_table_off),
            num_tokens, num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
            q_norm_w.ptr != nullptr, k_norm_w.ptr != nullptr, rope_theta, rms_eps, stream_,
            layer_kv_off256, v_half_elems, upload_rope_inv_freq(rope_inv_freq, head_dim),
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_t_off),
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_h_off),
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_w_off),
            mrope_s0, mrope_s1);
        return core::Status::Ok();
    }

    core::Status paged_attention(const void* q_buf_ptr,
                                 const void* kv_cache_k_ptr,
                                 const void* kv_cache_v_ptr,
                                 const std::int32_t* block_table,
                                 const std::int32_t* seq_lens,
                                 const std::int32_t* positions,
                                 const std::int32_t* token_seq_slots,
                                 void* attn_out_ptr,
                                 std::uint32_t num_tokens,
                                 std::uint32_t num_q_heads,
                                 std::uint32_t num_kv_heads,
                                 std::uint32_t head_dim,
                                 std::uint32_t block_size,
                                 std::uint32_t max_blocks_per_seq) override {
        if (hybrid_active_ && hybrid_cpu_phase_) {
            if (hybrid_cur_layer_ < hybrid_gpu_layers_) {
                return abort_with(core::Status::InvalidArgument(
                    "Hybrid CPU attention layer index out of range"));
            }
            if (auto st = hybrid_->cpu_paged_attention(
                    block_table, seq_lens, positions, token_seq_slots, num_tokens,
                    num_q_heads, num_kv_heads, head_dim, block_size, max_blocks_per_seq,
                    hybrid_cur_layer_ - hybrid_gpu_layers_);
                !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        if (!step_active_) {
            return core::Status::NotSupported("Standalone paged_attention outside step");
        }
        if (head_dim > 256U) {
            return abort_with(core::Status::NotSupported("CUDA paged attention supports head_dim <= 256"));
        }
        if (cur_layer_idx_ == 0) {
            const std::size_t sl_rows =
                capturing_body_ ? kv_plan_.max_seqs : kv_max_seq_slots_this_step_;
            const std::size_t sl_b = sl_rows * sizeof(std::int32_t);
            std::memcpy(meta_host_ptr(meta_layout_.seq_lens_off), seq_lens, sl_b);
            if (!replaying_body_) {
                cudaMemcpyAsync(d_meta_ + meta_layout_.seq_lens_off,
                                meta_host_ptr(meta_layout_.seq_lens_off), sl_b,
                                cudaMemcpyHostToDevice, stream_);
            }
        }
        if (replaying_body_) {
            ++cur_layer_idx_;
            return core::Status::Ok();
        }
        flush_pending_fuse();

        std::size_t q_off = 0, out_off = 0, kv_k_off = 0, kv_v_off = 0;
        if (!resolve_scratch_offset(q_buf_ptr, q_off) ||
            !resolve_scratch_offset(attn_out_ptr, out_off) ||
            !resolve_kv_offsets(kv_cache_k_ptr, kv_cache_v_ptr, kv_k_off, kv_v_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds paged_attention ptr"));
        }

        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const auto* layer_kv_off256 =
            reinterpret_cast<const std::uint32_t*>(d_meta_ + meta_layout_.arena_kv_off256_off) +
            static_cast<std::size_t>(cur_layer_idx_) * arena_kv_slots_per_layer_;
        const std::uint32_t v_half_elems =
            static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes >> 1);

        const std::int32_t* d_attn_bt =
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.block_table_off);
        const std::int32_t* d_attn_seq_lens =
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.seq_lens_off);
        std::uint32_t attn_bt_stride = max_blocks_per_seq;
        const std::int32_t* d_true_seq_lens = nullptr;

        if (tiered_kv_.active && !hiradix_active_ && tiered_kv_.has_offloaded_blocks()) {
            const std::uint32_t seq_slot = static_cast<std::uint32_t>(
                reinterpret_cast<const std::int32_t*>(
                    meta_host_ptr(meta_layout_.token_seq_slots_off))[0]);
            const std::uint32_t pos_last = static_cast<std::uint32_t>(
                reinterpret_cast<const std::int32_t*>(
                    meta_host_ptr(meta_layout_.positions_off))[num_tokens - 1U]);
            const std::uint32_t true_seq_len = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(seq_lens[seq_slot]), pos_last + 1U);
            const std::uint32_t total_blks = (true_seq_len + block_size - 1U) / block_size;
            const std::size_t half_b = kv_plan_.k_or_v_block_bytes;
            const std::size_t pair_b = 2ULL * half_b;
            const std::uint32_t bank = cur_layer_idx_ & 1U;
            const std::size_t bank_base =
                static_cast<std::size_t>(bank) * tiered_kv_.stage_cap_per_bank;

            if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8) {
                // Mode B: Score PageMetadata on GPU when d_page_meta_ is resident (eliminates
                // per-layer q D2H + CPU scoring), fallback to pinned q D2H only if tight VRAM.
                const std::uint32_t end_lb =
                    std::min(total_blks, tiered_kv_.cfg.max_blocks_per_seq);
                const std::uint32_t q_rows = num_tokens <= 8U ? num_tokens : 1U;
                const std::uint32_t q_elems = q_rows * num_q_heads * head_dim;
                const std::size_t q_rep_off = q_rows > 1U ? q_off :
                    q_off + static_cast<std::size_t>(num_tokens - 1U) * num_q_heads * head_dim *
                                sizeof(std::uint16_t);
                const float* ext_scores = nullptr;
                if (q_rows == 1U && d_page_meta_ && d_meta_scores_ && h_meta_scores_pinned_ &&
                    end_lb <= h_meta_scores_cap_floats_ && end_lb > 0U) {
                    const auto t_sc0 = std::chrono::steady_clock::now();
                    const std::size_t seq_meta_off =
                        (static_cast<std::size_t>(cur_layer_idx_) * d_page_meta_total_uids_ +
                         static_cast<std::size_t>(seq_slot) *
                             tiered_kv_.cfg.max_blocks_per_seq) *
                        d_page_meta_stride_;
                    cuda_kernels::launch_score_mode_b_metadata_f16(
                        d_scratch_ + q_rep_off, d_page_meta_ + seq_meta_off, d_meta_scores_,
                        end_lb, num_q_heads, num_kv_heads, head_dim, d_page_meta_stride_, stream_);
                    cudaMemcpyAsync(h_meta_scores_pinned_, d_meta_scores_,
                                    static_cast<std::size_t>(end_lb) * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream_);
                    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                        return abort_with(
                            core::Status::InternalError("CUDA Mode B GPU score sync failed"));
                    }
                    tiered_kv_.mgr.record_external_score_ns(static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t_sc0)
                            .count()));
                    ext_scores = h_meta_scores_pinned_;
                } else {
                    const auto t_q0 = std::chrono::steady_clock::now();
                    auto* h_q16 = reinterpret_cast<std::uint16_t*>(
                        static_cast<std::uint8_t*>(h_kv_bounce_pinned_) + h_q_readback_offset_);
                    cudaMemcpyAsync(h_q16, d_scratch_ + q_rep_off,
                                    q_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost,
                                    stream_);
                    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                        return abort_with(
                            core::Status::InternalError("CUDA Mode B q_buf D2H failed"));
                    }
                    for (std::uint32_t i = 0; i < q_elems; ++i) {
                        tiered_kv_.q_f32_tmp[i] = fp16_to_f32(h_q16[i]);
                    }
                    tiered_kv_.prof_q_sync_ns += static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t_q0)
                            .count());
                }

                auto* h_kv_pin = static_cast<std::uint8_t*>(h_kv_bounce_pinned_);
                for (std::uint32_t s = 0; s < tiered_kv_.stage_slots_total; ++s) {
                    tiered_kv_.stage_k_ptrs_tmp[s] = h_kv_pin + static_cast<std::size_t>(s) * pair_b;
                    tiered_kv_.stage_v_ptrs_tmp[s] =
                        h_kv_pin + static_cast<std::size_t>(s) * pair_b + half_b;
                }
                std::uint32_t topk_cnt = 0;
                std::uint32_t dirty_cnt = 0;
                if (auto st = tiered_kv_.mgr.resolve_mode_b_layer_cached(
                        seq_slot, cur_layer_idx_, total_blks, tiered_kv_.q_f32_tmp.data(),
                        num_q_heads, tiered_kv_.stage_k_ptrs_tmp.data(),
                        tiered_kv_.stage_v_ptrs_tmp.data(), tiered_kv_.selected_lbs_tmp.data(),
                        topk_cnt, tiered_kv_.dirty_stage_slots_tmp.data(), dirty_cnt, ext_scores, q_rows);
                    !st.ok()) {
                    return abort_with(st);
                }

                const auto t_h2d0 = std::chrono::steady_clock::now();
                for (std::uint32_t d = 0; d < dirty_cnt; ++d) {
                    const std::uint32_t s = tiered_kv_.dirty_stage_slots_tmp[d];
                    const std::int32_t stage_phys = tiered_kv_.stage_phys_slots[s];
                    const std::size_t h_idx =
                        static_cast<std::size_t>(cur_layer_idx_) * arena_kv_slots_per_layer_ +
                        static_cast<std::uint32_t>(stage_phys);
                    const std::uint64_t arena_off = arena_.kv_block_offset_bytes(
                        static_cast<std::uint32_t>(arena_kv_handles_[h_idx]));
                    cudaMemcpyAsync(d_arena_ + arena_off,
                                    h_kv_pin + static_cast<std::size_t>(s) * pair_b, pair_b,
                                    cudaMemcpyHostToDevice, stream_);
                }
                tiered_kv_.prof_h2d_ns += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t_h2d0)
                        .count());

                const std::size_t row_c =
                    static_cast<std::size_t>(seq_slot) * tiered_kv_.compact_max_blocks;
                const std::uint32_t out_n = tiered_kv_.build_mode_b_compact_table_from_slots(
                    seq_slot, true_seq_len, block_size, tiered_kv_.selected_lbs_tmp.data(),
                    topk_cnt);

                const std::size_t layer_cbt_off =
                    meta_layout_.compact_block_table_off +
                    static_cast<std::size_t>(cur_layer_idx_) * tiered_kv_.cfg.max_seqs *
                        tiered_kv_.compact_max_blocks * sizeof(std::int32_t);
                const std::size_t layer_csl_off =
                    meta_layout_.compact_seq_lens_off +
                    static_cast<std::size_t>(cur_layer_idx_) * tiered_kv_.cfg.max_seqs *
                        sizeof(std::int32_t);
                const std::size_t c_bt_b = static_cast<std::size_t>(out_n) * sizeof(std::int32_t);
                auto* h_cbt = reinterpret_cast<std::int32_t*>(meta_host_ptr(layer_cbt_off));
                std::memcpy(h_cbt + row_c, tiered_kv_.compact_block_table.data() + row_c, c_bt_b);
                cudaMemcpyAsync(d_meta_ + layer_cbt_off + row_c * sizeof(std::int32_t),
                                h_cbt + row_c, c_bt_b, cudaMemcpyHostToDevice, stream_);

                auto* h_csl = reinterpret_cast<std::int32_t*>(meta_host_ptr(layer_csl_off));
                h_csl[seq_slot] = tiered_kv_.compact_seq_lens[seq_slot];
                cudaMemcpyAsync(d_meta_ + layer_csl_off, h_csl,
                                static_cast<std::size_t>(seq_slot + 1U) * sizeof(std::int32_t),
                                cudaMemcpyHostToDevice, stream_);

                d_attn_bt = reinterpret_cast<const std::int32_t*>(d_meta_ + layer_cbt_off);
                d_attn_seq_lens = reinterpret_cast<const std::int32_t*>(d_meta_ + layer_csl_off);
                attn_bt_stride = tiered_kv_.compact_max_blocks;
                d_true_seq_lens = reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.seq_lens_off);
            } else {
                // Mode A lossless restore + layer-ahead prefetch (L -> L+1).
                const std::size_t row_l =
                    static_cast<std::size_t>(seq_slot) * tiered_kv_.cfg.max_blocks_per_seq;
                const std::size_t row_c =
                    static_cast<std::size_t>(seq_slot) * tiered_kv_.compact_max_blocks;
                tiered_kv_.restore_lbs_tmp.clear();
                for (std::uint32_t lb = 0; lb < total_blks; ++lb) {
                    if (tiered_kv_.logical_to_phys[row_l + lb] < 0 &&
                        tiered_kv_.mgr.block_tier(seq_slot, lb) != core::KvResidencyTier::Unallocated) {
                        tiered_kv_.restore_lbs_tmp.push_back(lb);
                    }
                }
                if (!tiered_kv_.restore_lbs_tmp.empty()) {
                    if (cur_layer_idx_ + 1U < kv_layers()) {
                        if (auto st = tiered_kv_.mgr.submit_layer_restore_prefetch(
                                seq_slot, cur_layer_idx_ + 1U, tiered_kv_.restore_lbs_tmp.data(),
                                tiered_kv_.restore_lbs_tmp.size(), (cur_layer_idx_ + 1U) & 1U);
                            !st.ok()) {
                            return abort_with(st);
                        }
                    }
                    if (cur_layer_idx_ > 0U) {
                        cudaStreamSynchronize(stream_);
                    }
                    auto* h_kv_pin = static_cast<std::uint8_t*>(h_kv_bounce_pinned_);
                    for (std::size_t i = 0; i < tiered_kv_.restore_lbs_tmp.size(); ++i) {
                        tiered_kv_.stage_k_ptrs_tmp[i] = h_kv_pin + i * pair_b;
                        tiered_kv_.stage_v_ptrs_tmp[i] = h_kv_pin + i * pair_b + half_b;
                    }
                    if (auto st = tiered_kv_.mgr.wait_and_materialize_layer_restore(
                            seq_slot, cur_layer_idx_, tiered_kv_.restore_lbs_tmp.data(),
                            tiered_kv_.restore_lbs_tmp.size(), tiered_kv_.stage_k_ptrs_tmp.data(),
                            tiered_kv_.stage_v_ptrs_tmp.data(), bank);
                        !st.ok()) {
                        return abort_with(st);
                    }
                    for (std::size_t i = 0; i < tiered_kv_.restore_lbs_tmp.size(); ++i) {
                        const std::int32_t stage_phys = tiered_kv_.stage_phys_slots[bank_base + i];
                        const std::size_t h_idx =
                            static_cast<std::size_t>(cur_layer_idx_) * arena_kv_slots_per_layer_ +
                            static_cast<std::uint32_t>(stage_phys);
                        const std::uint64_t arena_off = arena_.kv_block_offset_bytes(
                            static_cast<std::uint32_t>(arena_kv_handles_[h_idx]));
                        cudaMemcpyAsync(d_arena_ + arena_off, h_kv_pin + i * pair_b, pair_b,
                                        cudaMemcpyHostToDevice, stream_);
                    }
                }
                std::size_t r_idx = 0;
                for (std::uint32_t lb = 0; lb < total_blks; ++lb) {
                    const std::int32_t p = tiered_kv_.logical_to_phys[row_l + lb];
                    if (p >= 0) {
                        tiered_kv_.compact_block_table[row_c + lb] = p;
                    } else {
                        tiered_kv_.compact_block_table[row_c + lb] =
                            tiered_kv_.stage_phys_slots[bank_base + r_idx++];
                    }
                }
                const std::size_t layer_cbt_off =
                    meta_layout_.compact_block_table_off +
                    static_cast<std::size_t>(cur_layer_idx_) * tiered_kv_.cfg.max_seqs *
                        tiered_kv_.compact_max_blocks * sizeof(std::int32_t);
                const std::size_t c_bt_b =
                    static_cast<std::size_t>(total_blks) * sizeof(std::int32_t);
                auto* h_cbt = reinterpret_cast<std::int32_t*>(meta_host_ptr(layer_cbt_off));
                std::memcpy(h_cbt + row_c, tiered_kv_.compact_block_table.data() + row_c, c_bt_b);
                cudaMemcpyAsync(d_meta_ + layer_cbt_off + row_c * sizeof(std::int32_t),
                                h_cbt + row_c, c_bt_b, cudaMemcpyHostToDevice, stream_);

                d_attn_bt = reinterpret_cast<const std::int32_t*>(d_meta_ + layer_cbt_off);
                attn_bt_stride = tiered_kv_.compact_max_blocks;
            }
        }

        bool single_seq_batch = false;
        // HiRadix already maps every active block into Tier-0 and uses the same
        // append_block_table layout as the resident path, so it can take the
        // vectorized single-sequence prefill kernel (bit-identical to full GPU).
        if ((!tiered_kv_.active || hiradix_active_) && num_tokens > 8U && positions &&
            token_seq_slots && d_true_seq_lens == nullptr) {
            single_seq_batch = true;
            const std::int32_t s0 = token_seq_slots[0];
            for (std::uint32_t tt = 1U; tt < num_tokens; ++tt) {
                if (token_seq_slots[tt] != s0) { single_seq_batch = false; break; }
            }
        }
        if (opts_.kv_quant == core::KvCacheQuant::Q8_0) {
            const std::uint32_t q8_split_count =
                (d_attn_partial_ != nullptr && num_tokens <= 16U) ? 8U : 0U;
            cuda_kernels::launch_paged_attention_q8(
                d_scratch_ + q_off, d_arena_, d_attn_bt, d_attn_seq_lens,
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_off),
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.token_seq_slots_off),
                d_scratch_ + out_off, num_tokens, num_q_heads, num_kv_heads, head_dim, block_size,
                attn_bt_stride, inv_sqrt_d, stream_, layer_kv_off256,
                static_cast<std::uint32_t>(kv_plan_.k_or_v_block_bytes),
                static_cast<std::uint32_t>(
                    core::kv_q8_scale_region_bytes(block_size, num_kv_heads)),
                d_attn_partial_, q8_split_count, single_seq_batch);
            ++cur_layer_idx_;
            return core::Status::Ok();
        }
        const bool use_split = !tiered_kv_.active && d_attn_partial_ != nullptr &&
                               num_tokens <= 16U && d_true_seq_lens == nullptr &&
                               num_q_heads <= cfg_.num_attention_heads &&
                               d_attn_partial_bytes_ >=
                                   16ULL * num_q_heads * 8ULL * (head_dim + 2ULL) * sizeof(float);
        cuda_kernels::launch_paged_attention_f16(
            d_scratch_ + q_off, d_arena_, d_arena_, d_attn_bt, d_attn_seq_lens,
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.positions_off),
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.token_seq_slots_off),
            d_scratch_ + out_off, num_tokens, num_q_heads, num_kv_heads, head_dim, block_size,
            attn_bt_stride, inv_sqrt_d, stream_, layer_kv_off256, v_half_elems, d_true_seq_lens,
            use_split ? d_attn_partial_ : nullptr, use_split ? 8U : 0U, single_seq_batch);
        ++cur_layer_idx_;
        return core::Status::Ok();
    }

    core::Status swiglu(const void* gate_ptr,
                        const void* up_ptr,
                        void* out_ptr,
                        std::uint32_t rows,
                        std::uint32_t inter_dim) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone swiglu outside step");
        }
        if (hybrid_active_ && hybrid_cpu_phase_) {
            (void)gate_ptr;
            (void)up_ptr;
            (void)out_ptr;
            if (auto st = hybrid_->cpu_swiglu(rows, inter_dim); !st.ok()) {
                return abort_with(st);
            }
            return core::Status::Ok();
        }
        if (replaying_body_ || replaying_head_) {
            return core::Status::Ok();
        }
        xq_valid_ = false;
        flush_pending_fuse();

        std::size_t g_off = 0, u_off = 0, o_off = 0;
        if (!resolve_scratch_offset(gate_ptr, g_off) || !resolve_scratch_offset(up_ptr, u_off) ||
            !resolve_scratch_offset(out_ptr, o_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds swiglu ptr"));
        }
        cuda_kernels::launch_swiglu_f16(
            d_scratch_ + g_off, d_scratch_ + u_off, d_scratch_ + o_off, rows * inter_dim, stream_);
        return core::Status::Ok();
    }

    core::Status add_residual(const void* addend_ptr,
                              void* accum_io_ptr,
                              std::uint32_t count) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone add_residual outside step");
        }
        if (hybrid_active_ && hybrid_cpu_phase_) {
            (void)addend_ptr;
            (void)accum_io_ptr;
            if (auto st = hybrid_->cpu_add_residual(count); !st.ok()) {
                return abort_with(st);
            }
            ++hybrid_cur_layer_;
            return core::Status::Ok();
        }
        if (replaying_body_ || replaying_head_) {
            return core::Status::Ok();
        }
        flush_pending_fuse();

        std::size_t add_off = 0, acc_off = 0;
        if (!resolve_scratch_offset(addend_ptr, add_off) ||
            !resolve_scratch_offset(accum_io_ptr, acc_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds add_residual ptr"));
        }
        cuda_kernels::launch_add_residual_f16(
            d_scratch_ + add_off, d_scratch_ + acc_off, count, stream_);
        return core::Status::Ok();
    }

    core::Status moe_router_topk(const void* hidden_ptr,
                                   const core::DeviceSlice& router_w,
                                   std::int32_t* topk_ids_out,
                                   float* topk_weights_out,
                                   std::uint32_t num_tokens,
                                   std::uint32_t hidden_size,
                                   std::uint32_t num_experts,
                                   std::uint32_t top_k,
                                   bool norm_topk_prob) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone moe_router_topk outside step");
        }
        if (replaying_body_) {
            return core::Status::Ok();
        }
        flush_pending_fuse();

        if (num_experts > 256U) {
            return abort_with(core::Status::NotSupported("CUDA MoE router supports <= 256 experts"));
        }
        std::size_t h_off = 0, ids_off = 0, w_off = 0;
        if (!router_w.ptr || !resolve_scratch_offset(hidden_ptr, h_off) ||
            !resolve_scratch_offset(topk_ids_out, ids_off) ||
            !resolve_scratch_offset(topk_weights_out, w_off)) {
            return abort_with(core::Status::InvalidArgument("Invalid moe_router_topk buffers"));
        }
        cuda_kernels::launch_moe_router_topk_f32(
            d_scratch_ + h_off, static_cast<const float*>(router_w.ptr),
            reinterpret_cast<std::int32_t*>(d_scratch_ + ids_off),
            reinterpret_cast<float*>(d_scratch_ + w_off), num_tokens, hidden_size, num_experts,
            top_k, norm_topk_prob, stream_);
        return core::Status::Ok();
    }

    core::Status moe_grouped_forward_and_combine(
        const void* hidden_ptr,
        const std::vector<core::ExpertWeightsHandles>& experts,
        const std::int32_t* topk_ids,
        const float* topk_weights,
        void* expert_gate_scratch,
        void* expert_up_scratch,
        void* expert_out_scratch,
        void* out_accum,
        std::uint32_t num_tokens,
        std::uint32_t hidden_size,
        std::uint32_t moe_inter_size,
        std::uint32_t top_k) override {
        if (!step_active_ || experts.empty()) {
            return abort_with(core::Status::InvalidArgument("Invalid MoE grouped forward state"));
        }
        if (replaying_body_) {
            return core::Status::Ok();
        }
        flush_pending_fuse();

        std::size_t h_off = 0, ids_off = 0, tw_off = 0, eg_off = 0, eu_off = 0, eo_off = 0,
                    acc_off = 0;
        if (!resolve_scratch_offset(hidden_ptr, h_off) ||
            !resolve_scratch_offset(topk_ids, ids_off) ||
            !resolve_scratch_offset(topk_weights, tw_off) ||
            !resolve_scratch_offset(expert_gate_scratch, eg_off) ||
            !resolve_scratch_offset(expert_up_scratch, eu_off) ||
            !resolve_scratch_offset(expert_out_scratch, eo_off) ||
            !resolve_scratch_offset(out_accum, acc_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds MoE scratch ptr"));
        }

        const std::uint32_t total_slots = num_tokens * top_k;

        if (experts[0].gate_proj.layout == core::QuantLinearLayout::GgufBlocks) {
            return moe_grouped_forward_gguf(experts, num_tokens, hidden_size, moe_inter_size,
                                            top_k, h_off, ids_off, tw_off, acc_off);
        }

        if (!hetero_offload_active_) {
            const auto* gw0 = static_cast<const CudaQuantLinearWeight*>(experts[0].gate_proj.impl);
            const auto* uw0 = static_cast<const CudaQuantLinearWeight*>(experts[0].up_proj.impl);
            const auto* dw0 = static_cast<const CudaQuantLinearWeight*>(experts[0].down_proj.impl);
            if (!gw0 || !uw0 || !dw0) {
                return abort_with(core::Status::InvalidArgument("Null MoE expert CUDA handle"));
            }

            auto encode_moe_proj = [&](const CudaQuantLinearWeight* cw, std::size_t x_off,
                                       std::size_t y_off, std::uint32_t x_per_slot) {
                cuda_kernels::CudaMoeQuantLinearParams mp{
                    cw->in_features,
                    cw->out_features,
                    cw->group_size,
                    cw->in_features / cw->group_size,
                    total_slots,
                    top_k,
                    (cw->zero_mode == core::QuantZeroMode::AsymmetricPerGroup) ? 1U : 0U,
                    cw->has_bias ? 1U : 0U,
                    cw->in_features / 8U,
                    x_per_slot,
                    cw->w_stride_words,
                    cw->sz_stride_elems,
                };
                cuda_kernels::launch_moe_linear_indirect_w4a16(
                    cw->d_w_u32, cw->d_scales_f16, cw->d_qzeros_u8, cw->d_bias_f32,
                    d_scratch_ + x_off, reinterpret_cast<const std::int32_t*>(d_scratch_ + ids_off),
                    d_scratch_ + y_off, mp, stream_);
            };

            // Fixed-grid GPU-indirect gate/up -> SwiGLU -> down -> weighted combine.
            encode_moe_proj(gw0, h_off, eg_off, 0U);
            encode_moe_proj(uw0, h_off, eu_off, 0U);
            cuda_kernels::launch_swiglu_f16(
                d_scratch_ + eg_off, d_scratch_ + eu_off, d_scratch_ + eg_off,
                total_slots * moe_inter_size, stream_);
            encode_moe_proj(dw0, eg_off, eo_off, 1U);
            cuda_kernels::launch_moe_weighted_reduce_f16(
                d_scratch_ + eo_off, reinterpret_cast<const float*>(d_scratch_ + tw_off),
                d_scratch_ + acc_off, num_tokens, hidden_size, top_k, stream_);
            return core::Status::Ok();
        }

        // Hetero Dual-Track execution path (RFC-003 §3.1 strict race-free ordering).
        const std::size_t x_bytes =
            static_cast<std::size_t>(num_tokens) * hidden_size * sizeof(std::uint16_t);
        const std::size_t ids_bytes = static_cast<std::size_t>(total_slots) * sizeof(std::int32_t);
        const std::size_t tw_bytes = static_cast<std::size_t>(total_slots) * sizeof(float);

        cudaEventRecord(ev_router_ready_, stream_);
        cudaStreamWaitEvent(stream_xfer_, ev_router_ready_, 0);

        auto* h_base = static_cast<std::uint8_t*>(h_pinned_hetero_swap_);
        auto* h_topk_ids = reinterpret_cast<std::int32_t*>(h_base + swap_layout_.h_topk_ids_off);
        auto* h_topk_w = reinterpret_cast<float*>(h_base + swap_layout_.h_topk_w_off);
        auto* h_x_norm = reinterpret_cast<std::uint16_t*>(h_base + swap_layout_.h_x_off);
        auto* h_hot_off256 =
            reinterpret_cast<std::uint32_t*>(h_base + swap_layout_.h_hot_off256_off);
        auto* h_cold_accum =
            reinterpret_cast<std::uint16_t*>(h_base + swap_layout_.h_cold_accum_off);
        auto* h_gather_toks =
            reinterpret_cast<std::int32_t*>(h_base + swap_layout_.h_gather_toks_off);
        auto* h_gather_w = reinterpret_cast<float*>(h_base + swap_layout_.h_gather_w_off);

        cudaMemcpyAsync(h_topk_ids, d_scratch_ + ids_off, ids_bytes, cudaMemcpyDeviceToHost,
                        stream_xfer_);
        cudaMemcpyAsync(h_topk_w, d_scratch_ + tw_off, tw_bytes, cudaMemcpyDeviceToHost,
                        stream_xfer_);
        const bool may_run_track_a =
            (hetero_plan_.effective_policy == core::HeteroModePolicy::CpuCold) ||
            (hetero_plan_.effective_policy == core::HeteroModePolicy::Auto &&
             num_tokens < hetero_plan_.crossover_batch_size) ||
            (d_trackb_buf_[0] == nullptr);
        if (may_run_track_a) {
            cudaMemcpyAsync(h_x_norm, d_scratch_ + h_off, x_bytes, cudaMemcpyDeviceToHost,
                            stream_xfer_);
        }
        if (cudaStreamSynchronize(stream_xfer_) != cudaSuccess) {
            return abort_with(core::Status::InternalError("CUDA hetero D2H sync failed"));
        }

        cold_slots_.clear();
        bool all_hit = true;
        bool has_any_hot = false;
        for (std::uint32_t slot = 0; slot < total_slots; ++slot) {
            const std::int32_t exp_id = h_topk_ids[slot];
            if (exp_id < 0 || static_cast<std::size_t>(exp_id) >= experts.size()) {
                h_hot_off256[slot] = 0xFFFFFFFFU;
                continue;
            }
            const auto* gw =
                static_cast<const CudaQuantLinearWeight*>(experts[exp_id].gate_proj.impl);
            const std::int32_t exp_key = gw ? gw->expert_key : -1;
            const std::int32_t existing = (exp_key >= 0) ? arena_.find_expert_page(exp_key) : -1;
            if (existing >= 0) {
                bool hit = false;
                (void)arena_.acquire_expert_slot(exp_key, hetero_step_id_, hit);
                const std::uint32_t pid = static_cast<std::uint32_t>(existing);
                arena_.pin_page(pid);
                pinned_arena_pages_this_step_.push_back(pid);
                h_hot_off256[slot] = static_cast<std::uint32_t>(arena_.page_offset_bytes(pid) >> 8);
                has_any_hot = true;
                ++hetero_hot_hits_;
            } else {
                all_hit = false;
                h_hot_off256[slot] = 0xFFFFFFFFU;
                ++hetero_hot_misses_;
                if (exp_key >= 0 &&
                    static_cast<std::size_t>(exp_key) < hetero_miss_counts_.size()) {
                    ++hetero_miss_counts_[static_cast<std::size_t>(exp_key)];
                }
                cold_slots_.push_back(ColdSlotItem{slot / top_k, h_topk_w[slot], exp_id, exp_key});
            }
        }

        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);
        auto* d_hot_off256 =
            reinterpret_cast<std::uint32_t*>(d_hetero_swap_ + swap_layout_.hot_off256_off);
        auto run_hot_on_compute = [&]() {
            cudaMemcpyAsync(d_hot_off256, h_hot_off256, total_slots * sizeof(std::uint32_t),
                            cudaMemcpyHostToDevice, stream_);
            cuda_kernels::CudaMoeQuantLinearParams mp_gu{
                hidden_size,
                moe_inter_size,
                cfg_.group_size,
                hidden_size / cfg_.group_size,
                total_slots,
                top_k,
                asym ? 1U : 0U,
                0U,
                hidden_size / 8U,
                0U,
                0U,
                0U,
            };
            cuda_kernels::launch_moe_arena_linear_w4a16(
                d_arena_, d_hot_off256, expert_blob_layout_.gate_w_off,
                expert_blob_layout_.gate_s_off, expert_blob_layout_.gate_qz_off,
                d_scratch_ + h_off, d_scratch_ + eg_off, mp_gu, stream_);
            cuda_kernels::launch_moe_arena_linear_w4a16(
                d_arena_, d_hot_off256, expert_blob_layout_.up_w_off,
                expert_blob_layout_.up_s_off, expert_blob_layout_.up_qz_off,
                d_scratch_ + h_off, d_scratch_ + eu_off, mp_gu, stream_);
            cuda_kernels::launch_swiglu_f16(
                d_scratch_ + eg_off, d_scratch_ + eu_off, d_scratch_ + eg_off,
                total_slots * moe_inter_size, stream_);
            cuda_kernels::CudaMoeQuantLinearParams mp_dn{
                moe_inter_size,
                hidden_size,
                cfg_.group_size,
                moe_inter_size / cfg_.group_size,
                total_slots,
                top_k,
                asym ? 1U : 0U,
                0U,
                moe_inter_size / 8U,
                1U,
                0U,
                0U,
            };
            cuda_kernels::launch_moe_arena_linear_w4a16(
                d_arena_, d_hot_off256, expert_blob_layout_.down_w_off,
                expert_blob_layout_.down_s_off, expert_blob_layout_.down_qz_off,
                d_scratch_ + eg_off, d_scratch_ + eo_off, mp_dn, stream_);
            cuda_kernels::launch_moe_weighted_reduce_f16(
                d_scratch_ + eo_off, reinterpret_cast<const float*>(d_scratch_ + tw_off),
                d_scratch_ + acc_off, num_tokens, hidden_size, top_k, stream_, d_hot_off256);
        };

        core::HeteroStepTrack track = hetero_plan_.select_step_track(num_tokens, all_hit);
        if (track == core::HeteroStepTrack::TrackB_DoubleBufDma && d_trackb_buf_[0] == nullptr) {
            track = core::HeteroStepTrack::TrackA_CpuInPlace;
        }

        if (track == core::HeteroStepTrack::FullGpuResident) {
            if (has_any_hot) {
                run_hot_on_compute();
            } else {
                cudaMemsetAsync(d_scratch_ + acc_off, 0, x_bytes, stream_);
            }
            return core::Status::Ok();
        }

        if (track == core::HeteroStepTrack::TrackA_CpuInPlace) {
            // 1) Launch Hot Experts on stream_ FIRST (overlaps with CPU cold work).
            if (has_any_hot) {
                run_hot_on_compute();
            }

            // 2) Run Cold Experts in-place on Host RAM (zero cold weight PCIe H2D!).
            cpu_cold_specs_.clear();
            for (const auto& cs : cold_slots_) {
                if (cs.exp_key < 0) {
                    continue;
                }
                cpu_cold_specs_.push_back(CpuColdSlotSpec{
                    cs.tok_idx,
                    cs.weight,
                    host_cold_base_ + static_cast<std::size_t>(cs.exp_key) *
                                           expert_blob_layout_.total_bytes,
                });
            }
            if (!cpu_cold_specs_.empty()) {
                cpu_cold_runner_.evaluate_cold_experts_f16(
                    h_x_norm, num_tokens, cpu_cold_specs_.data(),
                    static_cast<std::uint32_t>(cpu_cold_specs_.size()), expert_blob_layout_,
                    h_cold_accum);
                hetero_cpu_cold_evals_ += cpu_cold_specs_.size();

                // 3) AFTER CPU finishes: H2D accum -> Record(ev_cpu_done_) -> Wait(stream_).
                void* h2d_dst =
                    has_any_hot ? static_cast<void*>(d_hetero_swap_ + swap_layout_.cold_accum_off)
                                : static_cast<void*>(d_scratch_ + acc_off);
                cudaMemcpyAsync(h2d_dst, h_cold_accum, x_bytes, cudaMemcpyHostToDevice,
                                stream_xfer_);
                cudaEventRecord(ev_cpu_done_, stream_xfer_);
                cudaStreamWaitEvent(stream_, ev_cpu_done_, 0);
                if (has_any_hot) {
                    cuda_kernels::launch_add_residual_f16(
                        d_hetero_swap_ + swap_layout_.cold_accum_off, d_scratch_ + acc_off,
                        num_tokens * hidden_size, stream_);
                }
            } else if (!has_any_hot) {
                cudaMemsetAsync(d_scratch_ + acc_off, 0, x_bytes, stream_);
            }
            return core::Status::Ok();
        }

        // Track B: Batched Double-Buffered Ping-Pong PCIe DMA + optional LRU-2 promotion.
        if (has_any_hot) {
            run_hot_on_compute();
        } else {
            cudaMemsetAsync(d_scratch_ + acc_off, 0, x_bytes, stream_);
        }

        if (cold_slots_.empty()) {
            return core::Status::Ok();
        }

        std::sort(cold_slots_.begin(), cold_slots_.end(),
                  [](const ColdSlotItem& a, const ColdSlotItem& b) {
                      if (a.exp_key != b.exp_key) {
                          return a.exp_key < b.exp_key;
                      }
                      return a.tok_idx < b.tok_idx;
                  });

        const std::uint32_t cold_n = static_cast<std::uint32_t>(cold_slots_.size());
        for (std::uint32_t i = 0; i < cold_n; ++i) {
            h_gather_toks[i] = static_cast<std::int32_t>(cold_slots_[i].tok_idx);
            h_gather_w[i] = cold_slots_[i].weight;
        }
        auto* d_gather_toks =
            reinterpret_cast<std::int32_t*>(d_hetero_swap_ + swap_layout_.gather_toks_off);
        auto* d_gather_w = reinterpret_cast<float*>(d_hetero_swap_ + swap_layout_.gather_w_off);
        void* d_gather_x = d_hetero_swap_ + swap_layout_.gather_x_off;
        cudaMemcpyAsync(d_gather_toks, h_gather_toks, cold_n * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_gather_w, h_gather_w, cold_n * sizeof(float), cudaMemcpyHostToDevice,
                        stream_);

        cold_groups_.clear();
        std::uint32_t g_start = 0;
        while (g_start < cold_n) {
            const std::int32_t ek = cold_slots_[g_start].exp_key;
            std::uint32_t g_end = g_start + 1U;
            while (g_end < cold_n && cold_slots_[g_end].exp_key == ek) {
                ++g_end;
            }
            if (ek >= 0) {
                cold_groups_.push_back(ColdGroupSpan{ek, g_start, g_end - g_start});
            }
            g_start = g_end;
        }
        if (cold_groups_.empty()) {
            return core::Status::Ok();
        }

        auto stage_group_async = [&](std::size_t gi) {
            const std::uint32_t p = static_cast<std::uint32_t>(gi & 1U);
            if (trackb_compute_armed_[p]) {
                cudaEventSynchronize(ev_trackb_compute_done_[p]);
                trackb_compute_armed_[p] = false;
            }
            const std::int32_t ek = cold_groups_[gi].exp_key;
            const std::uint8_t* src_blob =
                host_cold_base_ + static_cast<std::size_t>(ek) * expert_blob_layout_.total_bytes;
            std::memcpy(h_pinned_trackb_[p], src_blob, expert_blob_layout_.total_bytes);
            cudaMemcpyAsync(d_trackb_buf_[p], h_pinned_trackb_[p],
                            expert_blob_layout_.total_bytes, cudaMemcpyHostToDevice,
                            stream_xfer_);
            cudaEventRecord(ev_trackb_ready_[p], stream_xfer_);
            hetero_pcie_cold_h2d_bytes_ += expert_blob_layout_.total_bytes;
        };

        stage_group_async(0);
        const std::uint32_t asym_u = asym ? 1U : 0U;
        const std::uint32_t gs = cfg_.group_size;

        for (std::size_t gi = 0; gi < cold_groups_.size(); ++gi) {
            if (gi + 1U < cold_groups_.size()) {
                stage_group_async(gi + 1U);
            }
            const std::uint32_t p = static_cast<std::uint32_t>(gi & 1U);
            cudaStreamWaitEvent(stream_, ev_trackb_ready_[p], 0);

            const auto& grp = cold_groups_[gi];
            const std::uint32_t M = grp.count;
            const std::uint8_t* exp_dev = d_trackb_buf_[p];

            cuda_kernels::launch_gather_rows_f16(d_scratch_ + h_off, d_gather_toks + grp.start,
                                                 d_gather_x, M, hidden_size, stream_);

            cuda_kernels::CudaQuantLinearParams gp{hidden_size, moe_inter_size, gs,
                                                    hidden_size / gs, M, asym_u, 0U,
                                                    hidden_size / 8U};
            cuda_kernels::launch_linear_w4a16(
                reinterpret_cast<const std::uint32_t*>(exp_dev + expert_blob_layout_.gate_w_off),
                exp_dev + expert_blob_layout_.gate_s_off,
                asym ? (exp_dev + expert_blob_layout_.gate_qz_off) : nullptr, nullptr, d_gather_x,
                d_scratch_ + eg_off, gp, stream_);
            cuda_kernels::launch_linear_w4a16(
                reinterpret_cast<const std::uint32_t*>(exp_dev + expert_blob_layout_.up_w_off),
                exp_dev + expert_blob_layout_.up_s_off,
                asym ? (exp_dev + expert_blob_layout_.up_qz_off) : nullptr, nullptr, d_gather_x,
                d_scratch_ + eu_off, gp, stream_);
            cuda_kernels::launch_swiglu_f16(d_scratch_ + eg_off, d_scratch_ + eu_off,
                                            d_scratch_ + eg_off, M * moe_inter_size, stream_);

            cuda_kernels::CudaQuantLinearParams dp{moe_inter_size, hidden_size, gs,
                                                    moe_inter_size / gs, M, asym_u, 0U,
                                                    moe_inter_size / 8U};
            cuda_kernels::launch_linear_w4a16(
                reinterpret_cast<const std::uint32_t*>(exp_dev + expert_blob_layout_.down_w_off),
                exp_dev + expert_blob_layout_.down_s_off,
                asym ? (exp_dev + expert_blob_layout_.down_qz_off) : nullptr, nullptr,
                d_scratch_ + eg_off, d_scratch_ + eo_off, dp, stream_);
            cuda_kernels::launch_moe_scatter_weighted_add_f16(
                d_scratch_ + eo_off, d_gather_w + grp.start, d_gather_toks + grp.start,
                d_scratch_ + acc_off, M, hidden_size, stream_);

            if (hetero_plan_.effective_policy == core::HeteroModePolicy::Auto &&
                hetero_plan_.hot_expert_slots > 0 && grp.exp_key >= 0 &&
                static_cast<std::size_t>(grp.exp_key) < hetero_miss_counts_.size() &&
                hetero_miss_counts_[static_cast<std::size_t>(grp.exp_key)] >= 2U) {
                bool already_hit = false;
                auto prom_res =
                    arena_.acquire_expert_slot(grp.exp_key, hetero_step_id_, already_hit);
                if (prom_res.ok()) {
                    const std::uint32_t pid = prom_res.value();
                    arena_.pin_page(pid);
                    pinned_arena_pages_this_step_.push_back(pid);
                    if (!already_hit) {
                        cudaMemcpyAsync(d_arena_ + arena_.page_offset_bytes(pid), exp_dev,
                                        expert_blob_layout_.total_bytes, cudaMemcpyDeviceToDevice,
                                        stream_);
                    }
                    arena_.set_promoting(pid, false);
                }
            }

            cudaEventRecord(ev_trackb_compute_done_[p], stream_);
            trackb_compute_armed_[p] = true;
        }
        return core::Status::Ok();
    }

    core::Status moe_shared_expert_add(const void* hidden_ptr,
                                       const core::ExpertWeightsHandles& shared_expert,
                                       const core::DeviceSlice& shared_expert_gate_w,
                                       void* shared_gate_scratch,
                                       void* shared_up_scratch,
                                       void* shared_out_scratch,
                                       void* accum_io_ptr,
                                       std::uint32_t num_tokens,
                                       std::uint32_t hidden_size,
                                       std::uint32_t shared_inter_size) override {
        if (replaying_body_) {
            return core::Status::Ok();
        }
        if (auto st = linear_quant(
                hidden_ptr, shared_expert.gate_proj, shared_gate_scratch, num_tokens);
            !st.ok()) {
            return st;
        }
        if (auto st = linear_quant(
                hidden_ptr, shared_expert.up_proj, shared_up_scratch, num_tokens);
            !st.ok()) {
            return st;
        }
        if (auto st = swiglu(shared_gate_scratch, shared_up_scratch, shared_gate_scratch,
                             num_tokens, shared_inter_size);
            !st.ok()) {
            return st;
        }
        if (auto st = linear_quant(
                shared_gate_scratch, shared_expert.down_proj, shared_out_scratch, num_tokens);
            !st.ok()) {
            return st;
        }

        std::size_t h_off = 0, so_off = 0, acc_off = 0;
        if (!resolve_scratch_offset(hidden_ptr, h_off) ||
            !resolve_scratch_offset(shared_out_scratch, so_off) ||
            !resolve_scratch_offset(accum_io_ptr, acc_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds shared_expert ptr"));
        }
        cuda_kernels::launch_moe_shared_gate_combine_f16(
            d_scratch_ + h_off, static_cast<const float*>(shared_expert_gate_w.ptr),
            d_scratch_ + so_off, d_scratch_ + acc_off, num_tokens, hidden_size,
            shared_expert_gate_w.ptr != nullptr, stream_);
        return core::Status::Ok();
    }

    core::Status gather_rows(const void* src_ptr,
                             const std::int32_t* row_indices,
                             void* dst_ptr,
                             std::uint32_t num_rows,
                             std::uint32_t row_elems) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone gather_rows outside step");
        }
        if (hybrid_active_ && hybrid_cpu_phase_) {
            (void)src_ptr;
            (void)dst_ptr;
            if (auto st = hybrid_->cpu_gather_rows(row_indices, num_rows, row_elems);
                !st.ok()) {
                return abort_with(st);
            }
            hybrid_final_stage_ = true;
            return core::Status::Ok();
        }
        if (num_rows == 0 || num_rows > std::max<std::uint32_t>(8U, opts_.max_seqs)) {
            return abort_with(core::Status::InvalidArgument("gather_rows num_rows out of bounds"));
        }
        flush_pending_fuse();
        pending_embed_residual_mirror_ = false;

        // Finalize Body CUDA Graph boundary before Head starts.
        if (capturing_body_) {
            cudaGraph_t raw_graph = nullptr;
            const cudaError_t body_end = cudaStreamEndCapture(stream_, &raw_graph);
            capturing_body_ = false;
            if (body_end != cudaSuccess) {
                if (raw_graph) cudaGraphDestroy(raw_graph);
                return abort_with(core::Status::InternalError(
                    std::string("CUDA body graph capture failed: ") + cudaGetErrorString(body_end)));
            }
            if (raw_graph != nullptr) {
                cudaGraphExec_t exec = nullptr;
                const cudaError_t bi =
                    cudaGraphInstantiate(&exec, raw_graph, nullptr, nullptr, 0);
                if (graph_debug_enabled())
                    std::fprintf(stderr, "[gdbg] body instantiate %s tok=%u\n",
                                 bi == cudaSuccess ? "ok" : cudaGetErrorString(bi), body_bucket_);
                if (bi == cudaSuccess) {
                    graph_body_[body_bucket_] = exec;
                    const cudaError_t gl = cudaGraphLaunch(exec, stream_);
                    if (gl != cudaSuccess)
                        return abort_with(core::Status::InternalError(
                            std::string("CUDA body graph launch failed: ") + cudaGetErrorString(gl)));
                    // A pending graph launch blocks cudaStreamBeginCapture for the head.
                    // This runs only on the one-time capture step, never on replay.
                    (void)cudaStreamSynchronize(stream_);
                }
                cudaGraphDestroy(raw_graph);
            }
        } else if (replaying_body_) {
            replaying_body_ = false;
            ++body_graph_replays_;
            const cudaError_t gl = cudaGraphLaunch(graph_body_[body_bucket_], stream_);
            if (gl != cudaSuccess)
                return abort_with(core::Status::InternalError(
                    std::string("CUDA body graph replay failed: ") + cudaGetErrorString(gl)));
        }

        const std::size_t idx_b = static_cast<std::size_t>(num_rows) * sizeof(std::int32_t);
        std::memcpy(meta_host_ptr(meta_layout_.last_token_indices_off), row_indices, idx_b);

        if (graph_debug_enabled()) {
            std::fprintf(stderr,
                         "[gdbg] gather step_tok=%u rows=%u dec=%d body_replays=%llu head_replays=%llu\n",
                         step_num_tokens_, num_rows, static_cast<int>(step_decode_shape_),
                         static_cast<unsigned long long>(body_graph_replays_),
                         static_cast<unsigned long long>(graph_replays_));
        }
        if (step_decode_shape_ && !tiered_kv_.active && !partial_stage_ &&
            !gguf_moe_ && hetero_plan_.full_gpu_resident && opts_.enable_cuda_graphs &&
            is_decode_bucket(step_num_tokens_) && num_rows <= 8U) {
            head_seqs_ = num_rows;
            if (graph_head_[step_num_tokens_][num_rows] != nullptr) {
                replaying_head_ = true;
                return core::Status::Ok();
            }
            const cudaError_t hb = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
            if (hb == cudaSuccess) {
                capturing_head_ = true;
            } else {
                std::fprintf(stderr, "[weft] head BeginCapture failed: %s\n", cudaGetErrorString(hb));
                // Head capture is an optional optimization; fall back to eager execution
                // instead of leaving a sticky CUDA error for the next launch.
                (void)cudaGetLastError();
            }
        }

        std::size_t src_off = 0, dst_off = 0;
        if (!resolve_scratch_offset(src_ptr, src_off) ||
            !resolve_scratch_offset(dst_ptr, dst_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds gather_rows ptr"));
        }
        cudaMemcpyAsync(d_meta_ + meta_layout_.last_token_indices_off,
                        meta_host_ptr(meta_layout_.last_token_indices_off), idx_b,
                        cudaMemcpyHostToDevice, stream_);
        cuda_kernels::launch_gather_rows_f16(
            d_scratch_ + src_off,
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.last_token_indices_off),
            d_scratch_ + dst_off, num_rows, row_elems, stream_);
        return core::Status::Ok();
    }

    core::Status lm_head_logits(const void* hidden_ptr,
                                const core::DeviceSlice& lm_head_w,
                                float* logits_out,
                                std::uint32_t num_seqs,
                                std::uint32_t hidden_size,
                                std::uint32_t vocab_size) override {
        if (hybrid_active_ && !hybrid_gpu_head_phase_) {
            (void)hidden_ptr;
            (void)lm_head_w;
            if (!hybrid_cpu_phase_) {
                return abort_with(core::Status::InvalidArgument(
                    "Hybrid LM head invoked before CPU suffix"));
            }
            if (auto st = hybrid_->cpu_lm_head(logits_out, num_seqs, hidden_size, vocab_size);
                !st.ok()) {
                return abort_with(st);
            }
            hybrid_last_logits_host_ = logits_out;
            hybrid_last_logits_floats_ =
                static_cast<std::size_t>(num_seqs) * vocab_size;
            last_lm_logits_floats_ = hybrid_last_logits_floats_;
            return core::Status::Ok();
        }
        if (!lm_head_w.ptr) {
            return abort_with(core::Status::InvalidArgument("Null lm_head DeviceSlice"));
        }
        if (gguf_lm_head_ && lm_head_w.ptr == gguf_lm_head_->d_w) {
            const CudaGgufLinearWeight& gw = *gguf_lm_head_;
            cuda_kernels::CudaGgufLmHeadParams p{gw.out_features, gw.in_features, num_seqs,
                static_cast<std::uint32_t>(gw.type),
                static_cast<std::uint32_t>(gw.row_stride_bytes), gw.block_elems,
                gw.block_bytes, 0};
            if (!step_active_) {
                const std::size_t in_b =
                    static_cast<std::size_t>(num_seqs) * hidden_size * sizeof(std::uint16_t);
                const std::size_t out_b =
                    static_cast<std::size_t>(num_seqs) * vocab_size * sizeof(float);
                void* d_h = nullptr;
                float* d_l = nullptr;
                if (cudaMalloc(&d_h, in_b) != cudaSuccess ||
                    cudaMalloc(&d_l, out_b) != cudaSuccess) {
                    cudaFree(d_h);
                    cudaFree(d_l);
                    return core::Status::InternalError("GGUF lm_head CUDA alloc failed");
                }
                cudaMemcpyAsync(d_h, hidden_ptr, in_b, cudaMemcpyHostToDevice, stream_);
                const bool q8_ok =
                    cuda_kernels::gguf_mmvq_supported(p.type) &&
                    (gw.block_elems == 256U || gw.block_elems == 32U) &&
                    (hidden_size % 32U) == 0U;
                cudaError_t synced = cudaSuccess;
                if (q8_ok) {
                    const std::size_t xq_b = static_cast<std::size_t>(num_seqs) *
                                             static_cast<std::size_t>(hidden_size / 32U) *
                                             sizeof(cuda_kernels::CudaQ8Block);
                    cuda_kernels::CudaQ8Block* d_xq = nullptr;
                    if (cudaMalloc(&d_xq, xq_b) == cudaSuccess) {
                        cuda_kernels::launch_quantize_x_q8(d_h, d_xq, num_seqs, hidden_size,
                                                           stream_);
                        cuda_kernels::launch_lm_head_gguf_q8(
                            gw.d_w, d_xq, d_l, p, stream_);
                        cudaMemcpyAsync(logits_out, d_l, out_b, cudaMemcpyDeviceToHost,
                                        stream_);
                        synced = cudaStreamSynchronize(stream_);
                        cudaFree(d_xq);
                    } else {
                        cuda_kernels::launch_lm_head_gguf(gw.d_w, d_h, d_l, p, stream_);
                        cudaMemcpyAsync(logits_out, d_l, out_b, cudaMemcpyDeviceToHost,
                                        stream_);
                        synced = cudaStreamSynchronize(stream_);
                    }
                } else {
                    cuda_kernels::launch_lm_head_gguf(gw.d_w, d_h, d_l, p, stream_);
                    cudaMemcpyAsync(logits_out, d_l, out_b, cudaMemcpyDeviceToHost, stream_);
                    synced = cudaStreamSynchronize(stream_);
                }
                cudaFree(d_h);
                cudaFree(d_l);
                if (synced != cudaSuccess)
                    return core::Status::InternalError("GGUF lm_head failed");
                return core::Status::Ok();
            }
            std::size_t h_off = 0, out_off = 0;
            if (!resolve_scratch_offset(hidden_ptr, h_off) ||
                !resolve_scratch_offset(logits_out, out_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds GGUF lm_head ptr"));
            }
            last_lm_logits_off_ = out_off;
            last_lm_logits_floats_ = static_cast<std::size_t>(num_seqs) * vocab_size;
            if (replaying_head_) {
                replaying_head_ = false;
                const cudaError_t gl = cudaGraphLaunch(graph_head_[step_num_tokens_][head_seqs_], stream_);
                if (gl != cudaSuccess)
                    return abort_with(core::Status::InternalError(
                        std::string("CUDA GGUF head graph replay failed: ") + cudaGetErrorString(gl)));
                ++graph_replays_;
                return core::Status::Ok();
            }
            const bool q8_ok =
                d_xq_ != nullptr && d_xq_bytes_ > 0U &&
                cuda_kernels::gguf_mmvq_supported(p.type) &&
                (gw.block_elems == 256U || gw.block_elems == 32U) &&
                (hidden_size % 32U) == 0U &&
                static_cast<std::size_t>(num_seqs) *
                        static_cast<std::size_t>(hidden_size / 32U) *
                        sizeof(cuda_kernels::CudaQ8Block) <= d_xq_bytes_;
            if (q8_ok) {
                cuda_kernels::launch_quantize_x_q8(
                    d_scratch_ + h_off, d_xq_, num_seqs, hidden_size, stream_);
                cuda_kernels::launch_lm_head_gguf_q8(
                    gw.d_w, d_xq_, reinterpret_cast<float*>(d_scratch_ + out_off), p, stream_);
            } else {
                cuda_kernels::launch_lm_head_gguf(gw.d_w, d_scratch_ + h_off,
                    reinterpret_cast<float*>(d_scratch_ + out_off), p, stream_);
            }
            if (capturing_head_) {
                cudaGraph_t raw_graph = nullptr;
                const cudaError_t head_end = cudaStreamEndCapture(stream_, &raw_graph);
                capturing_head_ = false;
                if (head_end != cudaSuccess) {
                    (void)cudaGetLastError();
                } else if (raw_graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    const cudaError_t inst =
                        cudaGraphInstantiate(&exec, raw_graph, nullptr, nullptr, 0);
                    if (inst == cudaSuccess) {
                        graph_head_[step_num_tokens_][head_seqs_] = exec;
                        const cudaError_t gl = cudaGraphLaunch(exec, stream_);
                        if (gl != cudaSuccess)
                            return abort_with(core::Status::InternalError(
                                std::string("CUDA GGUF head graph launch failed: ") +
                                cudaGetErrorString(gl)));
                    }
                    cudaGraphDestroy(raw_graph);
                }
            }
            return core::Status::Ok();
        }
        if (step_active_) {
            std::size_t h_off = 0, out_off = 0;
            if (!resolve_scratch_offset(hidden_ptr, h_off) ||
                !resolve_scratch_offset(logits_out, out_off)) {
                return abort_with(core::Status::InvalidArgument("Out-of-bounds lm_head ptr"));
            }
            last_lm_logits_off_ = out_off;
            last_lm_logits_floats_ = static_cast<std::size_t>(num_seqs) * vocab_size;
            if (graph_debug_enabled()) {
            std::fprintf(stderr, "[gdbg] lmhead caphead=%d replayhead=%d row0=%zu\n",
                         static_cast<int>(capturing_head_), static_cast<int>(replaying_head_),
                         h_off);
        }
        if (replaying_head_) {
                replaying_head_ = false;
                const cudaError_t gl = cudaGraphLaunch(graph_head_[step_num_tokens_][head_seqs_], stream_);
                if (gl != cudaSuccess)
                    return abort_with(core::Status::InternalError(
                        std::string("CUDA head graph replay failed: ") + cudaGetErrorString(gl)));
                ++graph_replays_;
                return core::Status::Ok();
            }
            cuda_kernels::launch_lm_head_fp16(
                lm_head_w.ptr, d_scratch_ + h_off,
                reinterpret_cast<float*>(d_scratch_ + out_off), vocab_size, hidden_size,
                num_seqs, stream_);
            if (capturing_head_) {
                cudaGraph_t raw_graph = nullptr;
                const cudaError_t head_end = cudaStreamEndCapture(stream_, &raw_graph);
                capturing_head_ = false;
                if (head_end != cudaSuccess) {
                    if (graph_debug_enabled())
                        std::fprintf(stderr, "[gdbg] head EndCapture failed: %s\n",
                                     cudaGetErrorString(head_end));
                    (void)cudaGetLastError();
                } else if (raw_graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    const cudaError_t inst =
                        cudaGraphInstantiate(&exec, raw_graph, nullptr, nullptr, 0);
                    if (graph_debug_enabled())
                        std::fprintf(stderr, "[gdbg] head instantiate %s tok=%u seqs=%u\n",
                                     inst == cudaSuccess ? "ok" : cudaGetErrorString(inst),
                                     step_num_tokens_, head_seqs_);
                    if (inst == cudaSuccess) {
                        graph_head_[step_num_tokens_][head_seqs_] = exec;
                        const cudaError_t gl = cudaGraphLaunch(exec, stream_);
                        if (gl != cudaSuccess)
                            return abort_with(core::Status::InternalError(
                                std::string("CUDA head graph launch failed: ") +
                                cudaGetErrorString(gl)));
                    }
                    cudaGraphDestroy(raw_graph);
                }
            }
            return core::Status::Ok();
        }

        // Standalone synchronous fallback (expects FP16 hidden, outputs FP32 logits).
        const std::size_t in_b =
            static_cast<std::size_t>(num_seqs) * hidden_size * sizeof(std::uint16_t);
        const std::size_t out_b = static_cast<std::size_t>(num_seqs) * vocab_size * sizeof(float);
        void* d_h = nullptr;
        float* d_l = nullptr;
        if (cudaMalloc(&d_h, in_b) != cudaSuccess || cudaMalloc(&d_l, out_b) != cudaSuccess) {
            cudaFree(d_h);
            cudaFree(d_l);
            return core::Status::InternalError("Standalone CUDA lm_head alloc failed");
        }
        cudaMemcpyAsync(d_h, hidden_ptr, in_b, cudaMemcpyHostToDevice, stream_);
        cuda_kernels::launch_lm_head_fp16(
            lm_head_w.ptr, d_h, d_l, vocab_size, hidden_size, num_seqs, stream_);
        cudaMemcpyAsync(logits_out, d_l, out_b, cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        cudaFree(d_l);
        cudaFree(d_h);
        return core::Status::Ok();
    }

    core::Status sample_batch(const float* logits,
                              std::uint32_t num_seqs,
                              std::uint32_t vocab_size,
                              const std::int32_t* const* history_ptrs,
                              const std::uint32_t* history_lens,
                              const core::SamplingParams& params,
                              std::uint64_t* rng_states,
                              std::int32_t* sampled_ids_out) override {
        if (!step_active_) {
            return core::Status::NotSupported("Standalone sample_batch outside step");
        }
        if (hybrid_active_ && !hybrid_gpu_head_phase_) {
            if (auto st = hybrid_->cpu_sample_batch(logits, num_seqs, vocab_size,
                                                    history_ptrs, history_lens, params,
                                                    rng_states, sampled_ids_out);
                !st.ok()) {
                return abort_with(st);
            }
            unpin_step_pages();
            step_active_ = false;
            return core::Status::Ok();
        }
        std::size_t logits_off = 0;
        if (!resolve_scratch_offset(logits, logits_off)) {
            return abort_with(core::Status::InvalidArgument("Out-of-bounds logits ptr"));
        }

        if (params.vocab_limit != 0U) {
            // A shared tokenizer domain can be smaller than either model's padded
            // LM head. Use the exact distribution path for both AR and speculation.
            if (!num_seqs || num_seqs > std::max<std::uint32_t>(8U, opts_.max_seqs) ||
                !rng_states || !sampled_ids_out)
                return core::Status::InvalidArgument("Invalid capped CUDA sampling batch");
            if (params.temperature <= 0.0f) {
                if (vocab_size != cfg_.vocab_size || !vocab_size)
                    return core::Status::InvalidArgument("Invalid capped CUDA vocabulary stride");
                if (auto st = finish_speculative_head(); !st.ok()) return st;
                auto* lengths = reinterpret_cast<std::uint32_t*>(meta_host_ptr(meta_layout_.rep_history_lens_off));
                auto* histories = reinterpret_cast<std::int32_t*>(meta_host_ptr(meta_layout_.rep_history_off));
                bool has_history = false;
                for (std::uint32_t row = 0; row < num_seqs; ++row) {
                    const auto* history = history_ptrs ? history_ptrs[row] : nullptr;
                    const std::uint32_t length = history && history_lens && params.repetition_penalty != 1.0f
                        ? history_lens[row] : 0U;
                    if (length > meta_layout_.rep_history_cap_ints)
                        return core::Status::InvalidArgument("CUDA greedy history exceeds capacity");
                    lengths[row] = length;
                    if (length) {
                        has_history = true;
                        std::memcpy(histories + static_cast<std::size_t>(row) * meta_layout_.rep_history_cap_ints,
                                    history, static_cast<std::size_t>(length) * sizeof(std::int32_t));
                    }
                }
                cudaMemcpyAsync(d_meta_ + meta_layout_.rep_history_lens_off, lengths,
                    static_cast<std::size_t>(num_seqs) * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream_);
                if (has_history)
                    cudaMemcpyAsync(d_meta_ + meta_layout_.rep_history_off, histories,
                        static_cast<std::size_t>(num_seqs) * meta_layout_.rep_history_cap_ints * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice, stream_);
                auto* device_ids = reinterpret_cast<std::int32_t*>(d_meta_ + meta_layout_.out_tokens_off);
                auto* host_ids = reinterpret_cast<std::int32_t*>(meta_host_ptr(meta_layout_.out_tokens_off));
                cuda_kernels::launch_sample_greedy(reinterpret_cast<const float*>(d_scratch_ + logits_off),
                    num_seqs, std::min(params.vocab_limit, vocab_size), vocab_size,
                    reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.rep_history_off),
                    reinterpret_cast<const std::uint32_t*>(d_meta_ + meta_layout_.rep_history_lens_off),
                    meta_layout_.rep_history_cap_ints, params.repetition_penalty, d_spec_workspace_, device_ids, stream_);
                const std::size_t bytes = static_cast<std::size_t>(num_seqs) * sizeof(std::int32_t);
                const cudaError_t copied = cudaMemcpyAsync(host_ids, device_ids, bytes, cudaMemcpyDeviceToHost, stream_);
                const cudaError_t synced = cudaStreamSynchronize(stream_);
                unpin_step_pages();
                step_active_ = false;
                if (copied != cudaSuccess || synced != cudaSuccess)
                    return core::Status::InternalError("CUDA capped greedy sampling failed");
                std::memcpy(sampled_ids_out, host_ids, bytes);
                return core::Status::Ok();
            }
            for (std::uint32_t row = 0; row < num_seqs; ++row) {
                core::DeviceSlice distribution{};
                float confidence = 0.0f;
                const auto* history = history_ptrs ? history_ptrs[row] : nullptr;
                const std::uint32_t length = history && history_lens ? history_lens[row] : 0U;
                if (auto st = snapshot_distribution(logits, row, vocab_size, history, length,
                        params, 0U, distribution, confidence, sampled_ids_out[row], rng_states[row]); !st.ok())
                    return st;
            }
            return core::Status::Ok();
        }
        const std::size_t rng_b = static_cast<std::size_t>(num_seqs) * sizeof(std::uint64_t);
        std::memcpy(meta_host_ptr(meta_layout_.rng_states_off), rng_states, rng_b);

        const std::uint32_t k_eff = std::min<std::uint32_t>(
            vocab_size, (params.top_k == 0 || params.top_k > 128U) ? 128U : params.top_k);
        const std::uint32_t stages = std::clamp<std::uint32_t>(
            (vocab_size + 255U) / 256U, 1U, kMaxSampleStages);

        cuda_kernels::CudaSampleDynamicMeta dyn{};
        dyn.is_greedy = (params.temperature <= 0.0f) ? 1U : 0U;
        dyn.top_k = k_eff;
        dyn.num_stages = stages;
        dyn.vocab_size = vocab_size;
        dyn.inv_temp = (params.temperature > 0.0f) ? (1.0f / params.temperature) : 0.0f;
        dyn.top_p = params.top_p;
        dyn.rep_penalty = params.repetition_penalty;
        std::memcpy(meta_host_ptr(meta_layout_.sample_dyn_off), &dyn, sizeof(dyn));

        auto* h_rep_lens =
            reinterpret_cast<std::uint32_t*>(meta_host_ptr(meta_layout_.rep_history_lens_off));
        auto* h_rep_hist =
            reinterpret_cast<std::int32_t*>(meta_host_ptr(meta_layout_.rep_history_off));
        std::uint32_t max_hlen = 0;
        for (std::uint32_t s = 0; s < num_seqs; ++s) {
            std::uint32_t hlen = 0;
            if (params.repetition_penalty != 1.0f && history_ptrs && history_ptrs[s] &&
                history_lens && history_lens[s] > 0) {
                hlen = std::min<std::uint32_t>(history_lens[s], meta_layout_.rep_history_cap_ints);
                std::memcpy(
                    h_rep_hist + static_cast<std::size_t>(s) * meta_layout_.rep_history_cap_ints,
                    history_ptrs[s], static_cast<std::size_t>(hlen) * sizeof(std::int32_t));
            }
            h_rep_lens[s] = hlen;
            max_hlen = std::max(max_hlen, hlen);
        }

        // Head graph (gather -> final norm -> lm_head) is finalized inside lm_head_logits,
        // so sampling always runs eagerly here against the graph-produced logits.
        cudaMemcpyAsync(d_meta_ + meta_layout_.rng_states_off,
                        meta_host_ptr(meta_layout_.rng_states_off), rng_b,
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_meta_ + meta_layout_.sample_dyn_off,
                        meta_host_ptr(meta_layout_.sample_dyn_off), sizeof(dyn),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_meta_ + meta_layout_.rep_history_lens_off,
                        meta_host_ptr(meta_layout_.rep_history_lens_off),
                        static_cast<std::size_t>(num_seqs) * sizeof(std::uint32_t),
                        cudaMemcpyHostToDevice, stream_);
        if (max_hlen > 0) {
            const std::size_t hist_bytes =
                static_cast<std::size_t>(num_seqs) * meta_layout_.rep_history_cap_ints *
                sizeof(std::int32_t);
            cudaMemcpyAsync(d_meta_ + meta_layout_.rep_history_off,
                            meta_host_ptr(meta_layout_.rep_history_off), hist_bytes,
                            cudaMemcpyHostToDevice, stream_);
        }

        // Legacy sampling applies repetition penalties in-place. Preserve the
        // original LM logits so a subsequent snapshot sees the same distribution.
        float* sampling_logits = d_spec_probabilities_ + static_cast<std::size_t>(6U) * vocab_size;
        cudaMemcpyAsync(sampling_logits, d_scratch_ + logits_off,
                        static_cast<std::size_t>(num_seqs) * vocab_size * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_);
        cuda_kernels::launch_sample_unified_f32(
            sampling_logits,
            reinterpret_cast<const cuda_kernels::CudaSampleDynamicMeta*>(
                d_meta_ + meta_layout_.sample_dyn_off),
            reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.rep_history_off),
            reinterpret_cast<const std::uint32_t*>(
                d_meta_ + meta_layout_.rep_history_lens_off),
            meta_layout_.rep_history_cap_ints, d_sample_partials_,
            reinterpret_cast<std::int32_t*>(d_meta_ + meta_layout_.out_tokens_off),
            reinterpret_cast<std::uint64_t*>(d_meta_ + meta_layout_.rng_states_off), num_seqs,
            vocab_size, kMaxSampleStages, stream_);

        // Single D2H copy of ONLY B * 4 bytes token_ids (+ B * 8 bytes RNG states) to pinned host ring.
        const std::size_t out_b = static_cast<std::size_t>(num_seqs) * sizeof(std::int32_t);
        cudaMemcpyAsync(meta_host_ptr(meta_layout_.out_tokens_off),
                        d_meta_ + meta_layout_.out_tokens_off, out_b,
                        cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(meta_host_ptr(meta_layout_.rng_states_off),
                        d_meta_ + meta_layout_.rng_states_off, rng_b,
                        cudaMemcpyDeviceToHost, stream_);
        const cudaError_t sync_err = cudaStreamSynchronize(stream_);
        unpin_step_pages();
        if (hetero_offload_active_ && (hetero_step_id_ % 8ULL) == 0ULL) {
            arena_.decay_frequencies();
        }
        step_active_ = false;
        if (sync_err != cudaSuccess) {
            return core::Status::InternalError(
                std::string("CUDA step execution failed: ") + cudaGetErrorString(sync_err));
        }

        std::memcpy(sampled_ids_out, meta_host_ptr(meta_layout_.out_tokens_off), out_b);
        std::memcpy(rng_states, meta_host_ptr(meta_layout_.rng_states_off), rng_b);
        return core::Status::Ok();
    }

    core::Status snapshot_distribution(const float* logits, std::uint32_t row,
                                       std::uint32_t vocab, const std::int32_t* history,
                                       std::uint32_t history_len, const core::SamplingParams& params,
                                       std::uint32_t snapshot_slot, core::DeviceSlice& out,
                                       float& sampled_probability, std::int32_t& sampled_id,
                                       std::uint64_t& rng) override {
        if (hybrid_active_) {
            return core::Status::NotSupported(
                "Distribution snapshots are not supported with hybrid GGUF offload");
        }
        const std::uint32_t active_vocab = params.vocab_limit ? std::min(params.vocab_limit, vocab) : vocab;
        std::size_t offset = 0;
        if (snapshot_slot >= spec_snapshots_.size() || vocab != cfg_.vocab_size || !vocab ||
            !resolve_scratch_offset(logits, offset) ||
            offset + (static_cast<std::size_t>(row) + 1U) * vocab * sizeof(float) > scratch_plan_.total_bytes ||
            history_len > meta_layout_.rep_history_cap_ints || (history_len && !history)) {
            return core::Status::InvalidArgument("Invalid CUDA distribution snapshot arguments");
        }
        if (auto st = finish_speculative_head(); !st.ok()) return st;
        if (history_len) {
            std::memcpy(meta_host_ptr(meta_layout_.rep_history_off), history,
                        static_cast<std::size_t>(history_len) * sizeof(std::int32_t));
            cudaMemcpyAsync(d_meta_ + meta_layout_.rep_history_off,
                meta_host_ptr(meta_layout_.rep_history_off),
                static_cast<std::size_t>(history_len) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_);
        }
        spec_snapshots_[snapshot_slot].vocab = active_vocab;
        auto* probabilities = static_cast<float*>(spec_snapshots_[snapshot_slot].probabilities);
        const float* row_logits = reinterpret_cast<const float*>(d_scratch_ + offset) +
            static_cast<std::size_t>(row) * vocab;
        if (params.temperature <= 0.0f) {
            // Parallel argmax + parallel exp-sum: never scan the vocabulary on one thread.
            cuda_kernels::launch_spec_greedy_distribution(
                row_logits, probabilities, active_vocab,
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.rep_history_off),
                history_len, params.repetition_penalty, d_spec_workspace_, d_spec_result_, stream_);
        } else {
            cuda_kernels::launch_spec_distribution(
                row_logits, probabilities, active_vocab,
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.rep_history_off),
                history_len, params.temperature, params.top_k, params.top_p,
                params.repetition_penalty, d_spec_workspace_, stream_);
            cuda_kernels::launch_spec_sample(probabilities, d_spec_workspace_.keys_in,
                                             active_vocab, false, rng, d_spec_result_, stream_);
        }
        cuda_kernels::CudaSpecResult result{};
        if (auto st = read_speculative_result(result); !st.ok()) return st;
        sampled_id = result.token;
        sampled_probability = result.probability;
        if (params.temperature <= 0.0f) result.rng = rng; // greedy consumes no randomness
        rng = result.rng;
        out = {&spec_snapshots_[snapshot_slot], sizeof(SpeculativeDistribution)};
        return core::Status::Ok();
    }

    core::Status verify_speculative(const float* target_logits, std::uint32_t rows,
                                    std::uint32_t vocab, const core::DeviceSlice* draft_distributions,
                                    const std::int32_t* draft_ids, std::uint32_t draft_count,
                                    const std::int32_t* history, std::uint32_t history_len,
                                    const core::SamplingParams& params, std::uint64_t& rng,
                                    std::uint32_t& accepted, std::int32_t& correction) override {
        if (hybrid_active_ && !hybrid_gpu_head_) {
            return core::Status::NotSupported(
                "Speculative verification is not supported with pure-CPU hybrid GGUF offload");
        }
        const std::uint32_t active_vocab = params.vocab_limit ? std::min(params.vocab_limit, vocab) : vocab;
        std::size_t offset = 0;
        if (!vocab || vocab != cfg_.vocab_size || draft_count > 6U || rows != draft_count + 1U ||
            !resolve_scratch_offset(target_logits, offset) ||
            offset + static_cast<std::size_t>(rows) * vocab * sizeof(float) > scratch_plan_.total_bytes ||
            history_len + static_cast<std::uint64_t>(draft_count) > meta_layout_.rep_history_cap_ints ||
            (history_len && !history) || (draft_count && (!draft_ids ||
                (params.temperature > 0.0f && !draft_distributions)))) {
            return core::Status::InvalidArgument("Invalid CUDA speculative verification arguments");
        }
        std::array<const float*, 6> draft_pointers{};
        for (std::uint32_t i = 0; i < draft_count; ++i) {
            if (draft_ids[i] < 0 || static_cast<std::uint32_t>(draft_ids[i]) >= active_vocab)
                return core::Status::InvalidArgument("Invalid CUDA draft token ID");
            if (params.temperature <= 0.0f) continue;
            const auto& slice = draft_distributions[i];
            if (!slice.ptr || slice.byte_size != sizeof(SpeculativeDistribution))
                return core::Status::InvalidArgument("Invalid CUDA draft distribution descriptor");
            const auto& d = *static_cast<const SpeculativeDistribution*>(slice.ptr);
            if (d.magic != SpeculativeDistribution::kMagic || d.backend != SpeculativeDistribution::Cuda ||
                d.vocab != active_vocab || !d.probabilities ||
                d.device != reinterpret_cast<void*>(static_cast<std::uintptr_t>(opts_.device_index) + 1U) ||
                draft_ids[i] < 0 || static_cast<std::uint32_t>(draft_ids[i]) >= active_vocab) {
                return core::Status::InvalidArgument("CUDA draft distribution backend/device mismatch");
            }
            draft_pointers[i] = static_cast<const float*>(d.probabilities);
        }
        if (auto st = finish_speculative_head(); !st.ok()) return st;
        auto* h_history = reinterpret_cast<std::int32_t*>(meta_host_ptr(meta_layout_.rep_history_off));
        if (history_len) std::memcpy(h_history, history, static_cast<std::size_t>(history_len) * sizeof(std::int32_t));
        if (draft_count) std::memcpy(h_history + history_len, draft_ids, draft_count * sizeof(std::int32_t));
        if (history_len + draft_count)
            cudaMemcpyAsync(d_meta_ + meta_layout_.rep_history_off, h_history,
                static_cast<std::size_t>(history_len + draft_count) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_);
        if (params.temperature <= 0.0f) {
            auto* device_ids = reinterpret_cast<std::int32_t*>(d_meta_ + meta_layout_.out_tokens_off);
            auto* host_ids = reinterpret_cast<std::int32_t*>(meta_host_ptr(meta_layout_.out_tokens_off));
            cuda_kernels::launch_spec_verify_greedy(reinterpret_cast<const float*>(d_scratch_ + offset),
                rows, active_vocab, vocab,
                reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.rep_history_off),
                history_len, params.repetition_penalty, d_spec_workspace_, device_ids, stream_);
            const cudaError_t copied = cudaMemcpyAsync(host_ids, device_ids,
                static_cast<std::size_t>(rows) * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_);
            const cudaError_t synced = cudaStreamSynchronize(stream_);
            unpin_step_pages();
            step_active_ = false;
            if (copied != cudaSuccess || synced != cudaSuccess)
                return core::Status::InternalError("CUDA batched greedy verification failed");
            accepted = 0U;
            while (accepted < draft_count && host_ids[accepted] == draft_ids[accepted]) ++accepted;
            correction = host_ids[accepted];
            return core::Status::Ok();
        }
        if (draft_count) {
            cudaMemcpyAsync(d_spec_drafts_, draft_pointers.data(), draft_count * sizeof(float*), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(d_spec_ids_, draft_ids, draft_count * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_);
        }
        float* target = d_spec_probabilities_ + static_cast<std::size_t>(6U) * vocab;
        for (std::uint32_t row = 0; row < rows; ++row) {
            cuda_kernels::launch_spec_distribution(reinterpret_cast<const float*>(d_scratch_ + offset) +
                static_cast<std::size_t>(row) * vocab, target + static_cast<std::size_t>(row) * vocab,
                active_vocab, reinterpret_cast<const std::int32_t*>(d_meta_ + meta_layout_.rep_history_off),
                history_len + row, params.temperature, params.top_k, params.top_p,
                params.repetition_penalty, d_spec_workspace_, stream_);
        }
        cuda_kernels::launch_spec_verify(target, d_spec_drafts_, d_spec_ids_, draft_count,
            active_vocab, vocab, params.temperature <= 0.0f, rng, d_spec_result_, stream_);
        cuda_kernels::CudaSpecResult result{};
        if (auto st = read_speculative_result(result); !st.ok()) return st;
        accepted = result.accepted;
        correction = result.token;
        rng = result.rng;
        return core::Status::Ok();
    }

private:
    // The head graph (gather_rows -> final RMSNorm -> lm_head) is finalized inside
    // lm_head_logits, so by the time sampling/verification runs the graph is already
    // launched and replayed count updated. Nothing to flush here.
    core::Status finish_speculative_head() {
        if (cudaSetDevice(static_cast<int>(opts_.device_index)) != cudaSuccess)
            return core::Status::InternalError("CUDA speculative device selection failed");
        if (capturing_head_ || replaying_head_) {
            return core::Status::InternalError("CUDA speculative head graph left pending");
        }
        return core::Status::Ok();
    }
    core::Status read_speculative_result(cuda_kernels::CudaSpecResult& result) {
        const cudaError_t copied = cudaMemcpyAsync(&result, d_spec_result_, sizeof(result),
                                                   cudaMemcpyDeviceToHost, stream_);
        const cudaError_t synced = cudaStreamSynchronize(stream_);
        unpin_step_pages();
        step_active_ = false;
        if (copied != cudaSuccess || synced != cudaSuccess)
            return core::Status::InternalError("CUDA speculative sampling execution failed");
        return core::Status::Ok();
    }
    static constexpr std::uint32_t kMaxSampleStages = 256U;

    struct PendingFuse {
        bool active = false;
        const CudaQuantLinearWeight* head = nullptr;
        const CudaQuantLinearWeight* w1 = nullptr;
        std::size_t x_off = 0;
        std::size_t y0_off = 0;
        std::size_t y1_off = 0;
        std::uint32_t batch_rows = 0;
        std::uint32_t count = 0;

        void reset() noexcept {
            active = false;
            head = nullptr;
            w1 = nullptr;
            x_off = 0;
            y0_off = 0;
            y1_off = 0;
            batch_rows = 0;
            count = 0;
        }
    };

    bool gguf_gemm_supported(core::GgmlType type) const noexcept {
        switch (type) {
            case core::GgmlType::F32:
            case core::GgmlType::F16:
            case core::GgmlType::BF16:
            case core::GgmlType::Q4_0:
            case core::GgmlType::Q5_0:
            case core::GgmlType::Q8_0:
            case core::GgmlType::Q4_K:
            case core::GgmlType::Q5_K:
            case core::GgmlType::Q6_K:
                return true;
            default:
                return false;
        }
    }

    void allocate_gemm_staging(const core::ModelConfig& cfg) noexcept {
        if (!cublas_) {
            if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
                cublas_ = nullptr;
                return;
            }
            (void)cublasSetStream(cublas_, stream_);
        }
        const std::uint64_t hidden = cfg.hidden_size;
        const std::uint64_t q_dim =
            static_cast<std::uint64_t>(cfg.num_attention_heads) * cfg.head_dim;
        std::uint64_t max_elems = 0;
        auto consider = [&](std::uint64_t out_f, std::uint64_t in_f) {
            if (out_f * in_f > max_elems) max_elems = out_f * in_f;
        };
        consider(q_dim, hidden);
        consider(hidden, q_dim);
        consider(cfg.intermediate_size, hidden);
        consider(hidden, cfg.intermediate_size);
        if (cfg.arch == core::ModelArchKind::SparseMoE) {
            consider(cfg.moe_intermediate_size, hidden);
            consider(hidden, cfg.moe_intermediate_size);
            consider(cfg.shared_expert_intermediate_size, hidden);
            consider(hidden, cfg.shared_expert_intermediate_size);
        }
        const std::size_t bytes =
            static_cast<std::size_t>(max_elems * sizeof(std::uint16_t));
        if (bytes == 0U) return;
        void* p = alloc_device_bytes(bytes);
        if (p) {
            d_gemm_weight_f16_ = p;
            gemm_staging_bytes_ = align_up(bytes, 256ULL);
        }
    }

    core::Status run_gguf_gemm(const CudaGgufLinearWeight& gw, const void* d_x, void* d_y,
                               std::uint32_t batch_rows) {
        if (!cublas_ || !d_gemm_weight_f16_) {
            return core::Status::NotSupported("cuBLAS GGUF GEMM staging unavailable");
        }
        const void* w_ptr = nullptr;
        const std::size_t row_f16_bytes =
            static_cast<std::size_t>(gw.in_features) * sizeof(std::uint16_t);
        if (gw.type == core::GgmlType::F16 && gw.row_stride_bytes == row_f16_bytes) {
            w_ptr = gw.d_w;
        } else {
            const std::size_t need =
                static_cast<std::size_t>(gw.out_features) * gw.in_features *
                sizeof(std::uint16_t);
            if (need > gemm_staging_bytes_) {
                return core::Status::NotSupported("GGUF GEMM staging too small");
            }
            cuda_kernels::CudaGgufLinearParams dp{
                gw.in_features, gw.out_features, 1U,
                static_cast<std::uint32_t>(gw.type), 0U,
                static_cast<std::uint32_t>(gw.row_stride_bytes), gw.block_elems,
                gw.block_bytes};
            cuda_kernels::launch_dequant_gguf_f16(gw.d_w, d_gemm_weight_f16_, dp, stream_);
            w_ptr = d_gemm_weight_f16_;
        }
        if (cublasSetStream(cublas_, stream_) != CUBLAS_STATUS_SUCCESS) {
            return core::Status::InternalError("cuBLASSetStream failed");
        }
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(gw.out_features), static_cast<int>(batch_rows),
            static_cast<int>(gw.in_features),
            &alpha, w_ptr, CUDA_R_16F, static_cast<int>(gw.in_features),
            d_x, CUDA_R_16F, static_cast<int>(gw.in_features),
            &beta, d_y, CUDA_R_16F, static_cast<int>(gw.out_features),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            return core::Status::InternalError(
                "cuBLAS GGUF GEMM failed (status " + std::to_string(static_cast<int>(st)) +
                ")");
        }
        if (gw.has_bias && gw.d_bias) {
            cuda_kernels::launch_bias_add_f16(d_y, gw.d_bias, batch_rows, gw.out_features,
                                              stream_);
        }
        return core::Status::Ok();
    }

    void* alloc_device_bytes(std::size_t bytes) {
        const std::size_t alloc_sz = std::max<std::size_t>(256ULL, align_up(bytes, 256ULL));
        if (vram_budget_bytes_ > 0 && allocated_vram_bytes_ + alloc_sz > vram_budget_bytes_) {
            return nullptr;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, alloc_sz) != cudaSuccess || !p) {
            return nullptr;
        }
        allocated_vram_bytes_ += alloc_sz;
        owned_dev_ptrs_.push_back(p);
        return p;
    }

    std::uint8_t* meta_host_ptr(std::size_t off) noexcept {
        return static_cast<std::uint8_t*>(h_meta_pinned_) + off;
    }

    void launch_single_linear(const CudaQuantLinearWeight* cw,
                              const void* d_x,
                              void* d_y,
                              std::uint32_t batch_rows,
                              cudaStream_t stream) {
        cuda_kernels::CudaQuantLinearParams p{
            cw->in_features,
            cw->out_features,
            cw->group_size,
            cw->in_features / cw->group_size,
            batch_rows,
            (cw->zero_mode == core::QuantZeroMode::AsymmetricPerGroup) ? 1U : 0U,
            cw->has_bias ? 1U : 0U,
            cw->in_features / 8U,
        };
        cuda_kernels::launch_linear_w4a16(
            cw->d_w_u32, cw->d_scales_f16, cw->d_qzeros_u8, cw->d_bias_f32, d_x, d_y, p, stream);
    }

    // A verification window (2..8 query rows) shares one weight read and one
    // activation fetch per four output rows. Rows == 1 keeps the AR decode path.
    void launch_fused_multi_w4a16(const CudaQuantLinearWeight* h,
                                  const void* d_x,
                                  void* y0,
                                  void* y1,
                                  void* y2,
                                  std::uint32_t batch_rows) {
        cuda_kernels::CudaFusedMultiLinearParams mp{
            h->in_features,
            h->fused_total_out,
            h->out_features,
            h->fused_p1->out_features,
            h->group_size,
            h->in_features / h->group_size,
            batch_rows,
            (h->zero_mode == core::QuantZeroMode::AsymmetricPerGroup) ? 1U : 0U,
            h->has_bias ? 1U : 0U,
            h->in_features / 8U,
        };
        cuda_kernels::launch_linear_w4a16_fused_multi(
            h->d_w_u32, h->d_scales_f16, h->d_qzeros_u8, h->d_bias_f32, d_x, y0, y1, y2, mp,
            stream_);
    }

    bool tc_eligible(const CudaQuantLinearWeight* cw) const noexcept {
        return cw && cw->in_features % 16U == 0U && cw->in_features % 8U == 0U &&
               cw->group_size >= 16U && cw->group_size % 16U == 0U &&
               cw->in_features % cw->group_size == 0U && cw->out_features > 0U;
    }

    // Pick a K-split that keeps small-N projections (Down / O) busy without
    // changing the summation order between runs.
    static std::uint32_t tc_split_for(std::uint32_t n, std::uint32_t k) noexcept {
        const std::uint32_t blocks_n = (n + 63U) / 64U;
        if (k % 512U != 0U) return 1U;
        if (blocks_n < 160U) return 8U;
        if (blocks_n < 320U && k >= 2048U) return 4U;
        return 1U;
    }

    float* ensure_tc_partial(std::size_t floats) {
        if (floats > d_tc_partial_floats_) {
            void* p = alloc_device_bytes(floats * sizeof(float));
            if (!p) return nullptr;
            d_tc_partial_ = static_cast<float*>(p);
            d_tc_partial_floats_ = floats;
        }
        return d_tc_partial_;
    }

    bool launch_tc_linear(const CudaQuantLinearWeight* cw,
                          const void* d_x,
                          void* d_y,
                          std::uint32_t rows) {
        const std::uint32_t split_k = tc_split_for(cw->out_features, cw->in_features);
        cuda_kernels::CudaTcLinearParams p{
            cw->in_features / 8U,
            cw->in_features / cw->group_size,
            cw->group_size,
            cw->out_features,
            rows,
            (cw->zero_mode == core::QuantZeroMode::AsymmetricPerGroup) ? 1U : 0U,
            cw->has_bias ? 1U : 0U,
            cw->in_features,
            split_k,
        };
        float* scratch = nullptr;
        if (split_k > 1U) {
            scratch = ensure_tc_partial(static_cast<std::size_t>(split_k) * rows * p.n);
            if (!scratch) return false;  // caller falls back to the scalar path
        }
        cuda_kernels::launch_linear_w4a16_tc(cw->d_w_u32, cw->d_scales_f16, cw->d_qzeros_u8,
                                             cw->d_bias_f32, d_x, d_y, scratch, p, stream_);
        return true;
    }

    void flush_pending_fuse() {
        if (!pending_fuse_.active) {
            return;
        }
        if (pending_fuse_.count >= 1 && pending_fuse_.head) {
            launch_single_linear(pending_fuse_.head, d_scratch_ + pending_fuse_.x_off,
                                 d_scratch_ + pending_fuse_.y0_off, pending_fuse_.batch_rows,
                                 stream_);
        }
        if (pending_fuse_.count >= 2 && pending_fuse_.w1) {
            launch_single_linear(pending_fuse_.w1, d_scratch_ + pending_fuse_.x_off,
                                 d_scratch_ + pending_fuse_.y1_off, pending_fuse_.batch_rows,
                                 stream_);
        }
        pending_fuse_.reset();
    }

    core::Status load_f32_slice(const std::string& name, core::DeviceSlice& out_slice) {
        core::LogicalTensorDescriptor desc;
        auto view_res = active_loader_->tensor_view(name, &desc);
        if (!view_res.ok()) {
            return view_res.status();
        }
        std::size_t elems = 1;
        for (auto d : desc.shape) elems *= static_cast<std::size_t>(d);
        const std::size_t bytes = elems * sizeof(float);
        void* d_buf = alloc_device_bytes(bytes);
        if (!d_buf) {
            return core::Status::NotSupported("CUDA VRAM budget exceeded loading: " + name);
        }

        const std::uint8_t* raw = view_res.value();
        if (desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
            if (auto st = staging_ring_.upload_host_span_chunked(d_buf, raw, bytes); !st.ok()) {
                return st;
            }
        } else if (desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
            tmp_f32_.resize(elems);
            const auto* s16 = reinterpret_cast<const std::uint16_t*>(raw);
            for (std::size_t i = 0; i < elems; ++i) tmp_f32_[i] = fp16_to_f32(s16[i]);
            if (auto st = staging_ring_.upload_host_span_chunked(d_buf, tmp_f32_.data(), bytes);
                !st.ok()) {
                return st;
            }
        } else if (desc.source_format == core::SourceQuantFormat::SafetensorsBf16) {
            tmp_f32_.resize(elems);
            const auto* s16 = reinterpret_cast<const std::uint16_t*>(raw);
            for (std::size_t i = 0; i < elems; ++i) tmp_f32_[i] = bf16_to_f32(s16[i]);
            if (auto st = staging_ring_.upload_host_span_chunked(d_buf, tmp_f32_.data(), bytes);
                !st.ok()) {
                return st;
            }
        } else {
            return core::Status::InvalidArgument("Unsupported float dtype for " + name);
        }
        active_loader_->release_shard_pages(desc.shard_index, desc.byte_offset, desc.byte_size);

        out_slice.ptr = d_buf;
        out_slice.byte_size = bytes;
        stats_.total_resident_weight_bytes += bytes;
        return core::Status::Ok();
    }

    core::Status load_fp16_slice(const core::SafetensorsWeightLoader& loader,
                                 const std::string& name,
                                 core::DeviceSlice& out_slice) {
        core::LogicalTensorDescriptor desc;
        auto view_res = loader.tensor_view(name, &desc);
        if (!view_res.ok()) {
            return view_res.status();
        }
        std::size_t elems = 1;
        for (auto d : desc.shape) elems *= static_cast<std::size_t>(d);
        const std::size_t bytes = elems * sizeof(std::uint16_t);
        void* d_buf = alloc_device_bytes(bytes);
        if (!d_buf) {
            return core::Status::NotSupported("CUDA VRAM budget exceeded loading: " + name);
        }

        const std::uint8_t* raw = view_res.value();
        if (desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
            if (auto st = staging_ring_.upload_host_span_chunked(d_buf, raw, bytes); !st.ok()) {
                return st;
            }
        } else if (desc.source_format == core::SourceQuantFormat::SafetensorsBf16 ||
                   desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
            // Stream row/chunk conversions through the 64 MiB pinned ring cleanly.
            constexpr std::size_t kChunkElems = PinnedStagingRing::kSlotBytes / sizeof(std::uint16_t);
            std::size_t off_e = 0;
            while (off_e < elems) {
                const std::size_t n = std::min(kChunkElems, elems - off_e);
                std::uint8_t* slot = staging_ring_.acquire_slot(n * sizeof(std::uint16_t));
                auto* dst16 = reinterpret_cast<std::uint16_t*>(slot);
                if (desc.source_format == core::SourceQuantFormat::SafetensorsBf16) {
                    const auto* s16 = reinterpret_cast<const std::uint16_t*>(raw) + off_e;
                    for (std::size_t i = 0; i < n; ++i) dst16[i] = f32_to_fp16(bf16_to_f32(s16[i]));
                } else {
                    const auto* s32 = reinterpret_cast<const float*>(raw) + off_e;
                    for (std::size_t i = 0; i < n; ++i) dst16[i] = f32_to_fp16(s32[i]);
                }
                if (auto st = staging_ring_.submit_slot_async(
                        static_cast<std::uint16_t*>(d_buf) + off_e, n * sizeof(std::uint16_t));
                    !st.ok()) {
                    return st;
                }
                off_e += n;
            }
        } else {
            return core::Status::InvalidArgument("Unsupported FP16 slice dtype for " + name);
        }
        loader.release_shard_pages(desc.shard_index, desc.byte_offset, desc.byte_size);

        out_slice.ptr = d_buf;
        out_slice.byte_size = bytes;
        stats_.total_resident_weight_bytes += bytes;
        return core::Status::Ok();
    }

    core::Status unpack_quant_into_host(const core::SafetensorsWeightLoader& loader,
                                        const std::string& prefix,
                                        std::uint32_t in_f,
                                        std::uint32_t out_f,
                                        std::uint32_t group_size,
                                        bool opt_bias,
                                        std::uint8_t* dst_w,
                                        std::uint16_t* dst_scales,
                                        std::uint8_t* dst_qzeros,
                                        float* dst_bias,
                                        core::QuantZeroMode& out_mode,
                                        bool& out_has_bias) {
        core::LogicalTensorDescriptor qw_desc, sc_desc;
        auto qw_res = loader.tensor_view(prefix + ".qweight", &qw_desc);
        if (!qw_res.ok()) return qw_res.status();
        auto sc_res = loader.tensor_view(prefix + ".scales", &sc_desc);
        if (!sc_res.ok()) return sc_res.status();

        const std::uint32_t num_groups = in_f / group_size;
        const std::size_t w_stride = in_f / 2U;
        out_mode = qw_desc.zero_mode;

        const auto* qw_i32 = reinterpret_cast<const std::int32_t*>(qw_res.value());
        if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsAwqInt4G128) {
            if (auto st = core::unpack_awq_int32_to_rowmajor_int4(
                    qw_i32, in_f, out_f, dst_w, w_stride);
                !st.ok()) {
                return st;
            }
        } else if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsGptqInt4G128) {
            if (auto st = core::unpack_gptq_int32_to_rowmajor_int4(
                    qw_i32, in_f, out_f, dst_w, w_stride);
                !st.ok()) {
                return st;
            }
        } else {
            return core::Status::InvalidArgument("Unsupported qweight format for " + prefix);
        }

        if (sc_desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
            const auto* sc_f16 = reinterpret_cast<const std::uint16_t*>(sc_res.value());
            if (auto st = core::transpose_scales_f16_to_rowmajor(
                    sc_f16, num_groups, out_f, dst_scales, num_groups);
                !st.ok()) {
                return st;
            }
        } else if (sc_desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
            const auto* sc_f32 = reinterpret_cast<const float*>(sc_res.value());
            tmp_f16_.resize(static_cast<std::size_t>(num_groups) * out_f);
            for (std::size_t i = 0; i < tmp_f16_.size(); ++i) tmp_f16_[i] = f32_to_fp16(sc_f32[i]);
            if (auto st = core::transpose_scales_f16_to_rowmajor(
                    tmp_f16_.data(), num_groups, out_f, dst_scales, num_groups);
                !st.ok()) {
                return st;
            }
        } else {
            return core::Status::InvalidArgument("Unsupported scales format for " + prefix);
        }

        if (out_mode == core::QuantZeroMode::AsymmetricPerGroup && dst_qzeros) {
            core::LogicalTensorDescriptor qz_desc;
            auto qz_res = loader.tensor_view(prefix + ".qzeros", &qz_desc);
            if (!qz_res.ok()) return qz_res.status();
            const auto* qz_i32 = reinterpret_cast<const std::int32_t*>(qz_res.value());
            if (qw_desc.source_format == core::SourceQuantFormat::SafetensorsAwqInt4G128) {
                if (auto st = core::unpack_awq_qzeros_to_rowmajor(
                        qz_i32, num_groups, out_f, dst_qzeros, num_groups);
                    !st.ok()) {
                    return st;
                }
            } else {
                if (auto st = unpack_gptq_qzeros_to_rowmajor(
                        qz_i32, num_groups, out_f, dst_qzeros, num_groups);
                    !st.ok()) {
                    return st;
                }
            }
        }

        out_has_bias = false;
        if (opt_bias && dst_bias && loader.find_tensor(prefix + ".bias") != nullptr) {
            core::LogicalTensorDescriptor b_desc;
            auto b_res = loader.tensor_view(prefix + ".bias", &b_desc);
            if (!b_res.ok()) return b_res.status();
            const std::uint8_t* raw = b_res.value();
            if (b_desc.source_format == core::SourceQuantFormat::SafetensorsFp32) {
                std::memcpy(dst_bias, raw, static_cast<std::size_t>(out_f) * sizeof(float));
            } else if (b_desc.source_format == core::SourceQuantFormat::SafetensorsFp16) {
                const auto* b16 = reinterpret_cast<const std::uint16_t*>(raw);
                for (std::uint32_t i = 0; i < out_f; ++i) dst_bias[i] = fp16_to_f32(b16[i]);
            } else if (b_desc.source_format == core::SourceQuantFormat::SafetensorsBf16) {
                const auto* b16 = reinterpret_cast<const std::uint16_t*>(raw);
                for (std::uint32_t i = 0; i < out_f; ++i) dst_bias[i] = bf16_to_f32(b16[i]);
            }
            out_has_bias = true;
        }

        if (loader.find_tensor(prefix + ".g_idx") != nullptr) {
            auto gidx_res = loader.tensor_view(prefix + ".g_idx");
            if (!gidx_res.ok()) return gidx_res.status();
            const auto* gidx = reinterpret_cast<const std::int32_t*>(gidx_res.value());
            for (std::uint32_t k = 0; k < in_f; ++k) {
                if (gidx[k] != static_cast<std::int32_t>(k / group_size)) {
                    return core::Status::NotSupported(
                        "Non-identity GPTQ g_idx (desc_act=true) unsupported: " + prefix);
                }
            }
        }

        loader.release_shard_pages(qw_desc.shard_index, qw_desc.byte_offset, qw_desc.byte_size);
        return core::Status::Ok();
    }

    core::Status upload_quant_linear_into_device(const std::string& prefix,
                                                 std::uint32_t in_f,
                                                 std::uint32_t out_f,
                                                 bool opt_bias,
                                                 std::uint32_t* d_w_dst,
                                                 std::uint16_t* d_sc_dst,
                                                 std::uint8_t* d_qz_dst,
                                                 float* d_b_dst,
                                                 core::QuantZeroMode& out_mode,
                                                 bool& out_has_bias) {
        const std::uint32_t num_groups = in_f / cfg_.group_size;
        const std::size_t w_bytes = static_cast<std::size_t>(out_f) * (in_f / 2U);
        const std::size_t sc_bytes =
            static_cast<std::size_t>(out_f) * num_groups * sizeof(std::uint16_t);
        const std::size_t qz_bytes = static_cast<std::size_t>(out_f) * num_groups;
        const std::size_t b_bytes = static_cast<std::size_t>(out_f) * sizeof(float);

        tmp_u8_.resize(w_bytes);
        tmp_f16_.resize(static_cast<std::size_t>(out_f) * num_groups);
        if (d_qz_dst) {
            tmp_qz_u8_.resize(qz_bytes);
        }
        if (opt_bias && d_b_dst) {
            tmp_f32_.assign(out_f, 0.0f);
        }

        if (auto st = unpack_quant_into_host(
                *active_loader_, prefix, in_f, out_f, cfg_.group_size, opt_bias, tmp_u8_.data(),
                tmp_f16_.data(), d_qz_dst ? tmp_qz_u8_.data() : nullptr,
                (opt_bias && d_b_dst) ? tmp_f32_.data() : nullptr, out_mode, out_has_bias);
            !st.ok()) {
            return st;
        }

        if (auto st = staging_ring_.upload_host_span_chunked(d_w_dst, tmp_u8_.data(), w_bytes);
            !st.ok()) {
            return st;
        }
        if (auto st = staging_ring_.upload_host_span_chunked(d_sc_dst, tmp_f16_.data(), sc_bytes);
            !st.ok()) {
            return st;
        }
        if (d_qz_dst && out_mode == core::QuantZeroMode::AsymmetricPerGroup) {
            if (auto st =
                    staging_ring_.upload_host_span_chunked(d_qz_dst, tmp_qz_u8_.data(), qz_bytes);
                !st.ok()) {
                return st;
            }
        }
        if (opt_bias && d_b_dst) {
            if (auto st = staging_ring_.upload_host_span_chunked(d_b_dst, tmp_f32_.data(), b_bytes);
                !st.ok()) {
                return st;
            }
        }
        return core::Status::Ok();
    }

    core::Status load_quant_linear(const std::string& prefix,
                                   std::uint32_t in_f,
                                   std::uint32_t out_f,
                                   bool opt_bias,
                                   core::QuantLinearHandle& out_handle,
                                   std::uint64_t& out_bytes) {
        const std::uint32_t num_groups = in_f / cfg_.group_size;
        const std::size_t w_bytes = static_cast<std::size_t>(out_f) * (in_f / 2U);
        const std::size_t sc_bytes =
            static_cast<std::size_t>(out_f) * num_groups * sizeof(std::uint16_t);
        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);
        const std::size_t qz_bytes = asym ? static_cast<std::size_t>(out_f) * num_groups : 0U;
        const bool bias_present = opt_bias && (active_loader_->find_tensor(prefix + ".bias") != nullptr);

        auto cw = std::make_unique<CudaQuantLinearWeight>();
        cw->in_features = in_f;
        cw->out_features = out_f;
        cw->group_size = cfg_.group_size;
        cw->d_w_u32 = static_cast<std::uint32_t*>(alloc_device_bytes(w_bytes));
        cw->d_scales_f16 = static_cast<std::uint16_t*>(alloc_device_bytes(sc_bytes));
        if (!cw->d_w_u32 || !cw->d_scales_f16) {
            return core::Status::NotSupported("Quant linear exceeds CUDA VRAM budget: " + prefix);
        }
        if (asym) {
            cw->d_qzeros_u8 = static_cast<std::uint8_t*>(alloc_device_bytes(qz_bytes));
            if (!cw->d_qzeros_u8) {
                return core::Status::NotSupported("Quant qzeros exceeds CUDA VRAM budget");
            }
        }
        if (bias_present) {
            cw->d_bias_f32 = static_cast<float*>(
                alloc_device_bytes(static_cast<std::size_t>(out_f) * sizeof(float)));
            if (!cw->d_bias_f32) {
                return core::Status::NotSupported("Quant bias exceeds CUDA VRAM budget");
            }
        }

        if (auto st = upload_quant_linear_into_device(
                prefix, in_f, out_f, bias_present, cw->d_w_u32, cw->d_scales_f16, cw->d_qzeros_u8,
                cw->d_bias_f32, cw->zero_mode, cw->has_bias);
            !st.ok()) {
            return st;
        }

        out_bytes = w_bytes + sc_bytes + (asym ? qz_bytes : 0U) +
                    (cw->has_bias ? static_cast<std::uint64_t>(out_f) * sizeof(float) : 0U);
        stats_.total_resident_weight_bytes += out_bytes;

        out_handle.impl = cw.get();
        out_handle.in_features = in_f;
        out_handle.out_features = out_f;
        out_handle.has_bias = cw->has_bias;
        quant_weights_.push_back(std::move(cw));
        return core::Status::Ok();
    }

    core::Status load_row_fused_group(const std::vector<std::string>& prefixes,
                                      const std::vector<std::uint32_t>& out_dims,
                                      std::uint32_t in_f,
                                      bool opt_bias,
                                      std::vector<core::QuantLinearHandle*>& out_handles,
                                      std::uint64_t& out_bytes) {
        const std::size_t n_parts = prefixes.size();
        if (!opts_.fuse_qkv_gate_up || n_parts < 2 || n_parts > 3) {
            out_bytes = 0;
            for (std::size_t i = 0; i < n_parts; ++i) {
                std::uint64_t b = 0;
                if (auto st = load_quant_linear(
                        prefixes[i], in_f, out_dims[i], opt_bias, *out_handles[i], b);
                    !st.ok()) {
                    return st;
                }
                out_bytes += b;
            }
            return core::Status::Ok();
        }

        std::uint32_t total_out = 0;
        for (auto d : out_dims) total_out += d;
        const std::uint32_t num_groups = in_f / cfg_.group_size;
        const std::uint32_t k_packs = in_f / 8U;
        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);

        bool any_bias = false;
        if (opt_bias) {
            for (const auto& pfx : prefixes) {
                if (active_loader_->find_tensor(pfx + ".bias") != nullptr) {
                    any_bias = true;
                    break;
                }
            }
        }

        const std::size_t w_bytes = static_cast<std::size_t>(total_out) * (in_f / 2U);
        const std::size_t sc_bytes =
            static_cast<std::size_t>(total_out) * num_groups * sizeof(std::uint16_t);
        const std::size_t qz_bytes = asym ? static_cast<std::size_t>(total_out) * num_groups : 0U;
        const std::size_t b_bytes = any_bias ? static_cast<std::size_t>(total_out) * sizeof(float) : 0U;

        auto* d_w = static_cast<std::uint32_t*>(alloc_device_bytes(w_bytes));
        auto* d_sc = static_cast<std::uint16_t*>(alloc_device_bytes(sc_bytes));
        auto* d_qz = asym ? static_cast<std::uint8_t*>(alloc_device_bytes(qz_bytes)) : nullptr;
        auto* d_b = any_bias ? static_cast<float*>(alloc_device_bytes(b_bytes)) : nullptr;
        if (!d_w || !d_sc || (asym && !d_qz) || (any_bias && !d_b)) {
            return core::Status::NotSupported("Row-fused weights exceed CUDA VRAM budget");
        }

        std::vector<std::unique_ptr<CudaQuantLinearWeight>> parts;
        parts.reserve(n_parts);
        std::uint32_t row_off = 0;
        core::QuantZeroMode common_mode = cfg_.quant_zero_mode;
        bool common_bias = false;

        for (std::size_t i = 0; i < n_parts; ++i) {
            const std::uint32_t od = out_dims[i];
            auto cw = std::make_unique<CudaQuantLinearWeight>();
            cw->in_features = in_f;
            cw->out_features = od;
            cw->group_size = cfg_.group_size;
            cw->d_w_u32 = d_w + static_cast<std::size_t>(row_off) * k_packs;
            cw->d_scales_f16 = d_sc + static_cast<std::size_t>(row_off) * num_groups;
            cw->d_qzeros_u8 = d_qz ? (d_qz + static_cast<std::size_t>(row_off) * num_groups) : nullptr;
            cw->d_bias_f32 = d_b ? (d_b + row_off) : nullptr;

            bool part_bias = false;
            if (auto st = upload_quant_linear_into_device(
                    prefixes[i], in_f, od, any_bias, cw->d_w_u32, cw->d_scales_f16,
                    cw->d_qzeros_u8, cw->d_bias_f32, cw->zero_mode, part_bias);
                !st.ok()) {
                return st;
            }
            if (i == 0) {
                common_mode = cw->zero_mode;
                common_bias = any_bias;
            }
            cw->has_bias = any_bias;
            row_off += od;
            parts.push_back(std::move(cw));
        }

        // Only link fusion if all components share the exact same QuantZeroMode.
        bool can_link = true;
        for (const auto& p : parts) {
            if (p->zero_mode != common_mode) {
                can_link = false;
                break;
            }
        }
        if (can_link) {
            parts[0]->fused_p1 = parts[1].get();
            parts[0]->fused_p2 = (n_parts == 3) ? parts[2].get() : nullptr;
            parts[0]->fused_total_out = total_out;
        }
        (void)common_bias;

        for (std::size_t i = 0; i < n_parts; ++i) {
            out_handles[i]->impl = parts[i].get();
            out_handles[i]->in_features = in_f;
            out_handles[i]->out_features = out_dims[i];
            out_handles[i]->has_bias = parts[i]->has_bias;
            quant_weights_.push_back(std::move(parts[i]));
        }

        out_bytes = w_bytes + sc_bytes + qz_bytes + b_bytes;
        stats_.total_resident_weight_bytes += out_bytes;
        return core::Status::Ok();
    }

    core::Status load_qkv_projections(const std::string& layer_prefix,
                                      std::uint32_t hidden_size,
                                      std::uint32_t q_dim,
                                      std::uint32_t kv_dim,
                                      bool opt_bias,
                                      core::QuantLinearHandle& q_out,
                                      core::QuantLinearHandle& k_out,
                                      core::QuantLinearHandle& v_out,
                                      std::uint64_t& out_bytes) {
        std::vector<std::string> pfx = {
            layer_prefix + ".self_attn.q_proj",
            layer_prefix + ".self_attn.k_proj",
            layer_prefix + ".self_attn.v_proj",
        };
        std::vector<std::uint32_t> dims = {q_dim, kv_dim, kv_dim};
        std::vector<core::QuantLinearHandle*> hs = {&q_out, &k_out, &v_out};
        return load_row_fused_group(pfx, dims, hidden_size, opt_bias, hs, out_bytes);
    }

    core::Status load_gate_up_projections(const std::string& mlp_prefix,
                                          std::uint32_t hidden_size,
                                          std::uint32_t inter_size,
                                          core::QuantLinearHandle& gate_out,
                                          core::QuantLinearHandle& up_out,
                                          std::uint64_t& out_bytes) {
        std::vector<std::string> pfx = {
            mlp_prefix + ".gate_proj",
            mlp_prefix + ".up_proj",
        };
        std::vector<std::uint32_t> dims = {inter_size, inter_size};
        std::vector<core::QuantLinearHandle*> hs = {&gate_out, &up_out};
        return load_row_fused_group(pfx, dims, hidden_size, false, hs, out_bytes);
    }

    core::Status load_moe_experts_layer(const std::string& layer_prefix,
                                        std::uint32_t /*layer_idx*/,
                                        std::vector<core::ExpertWeightsHandles>& out_experts,
                                        std::uint64_t& out_per_expert_bytes) {
        if (active_loader_ == nullptr) {
            return core::Status::NotSupported(
                "CUDA MoE expert loading requires a 4-bit AWQ/GPTQ safetensors checkpoint");
        }
        const std::uint32_t E = cfg_.num_experts;
        const std::uint32_t H = cfg_.hidden_size;
        const std::uint32_t I = cfg_.moe_intermediate_size;
        const std::uint32_t G = cfg_.group_size;
        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);
        out_experts.resize(E);

        auto build_expert_proj_array = [&](const std::string& proj_name, std::uint32_t in_f,
                                           std::uint32_t out_f,
                                           std::uint32_t* w_stride_words_out,
                                           std::uint32_t* sz_stride_elems_out,
                                           std::uint64_t& per_exp_b,
                                           std::vector<CudaQuantLinearWeight*>& created_handles)
            -> core::Status {
            const std::uint32_t num_groups = in_f / G;
            const std::uint32_t k_packs = in_f / 8U;
            const std::size_t one_w_b = static_cast<std::size_t>(out_f) * (in_f / 2U);
            const std::size_t one_sc_b =
                static_cast<std::size_t>(out_f) * num_groups * sizeof(std::uint16_t);
            const std::size_t one_qz_b = asym ? static_cast<std::size_t>(out_f) * num_groups : 0U;

            auto* d_w = static_cast<std::uint32_t*>(alloc_device_bytes(E * one_w_b));
            auto* d_sc = static_cast<std::uint16_t*>(alloc_device_bytes(E * one_sc_b));
            auto* d_qz =
                asym ? static_cast<std::uint8_t*>(alloc_device_bytes(E * one_qz_b)) : nullptr;
            if (!d_w || !d_sc || (asym && !d_qz)) {
                return core::Status::NotSupported("CUDA MoE expert array exceeds VRAM budget");
            }

            const std::uint32_t w_stride = out_f * k_packs;
            const std::uint32_t sz_stride = out_f * num_groups;
            *w_stride_words_out = w_stride;
            *sz_stride_elems_out = sz_stride;

            core::QuantZeroMode zm = cfg_.quant_zero_mode;
            tmp_u8_.resize(one_w_b);
            tmp_f16_.resize(static_cast<std::size_t>(out_f) * num_groups);
            if (d_qz) tmp_qz_u8_.resize(one_qz_b);

            for (std::uint32_t e = 0; e < E; ++e) {
                const std::string ep = layer_prefix + ".mlp.experts." + std::to_string(e) + "." + proj_name;
                bool has_b = false;
                if (auto st = unpack_quant_into_host(
                        *active_loader_, ep, in_f, out_f, G, false, tmp_u8_.data(), tmp_f16_.data(),
                        d_qz ? tmp_qz_u8_.data() : nullptr, nullptr, zm, has_b);
                    !st.ok()) {
                    return st;
                }
                if (auto st = staging_ring_.upload_host_span_chunked(
                        d_w + static_cast<std::size_t>(e) * w_stride, tmp_u8_.data(), one_w_b);
                    !st.ok()) {
                    return st;
                }
                if (auto st = staging_ring_.upload_host_span_chunked(
                        d_sc + static_cast<std::size_t>(e) * sz_stride, tmp_f16_.data(), one_sc_b);
                    !st.ok()) {
                    return st;
                }
                if (d_qz && zm == core::QuantZeroMode::AsymmetricPerGroup) {
                    if (auto st = staging_ring_.upload_host_span_chunked(
                            d_qz + static_cast<std::size_t>(e) * sz_stride, tmp_qz_u8_.data(),
                            one_qz_b);
                        !st.ok()) {
                        return st;
                    }
                }
            }

            created_handles.resize(E);
            for (std::uint32_t e = 0; e < E; ++e) {
                auto cw = std::make_unique<CudaQuantLinearWeight>();
                cw->in_features = in_f;
                cw->out_features = out_f;
                cw->group_size = G;
                cw->zero_mode = zm;
                cw->d_w_u32 = d_w; // Shared base for device-indirect fixed-grid indexing!
                cw->d_scales_f16 = d_sc;
                cw->d_qzeros_u8 = d_qz;
                cw->w_stride_words = w_stride;
                cw->sz_stride_elems = sz_stride;
                created_handles[e] = cw.get();
                quant_weights_.push_back(std::move(cw));
            }
            per_exp_b = one_w_b + one_sc_b + one_qz_b;
            stats_.total_resident_weight_bytes += static_cast<std::uint64_t>(E) * per_exp_b;
            return core::Status::Ok();
        };

        std::uint32_t gw_s = 0, gsz_s = 0, uw_s = 0, usz_s = 0, dw_s = 0, dsz_s = 0;
        std::uint64_t gb = 0, ub = 0, db = 0;
        std::vector<CudaQuantLinearWeight*> gs, us, ds;
        if (auto st = build_expert_proj_array("gate_proj", H, I, &gw_s, &gsz_s, gb, gs); !st.ok())
            return st;
        if (auto st = build_expert_proj_array("up_proj", H, I, &uw_s, &usz_s, ub, us); !st.ok())
            return st;
        if (auto st = build_expert_proj_array("down_proj", I, H, &dw_s, &dsz_s, db, ds); !st.ok())
            return st;

        for (std::uint32_t e = 0; e < E; ++e) {
            out_experts[e].gate_proj = {gs[e], H, I, false};
            out_experts[e].up_proj = {us[e], H, I, false};
            out_experts[e].down_proj = {ds[e], I, H, false};
        }
        out_per_expert_bytes = gb + ub + db;
        return core::Status::Ok();
    }

    core::Status setup_hetero_moe_resources(std::uint32_t max_batch_tokens,
                                            const CudaHeteroSwapLayout& swap_layout) {
        if (active_loader_ == nullptr) {
            return core::Status::NotSupported(
                "CUDA hetero MoE requires a 4-bit AWQ/GPTQ safetensors checkpoint");
        }
        swap_layout_ = swap_layout;
        d_hetero_swap_ = static_cast<std::uint8_t*>(alloc_device_bytes(swap_layout_.dev_total_bytes));
        if (!d_hetero_swap_) {
            return core::Status::NotSupported("CUDA hetero swap allocation exceeds VRAM budget");
        }
        cudaMemsetAsync(d_hetero_swap_, 0, swap_layout_.dev_total_bytes, stream_);

        if (cudaHostAlloc(&h_pinned_hetero_swap_, swap_layout_.host_total_bytes,
                          cudaHostAllocDefault) != cudaSuccess) {
            return core::Status::InternalError("Failed to allocate CUDA pinned hetero swap");
        }
        std::memset(h_pinned_hetero_swap_, 0, swap_layout_.host_total_bytes);

        if (cudaStreamCreateWithFlags(&stream_xfer_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_router_ready_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_cpu_done_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_trackb_ready_[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_trackb_ready_[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_trackb_compute_done_[0], cudaEventDisableTiming) !=
                cudaSuccess ||
            cudaEventCreateWithFlags(&ev_trackb_compute_done_[1], cudaEventDisableTiming) !=
                cudaSuccess) {
            return core::Status::InternalError("Failed to create CUDA hetero stream/events");
        }

        if (hetero_plan_.trackb_staging_pages > 0) {
            for (int p = 0; p < 2; ++p) {
                d_trackb_buf_[p] =
                    static_cast<std::uint8_t*>(alloc_device_bytes(hetero_plan_.arena_page_bytes));
                if (!d_trackb_buf_[p]) {
                    return core::Status::NotSupported(
                        "CUDA Track B double-buffer exceeds VRAM budget");
                }
                if (cudaHostAlloc(&h_pinned_trackb_[p], expert_blob_layout_.total_bytes,
                                  cudaHostAllocDefault) != cudaSuccess) {
                    return core::Status::InternalError(
                        "Failed to allocate CUDA Track B pinned buffer");
                }
            }
        }

        const std::uint32_t L = cfg_.num_hidden_layers;
        const std::uint32_t E = cfg_.num_experts;
        const std::uint32_t H = cfg_.hidden_size;
        const std::uint32_t I = cfg_.moe_intermediate_size;
        const std::uint32_t G = cfg_.group_size;
        const std::size_t total_exp = static_cast<std::size_t>(L) * E;

        // Allocate ONE contiguous regular Host RAM blob for all experts (NO full-model cudaHostAlloc).
        host_cold_blobs_.assign(total_exp * expert_blob_layout_.total_bytes + 256ULL, 0U);
        host_cold_base_ = reinterpret_cast<std::uint8_t*>(
            align_up(reinterpret_cast<std::uintptr_t>(host_cold_blobs_.data()), 256ULL));

        const std::uint64_t raw_one_expert_bytes =
            expert_blob_layout_.gate_w_bytes + expert_blob_layout_.up_w_bytes +
            expert_blob_layout_.down_w_bytes + expert_blob_layout_.gate_s_bytes +
            expert_blob_layout_.up_s_bytes + expert_blob_layout_.down_s_bytes +
            expert_blob_layout_.gate_qz_bytes + expert_blob_layout_.up_qz_bytes +
            expert_blob_layout_.down_qz_bytes;
        const bool asym = (cfg_.quant_zero_mode == core::QuantZeroMode::AsymmetricPerGroup);

        for (std::uint32_t l = 0; l < L; ++l) {
            const std::string lp = "model.layers." + std::to_string(l);
            auto& experts = handles_.layers[l].experts;
            experts.resize(E);
            for (std::uint32_t e = 0; e < E; ++e) {
                const std::uint32_t exp_key = l * E + e;
                std::uint8_t* dst =
                    host_cold_base_ + static_cast<std::size_t>(exp_key) *
                                          expert_blob_layout_.total_bytes;
                const std::string ep = lp + ".mlp.experts." + std::to_string(e);
                core::QuantZeroMode zm = cfg_.quant_zero_mode;
                bool has_b = false;

                if (auto st = unpack_quant_into_host(
                        *active_loader_, ep + ".gate_proj", H, I, G, false,
                        dst + expert_blob_layout_.gate_w_off,
                        reinterpret_cast<std::uint16_t*>(dst + expert_blob_layout_.gate_s_off),
                        asym ? (dst + expert_blob_layout_.gate_qz_off) : nullptr, nullptr, zm,
                        has_b);
                    !st.ok()) {
                    return st;
                }
                if (auto st = unpack_quant_into_host(
                        *active_loader_, ep + ".up_proj", H, I, G, false,
                        dst + expert_blob_layout_.up_w_off,
                        reinterpret_cast<std::uint16_t*>(dst + expert_blob_layout_.up_s_off),
                        asym ? (dst + expert_blob_layout_.up_qz_off) : nullptr, nullptr, zm, has_b);
                    !st.ok()) {
                    return st;
                }
                if (auto st = unpack_quant_into_host(
                        *active_loader_, ep + ".down_proj", I, H, G, false,
                        dst + expert_blob_layout_.down_w_off,
                        reinterpret_cast<std::uint16_t*>(dst + expert_blob_layout_.down_s_off),
                        asym ? (dst + expert_blob_layout_.down_qz_off) : nullptr, nullptr, zm,
                        has_b);
                    !st.ok()) {
                    return st;
                }

                auto cw_g = std::make_unique<CudaQuantLinearWeight>();
                cw_g->in_features = H;
                cw_g->out_features = I;
                cw_g->group_size = G;
                cw_g->zero_mode = zm;
                cw_g->expert_key = static_cast<std::int32_t>(exp_key);

                auto cw_u = std::make_unique<CudaQuantLinearWeight>();
                cw_u->in_features = H;
                cw_u->out_features = I;
                cw_u->group_size = G;
                cw_u->zero_mode = zm;
                cw_u->expert_key = static_cast<std::int32_t>(exp_key);

                auto cw_d = std::make_unique<CudaQuantLinearWeight>();
                cw_d->in_features = I;
                cw_d->out_features = H;
                cw_d->group_size = G;
                cw_d->zero_mode = zm;
                cw_d->expert_key = static_cast<std::int32_t>(exp_key);

                experts[e].gate_proj = {cw_g.get(), H, I, false};
                experts[e].up_proj = {cw_u.get(), H, I, false};
                experts[e].down_proj = {cw_d.get(), I, H, false};

                quant_weights_.push_back(std::move(cw_g));
                quant_weights_.push_back(std::move(cw_u));
                quant_weights_.push_back(std::move(cw_d));
            }
            stats_.active_decode_weight_bytes +=
                static_cast<std::uint64_t>(cfg_.num_experts_per_tok) * raw_one_expert_bytes;
        }

        if (auto st = cpu_cold_runner_.initialize(
                max_batch_tokens, H, I, cfg_.num_experts_per_tok, G, opts_.profile_path,
                opts_.cpu_threads_override);
            !st.ok()) {
            return st;
        }

        const std::size_t max_slots =
            static_cast<std::size_t>(max_batch_tokens) * cfg_.num_experts_per_tok;
        cold_slots_.reserve(max_slots);
        cold_groups_.reserve(max_slots);
        cpu_cold_specs_.reserve(max_slots);
        pinned_arena_pages_this_step_.reserve(static_cast<std::size_t>(L) * max_slots * 2ULL);
        hetero_miss_counts_.assign(total_exp, 0U);
        return core::Status::Ok();
    }

    bool resolve_scratch_offset(const void* ptr, std::size_t& out_off) const noexcept {
        if (!ptr || !host_scratch_base_ || !d_scratch_) {
            return false;
        }
        const auto* p = static_cast<const std::uint8_t*>(ptr);
        if (p < host_scratch_base_) {
            return false;
        }
        const std::size_t off = static_cast<std::size_t>(p - host_scratch_base_);
        if (off >= d_scratch_bytes_ || d_scratch_bytes_ == 0) {
            return false;
        }
        out_off = off;
        return true;
    }

    // -------------------------------------------------------------------------
    // HiRadix: global physical block IDs -> Tier-0 arena slots with Tier-1 RAM /
    // Tier-2 NVMe demotion and promotion. Active sequence block-table entries are
    // pinned; unreferenced radix-cached blocks are evicted LRU to RAM/NVMe.
    // -------------------------------------------------------------------------
    core::Status hiradix_demote_victims_batch(std::uint32_t max_victims,
                                              std::uint64_t step) {
        if (max_victims == 0U) return core::Status::Ok();
        constexpr std::size_t kBatch = core::KvTierManager::kGlobalOffloadBatchBlocks;
        const std::uint32_t want =
            std::min<std::uint32_t>(max_victims, static_cast<std::uint32_t>(kBatch));
        const std::size_t half_b = kv_plan_.k_or_v_block_bytes;
        const std::size_t pair_b = 2ULL * half_b;
        auto* h_kv_pin = static_cast<std::uint8_t*>(h_kv_bounce_pinned_);
        std::uint32_t victim_slots[kBatch];
        std::uint32_t victim_phys[kBatch];
        std::uint64_t victim_steps[kBatch];
        std::size_t cnt = 0;
        for (std::uint32_t slot = 0; slot < tiered_kv_.tier0_pool_slots; ++slot) {
            const std::int32_t p = slot_to_phys_[slot];
            if (p < 0) continue;
            const std::uint32_t phys = static_cast<std::uint32_t>(p);
            if (phys >= hiradix_pinned_tmp_.size() ||
                hiradix_pinned_tmp_[static_cast<std::size_t>(phys)] != 0U) {
                continue;
            }
            const std::uint64_t st = phys_last_step_[static_cast<std::size_t>(phys)];
            if (cnt < want) {
                victim_slots[cnt] = slot;
                victim_phys[cnt] = phys;
                victim_steps[cnt] = st;
                ++cnt;
                continue;
            }
            std::size_t worst = 0;
            for (std::size_t i = 1; i < cnt; ++i) {
                if (victim_steps[i] > victim_steps[worst]) worst = i;
            }
            if (st < victim_steps[worst]) {
                victim_slots[worst] = slot;
                victim_phys[worst] = phys;
                victim_steps[worst] = st;
            }
        }
        if (cnt == 0U) {
            return core::Status::NotSupported(
                "Tier-0 VRAM KV full with no evictable HiRadix block");
        }
        for (std::size_t i = 0; i < cnt; ++i) {
            const std::uint32_t slot = victim_slots[i];
            for (std::uint32_t l = 0; l < kv_layers(); ++l) {
                const std::size_t idx =
                    static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ + slot;
                const std::int32_t h = arena_kv_handles_[idx];
                if (h < 0) {
                    return core::Status::InternalError(
                        "Missing Arena KV handle during HiRadix demote");
                }
                const std::uint64_t arena_off =
                    arena_.kv_block_offset_bytes(static_cast<std::uint32_t>(h));
                cudaMemcpyAsync(
                    h_kv_pin + (i * static_cast<std::size_t>(kv_layers()) + l) * pair_b,
                    d_arena_ + arena_off, pair_b, cudaMemcpyDeviceToHost, stream_);
            }
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return core::Status::InternalError("CUDA HiRadix demote D2H sync failed");
        }
        for (std::size_t i = 0; i < cnt; ++i) {
            for (std::uint32_t l = 0; l < kv_layers(); ++l) {
                std::uint8_t* dst = tiered_kv_.mgr.offload_global_stage_ptr(
                    static_cast<std::uint32_t>(i), l);
                if (!dst) {
                    return core::Status::InternalError(
                        "Missing batched offload staging layer during HiRadix demote");
                }
                std::memcpy(dst,
                            h_kv_pin + (i * static_cast<std::size_t>(kv_layers()) + l) * pair_b,
                            pair_b);
            }
        }
        std::uint32_t uids[kBatch];
        for (std::size_t i = 0; i < cnt; ++i) uids[i] = victim_phys[i];
        if (auto st = tiered_kv_.mgr.offload_blocks_global_batch(uids, cnt, step);
            !st.ok()) {
            return st;
        }
        for (std::size_t i = 0; i < cnt; ++i) {
            const std::uint32_t slot = victim_slots[i];
            const std::uint32_t phys = victim_phys[i];
            free_phys_block_arena_handles(static_cast<std::int32_t>(slot));
            phys_to_slot_[phys] = -1;
            slot_to_phys_[slot] = -1;
            tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] =
                static_cast<std::int32_t>(slot);
        }
        return core::Status::Ok();
    }

    core::Status hiradix_restore_pending(std::uint64_t step) {
        const std::size_t half_b = kv_plan_.k_or_v_block_bytes;
        const std::size_t pair_b = 2ULL * half_b;
        auto* h_kv_pin = static_cast<std::uint8_t*>(h_kv_bounce_pinned_);
        constexpr std::size_t kBatch = core::KvTierManager::kGlobalRestoreBatchBlocks;
        const std::size_t total = hiradix_pending_phys_.size();
        auto rollback_from = [this](std::size_t first) {
            for (std::size_t i = first; i < hiradix_pending_phys_.size(); ++i) {
                const std::uint32_t phys = hiradix_pending_phys_[i];
                const std::uint32_t slot = hiradix_pending_slot_[i];
                free_phys_block_arena_handles(static_cast<std::int32_t>(slot));
                if (phys_to_slot_[phys] == static_cast<std::int32_t>(slot)) {
                    phys_to_slot_[phys] = -1;
                }
                if (slot_to_phys_[slot] == static_cast<std::int32_t>(phys)) {
                    slot_to_phys_[slot] = -1;
                }
                tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] =
                    static_cast<std::int32_t>(slot);
            }
            hiradix_pending_phys_.clear();
            hiradix_pending_slot_.clear();
            hiradix_pending_copy_.clear();
        };
        for (std::size_t base = 0; base < total; base += kBatch) {
            const std::size_t cnt = std::min(kBatch, total - base);
            std::uint32_t uids[kBatch];
            for (std::size_t i = 0; i < cnt; ++i) {
                uids[i] = hiradix_pending_phys_[base + i];
            }
            if (auto st = tiered_kv_.mgr.restore_blocks_global_batch(uids, cnt); !st.ok()) {
                rollback_from(base);
                return st;
            }
            bool copied = false;
            for (std::size_t i = 0; i < cnt; ++i) {
                if (hiradix_pending_copy_[base + i] == 0U) continue;
                copied = true;
                for (std::uint32_t l = 0; l < kv_layers(); ++l) {
                    const std::uint8_t* src = tiered_kv_.mgr.restored_global_layer_ptr(
                        static_cast<std::uint32_t>(i), l);
                    if (!src) {
                        rollback_from(base);
                        return core::Status::InternalError(
                            "Missing batched restore staging layer during HiRadix promote");
                    }
                    std::memcpy(h_kv_pin +
                                    (i * static_cast<std::size_t>(kv_layers()) + l) * pair_b,
                                src, pair_b);
                }
            }
            if (copied) {
                for (std::size_t i = 0; i < cnt; ++i) {
                    if (hiradix_pending_copy_[base + i] == 0U) continue;
                    const std::uint32_t slot = hiradix_pending_slot_[base + i];
                    for (std::uint32_t l = 0; l < kv_layers(); ++l) {
                        const std::size_t idx =
                            static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ + slot;
                        const std::int32_t h = arena_kv_handles_[idx];
                        if (h < 0) {
                            rollback_from(base);
                            return core::Status::InternalError(
                                "Missing Arena KV handle during HiRadix promote");
                        }
                        const std::uint64_t arena_off =
                            arena_.kv_block_offset_bytes(static_cast<std::uint32_t>(h));
                        cudaMemcpyAsync(
                            d_arena_ + arena_off,
                            h_kv_pin + (i * static_cast<std::size_t>(kv_layers()) + l) * pair_b,
                            pair_b, cudaMemcpyHostToDevice, stream_);
                    }
                }
                if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                    rollback_from(base);
                    return core::Status::InternalError("CUDA HiRadix promote H2D sync failed");
                }
            }
            for (std::size_t i = 0; i < cnt; ++i) {
                tiered_kv_.mgr.register_tier0_block_global(
                    hiradix_pending_phys_[base + i],
                    static_cast<std::int32_t>(hiradix_pending_slot_[base + i]), step);
            }
        }
        hiradix_pending_phys_.clear();
        hiradix_pending_slot_.clear();
        hiradix_pending_copy_.clear();
        return core::Status::Ok();
    }

    void hiradix_free_phys(std::uint32_t phys) noexcept {
        if (!hiradix_active_ || phys >= phys_to_slot_.size()) {
            return;
        }
        const std::int32_t slot = phys_to_slot_[phys];
        if (slot >= 0) {
            free_phys_block_arena_handles(slot);
            phys_to_slot_[phys] = -1;
            slot_to_phys_[static_cast<std::size_t>(slot)] = -1;
            tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] = slot;
        }
        tiered_kv_.mgr.release_block_global(phys);
    }

    core::Status hiradix_ensure_step(const std::int32_t* block_table,
                                     const std::int32_t* positions,
                                     const std::int32_t* token_seq_slots,
                                     std::uint32_t num_tokens,
                                     std::uint32_t block_size,
                                     std::uint32_t max_blocks_per_seq,
                                     bool& out_dirty) {
        out_dirty = false;
        if (!block_table || !positions || !token_seq_slots || block_size == 0U ||
            max_blocks_per_seq > kv_plan_.max_blocks_per_seq) {
            return core::Status::InvalidArgument("Invalid HiRadix block table");
        }
        const std::uint32_t num_phys = kv_plan_.num_blocks;
        const std::uint32_t rows = tiered_kv_.cfg.max_seqs;
        std::fill(hiradix_pinned_tmp_.begin(), hiradix_pinned_tmp_.end(), 0U);
        for (std::uint32_t s = 0; s < rows; ++s) {
            const std::int32_t* row =
                block_table + static_cast<std::size_t>(s) * max_blocks_per_seq;
            for (std::uint32_t lb = 0; lb < max_blocks_per_seq; ++lb) {
                const std::int32_t p = row[lb];
                if (p >= 0 && static_cast<std::uint32_t>(p) < num_phys) {
                    hiradix_pinned_tmp_[static_cast<std::size_t>(p)] = 1U;
                }
            }
        }
        std::fill(hiradix_max_lb_tmp_.begin(), hiradix_max_lb_tmp_.end(), -1);
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const std::uint32_t s = static_cast<std::uint32_t>(token_seq_slots[t]);
            if (s >= rows || positions[t] < 0) continue;
            const std::int32_t lb = positions[t] / static_cast<std::int32_t>(block_size);
            if (lb > hiradix_max_lb_tmp_[s]) hiradix_max_lb_tmp_[s] = lb;
        }
        const std::uint64_t step = tiered_kv_.step_id;
        hiradix_pending_phys_.clear();
        hiradix_pending_slot_.clear();
        hiradix_pending_copy_.clear();
        // Collect missing blocks across active sequences first (dedup via -2 sentinel).
        for (std::uint32_t s = 0; s < rows; ++s) {
            const std::int32_t max_lb = hiradix_max_lb_tmp_[s];
            if (max_lb < 0) continue;
            const std::int32_t* row =
                block_table + static_cast<std::size_t>(s) * max_blocks_per_seq;
            for (std::int32_t lb = 0; lb <= max_lb && lb < static_cast<std::int32_t>(max_blocks_per_seq); ++lb) {
                const std::int32_t p = row[lb];
                if (p < 0) continue;
                const std::uint32_t phys = static_cast<std::uint32_t>(p);
                if (phys >= num_phys) {
                    return core::Status::InvalidArgument("HiRadix physical block out of range");
                }
                if (phys_to_slot_[phys] < 0 && phys_to_slot_[phys] != -2) {
                    phys_to_slot_[phys] = -2;
                    hiradix_pending_phys_.push_back(phys);
                }
                phys_last_step_[phys] = step;
            }
        }
        const std::size_t missing_total = hiradix_pending_phys_.size();
        hiradix_pending_slot_.reserve(missing_total);
        hiradix_pending_copy_.reserve(missing_total);
        auto rollback_assigned = [&](std::size_t assigned) {
            for (std::size_t i = 0; i < assigned; ++i) {
                const std::uint32_t phys = hiradix_pending_phys_[i];
                const std::uint32_t slot = hiradix_pending_slot_[i];
                free_phys_block_arena_handles(static_cast<std::int32_t>(slot));
                if (phys_to_slot_[phys] == static_cast<std::int32_t>(slot)) {
                    phys_to_slot_[phys] = -1;
                }
                if (slot_to_phys_[slot] == static_cast<std::int32_t>(phys)) {
                    slot_to_phys_[slot] = -1;
                }
                tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] =
                    static_cast<std::int32_t>(slot);
            }
            for (std::size_t i = assigned; i < missing_total; ++i) {
                const std::uint32_t phys = hiradix_pending_phys_[i];
                if (phys_to_slot_[phys] == -2) phys_to_slot_[phys] = -1;
            }
            hiradix_pending_phys_.clear();
            hiradix_pending_slot_.clear();
            hiradix_pending_copy_.clear();
        };
        for (std::size_t idx = 0; idx < missing_total; ++idx) {
            if (tiered_kv_.free_phys_top == 0U) {
                const std::uint32_t rem =
                    static_cast<std::uint32_t>(missing_total - idx);
                if (auto st = hiradix_demote_victims_batch(
                        std::min<std::uint32_t>(
                            rem, core::KvTierManager::kGlobalOffloadBatchBlocks),
                        step);
                    !st.ok()) {
                    rollback_assigned(idx);
                    return st;
                }
            }
            if (tiered_kv_.free_phys_top == 0U) {
                rollback_assigned(idx);
                return core::Status::NotSupported(
                    "Tier-0 VRAM KV full with no evictable HiRadix block");
            }
            const std::uint32_t slot = static_cast<std::uint32_t>(
                tiered_kv_.free_phys_stack[--tiered_kv_.free_phys_top]);
            if (auto st = alloc_phys_block_arena_handles(static_cast<std::int32_t>(slot));
                !st.ok()) {
                tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] =
                    static_cast<std::int32_t>(slot);
                rollback_assigned(idx);
                return st;
            }
            const std::uint32_t phys = hiradix_pending_phys_[idx];
            const core::KvResidencyTier tier = tiered_kv_.mgr.block_tier_global(phys);
            const bool needs_copy = tier == core::KvResidencyTier::Tier1_Ram ||
                                    tier == core::KvResidencyTier::Tier2_Disk;
            phys_to_slot_[phys] = static_cast<std::int32_t>(slot);
            slot_to_phys_[slot] = static_cast<std::int32_t>(phys);
            hiradix_pending_slot_.push_back(slot);
            hiradix_pending_copy_.push_back(needs_copy ? 1U : 0U);
            out_dirty = true;
        }
        if (auto st = hiradix_restore_pending(step); !st.ok()) return st;
        const std::size_t table_elems =
            static_cast<std::size_t>(rows) * max_blocks_per_seq;
        for (std::size_t i = 0; i < table_elems; ++i) {
            const std::int32_t p = block_table[i];
            std::int32_t slot = -1;
            if (p >= 0 && static_cast<std::uint32_t>(p) < num_phys) {
                slot = phys_to_slot_[static_cast<std::size_t>(p)];
            }
            tiered_kv_.append_block_table[i] = slot;
        }
        return core::Status::Ok();
    }

    core::Status offload_phys_block_to_kv_tier(std::uint32_t seq_slot,
                                               std::uint32_t lb,
                                               std::int32_t phys_slot) {
        const std::size_t half_b = kv_plan_.k_or_v_block_bytes;
        const std::size_t pair_b = 2ULL * half_b;
        auto* h_kv_pin = static_cast<std::uint8_t*>(h_kv_bounce_pinned_);
        for (std::uint32_t l = 0; l < kv_layers(); ++l) {
            const std::size_t idx =
                static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ +
                static_cast<std::uint32_t>(phys_slot);
            const std::int32_t h = arena_kv_handles_[idx];
            if (h < 0) {
                return core::Status::InternalError("Missing Arena KV handle during offload");
            }
            const std::uint64_t arena_off = arena_.kv_block_offset_bytes(static_cast<std::uint32_t>(h));
            cudaMemcpyAsync(h_kv_pin + static_cast<std::size_t>(l) * pair_b,
                            d_arena_ + arena_off, pair_b, cudaMemcpyDeviceToHost, stream_);
            tiered_kv_.k_ptrs_tmp[l] = h_kv_pin + static_cast<std::size_t>(l) * pair_b;
            tiered_kv_.v_ptrs_tmp[l] = h_kv_pin + static_cast<std::size_t>(l) * pair_b + half_b;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return core::Status::InternalError("CUDA KV D2H offload sync failed");
        }
        auto st = tiered_kv_.mgr.offload_block_from_tier0(
            seq_slot, lb, tiered_kv_.k_ptrs_tmp.data(), tiered_kv_.v_ptrs_tmp.data(),
            tiered_kv_.step_id);
        if (!st.ok()) {
            return st;
        }
        if (d_page_meta_ && tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8) {
            const std::size_t mb = d_page_meta_stride_;
            const std::size_t uid =
                static_cast<std::size_t>(seq_slot) * tiered_kv_.cfg.max_blocks_per_seq + lb;
            auto* h_meta_stg =
                static_cast<std::uint8_t*>(h_kv_bounce_pinned_) + h_meta_offload_offset_;
            for (std::uint32_t l = 0; l < kv_layers(); ++l) {
                const std::uint8_t* src_m =
                    tiered_kv_.mgr.layer_page_meta_ptr(l) + uid * mb;
                std::memcpy(h_meta_stg + static_cast<std::size_t>(l) * mb, src_m, mb);
                const std::size_t dst_off =
                    (static_cast<std::size_t>(l) * d_page_meta_total_uids_ + uid) * mb;
                cudaMemcpyAsync(d_page_meta_ + dst_off,
                                h_meta_stg + static_cast<std::size_t>(l) * mb, mb,
                                cudaMemcpyHostToDevice, stream_);
            }
        }
        return core::Status::Ok();
    }

    void free_phys_block_arena_handles(std::int32_t phys_slot) noexcept {
        if (phys_slot < 0 || !h_meta_pinned_) {
            return;
        }
        auto* off_ptr = reinterpret_cast<std::uint32_t*>(
            meta_host_ptr(meta_layout_.arena_kv_off256_off));
        for (std::uint32_t l = 0; l < kv_layers(); ++l) {
            const std::size_t idx =
                static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ +
                static_cast<std::uint32_t>(phys_slot);
            if (arena_kv_handles_[idx] >= 0) {
                arena_.free_kv_block(static_cast<std::uint32_t>(arena_kv_handles_[idx]));
                arena_kv_handles_[idx] = -1;
                off_ptr[idx] = 0U;
            }
        }
    }

    core::Status alloc_phys_block_arena_handles(std::int32_t phys_slot) noexcept {
        auto* off_ptr = reinterpret_cast<std::uint32_t*>(
            meta_host_ptr(meta_layout_.arena_kv_off256_off));
        for (std::uint32_t l = 0; l < kv_layers(); ++l) {
            auto bres = arena_.alloc_kv_block();
            if (!bres.ok()) {
                for (std::uint32_t rl = 0; rl < l; ++rl) {
                    const std::size_t ridx =
                        static_cast<std::size_t>(rl) * arena_kv_slots_per_layer_ +
                        static_cast<std::uint32_t>(phys_slot);
                    if (arena_kv_handles_[ridx] >= 0) {
                        arena_.free_kv_block(static_cast<std::uint32_t>(arena_kv_handles_[ridx]));
                        arena_kv_handles_[ridx] = -1;
                        off_ptr[ridx] = 0U;
                    }
                }
                return bres.status();
            }
            const std::uint32_t h = bres.value();
            const std::size_t idx =
                static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ +
                static_cast<std::uint32_t>(phys_slot);
            arena_kv_handles_[idx] = static_cast<std::int32_t>(h);
            off_ptr[idx] = static_cast<std::uint32_t>(arena_.kv_block_offset_bytes(h) >> 8);
        }
        return core::Status::Ok();
    }

    void arena_reset_all_kv() noexcept {
        const std::uint32_t clear_limit =
            tiered_kv_.active ? tiered_kv_.tier0_pool_slots : arena_kv_slots_per_layer_;
        auto* off_ptr = h_meta_pinned_
                            ? reinterpret_cast<std::uint32_t*>(
                                  meta_host_ptr(meta_layout_.arena_kv_off256_off))
                            : nullptr;
        for (std::uint32_t l = 0; l < kv_layers(); ++l) {
            for (std::uint32_t b = 0; b < clear_limit; ++b) {
                const std::size_t idx =
                    static_cast<std::size_t>(l) * arena_kv_slots_per_layer_ + b;
                if (idx < arena_kv_handles_.size() && arena_kv_handles_[idx] >= 0) {
                    arena_.free_kv_block(static_cast<std::uint32_t>(arena_kv_handles_[idx]));
                    arena_kv_handles_[idx] = -1;
                    if (off_ptr) {
                        off_ptr[idx] = 0U;
                    }
                }
            }
        }
        std::fill(phys_blk_refcnt_.begin(), phys_blk_refcnt_.end(), 0);
        std::fill(slot_bound_highwater_.begin(), slot_bound_highwater_.end(), 0U);
        std::fill(slot_bound_blocks_.begin(), slot_bound_blocks_.end(), -1);
        if (tiered_kv_.active) {
            tiered_kv_.reset_all_sequences();
        }
        if (hiradix_active_) {
            std::fill(phys_to_slot_.begin(), phys_to_slot_.end(), -1);
            std::fill(slot_to_phys_.begin(), slot_to_phys_.end(), -1);
            std::fill(phys_last_step_.begin(), phys_last_step_.end(), 0ULL);
        }
    }

    void retain_kv_blocks(const std::int32_t* phys_blocks, std::uint32_t count) noexcept override {
        if (!phys_blocks || tiered_kv_.active) {
            return;
        }
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::int32_t blk = phys_blocks[i];
            if (blk >= 0 && static_cast<std::size_t>(blk) < phys_blk_refcnt_.size()) {
                ++phys_blk_refcnt_[static_cast<std::size_t>(blk)];
            }
        }
    }

    void release_kv_blocks(const std::int32_t* phys_blocks, std::uint32_t count) noexcept override {
        if (!phys_blocks) {
            return;
        }
        if (hiradix_active_) {
            for (std::uint32_t i = 0; i < count; ++i) {
                if (phys_blocks[i] >= 0) {
                    hiradix_free_phys(static_cast<std::uint32_t>(phys_blocks[i]));
                }
            }
            return;
        }
        if (tiered_kv_.active) {
            return;
        }
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::int32_t blk = phys_blocks[i];
            if (blk >= 0 && static_cast<std::size_t>(blk) < phys_blk_refcnt_.size()) {
                auto& rc = phys_blk_refcnt_[static_cast<std::size_t>(blk)];
                if (rc > 0) {
                    --rc;
                }
                if (rc == 0) {
                    free_phys_block_arena_handles(blk);
                }
            }
        }
    }

    void rollback_kv_sequence(std::uint32_t seq_slot, std::uint32_t total_tokens) noexcept override {
        if (seq_slot >= kv_plan_.max_seqs) return;
        cudaSetDevice(static_cast<int>(opts_.device_index));
        // All tentative attention writes finish before arena handles can be recycled.
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return;
        unpin_step_pages();
        if (hiradix_active_) {
            // Engine kv_allocator already released zero-ref blocks through release_kv_blocks.
        } else if (tiered_kv_.active) {
            tiered_kv_.rollback_sequence(seq_slot, total_tokens, [this](std::int32_t phys) {
                free_phys_block_arena_handles(phys);
            });
        } else {
            const std::uint32_t keep = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(total_tokens) + kv_plan_.block_size - 1U) / kv_plan_.block_size);
            const std::size_t row = static_cast<std::size_t>(seq_slot) * kv_plan_.max_blocks_per_seq;
            const std::uint32_t end = slot_bound_highwater_[seq_slot];
            for (std::uint32_t lb = keep; lb < end; ++lb) {
                const std::int32_t phys = slot_bound_blocks_[row + lb];
                if (phys < 0) continue;
                slot_bound_blocks_[row + lb] = -1;
                release_kv_blocks(&phys, 1U);
            }
            slot_bound_highwater_[seq_slot] = std::min(keep, end);
        }
        if (h_meta_pinned_) {
            auto* seq_lens = reinterpret_cast<std::int32_t*>(meta_host_ptr(meta_layout_.seq_lens_off));
            seq_lens[seq_slot] = static_cast<std::int32_t>(total_tokens);
        }
        kv_meta_copied_this_step_ = false;
    }

    void unbind_kv_sequence_slot(std::uint32_t seq_slot) noexcept override {
        if (hiradix_active_) {
            return; // Radix-shared payloads remain tracked by physical block ID.
        }
        if (seq_slot < kv_plan_.max_seqs) {
            arena_free_slot_kv(seq_slot);
        }
    }

    void drop_kv_block_phys(std::int32_t phys_blk) noexcept override {
        if (hiradix_active_ && phys_blk >= 0) {
            hiradix_free_phys(static_cast<std::uint32_t>(phys_blk));
        }
    }

    void rebind_kv_block(std::uint32_t seq_slot,
                         std::uint32_t lb,
                         std::int32_t new_phys_blk) noexcept override {
        if (tiered_kv_.active || seq_slot >= kv_plan_.max_seqs ||
            lb >= kv_plan_.max_blocks_per_seq) {
            return;
        }
        const std::size_t slot_idx =
            static_cast<std::size_t>(seq_slot) * kv_plan_.max_blocks_per_seq + lb;
        const std::int32_t old_blk = slot_bound_blocks_[slot_idx];
        if (old_blk == new_phys_blk) {
            return;
        }
        if (old_blk >= 0 && static_cast<std::size_t>(old_blk) < phys_blk_refcnt_.size()) {
            auto& rc = phys_blk_refcnt_[static_cast<std::size_t>(old_blk)];
            if (rc > 0) {
                --rc;
            }
            if (rc == 0) {
                free_phys_block_arena_handles(old_blk);
            }
        }
        if (new_phys_blk >= 0 &&
            static_cast<std::size_t>(new_phys_blk) < phys_blk_refcnt_.size()) {
            ++phys_blk_refcnt_[static_cast<std::size_t>(new_phys_blk)];
        }
        slot_bound_blocks_[slot_idx] = new_phys_blk;
        if (new_phys_blk >= 0) slot_bound_highwater_[seq_slot] = std::max(slot_bound_highwater_[seq_slot], lb + 1U);
    }

    void arena_free_slot_kv(std::uint32_t slot) noexcept {
        if (hiradix_active_) {
            return;
        }
        if (tiered_kv_.active) {
            tiered_kv_.free_sequence(slot, [this](std::int32_t phys) {
                free_phys_block_arena_handles(phys);
            });
            return;
        }
        const std::size_t row_off = static_cast<std::size_t>(slot) * kv_plan_.max_blocks_per_seq;
        for (std::uint32_t lb = 0; lb < kv_plan_.max_blocks_per_seq; ++lb) {
            const std::int32_t blk = slot_bound_blocks_[row_off + lb];
            if (blk >= 0) {
                slot_bound_blocks_[row_off + lb] = -1;
                if (static_cast<std::size_t>(blk) < phys_blk_refcnt_.size()) {
                    auto& rc = phys_blk_refcnt_[static_cast<std::size_t>(blk)];
                    if (rc > 0) {
                        --rc;
                    }
                    if (rc == 0) {
                        free_phys_block_arena_handles(blk);
                    }
                } else {
                    free_phys_block_arena_handles(blk);
                }
            }
        }
        slot_bound_highwater_[slot] = 0U;
    }

    core::Status ensure_arena_kv_for_step(const void* kv_cache_k_ptr,
                                          const void* kv_cache_v_ptr,
                                          const std::int32_t* positions,
                                          const std::int32_t* token_seq_slots,
                                          const std::int32_t* block_table,
                                          std::uint32_t num_tokens,
                                          std::uint32_t block_size,
                                          std::uint32_t max_blocks_per_seq,
                                          bool& out_dirty) {
        out_dirty = false;
        if (!host_kv_latched_ || kv_cache_k_ptr != host_kv_k_base_ ||
            kv_cache_v_ptr != host_kv_v_base_) {
            arena_reset_all_kv();
            host_kv_k_base_ = static_cast<const std::uint8_t*>(kv_cache_k_ptr);
            host_kv_v_base_ = static_cast<const std::uint8_t*>(kv_cache_v_ptr);
            host_kv_latched_ = true;
            out_dirty = true;
        }
        if (hiradix_active_) {
            return hiradix_ensure_step(block_table, positions, token_seq_slots, num_tokens,
                                       block_size, max_blocks_per_seq, out_dirty);
        }
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            if (positions[t] == 0) {
                arena_free_slot_kv(static_cast<std::uint32_t>(token_seq_slots[t]));
                out_dirty = true;
            }
        }
        if (tiered_kv_.active) {
            for (std::uint32_t t = 0; t < num_tokens; ++t) {
                const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
                const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
                const std::uint32_t lb = pos / block_size;
                if (lb >= tiered_kv_.cfg.max_blocks_per_seq) {
                    return core::Status::InvalidArgument("Logical KV block exceeds max_blocks_per_seq");
                }
                const std::size_t row =
                    static_cast<std::size_t>(slot) * tiered_kv_.cfg.max_blocks_per_seq;
                std::int32_t phys = tiered_kv_.logical_to_phys[row + lb];
                if (phys < 0) {
                    bool need_evict = (tiered_kv_.free_phys_top == 0);
                    if (!need_evict) {
                        phys = tiered_kv_.free_phys_stack[--tiered_kv_.free_phys_top];
                        if (!alloc_phys_block_arena_handles(phys).ok()) {
                            tiered_kv_.free_phys_stack[tiered_kv_.free_phys_top++] = phys;
                            phys = -1;
                            need_evict = true;
                        }
                    }
                    if (need_evict) {
                        const std::int32_t victim_lb =
                            tiered_kv_.mgr.select_eviction_victim_block(slot, lb + 1U);
                        if (victim_lb < 0) {
                            return core::Status::NotSupported(
                                "Tier-0 VRAM KV full with no unpinned eviction victim");
                        }
                        const std::int32_t vphys = tiered_kv_.logical_to_phys[row + victim_lb];
                        if (auto st = offload_phys_block_to_kv_tier(
                                slot, static_cast<std::uint32_t>(victim_lb), vphys);
                            !st.ok()) {
                            return st;
                        }
                        tiered_kv_.logical_to_phys[row + victim_lb] = -1;
                        tiered_kv_.append_block_table[row + victim_lb] = -1;
                        phys = vphys;
                    }
                    tiered_kv_.logical_to_phys[row + lb] = phys;
                    tiered_kv_.append_block_table[row + lb] = phys;
                    tiered_kv_.register_tier0_block(slot, lb, phys, tiered_kv_.step_id);
                    out_dirty = true;
                } else {
                    tiered_kv_.register_tier0_block(slot, lb, phys, tiered_kv_.step_id);
                }
            }
            if (tiered_kv_.cfg.sparse_mode == core::KvSparseOffloadMode::Int8 &&
                tiered_kv_.has_offloaded_blocks() && num_tokens == 1U) {
                (void)tiered_kv_.mgr.submit_mode_b_speculative_prefetch(
                    static_cast<std::uint32_t>(token_seq_slots[0]), 0U);
            }
            return core::Status::Ok();
        }

        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            const std::uint32_t pos = static_cast<std::uint32_t>(positions[t]);
            const std::uint32_t slot = static_cast<std::uint32_t>(token_seq_slots[t]);
            const std::uint32_t lb = pos / block_size;
            const std::int32_t logical_blk =
                block_table[static_cast<std::size_t>(slot) * max_blocks_per_seq + lb];
            if (logical_blk < 0 ||
                static_cast<std::uint32_t>(logical_blk) >= arena_kv_slots_per_layer_) {
                return core::Status::InvalidArgument("Logical KV block index out of Arena bounds");
            }
            const std::size_t slot_idx =
                static_cast<std::size_t>(slot) * kv_plan_.max_blocks_per_seq + lb;
            const std::int32_t old_blk = slot_bound_blocks_[slot_idx];
            if (old_blk != logical_blk) {
                if (old_blk >= 0 && static_cast<std::size_t>(old_blk) < phys_blk_refcnt_.size()) {
                    auto& old_rc = phys_blk_refcnt_[static_cast<std::size_t>(old_blk)];
                    if (old_rc > 0) {
                        --old_rc;
                    }
                    if (old_rc == 0) {
                        free_phys_block_arena_handles(old_blk);
                    }
                }
                if (arena_kv_handles_[static_cast<std::uint32_t>(logical_blk)] < 0) {
                    if (auto st = alloc_phys_block_arena_handles(logical_blk); !st.ok()) {
                        return st;
                    }
                }
                ++phys_blk_refcnt_[static_cast<std::size_t>(logical_blk)];
                slot_bound_blocks_[slot_idx] = logical_blk;
                slot_bound_highwater_[slot] = std::max(slot_bound_highwater_[slot], lb + 1U);
                out_dirty = true;
            }
        }
        return core::Status::Ok();
    }

    bool resolve_kv_offsets(const void* k_ptr,
                            const void* v_ptr,
                            std::size_t& out_k_off,
                            std::size_t& out_v_off) const noexcept {
        if (!host_kv_latched_ || !d_arena_) {
            return false;
        }
        const auto* ku8 = static_cast<const std::uint8_t*>(k_ptr);
        const auto* vu8 = static_cast<const std::uint8_t*>(v_ptr);
        if (ku8 < host_kv_k_base_ || vu8 < host_kv_v_base_) {
            return false;
        }
        const std::size_t ko = static_cast<std::size_t>(ku8 - host_kv_k_base_);
        const std::size_t vo = static_cast<std::size_t>(vu8 - host_kv_v_base_);
        const std::size_t max_sentinel = std::max<std::size_t>(
            static_cast<std::size_t>(cfg_.num_hidden_layers) * 64ULL, kv_plan_.total_kv_bytes / 2ULL);
        if (ko >= max_sentinel || vo >= max_sentinel) {
            return false;
        }
        out_k_off = ko;
        out_v_off = vo;
        return true;
    }

    void destroy_graphs() noexcept {
        for (auto& g : graph_body_) {
            if (g) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
        for (auto& row : graph_head_) {
            for (auto& g : row) {
                if (g) {
                    cudaGraphExecDestroy(g);
                    g = nullptr;
                }
            }
        }
    }

    void unpin_step_pages() noexcept {
        for (std::uint32_t pid : pinned_arena_pages_this_step_) {
            arena_.unpin_page(pid);
        }
        pinned_arena_pages_this_step_.clear();
    }

    // ---------------------------------------------------------------------
    // Sprint 6J: GGUF MoE heterogeneous hot-expert slots + CPU integer SIMD cold path
    // ---------------------------------------------------------------------
    core::Status prepare_gguf_moe(const core::ModelConfig& cfg,
                                  const core::GgufModelLoader& loader) {
        const std::uint32_t L = cfg.num_hidden_layers;
        const std::uint32_t E = cfg.num_experts;
        gguf_moe_total_experts_ = L * E;
        gguf_moe_layers_.clear();
        gguf_moe_layers_.resize(L);
        gguf_moe_host_bytes_ = 0;
        std::size_t gate_max = 0, up_max = 0, down_max = 0;
        auto fill_proj = [&](const std::string& lname, const char* proj_name,
                             std::uint32_t in_f, std::uint32_t out_f,
                             GgufMoeProjMeta& out) -> core::Status {
            const std::string name =
                "model.layers." + lname + ".mlp.experts." + proj_name + ".weight";
            core::GgufTensorInfo info;
            auto res = loader.tensor_view(name, &info);
            if (!res.ok()) return res.status();
            if (info.n_dims != 3 || info.dims[0] != in_f || info.dims[1] != out_f ||
                info.dims[2] != E) {
                return core::Status::InvalidArgument("GGUF MoE tensor shape mismatch: " + name);
            }
            const std::size_t row_bytes = core::gguf_row_bytes(info.type, in_f);
            if (row_bytes == 0) {
                return core::Status::NotSupported(std::string("Unsupported GGUF MoE type ") +
                                                  core::ggml_type_name(info.type));
            }
            const std::uint32_t be = core::ggml_type_block_elems(info.type);
            const std::uint32_t bb = core::ggml_type_block_bytes(info.type);
            if (be == 0 || bb == 0) {
                return core::Status::NotSupported("Invalid GGUF MoE block layout");
            }
            out.type = info.type;
            out.in_features = in_f;
            out.out_features = out_f;
            out.block_elems = be;
            out.block_bytes = bb;
            out.row_stride_bytes = row_bytes;
            out.slice_bytes = row_bytes * static_cast<std::size_t>(out_f);
            out.host_base = res.value();
            if (static_cast<std::uint64_t>(info.byte_size) <
                static_cast<std::uint64_t>(out.slice_bytes) * E) {
                return core::Status::InvalidArgument("GGUF MoE packed tensor too small: " + name);
            }
            return core::Status::Ok();
        };
        for (std::uint32_t l = 0; l < L; ++l) {
            auto meta = std::make_unique<GgufMoeLayerMeta>();
            meta->layer = l;
            const std::string ls = std::to_string(l);
            if (auto st = fill_proj(ls, "gate_proj", cfg.hidden_size,
                                    cfg.moe_intermediate_size, meta->gate);
                !st.ok()) return st;
            if (auto st = fill_proj(ls, "up_proj", cfg.hidden_size,
                                    cfg.moe_intermediate_size, meta->up);
                !st.ok()) return st;
            if (auto st = fill_proj(ls, "down_proj", cfg.moe_intermediate_size,
                                    cfg.hidden_size, meta->down);
                !st.ok()) return st;
            gate_max = std::max(gate_max, meta->gate.slice_bytes);
            up_max = std::max(up_max, meta->up.slice_bytes);
            down_max = std::max(down_max, meta->down.slice_bytes);
            gguf_moe_host_bytes_ +=
                static_cast<std::uint64_t>(meta->gate.slice_bytes + meta->up.slice_bytes +
                                           meta->down.slice_bytes) *
                E;
            gguf_moe_layers_[l] = std::move(meta);
        }
        gguf_moe_gate_cap_ = align_up(gate_max, 256ULL);
        gguf_moe_up_cap_ = align_up(up_max, 256ULL);
        gguf_moe_down_cap_ = align_up(down_max, 256ULL);
        gguf_moe_gate_off_ = 0;
        gguf_moe_up_off_ = gguf_moe_gate_cap_;
        gguf_moe_down_off_ = gguf_moe_up_off_ + gguf_moe_up_cap_;
        gguf_moe_slot_stride_ = gguf_moe_down_off_ + gguf_moe_down_cap_;

        moe_max_tokens_ = std::max<std::uint32_t>(8U, scratch_plan_.max_tokens);
        moe_max_pairs_ = moe_max_tokens_ * E;
        const std::size_t max_in_elems =
            static_cast<std::size_t>(moe_max_tokens_) * cfg.hidden_size;
        const std::size_t max_inter_elems =
            static_cast<std::size_t>(moe_max_tokens_) * cfg.moe_intermediate_size;
        const std::size_t xq_chunks =
            static_cast<std::size_t>(moe_max_tokens_) *
            (std::max(cfg.hidden_size, cfg.moe_intermediate_size) / 32U);
        d_moe_gather_x_ = static_cast<std::uint8_t*>(
            alloc_device_bytes(max_in_elems * sizeof(std::uint16_t)));
        d_moe_xq_ = static_cast<cuda_kernels::CudaQ8Block*>(
            alloc_device_bytes(xq_chunks * sizeof(cuda_kernels::CudaQ8Block)));
        d_moe_gate_ = alloc_device_bytes(max_inter_elems * sizeof(std::uint16_t));
        d_moe_up_ = alloc_device_bytes(max_inter_elems * sizeof(std::uint16_t));
        d_moe_out_ = alloc_device_bytes(max_in_elems * sizeof(std::uint16_t));
        d_moe_pair_toks_ = static_cast<std::int32_t*>(
            alloc_device_bytes(static_cast<std::size_t>(moe_max_pairs_) * sizeof(std::int32_t)));
        d_moe_pair_w_ = static_cast<float*>(
            alloc_device_bytes(static_cast<std::size_t>(moe_max_pairs_) * sizeof(float)));
        if (!d_moe_gather_x_ || !d_moe_xq_ || !d_moe_gate_ || !d_moe_up_ || !d_moe_out_ ||
            !d_moe_pair_toks_ || !d_moe_pair_w_) {
            return core::Status::NotSupported("GGUF MoE scratch buffers exceed VRAM budget");
        }
        if (!gguf_moe_hybrid_) return core::Status::Ok();

        gguf_moe_hot_slots_ =
            std::min<std::uint32_t>(opts_.hot_expert_slots, gguf_moe_total_experts_);
        if (gguf_moe_hot_slots_ > 0U) {
            const std::size_t bytes =
                static_cast<std::size_t>(gguf_moe_hot_slots_) * gguf_moe_slot_stride_;
            d_moe_hot_ = static_cast<std::uint8_t*>(alloc_device_bytes(bytes));
            if (!d_moe_hot_) {
                return core::Status::NotSupported(
                    "GGUF MoE hot-expert arena exceeds --vram-budget / safe_working_set_bytes");
            }
            moe_slots_.assign(gguf_moe_hot_slots_, GgufMoeHotSlot{});
            for (auto& s : moe_slots_) {
                if (cudaEventCreateWithFlags(&s.ev, cudaEventDisableTiming) != cudaSuccess) {
                    return core::Status::InternalError("CUDA MoE hot-slot event create failed");
                }
            }
        }
        moe_expert_slot_.assign(gguf_moe_total_experts_, -1);
        moe_promoting_.assign(gguf_moe_total_experts_, 0U);
        moe_heat_.assign(gguf_moe_total_experts_, 0.0f);
        moe_last_hit_step_.assign(gguf_moe_total_experts_, 0ULL);
        if (cudaStreamCreateWithFlags(&moe_migrate_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            return core::Status::InternalError("CUDA MoE migration stream create failed");
        }
        d_moe_cold_f16_ =
            alloc_device_bytes(max_in_elems * sizeof(std::uint16_t));
        if (!d_moe_cold_f16_) {
            return core::Status::NotSupported("GGUF MoE cold staging exceeds VRAM budget");
        }
        const std::size_t hidden_bytes =
            align_up(max_in_elems * sizeof(std::uint16_t), 256ULL);
        const std::size_t cold_f16_bytes = hidden_bytes;
        const std::size_t cold_acc_bytes =
            align_up(max_in_elems * sizeof(float), 256ULL);
        const std::size_t pinned_total = hidden_bytes + cold_f16_bytes + cold_acc_bytes;
        if (cudaHostAlloc(&h_moe_pinned_base_, pinned_total, cudaHostAllocDefault) !=
            cudaSuccess) {
            return core::Status::InternalError("CUDA MoE pinned host staging failed");
        }
        auto* base = static_cast<std::uint8_t*>(h_moe_pinned_base_);
        h_moe_hidden_pinned_ = base;
        h_moe_cold_f16_pinned_ = reinterpret_cast<std::uint16_t*>(base + hidden_bytes);
        h_moe_cold_accum_ = reinterpret_cast<float*>(base + hidden_bytes + cold_f16_bytes);
        moe_cpu_x_.assign(static_cast<std::size_t>(8U) * cfg.hidden_size, 0.0f);
        moe_cpu_gate_.assign(static_cast<std::size_t>(8U) * cfg.moe_intermediate_size, 0.0f);
        moe_cpu_up_.assign(static_cast<std::size_t>(8U) * cfg.moe_intermediate_size, 0.0f);
        moe_cpu_out_.assign(static_cast<std::size_t>(8U) * cfg.hidden_size, 0.0f);
        moe_cpu_threads_ = opts_.cpu_threads_override;
        auto sys = pal::create_sys_probe();
        if (moe_cpu_threads_ == 0U && sys) {
            if (auto topo = sys->probe_cpu_topology(); topo.ok()) {
                const auto& t = topo.value();
                if (t.performance_cores > 0U && t.performance_cores <= t.physical_cores) {
                    moe_cpu_threads_ = t.performance_cores;
                } else if (t.physical_cores > 0U) {
                    moe_cpu_threads_ = t.physical_cores;
                } else {
                    moe_cpu_threads_ = std::max<std::uint32_t>(1U, t.logical_cores);
                }
            }
        }
        if (moe_cpu_threads_ == 0U) moe_cpu_threads_ = 1U;
        moe_cpu_team_ =
            std::make_unique<detail::PersistentTeam>(moe_cpu_threads_, sys.get(), false);
        return core::Status::Ok();
    }

    void poll_gguf_moe_migrations() noexcept {
        if (!gguf_moe_hybrid_) return;
        for (std::uint32_t i = 0; i < moe_slots_.size(); ++i) {
            auto& s = moe_slots_[i];
            if (!s.pending || !s.ev) continue;
            if (cudaEventQuery(s.ev) == cudaSuccess) {
                s.pending = false;
                s.ready = true;
                if (s.exp_key >= 0) {
                    moe_expert_slot_[static_cast<std::size_t>(s.exp_key)] =
                        static_cast<std::int32_t>(i);
                    moe_promoting_[static_cast<std::size_t>(s.exp_key)] = 0U;
                    ++moe_migrations_;
                }
            }
        }
    }

    void maybe_promote_gguf_moe(const GgufMoeLayerMeta& meta, std::uint32_t expert,
                                std::uint32_t& migrations_this_call) {
        if (!gguf_moe_hybrid_ || moe_slots_.empty() || migrations_this_call >= 2U) return;
        const std::size_t key =
            static_cast<std::size_t>(meta.layer) * cfg_.num_experts + expert;
        if (key >= moe_expert_slot_.size()) return;
        if (moe_expert_slot_[key] >= 0 || moe_promoting_[key] != 0U) return;
        if (moe_heat_[key] < 1.5f) return;
        std::int32_t best = -1;
        float best_heat = 1.0e30f;
        for (std::uint32_t i = 0; i < moe_slots_.size(); ++i) {
            auto& s = moe_slots_[i];
            if (s.pending) continue;
            if (s.exp_key < 0) {
                best = static_cast<std::int32_t>(i);
                best_heat = -1.0f;
                break;
            }
            if (!s.ready) continue;
            if (s.last_used_step >= hetero_step_id_ || s.pin_step >= hetero_step_id_) continue;
            const float vh = moe_heat_[static_cast<std::size_t>(s.exp_key)];
            if (vh < best_heat && vh < moe_heat_[key] * 0.85f) {
                best_heat = vh;
                best = static_cast<std::int32_t>(i);
            }
        }
        if (best < 0) return;
        auto& slot = moe_slots_[static_cast<std::size_t>(best)];
        if (slot.exp_key >= 0) {
            const std::size_t old_key = static_cast<std::size_t>(slot.exp_key);
            if (old_key < moe_expert_slot_.size()) {
                moe_expert_slot_[old_key] = -1;
                moe_heat_[old_key] *= 0.5f;
            }
        }
        slot.exp_key = static_cast<std::int32_t>(key);
        slot.pending = true;
        slot.ready = false;
        slot.last_used_step = hetero_step_id_;
        slot.pin_step = hetero_step_id_;
        moe_promoting_[key] = 1U;
        std::uint8_t* dst = d_moe_hot_ +
                            static_cast<std::size_t>(best) * gguf_moe_slot_stride_;
        const std::uint8_t* gsrc = meta.gate.host_base +
                                   static_cast<std::size_t>(expert) * meta.gate.slice_bytes;
        const std::uint8_t* usrc = meta.up.host_base +
                                   static_cast<std::size_t>(expert) * meta.up.slice_bytes;
        const std::uint8_t* dsrc = meta.down.host_base +
                                   static_cast<std::size_t>(expert) * meta.down.slice_bytes;
        cudaMemcpyAsync(dst + gguf_moe_gate_off_, gsrc, meta.gate.slice_bytes,
                        cudaMemcpyHostToDevice, moe_migrate_stream_);
        cudaMemcpyAsync(dst + gguf_moe_up_off_, usrc, meta.up.slice_bytes,
                        cudaMemcpyHostToDevice, moe_migrate_stream_);
        cudaMemcpyAsync(dst + gguf_moe_down_off_, dsrc, meta.down.slice_bytes,
                        cudaMemcpyHostToDevice, moe_migrate_stream_);
        cudaEventRecord(slot.ev, moe_migrate_stream_);
        ++migrations_this_call;
    }

    void cpu_moe_run_rows(const CpuGgufLinearWeight& w, const CpuQ8ActivationBuffer& qact,
                          float* out) {
        if (moe_cpu_team_ && moe_cpu_threads_ > 1U && w.out_features > 64U) {
            moe_cpu_team_->parallel_for(w.out_features, [&](std::size_t r0, std::size_t r1) {
                (void)cpu_gguf_linear_gemv_q8(w, qact, out, static_cast<std::uint32_t>(r0),
                                              static_cast<std::uint32_t>(r1));
            });
        } else {
            (void)cpu_gguf_linear_gemv_q8(w, qact, out, 0U, w.out_features);
        }
    }

    void cpu_moe_expert_eval_batch(const GgufMoeLayerMeta& meta, const float* hidden_f32,
                                   const std::vector<GgufMoePair>& pairs, std::uint32_t start,
                                   std::uint32_t count, float* accum,
                                   std::uint32_t hidden_size, std::uint32_t moe_inter_size) {
        if (count == 0U) return;
        const std::uint32_t expert = pairs[start].expert;
        auto make_weight = [&](const GgufMoeProjMeta& p) {
            CpuGgufLinearWeight w;
            w.layout = core::QuantLinearLayout::GgufBlocks;
            w.type = p.type;
            w.in_features = p.in_features;
            w.out_features = p.out_features;
            w.row_stride_bytes = p.row_stride_bytes;
            w.data = p.host_base + static_cast<std::size_t>(expert) * p.slice_bytes;
            return w;
        };
        const CpuGgufLinearWeight gw = make_weight(meta.gate);
        const CpuGgufLinearWeight uw = make_weight(meta.up);
        const CpuGgufLinearWeight dw = make_weight(meta.down);
        for (std::uint32_t off = 0; off < count; off += 8U) {
            const std::uint32_t n = std::min<std::uint32_t>(8U, count - off);
            for (std::uint32_t i = 0; i < n; ++i) {
                const auto& pr = pairs[start + off + i];
                std::memcpy(moe_cpu_x_.data() + static_cast<std::size_t>(i) * hidden_size,
                            hidden_f32 + static_cast<std::size_t>(pr.token) * hidden_size,
                            static_cast<std::size_t>(hidden_size) * sizeof(float));
            }
            prepare_cpu_q8_activation(moe_cpu_x_.data(), n, hidden_size, moe_cpu_qact_);
            cpu_moe_run_rows(gw, moe_cpu_qact_, moe_cpu_gate_.data());
            cpu_moe_run_rows(uw, moe_cpu_qact_, moe_cpu_up_.data());
            const std::uint32_t inter_elems = n * moe_inter_size;
            for (std::uint32_t i = 0; i < inter_elems; ++i) {
                const float g = moe_cpu_gate_[i];
                moe_cpu_gate_[i] = (g / (1.0f + std::exp(-g))) * moe_cpu_up_[i];
            }
            prepare_cpu_q8_activation(moe_cpu_gate_.data(), n, moe_inter_size, moe_cpu_qact_);
            cpu_moe_run_rows(dw, moe_cpu_qact_, moe_cpu_out_.data());
            for (std::uint32_t i = 0; i < n; ++i) {
                const auto& pr = pairs[start + off + i];
                float* dst = accum + static_cast<std::size_t>(pr.token) * hidden_size;
                const float* outrow = moe_cpu_out_.data() +
                                      static_cast<std::size_t>(i) * hidden_size;
                for (std::uint32_t j = 0; j < hidden_size; ++j) {
                    dst[j] += pr.weight * outrow[j];
                }
            }
        }
    }

    core::Status moe_grouped_forward_gguf(
        const std::vector<core::ExpertWeightsHandles>& experts,
        std::uint32_t num_tokens, std::uint32_t hidden_size, std::uint32_t moe_inter_size,
        std::uint32_t top_k, std::size_t h_off, std::size_t ids_off, std::size_t tw_off,
        std::size_t acc_off) {
        const std::uint32_t total_slots = num_tokens * top_k;
        if (total_slots > moe_max_pairs_ || num_tokens > moe_max_tokens_) {
            return abort_with(core::Status::InvalidArgument("GGUF MoE batch exceeds scratch capacity"));
        }
        const std::size_t x_bytes =
            static_cast<std::size_t>(num_tokens) * hidden_size * sizeof(std::uint16_t);
        const GgufMoeLayerMeta* hmeta = nullptr;
        if (gguf_moe_hybrid_) {
            hmeta = static_cast<const GgufMoeLayerMeta*>(experts[0].gate_proj.impl);
            if (!hmeta) {
                return abort_with(core::Status::InvalidArgument("Null GGUF MoE layer metadata"));
            }
        }
        poll_gguf_moe_migrations();
        cudaMemsetAsync(d_scratch_ + acc_off, 0, x_bytes, stream_);
        moe_h_ids_.resize(total_slots);
        moe_h_w_.resize(total_slots);
        if (cudaMemcpyAsync(moe_h_ids_.data(), d_scratch_ + ids_off,
                            static_cast<std::size_t>(total_slots) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaMemcpyAsync(moe_h_w_.data(), d_scratch_ + tw_off,
                            static_cast<std::size_t>(total_slots) * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
            return abort_with(core::Status::InternalError("GGUF MoE topk copy failed"));
        }
        if (gguf_moe_hybrid_) {
            if (cudaMemcpyAsync(h_moe_hidden_pinned_, d_scratch_ + h_off, x_bytes,
                                cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
                return abort_with(core::Status::InternalError("GGUF MoE hidden copy failed"));
            }
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return abort_with(core::Status::InternalError("GGUF MoE router sync failed"));
        }
        const std::uint32_t num_experts = cfg_.num_experts;
        moe_pairs_.clear();
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint32_t idx = t * top_k + k;
                const std::int32_t e = moe_h_ids_[idx];
                if (e < 0 || static_cast<std::uint32_t>(e) >= num_experts) {
                    return abort_with(core::Status::InvalidArgument("Invalid MoE expert id"));
                }
                moe_pairs_.push_back(GgufMoePair{static_cast<std::uint32_t>(e), t, idx,
                                                 moe_h_w_[idx]});
            }
        }
        std::sort(moe_pairs_.begin(), moe_pairs_.end(),
                  [](const GgufMoePair& a, const GgufMoePair& b) {
                      if (a.expert != b.expert) return a.expert < b.expert;
                      return a.ordinal < b.ordinal;
                  });
        moe_sorted_toks_.resize(total_slots);
        moe_sorted_w_.resize(total_slots);
        for (std::uint32_t i = 0; i < total_slots; ++i) {
            moe_sorted_toks_[i] = static_cast<std::int32_t>(moe_pairs_[i].token);
            moe_sorted_w_[i] = moe_pairs_[i].weight;
        }
        if (cudaMemcpyAsync(d_moe_pair_toks_, moe_sorted_toks_.data(),
                            static_cast<std::size_t>(total_slots) * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(d_moe_pair_w_, moe_sorted_w_.data(),
                            static_cast<std::size_t>(total_slots) * sizeof(float),
                            cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            return abort_with(core::Status::InternalError("GGUF MoE pair upload failed"));
        }
        if (gguf_moe_hybrid_) {
            const std::size_t elems = static_cast<std::size_t>(num_tokens) * hidden_size;
            h_moe_hidden_f32_.resize(elems);
            const auto* src = static_cast<const std::uint16_t*>(h_moe_hidden_pinned_);
            for (std::size_t i = 0; i < elems; ++i) {
                h_moe_hidden_f32_[i] = core::gguf_fp16_to_f32(src[i]);
            }
            std::fill(h_moe_cold_accum_, h_moe_cold_accum_ + elems, 0.0f);
        }
        auto make_params = [](std::uint32_t in_f, std::uint32_t out_f, std::uint32_t rows,
                              core::GgmlType type, std::uint32_t block_elems,
                              std::uint32_t block_bytes, std::size_t row_stride) {
            cuda_kernels::CudaGgufLinearParams p{};
            p.in_features = in_f;
            p.out_features = out_f;
            p.batch_rows = rows;
            p.type = static_cast<std::uint32_t>(type);
            p.has_bias = 0U;
            p.row_stride_bytes = static_cast<std::uint32_t>(row_stride);
            p.block_elems = block_elems;
            p.block_bytes = block_bytes;
            return p;
        };
        auto run_gpu_group = [&](std::uint32_t start, std::uint32_t cnt,
                                 std::uint32_t expert, std::uint32_t slot) {
            const void* gate_w = nullptr;
            const void* up_w = nullptr;
            const void* down_w = nullptr;
            cuda_kernels::CudaGgufLinearParams p_gate{};
            cuda_kernels::CudaGgufLinearParams p_up{};
            cuda_kernels::CudaGgufLinearParams p_dn{};
            if (gguf_moe_hybrid_) {
                const std::uint8_t* sb = d_moe_hot_ +
                                         static_cast<std::size_t>(slot) * gguf_moe_slot_stride_;
                gate_w = sb + gguf_moe_gate_off_;
                up_w = sb + gguf_moe_up_off_;
                down_w = sb + gguf_moe_down_off_;
                p_gate = make_params(hmeta->gate.in_features, hmeta->gate.out_features, cnt,
                                     hmeta->gate.type, hmeta->gate.block_elems,
                                     hmeta->gate.block_bytes, hmeta->gate.row_stride_bytes);
                p_up = make_params(hmeta->up.in_features, hmeta->up.out_features, cnt,
                                   hmeta->up.type, hmeta->up.block_elems,
                                   hmeta->up.block_bytes, hmeta->up.row_stride_bytes);
                p_dn = make_params(hmeta->down.in_features, hmeta->down.out_features, cnt,
                                   hmeta->down.type, hmeta->down.block_elems,
                                   hmeta->down.block_bytes, hmeta->down.row_stride_bytes);
            } else {
                if (expert >= experts.size()) {
                    return core::Status::InvalidArgument("GGUF MoE expert out of range");
                }
                const auto* gw = static_cast<const CudaGgufLinearWeight*>(
                    experts[expert].gate_proj.impl);
                const auto* uw = static_cast<const CudaGgufLinearWeight*>(
                    experts[expert].up_proj.impl);
                const auto* dw = static_cast<const CudaGgufLinearWeight*>(
                    experts[expert].down_proj.impl);
                if (!gw || !uw || !dw) {
                    return core::Status::InvalidArgument("Null GGUF MoE expert handle");
                }
                gate_w = gw->d_w;
                up_w = uw->d_w;
                down_w = dw->d_w;
                p_gate = make_params(gw->in_features, gw->out_features, cnt, gw->type,
                                     gw->block_elems, gw->block_bytes, gw->row_stride_bytes);
                p_up = make_params(uw->in_features, uw->out_features, cnt, uw->type,
                                   uw->block_elems, uw->block_bytes, uw->row_stride_bytes);
                p_dn = make_params(dw->in_features, dw->out_features, cnt, dw->type,
                                   dw->block_elems, dw->block_bytes, dw->row_stride_bytes);
            }
            cuda_kernels::launch_gather_rows_f16(
                d_scratch_ + h_off, d_moe_pair_toks_ + start, d_moe_gather_x_, cnt,
                hidden_size, stream_);
            cuda_kernels::launch_quantize_x_q8(d_moe_gather_x_, d_moe_xq_, cnt, hidden_size,
                                               stream_);
            cuda_kernels::launch_linear_gguf_q8(gate_w, nullptr, d_moe_xq_, d_moe_gate_, p_gate,
                                                stream_);
            cuda_kernels::launch_linear_gguf_q8(up_w, nullptr, d_moe_xq_, d_moe_up_, p_up,
                                                stream_);
            cuda_kernels::launch_swiglu_f16(d_moe_gate_, d_moe_up_, d_moe_gate_,
                                            cnt * moe_inter_size, stream_);
            cuda_kernels::launch_quantize_x_q8(d_moe_gate_, d_moe_xq_, cnt, moe_inter_size,
                                               stream_);
            cuda_kernels::launch_linear_gguf_q8(down_w, nullptr, d_moe_xq_, d_moe_out_, p_dn,
                                                stream_);
            cuda_kernels::launch_moe_scatter_weighted_add_f16(
                d_moe_out_, d_moe_pair_w_ + start, d_moe_pair_toks_ + start,
                d_scratch_ + acc_off, cnt, hidden_size, stream_);
            return core::Status::Ok();
        };
        moe_cold_groups_.clear();
        std::uint32_t gstart = 0;
        std::uint32_t migrations_this_call = 0;
        while (gstart < total_slots) {
            const std::uint32_t expert = moe_pairs_[gstart].expert;
            std::uint32_t gend = gstart + 1U;
            while (gend < total_slots && moe_pairs_[gend].expert == expert) ++gend;
            const std::uint32_t cnt = gend - gstart;
            bool hot = true;
            std::uint32_t slot = 0U;
            if (gguf_moe_hybrid_) {
                const std::size_t key =
                    static_cast<std::size_t>(hmeta->layer) * num_experts + expert;
                uint64_t last = moe_last_hit_step_[key];
                float& heat = moe_heat_[key];
                if (last != 0ULL && hetero_step_id_ > last) {
                    const uint64_t delta =
                        std::min<std::uint64_t>(hetero_step_id_ - last, 64ULL);
                    heat *= std::pow(0.98f, static_cast<float>(delta));
                }
                heat += static_cast<float>(cnt);
                moe_last_hit_step_[key] = hetero_step_id_;
                const std::int32_t mapped = moe_expert_slot_[key];
                hot = mapped >= 0 && static_cast<std::uint32_t>(mapped) < moe_slots_.size() &&
                      moe_slots_[static_cast<std::size_t>(mapped)].ready &&
                      !moe_slots_[static_cast<std::size_t>(mapped)].pending;
                if (hot) {
                    slot = static_cast<std::uint32_t>(mapped);
                    moe_slots_[slot].last_used_step = hetero_step_id_;
                    moe_slots_[slot].pin_step = hetero_step_id_;
                    moe_hot_evals_ += cnt;
                } else {
                    maybe_promote_gguf_moe(*hmeta, expert, migrations_this_call);
                    moe_cold_groups_.push_back(GgufMoeColdGroup{gstart, cnt, expert});
                    moe_cold_evals_ += cnt;
                }
            } else {
                moe_hot_evals_ += cnt;
            }
            if (hot) {
                if (auto st = run_gpu_group(gstart, cnt, expert, slot); !st.ok()) {
                    return abort_with(st);
                }
            }
            gstart = gend;
        }
        moe_total_evals_ += total_slots;
        if (gguf_moe_hybrid_ && !moe_cold_groups_.empty()) {
            for (const auto& cg : moe_cold_groups_) {
                cpu_moe_expert_eval_batch(*hmeta, h_moe_hidden_f32_.data(), moe_pairs_,
                                          cg.start, cg.count, h_moe_cold_accum_,
                                          hidden_size, moe_inter_size);
            }
            const std::size_t elems = static_cast<std::size_t>(num_tokens) * hidden_size;
            auto* dst16 = static_cast<std::uint16_t*>(h_moe_cold_f16_pinned_);
            for (std::size_t i = 0; i < elems; ++i) {
                dst16[i] = core::gguf_f32_to_fp16(h_moe_cold_accum_[i]);
            }
            if (cudaMemcpyAsync(d_moe_cold_f16_, h_moe_cold_f16_pinned_, x_bytes,
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                return abort_with(core::Status::InternalError("GGUF MoE cold upload failed"));
            }
            cuda_kernels::launch_add_residual_f16(d_moe_cold_f16_, d_scratch_ + acc_off,
                                                  num_tokens * hidden_size, stream_);
        }
        return core::Status::Ok();
    }

    void cleanup_gguf_moe_resources() noexcept {
        if (moe_migrate_stream_) {
            cudaStreamSynchronize(moe_migrate_stream_);
            cudaStreamDestroy(moe_migrate_stream_);
            moe_migrate_stream_ = nullptr;
        }
        for (auto& s : moe_slots_) {
            if (s.ev) {
                cudaEventDestroy(s.ev);
                s.ev = nullptr;
            }
        }
        moe_slots_.clear();
        if (h_moe_pinned_base_) {
            cudaFreeHost(h_moe_pinned_base_);
            h_moe_pinned_base_ = nullptr;
        }
        h_moe_hidden_pinned_ = nullptr;
        h_moe_cold_f16_pinned_ = nullptr;
        h_moe_cold_accum_ = nullptr;
        moe_cpu_team_.reset();
        moe_cpu_threads_ = 1;
        gguf_moe_ = false;
        gguf_moe_hybrid_ = false;
        gguf_moe_hot_slots_ = 0;
        gguf_moe_total_experts_ = 0;
        gguf_moe_layers_.clear();
        gguf_moe_host_bytes_ = 0;
        gguf_moe_gate_cap_ = gguf_moe_up_cap_ = gguf_moe_down_cap_ = 0;
        gguf_moe_slot_stride_ = 0;
        gguf_moe_gate_off_ = gguf_moe_up_off_ = gguf_moe_down_off_ = 0;
        d_moe_hot_ = nullptr;
        moe_expert_slot_.clear();
        moe_promoting_.clear();
        moe_heat_.clear();
        moe_last_hit_step_.clear();
        moe_migrations_ = 0;
        moe_total_evals_ = 0;
        moe_hot_evals_ = 0;
        moe_cold_evals_ = 0;
        d_moe_gather_x_ = nullptr;
        d_moe_xq_ = nullptr;
        d_moe_gate_ = nullptr;
        d_moe_up_ = nullptr;
        d_moe_out_ = nullptr;
        d_moe_pair_toks_ = nullptr;
        d_moe_pair_w_ = nullptr;
        d_moe_cold_f16_ = nullptr;
        moe_max_tokens_ = 0;
        moe_max_pairs_ = 0;
        moe_pairs_.clear();
        moe_sorted_toks_.clear();
        moe_sorted_w_.clear();
        moe_h_ids_.clear();
        moe_h_w_.clear();
        h_moe_hidden_f32_.clear();
        moe_cold_groups_.clear();
        moe_cpu_x_.clear();
        moe_cpu_gate_.clear();
        moe_cpu_up_.clear();
        moe_cpu_out_.clear();
    }

    void reset_device_resources_only() noexcept {
        abort_active_step();
        cleanup_gguf_moe_resources();
        if (stream_) {
            cudaStreamSynchronize(stream_);
        }
        if (stream_xfer_) {
            cudaStreamSynchronize(stream_xfer_);
        }
        destroy_graphs();
        quant_weights_.clear();
        gguf_linear_weights_.clear();
        gguf_embed_.reset();
        gguf_lm_head_.reset();
        for (void* p : owned_dev_ptrs_) {
            cudaFree(p);
        }
        owned_dev_ptrs_.clear();
        if (h_meta_pinned_) {
            cudaFreeHost(h_meta_pinned_);
            h_meta_pinned_ = nullptr;
        }
        if (h_pinned_hetero_swap_) {
            cudaFreeHost(h_pinned_hetero_swap_);
            h_pinned_hetero_swap_ = nullptr;
        }
        if (h_kv_bounce_pinned_) {
            cudaFreeHost(h_kv_bounce_pinned_);
            h_kv_bounce_pinned_ = nullptr;
        }
        if (h_meta_scores_pinned_) {
            cudaFreeHost(h_meta_scores_pinned_);
            h_meta_scores_pinned_ = nullptr;
        }
        if (h_hybrid_bridge_) {
            cudaFreeHost(h_hybrid_bridge_);
            h_hybrid_bridge_ = nullptr;
        }
        h_hybrid_bridge_bytes_ = 0;
        hybrid_.reset();
        hybrid_active_ = false;
        hybrid_gpu_head_ = false;
        hybrid_gpu_head_phase_ = false;
        hybrid_cpu_phase_ = false;
        hybrid_final_stage_ = false;
        hybrid_gpu_layers_ = 0;
        hybrid_cur_layer_ = 0;
        hybrid_last_logits_host_ = nullptr;
        hybrid_last_logits_floats_ = 0;
        offload_info_ = OffloadTelemetry{};
        h_kv_bounce_bytes_ = 0;
        h_q_readback_offset_ = 0;
        h_meta_offload_offset_ = 0;
        h_meta_scores_cap_floats_ = 0;
        d_page_meta_ = nullptr;
        d_page_meta_bytes_ = 0;
        d_page_meta_total_uids_ = 0;
        d_page_meta_stride_ = 0;
        d_meta_scores_ = nullptr;
        tiered_kv_.reset();
        hiradix_active_ = false;
        phys_to_slot_.clear();
        slot_to_phys_.clear();
        phys_last_step_.clear();
        hiradix_pinned_tmp_.clear();
        hiradix_block_tmp_.clear();
        hiradix_max_lb_tmp_.clear();
        hiradix_pending_phys_.clear();
        hiradix_pending_slot_.clear();
        hiradix_pending_copy_.clear();
        arena_kv_slots_per_layer_ = 0;
        for (int p = 0; p < 2; ++p) {
            if (h_pinned_trackb_[p]) {
                cudaFreeHost(h_pinned_trackb_[p]);
                h_pinned_trackb_[p] = nullptr;
            }
            d_trackb_buf_[p] = nullptr;
            if (ev_trackb_ready_[p]) {
                cudaEventDestroy(ev_trackb_ready_[p]);
                ev_trackb_ready_[p] = nullptr;
            }
            if (ev_trackb_compute_done_[p]) {
                cudaEventDestroy(ev_trackb_compute_done_[p]);
                ev_trackb_compute_done_[p] = nullptr;
            }
            trackb_compute_armed_[p] = false;
        }
        if (ev_router_ready_) {
            cudaEventDestroy(ev_router_ready_);
            ev_router_ready_ = nullptr;
        }
        if (ev_cpu_done_) {
            cudaEventDestroy(ev_cpu_done_);
            ev_cpu_done_ = nullptr;
        }
        if (stream_xfer_) {
            cudaStreamDestroy(stream_xfer_);
            stream_xfer_ = nullptr;
        }
        d_scratch_ = nullptr;
        d_scratch_bytes_ = 0;
        d_xq_ = nullptr;
        d_xq_bytes_ = 0;
        xq_valid_ = false;
        d_attn_partial_ = nullptr;
        d_attn_partial_bytes_ = 0;
        d_int8_wire_ = nullptr;
        d_rope_inv_freq_ = nullptr;
        cached_rope_inv_host_ = nullptr;
        cached_rope_inv_floats_ = 0;
        d_tc_partial_ = nullptr;
        d_tc_partial_floats_ = 0;
        d_gemm_weight_f16_ = nullptr;
        gemm_staging_bytes_ = 0;
        d_arena_ = nullptr;
        d_meta_ = nullptr;
        d_hetero_swap_ = nullptr;
        d_sample_partials_ = nullptr;
        d_spec_probabilities_ = nullptr;
        d_spec_workspace_ = {};
        d_spec_drafts_ = nullptr;
        d_spec_ids_ = nullptr;
        d_spec_result_ = nullptr;
        spec_snapshots_ = {};
        arena_ = core::UnifiedVramArena{};
        hetero_plan_ = core::HeteroPlan{};
        expert_blob_layout_ = core::ExpertBlobLayout{};
        swap_layout_ = CudaHeteroSwapLayout{};
        hetero_offload_active_ = false;
        host_cold_blobs_.clear();
        host_cold_blobs_.shrink_to_fit();
        host_cold_base_ = nullptr;
        cold_slots_.clear();
        cold_groups_.clear();
        cpu_cold_specs_.clear();
        pinned_arena_pages_this_step_.clear();
        hetero_miss_counts_.clear();
        hetero_step_id_ = 0;
        hetero_hot_hits_ = 0;
        hetero_hot_misses_ = 0;
        hetero_cpu_cold_evals_ = 0;
        hetero_pcie_cold_h2d_bytes_ = 0;
        arena_kv_handles_.clear();
        phys_blk_refcnt_.clear();
        slot_bound_blocks_.clear();
        slot_bound_highwater_.clear();
        allocated_vram_bytes_ = 0;
        handles_ = core::ModelWeightHandles{};
        host_kv_latched_ = false;
        last_lm_logits_off_ = 0;
        last_lm_logits_floats_ = 0;
        graph_replays_ = 0;
        body_graph_replays_ = 0;
        // Force a device-wide sync so every freed buffer is truly returned before the
        // next runtime measures free VRAM.
        if (device_ready_) {
            (void)cudaDeviceSynchronize();
        }
    }

    void reset_allocations() noexcept {
        reset_device_resources_only();
        staging_ring_.destroy();
        if (cublas_) {
            cublasDestroy(cublas_);
            cublas_ = nullptr;
        }
        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    void abort_active_step() noexcept {
        if (graph_debug_enabled() && (capturing_body_ || capturing_head_ || replaying_body_ || replaying_head_)) {
            std::fprintf(stderr, "[gdbg] abort_active_step capbody=%d caphead=%d repbody=%d rephead=%d\n",
                         static_cast<int>(capturing_body_), static_cast<int>(capturing_head_),
                         static_cast<int>(replaying_body_), static_cast<int>(replaying_head_));
        }
        unpin_step_pages();
        if ((capturing_body_ || capturing_head_) && stream_) {
            cudaGraph_t raw = nullptr;
            cudaStreamEndCapture(stream_, &raw);
            if (raw) {
                cudaGraphDestroy(raw);
            }
        }
        capturing_body_ = false;
        capturing_head_ = false;
        replaying_body_ = false;
        replaying_head_ = false;
        step_decode_shape_ = false;
        step_active_ = false;
        pending_embed_residual_mirror_ = false;
        hybrid_cpu_phase_ = false;
        hybrid_final_stage_ = false;
        hybrid_gpu_head_phase_ = false;
        hybrid_cur_layer_ = 0;
        pending_fuse_.reset();
    }

    core::Status abort_with(const core::Status& st) noexcept {
        if (graph_debug_enabled())
            std::fprintf(stderr, "[gdbg] abort_with: %s\n", st.message().c_str());
        abort_active_step();
        return st;
    }

    CudaSessionOptions opts_;
    bool device_ready_ = false;
    std::string init_error_;
    std::function<void(int)> progress_cb_;
    std::uint64_t vram_budget_bytes_ = 0;
    std::uint32_t crossover_batch_size_ = 4;
    std::uint64_t allocated_vram_bytes_ = 0;
    std::uint64_t graph_replays_ = 0;
    std::uint64_t body_graph_replays_ = 0;

    cudaStream_t stream_ = nullptr;
    cudaStream_t stream_xfer_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    void* d_gemm_weight_f16_ = nullptr;
    std::size_t gemm_staging_bytes_ = 0;
    float* d_tc_partial_ = nullptr;
    std::size_t d_tc_partial_floats_ = 0;
    bool tc_ok_ = false;
    cudaEvent_t ev_router_ready_ = nullptr;
    cudaEvent_t ev_cpu_done_ = nullptr;
    cudaEvent_t ev_trackb_ready_[2] = {nullptr, nullptr};
    cudaEvent_t ev_trackb_compute_done_[2] = {nullptr, nullptr};
    bool trackb_compute_armed_[2] = {false, false};
    PinnedStagingRing staging_ring_;

    struct ColdGroupSpan {
        std::int32_t exp_key = -1;
        std::uint32_t start = 0;
        std::uint32_t count = 0;
    };

    core::ModelConfig cfg_;
    core::ModelWeightHandles handles_;
    WeightMemoryStats stats_;
    core::ActivationScratchpadPlan scratch_plan_;
    core::PagedKvPoolPlan kv_plan_;
    CudaMetaLayout meta_layout_;
    const core::SafetensorsWeightLoader* active_loader_ = nullptr;
    const core::GgufModelLoader* active_gguf_loader_ = nullptr;

    std::vector<std::unique_ptr<CudaQuantLinearWeight>> quant_weights_;
    std::vector<std::unique_ptr<CudaGgufLinearWeight>> gguf_linear_weights_;
    std::unique_ptr<CudaGgufTensor> gguf_embed_;
    std::unique_ptr<CudaGgufLinearWeight> gguf_lm_head_;
    std::vector<void*> owned_dev_ptrs_;

    std::uint8_t* d_scratch_ = nullptr;
    std::size_t d_scratch_bytes_ = 0;
    std::unique_ptr<CudaGgufHybridWorker> hybrid_;
    bool hybrid_active_ = false;
    bool gguf_moe_ = false;
    bool gguf_moe_hybrid_ = false;
    std::uint32_t gguf_moe_hot_slots_ = 0;
    std::uint32_t gguf_moe_total_experts_ = 0;
    std::vector<std::unique_ptr<GgufMoeLayerMeta>> gguf_moe_layers_;
    std::uint64_t gguf_moe_host_bytes_ = 0;
    std::size_t gguf_moe_gate_cap_ = 0;
    std::size_t gguf_moe_up_cap_ = 0;
    std::size_t gguf_moe_down_cap_ = 0;
    std::size_t gguf_moe_slot_stride_ = 0;
    std::size_t gguf_moe_gate_off_ = 0;
    std::size_t gguf_moe_up_off_ = 0;
    std::size_t gguf_moe_down_off_ = 0;
    std::uint8_t* d_moe_hot_ = nullptr;
    std::vector<GgufMoeHotSlot> moe_slots_;
    std::vector<std::int32_t> moe_expert_slot_;
    std::vector<std::uint8_t> moe_promoting_;
    std::vector<float> moe_heat_;
    std::vector<std::uint64_t> moe_last_hit_step_;
    cudaStream_t moe_migrate_stream_ = nullptr;
    std::uint64_t moe_migrations_ = 0;
    std::uint64_t moe_total_evals_ = 0;
    std::uint64_t moe_hot_evals_ = 0;
    std::uint64_t moe_cold_evals_ = 0;
    std::unique_ptr<detail::PersistentTeam> moe_cpu_team_;
    std::uint32_t moe_cpu_threads_ = 1;
    std::uint32_t moe_max_tokens_ = 0;
    std::uint32_t moe_max_pairs_ = 0;
    std::uint8_t* d_moe_gather_x_ = nullptr;
    cuda_kernels::CudaQ8Block* d_moe_xq_ = nullptr;
    void* d_moe_gate_ = nullptr;
    void* d_moe_up_ = nullptr;
    void* d_moe_out_ = nullptr;
    std::int32_t* d_moe_pair_toks_ = nullptr;
    float* d_moe_pair_w_ = nullptr;
    void* d_moe_cold_f16_ = nullptr;
    void* h_moe_pinned_base_ = nullptr;
    void* h_moe_hidden_pinned_ = nullptr;
    std::uint16_t* h_moe_cold_f16_pinned_ = nullptr;
    float* h_moe_cold_accum_ = nullptr;
    std::vector<GgufMoePair> moe_pairs_;
    std::vector<std::int32_t> moe_sorted_toks_;
    std::vector<float> moe_sorted_w_;
    std::vector<std::int32_t> moe_h_ids_;
    std::vector<float> moe_h_w_;
    std::vector<float> h_moe_hidden_f32_;
    std::vector<GgufMoeColdGroup> moe_cold_groups_;
    std::vector<float> moe_cpu_x_;
    std::vector<float> moe_cpu_gate_;
    std::vector<float> moe_cpu_up_;
    std::vector<float> moe_cpu_out_;
    CpuQ8ActivationBuffer moe_cpu_qact_;
    bool hybrid_gpu_head_ = false;
    bool hybrid_gpu_head_phase_ = false;
    bool hybrid_cpu_phase_ = false;
    bool hybrid_final_stage_ = false;
    std::uint32_t hybrid_gpu_layers_ = 0;
    std::uint32_t hybrid_cur_layer_ = 0;
    void* h_hybrid_bridge_ = nullptr;
    std::size_t h_hybrid_bridge_bytes_ = 0;
    OffloadTelemetry offload_info_{};
    const float* hybrid_last_logits_host_ = nullptr;
    std::size_t hybrid_last_logits_floats_ = 0;
    std::uint8_t* d_int8_wire_ = nullptr;
    float* d_rope_inv_freq_ = nullptr;
    const float* cached_rope_inv_host_ = nullptr;
    std::size_t cached_rope_inv_floats_ = 0;
    std::uint8_t* d_arena_ = nullptr;
    std::uint8_t* d_hetero_swap_ = nullptr;
    void* h_pinned_hetero_swap_ = nullptr;
    std::uint8_t* d_trackb_buf_[2] = {nullptr, nullptr};
    void* h_pinned_trackb_[2] = {nullptr, nullptr};

    core::HeteroPlan hetero_plan_;
    core::ExpertBlobLayout expert_blob_layout_;
    CudaHeteroSwapLayout swap_layout_;
    bool hetero_offload_active_ = false;
    std::vector<std::uint8_t> host_cold_blobs_;
    std::uint8_t* host_cold_base_ = nullptr;
    CpuColdExpertRunner cpu_cold_runner_;
    std::vector<ColdSlotItem> cold_slots_;
    std::vector<ColdGroupSpan> cold_groups_;
    std::vector<CpuColdSlotSpec> cpu_cold_specs_;
    std::vector<std::uint32_t> pinned_arena_pages_this_step_;
    std::vector<std::uint32_t> hetero_miss_counts_;
    std::uint64_t hetero_step_id_ = 0;
    std::uint64_t hetero_hot_hits_ = 0;
    std::uint64_t hetero_hot_misses_ = 0;
    std::uint64_t hetero_cpu_cold_evals_ = 0;
    std::uint64_t hetero_pcie_cold_h2d_bytes_ = 0;

    core::UnifiedVramArena arena_;
    TieredKvRuntime tiered_kv_;
    bool hiradix_active_ = false;
    std::vector<std::int32_t> phys_to_slot_;
    std::vector<std::int32_t> slot_to_phys_;
    std::vector<std::uint64_t> phys_last_step_;
    std::vector<std::uint8_t> hiradix_pinned_tmp_;
    std::vector<std::uint32_t> hiradix_block_tmp_;
    std::vector<std::int32_t> hiradix_max_lb_tmp_;
    std::vector<std::uint32_t> hiradix_pending_phys_;
    std::vector<std::uint32_t> hiradix_pending_slot_;
    std::vector<std::uint8_t> hiradix_pending_copy_;
    void* h_kv_bounce_pinned_ = nullptr;
    std::size_t h_kv_bounce_bytes_ = 0;
    std::size_t h_q_readback_offset_ = 0;
    std::size_t h_meta_offload_offset_ = 0;
    std::uint8_t* d_page_meta_ = nullptr;
    std::size_t d_page_meta_bytes_ = 0;
    std::uint32_t d_page_meta_total_uids_ = 0;
    std::size_t d_page_meta_stride_ = 0;
    float* d_meta_scores_ = nullptr;
    float* h_meta_scores_pinned_ = nullptr;
    std::size_t h_meta_scores_cap_floats_ = 0;
    std::uint32_t arena_kv_slots_per_layer_ = 0;
    std::vector<std::int32_t> arena_kv_handles_;
    std::vector<std::int32_t> phys_blk_refcnt_;
    std::vector<std::int32_t> slot_bound_blocks_;
    std::vector<std::uint32_t> slot_bound_highwater_;
    std::uint8_t* d_meta_ = nullptr;
    void* h_meta_pinned_ = nullptr;
    float* d_spec_probabilities_ = nullptr;
    cuda_kernels::CudaSpecWorkspace d_spec_workspace_{};
    const float** d_spec_drafts_ = nullptr;
    std::int32_t* d_spec_ids_ = nullptr;
    cuda_kernels::CudaSpecResult* d_spec_result_ = nullptr;
    std::array<SpeculativeDistribution, 6> spec_snapshots_{};
    cuda_kernels::CudaSampleCandidate* d_sample_partials_ = nullptr;
    cuda_kernels::CudaQ8Block* d_xq_ = nullptr;
    std::size_t d_xq_bytes_ = 0;
    std::size_t xq_cached_x_off_ = SIZE_MAX;
    std::uint32_t xq_cached_rows_ = 0;
    std::uint32_t xq_cached_in_ = 0;
    bool xq_valid_ = false;
    float* d_attn_partial_ = nullptr;
    std::size_t d_attn_partial_bytes_ = 0;

    // Captured CUDA Graphs keyed by Decode bucket B in {1,2,4,8} and num_seqs in {1..8}.
    std::array<cudaGraphExec_t, 9> graph_body_{};
    std::array<std::array<cudaGraphExec_t, 9>, 9> graph_head_{};

    // Ephemeral load buffers freed immediately after upload drain.
    std::vector<std::uint8_t> tmp_u8_;
    std::vector<std::uint8_t> tmp_qz_u8_;
    std::vector<std::uint16_t> tmp_f16_;
    std::vector<float> tmp_f32_;

    // Per-step execution state.
    const std::uint8_t* host_scratch_base_ = nullptr;
    const std::uint8_t* host_kv_k_base_ = nullptr;
    const std::uint8_t* host_kv_v_base_ = nullptr;
    bool host_kv_latched_ = false;
    bool step_active_ = false;
    bool pending_embed_residual_mirror_ = false;
    bool kv_meta_copied_this_step_ = false;
    bool capturing_body_ = false;
    bool capturing_head_ = false;
    bool partial_stage_ = false;
    bool step_decode_shape_ = false;
    std::uint32_t decode_hint_tokens_ = 0;
    bool replaying_body_ = false;
    bool replaying_head_ = false;
    std::uint32_t body_bucket_ = 0;
    std::uint32_t head_seqs_ = 0;
    std::uint32_t step_num_tokens_ = 0;
    std::uint32_t cur_layer_idx_ = 0;
    std::uint32_t kv_max_seq_slots_this_step_ = 0;
    std::size_t last_lm_logits_off_ = 0;
    std::size_t last_lm_logits_floats_ = 0;
    PendingFuse pending_fuse_;
};

bool is_cuda_device_available() noexcept {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0);
}

std::unique_ptr<IExecutionSession> create_cuda_execution_session(const CudaSessionOptions& opts) {
    if (!is_cuda_device_available()) {
        return nullptr;
    }
    return std::make_unique<CudaExecutionSession>(opts);
}

} // namespace udf::backends
