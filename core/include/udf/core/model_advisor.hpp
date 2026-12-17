#pragma once

// Hardware-aware model advisor.
//
// Given a measured HardwareProfile, decide for each catalogued checkpoint whether
// it fits fully resident, needs MoE offload, needs tiered long-context KV, or needs
// a cluster; then report the safe context and an estimated decode rate plus a
// ready-to-paste launch command. Pure C++20, no OS or GPU headers.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "udf/core/multi_gpu_topology.hpp"
#include "udf/core/profile_schema.hpp"

namespace udf::core {

/// Deployment tier chosen for a (model, hardware) pair.
enum class AdvisorMode : std::uint8_t {
    FullResident = 0,     // weights + KV fit in the device/unified budget
    HeteroMoE = 1,        // only the active experts stay resident, rest streams
    TieredLongContext = 2,// weights fit, KV spilling to host/NVMe is required
    NeedsCluster = 3,     // no single-node placement can hold it
    Unsupported = 4,      // this engine cannot load or infer this checkpoint
    HybridOffload = 5,    // dense weights split: prefix layers in VRAM, suffix in Host RAM
};

[[nodiscard]] const char* advisor_mode_name(AdvisorMode mode) noexcept;

struct AdvisorModelSpec {
    std::string id;            // stable catalog id
    std::string family;        // qwen2.5 / qwen3 / llama3.1 / mistral / mixtral
    std::string hf_repo;       // what to pass to --model after downloading
    std::uint32_t layers = 0;
    std::uint32_t hidden = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t native_context = 32768;
    std::uint64_t weight_bytes_int4 = 0;   // resident 4-bit AWQ/GPTQ footprint
    std::uint64_t active_weight_bytes_int4 = 0;  // MoE: per-token expert slice
    double total_params_b = 0.0;
    double active_params_b = 0.0;
    bool moe = false;
    std::uint32_t moe_experts = 0; // routed experts per layer (for hot-slot estimates)
    std::string note;
    std::string quant_family = "q4_k";
    std::vector<std::string> capabilities{"general"};
    bool vision = false;
    std::string mmproj_filename;
    std::uint64_t mmproj_bytes = 0;
    /// False when this engine cannot actually load/infer the checkpoint format or
    /// architecture (e.g. unquantized BF16 safetensors that its 4-bit loader rejects).
    bool engine_supported = true;
    std::string unsupported_reason;
};

/// Everything the advisor needs from the machine. Filled from a HardwareProfile.
struct AdvisorHardware {
    std::uint64_t device_budget_bytes = 0;  // safe VRAM / unified wired limit
    std::uint64_t ram_bytes = 0;
    double device_bw_gbps = 0.0;            // effective decode bandwidth
    double cpu_bw_gbps = 0.0;               // CPU W4A8 weight streaming
    double pcie_gbps = 0.0;                 // pinned H2D
    bool unified_memory = false;
    bool nvme_hot_kv = true;                // storage tier can hold cold KV
    std::string device_name;
    std::string backend;
    /// Empirical efficiency calibrated from real local generations, or 0 when uncalibrated.
    double empirical_bw_efficiency = 0.0;
    bool calibrated = false;
    /// Tier-2 NVMe cache disk free space and safe cache budget (10% free, capped 32 GiB).
    std::uint64_t disk_free_bytes = 0;
    std::uint64_t disk_cache_budget_bytes = 0;
    std::uint32_t gpu_count = 0;
    std::vector<GpuDeviceInfo> gpus;
};

struct AdvisorCandidate {
    std::string model_id;
    std::string hf_repo;
    AdvisorMode mode = AdvisorMode::NeedsCluster;
    std::uint32_t safe_context = 0;
    std::uint32_t safe_context_q8 = 0;
    std::uint64_t kv_bytes_per_token_fp16 = 0;
    std::uint64_t kv_bytes_per_token_q8 = 0;
    std::uint64_t resident_bytes = 0;
    std::uint64_t offloaded_bytes = 0;
    double decode_tok_s = 0.0;
    double prefill_tok_s = 0.0;
    std::vector<std::string> launch_args;
    std::string note;
    std::vector<std::string> capabilities;
    std::string kv_mode = "resident";
    bool calibrated = false;
    bool needs_mmproj = false;
    std::string mmproj_filename;
    double effective_efficiency = 0.0;
    // Context-First joint planner outputs (single source of truth for recommend -> load).
    std::string kv_type = "q8_0";
    std::uint32_t context_floor = 0;
    bool tiered_kv = false;
    std::uint32_t tier0_blocks = 0;
    std::uint32_t hot_experts = 0;
    std::uint32_t gpu_layers = 0;
    std::uint64_t pooled_kv_tokens = 0;
    std::uint64_t ram_kv_mb = 0;
    std::uint64_t disk_kv_mb = 0;
};

struct AdvisorScenePick {
    std::string scene;
    bool available = false;
    std::string model_id;
    std::string mode;
    std::string kv_mode = "resident";
    std::uint32_t recommended_ctx = 0;
    std::uint32_t recommended_ctx_q8 = 0;
    double decode_tok_s = 0.0;
    bool calibrated = false;
    bool needs_mmproj = false;
    std::string mmproj_filename;
};

struct AdvisorReport {
    AdvisorHardware hardware;
    std::vector<AdvisorCandidate> all;
    // Legacy picks (kept for compatibility): fastest / most capable / longest context.
    std::size_t fastest = 0;
    std::size_t most_capable = 0;
    std::size_t longest_context = 0;
    bool has_recommendation = false;
    // Five task scenes: general / reasoning / vision / coding / long_context.
    std::vector<AdvisorScenePick> scenes;
};

/// Conservative default decode efficiency for a backend/quant pair when no local
/// calibration sample exists yet. Never returns 1.0.
[[nodiscard]] double default_bandwidth_efficiency(std::string_view backend,
                                                  std::string_view quant_family) noexcept;

/// The built-in catalog (Qwen2.5/Qwen3, Llama 3.1/3.3, Mistral, Mixtral, INT4).
[[nodiscard]] const std::vector<AdvisorModelSpec>& advisor_model_catalog();

/// Describes the deployment for one model on one machine.
[[nodiscard]] AdvisorCandidate advise_model(const AdvisorModelSpec& spec,
                                            const AdvisorHardware& hw);

/// Runs the full catalog and picks the three headline recommendations.
[[nodiscard]] AdvisorReport advise(const AdvisorHardware& hw);

/// Fills `AdvisorHardware` from a measured profile.
[[nodiscard]] AdvisorHardware advisor_hardware_from_profile(const HardwareProfile& profile);

/// Same, reading the serialized profile.json text (used by `weft recommend
/// --profile` and the `/v1/system/recommend` endpoint, which only keep the file).
[[nodiscard]] AdvisorHardware advisor_hardware_from_profile_json(std::string_view json);

/// JSON rendering for the CLI (`--json`) and `GET /v1/system/recommend`.
[[nodiscard]] std::string advisor_report_to_json(const AdvisorReport& report,
                                                 bool pretty = false);

}  // namespace udf::core
