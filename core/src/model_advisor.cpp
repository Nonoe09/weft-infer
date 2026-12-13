#include "udf/core/model_advisor.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace udf::core {

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

std::uint64_t kv_bytes_per_token(const AdvisorModelSpec& s) {
    // K and V, FP16, per layer.
    return 2ULL * 2ULL * static_cast<std::uint64_t>(s.layers) * s.kv_heads * s.head_dim;
}

std::string fmt_budget(std::uint64_t bytes) {
    // Round up to the next 128 MiB so the flag never under-budgets.
    const std::uint64_t step = 128ULL * kMiB;
    const std::uint64_t rounded = ((bytes + step - 1) / step) * step;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%lluMiB",
                  static_cast<unsigned long long>(rounded / kMiB));
    return buf;
}

std::string join_args(const std::vector<std::string>& args) {
    std::string out;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (i) out += " ";
        out += args[i];
    }
    return out;
}

}  // namespace

const char* advisor_mode_name(AdvisorMode mode) noexcept {
    switch (mode) {
        case AdvisorMode::FullResident: return "FullResident";
        case AdvisorMode::HeteroMoE: return "HeteroMoE";
        case AdvisorMode::TieredLongContext: return "TieredLongContext";
        case AdvisorMode::NeedsCluster: return "NeedsCluster";
    }
    return "NeedsCluster";
}

const std::vector<AdvisorModelSpec>& advisor_model_catalog() {
    // 4-bit AWQ/GPTQ resident footprints are measured from the published
    // checkpoints (packed weights + FP16 scales), rounded up slightly.
    static const std::vector<AdvisorModelSpec> catalog = [] {
        std::vector<AdvisorModelSpec> v;
        auto add = [&](const char* id, const char* family, const char* repo, std::uint32_t layers,
                       std::uint32_t hidden, std::uint32_t kv_heads, std::uint32_t head_dim,
                       std::uint32_t ctx, double weights_gib, double params_b, const char* note) {
            AdvisorModelSpec s;
            s.id = id;
            s.family = family;
            s.hf_repo = repo;
            s.layers = layers;
            s.hidden = hidden;
            s.kv_heads = kv_heads;
            s.head_dim = head_dim;
            s.native_context = ctx;
            s.weight_bytes_int4 =
                static_cast<std::uint64_t>(weights_gib * static_cast<double>(kGiB));
            s.active_weight_bytes_int4 = s.weight_bytes_int4;
            s.total_params_b = params_b;
            s.active_params_b = params_b;
            s.note = note;
            v.push_back(std::move(s));
        };
        auto add_moe = [&](const char* id, const char* family, const char* repo,
                           std::uint32_t layers, std::uint32_t hidden, std::uint32_t kv_heads,
                           std::uint32_t head_dim, std::uint32_t ctx, double weights_gib,
                           double active_gib, double params_b, double active_b,
                           const char* note) {
            add(id, family, repo, layers, hidden, kv_heads, head_dim, ctx, weights_gib, params_b,
                note);
            auto& s = v.back();
            s.moe = true;
            s.active_weight_bytes_int4 =
                static_cast<std::uint64_t>(active_gib * static_cast<double>(kGiB));
            s.active_params_b = active_b;
        };

        add("qwen2.5-0.5b", "qwen2.5", "Qwen/Qwen2.5-0.5B-Instruct-AWQ", 24, 896, 2, 64, 32768,
            0.4, 0.5, "smallest Qwen2.5; ideal first-run model");
        add("qwen2.5-1.5b", "qwen2.5", "Qwen/Qwen2.5-1.5B-Instruct-AWQ", 28, 1536, 2, 128, 32768,
            1.1, 1.5, "light chat");
        add("qwen2.5-3b", "qwen2.5", "Qwen/Qwen2.5-3B-Instruct-AWQ", 36, 2048, 2, 128, 32768, 2.1,
            3.0, "balanced small model");
        add("qwen2.5-7b", "qwen2.5", "Qwen/Qwen2.5-7B-Instruct-AWQ", 28, 3584, 4, 128, 32768, 4.5,
            7.0, "default 7B workhorse");
        add("qwen2.5-14b", "qwen2.5", "Qwen/Qwen2.5-14B-Instruct-AWQ", 48, 5120, 8, 128, 32768,
            8.5, 14.0, "higher quality 14B");
        add("qwen2.5-32b", "qwen2.5", "Qwen/Qwen2.5-32B-Instruct-AWQ", 64, 5120, 8, 128, 32768,
            18.5, 32.0, "large dense model");
        add("qwen2.5-72b", "qwen2.5", "Qwen/Qwen2.5-72B-Instruct-AWQ", 80, 8192, 8, 128, 32768,
            40.0, 72.0, "flagship dense; cluster territory on 24 GB");
        add("qwen3-8b", "qwen3", "Qwen/Qwen3-8B-AWQ", 36, 4096, 8, 128, 40960, 5.2, 8.0,
            "Qwen3 dense with QK-norm");
        add_moe("qwen3-30b-a3b", "qwen3", "Qwen/Qwen3-30B-A3B-AWQ", 48, 2048, 4, 128, 40960, 17.0,
                2.4, 30.0, 3.0, "MoE: 3B active, 30B quality (active = experts + shared + lm_head)");
        add("llama3.1-8b", "llama3.1", "meta-llama/Llama-3.1-8B-Instruct", 32, 4096, 8, 128,
            131072, 5.2, 8.0, "128K context, llama3 RoPE scaling");
        add("llama3.3-70b", "llama3.3", "meta-llama/Llama-3.3-70B-Instruct", 80, 8192, 8, 128,
            131072, 40.0, 70.0, "flagship dense, 128K context");
        add("mistral-7b", "mistral", "mistralai/Mistral-7B-Instruct-v0.3", 32, 4096, 8, 128, 32768,
            4.4, 7.0, "dense GQA, [INST] template");
        add_moe("mixtral-8x7b", "mixtral", "mistralai/Mixtral-8x7B-Instruct-v0.1", 32, 4096, 8,
                128, 32768, 23.0, 6.0, 46.7, 12.9, "sparse MoE, w1/w2/w3 layout");
        add_moe("mixtral-8x22b", "mixtral", "mistralai/Mixtral-8x22B-Instruct-v0.1", 56, 6144, 8,
                128, 65536, 42.0, 8.5, 141.0, 39.0, "large sparse MoE");
        return v;
    }();
    return catalog;
}

AdvisorCandidate advise_model(const AdvisorModelSpec& spec, const AdvisorHardware& hw) {
    AdvisorCandidate c;
    c.model_id = spec.id;
    c.hf_repo = spec.hf_repo;
    c.note = spec.note;

    const std::uint64_t kv_per_token = kv_bytes_per_token(spec);
    const std::uint64_t budget = hw.device_budget_bytes > 0 ? hw.device_budget_bytes : hw.ram_bytes;
    const double gpu_bw = hw.device_bw_gbps > 0.0 ? hw.device_bw_gbps : 20.0;
    const double cpu_bw = hw.cpu_bw_gbps > 0.0 ? hw.cpu_bw_gbps : 10.0;
    const double pcie_bw = hw.pcie_gbps > 0.0 ? hw.pcie_gbps : 6.0;
    // Achievable share of the theoretical bandwidth ceiling (88-92% measured on
    // the 3090, ~85% on M3). Using 100% produced 1960 tok/s for a 0.5B checkpoint,
    // which is not a rate any real step loop reaches.
    constexpr double kBandwidthEfficiency = 0.80;

    // Headroom for the runtime: tokenizer, activations, workspace.
    const std::uint64_t runtime_overhead = 512ULL * kMiB;
    // Nothing may be staged through host RAM beyond 80% of physical memory: a
    // 42 GiB MoE cannot be "offloaded" onto a 24 GiB machine.
    const std::uint64_t usable_ram = (hw.ram_bytes / 10U) * 8U;
    const bool weights_fit = spec.weight_bytes_int4 + runtime_overhead < budget;
    const bool active_fits = spec.active_weight_bytes_int4 + runtime_overhead < budget;
    const bool ram_feasible =
        usable_ram == 0U || spec.weight_bytes_int4 + runtime_overhead <= usable_ram;

    // Sparse MoE only streams the active experts + shared layers + lm_head per
    // token; a dense model streams every weight.
    const std::uint64_t decode_traffic =
        spec.moe ? spec.active_weight_bytes_int4 : spec.weight_bytes_int4;
    const double traffic_gb = static_cast<double>(decode_traffic) / 1.0e9;

    if (weights_fit) {
        c.mode = AdvisorMode::FullResident;
        c.resident_bytes = spec.weight_bytes_int4;
        c.offloaded_bytes = 0;
        // Decode is bandwidth bound: one pass over the per-token working set.
        c.decode_tok_s = kBandwidthEfficiency * gpu_bw / std::max(traffic_gb, 1.0e-6);
        c.prefill_tok_s = c.decode_tok_s * 8.0;
        const std::uint64_t kv_budget = budget - spec.weight_bytes_int4 - runtime_overhead;
        const std::uint64_t ctx = kv_per_token > 0 ? kv_budget / kv_per_token : 0;
        c.safe_context =
            static_cast<std::uint32_t>(std::min<std::uint64_t>(ctx, spec.native_context));
        if (c.safe_context < spec.native_context && hw.nvme_hot_kv) {
            c.mode = AdvisorMode::TieredLongContext;
            c.safe_context = spec.native_context;
            c.note += "; long context via NVMe KV tier";
        }
    } else if (spec.moe && active_fits && ram_feasible) {
        c.mode = AdvisorMode::HeteroMoE;
        // RFC-003 two-track model: the hot expert share runs from VRAM, the cold
        // share streams from host RAM (unified) or over PCIe (discrete).
        const std::uint64_t resident_capacity =
            budget > runtime_overhead ? budget - runtime_overhead : 0;
        double r_hot = spec.weight_bytes_int4 > 0
                           ? static_cast<double>(resident_capacity) /
                                 static_cast<double>(spec.weight_bytes_int4)
                           : 1.0;
        if (r_hot < 0.0) r_hot = 0.0;
        if (r_hot > 1.0) r_hot = 1.0;
        const double hot_gb = traffic_gb * r_hot;
        const double cold_gb = traffic_gb * (1.0 - r_hot);
        const double cold_bw = std::max(cpu_bw, pcie_bw);
        const double hot_ms = hot_gb / (kBandwidthEfficiency * gpu_bw) * 1000.0;
        const double cold_ms = cold_gb / cold_bw * 1000.0;
        c.decode_tok_s = 1000.0 / std::max(hot_ms + cold_ms, 0.05);
        c.prefill_tok_s = c.decode_tok_s * 4.0;
        c.resident_bytes = std::min(resident_capacity, spec.weight_bytes_int4);
        c.offloaded_bytes = spec.weight_bytes_int4 - c.resident_bytes;
        const std::uint64_t kv_budget =
            resident_capacity > spec.active_weight_bytes_int4
                ? resident_capacity - spec.active_weight_bytes_int4
                : 0;
        const std::uint64_t ctx = kv_per_token > 0 ? kv_budget / kv_per_token : 0;
        c.safe_context =
            static_cast<std::uint32_t>(std::min<std::uint64_t>(ctx, spec.native_context));
        c.note += "; hot experts in VRAM, cold experts streamed";
    } else if (ram_feasible && usable_ram > spec.weight_bytes_int4 + runtime_overhead) {
        c.mode = AdvisorMode::TieredLongContext;
        c.resident_bytes = std::min(budget, spec.weight_bytes_int4);
        c.offloaded_bytes = spec.weight_bytes_int4 - c.resident_bytes;
        // Host streaming reaches ~60% of the measured GEMV bandwidth in practice.
        const double stream_bw = cpu_bw * 0.6;
        const double resident =
            static_cast<double>(c.resident_bytes) /
            (kBandwidthEfficiency * gpu_bw * 1.0e9) * 1000.0;
        const double streamed = static_cast<double>(c.offloaded_bytes) /
                                (stream_bw * 1.0e9) * 1000.0;
        c.decode_tok_s = 1000.0 / std::max(resident + streamed, 0.05);
        c.prefill_tok_s = c.decode_tok_s * 3.0;
        c.safe_context = 4096;
        c.note += "; weights stream from host RAM";
    } else {
        c.mode = AdvisorMode::NeedsCluster;
        c.resident_bytes = 0;
        c.offloaded_bytes = spec.weight_bytes_int4;
        c.decode_tok_s = 0.0;
        c.prefill_tok_s = 0.0;
        c.safe_context = 0;
        c.note += spec.weight_bytes_int4 + runtime_overhead > usable_ram && usable_ram > 0
                      ? "; exceeds 80% host RAM, needs a pipeline cluster"
                      : "; needs a pipeline cluster";
    }

    // Launch recipe (copy-paste ready).
    c.launch_args.push_back("weft");
    c.launch_args.push_back("run");
    c.launch_args.push_back("--model");
    c.launch_args.push_back(spec.hf_repo);
    if (c.mode == AdvisorMode::FullResident || c.mode == AdvisorMode::TieredLongContext) {
        c.launch_args.push_back("--vram-budget");
        c.launch_args.push_back(fmt_budget(spec.weight_bytes_int4 + runtime_overhead));
    }
    c.launch_args.push_back("--max-seq-len");
    c.launch_args.push_back(std::to_string(c.safe_context > 0 ? c.safe_context : 2048));
    if (c.mode == AdvisorMode::TieredLongContext && hw.nvme_hot_kv) {
        c.launch_args.push_back("--kv-sparse-offload");
        c.launch_args.push_back("int8");
    }
    c.launch_args.push_back("--prompt");
    c.launch_args.push_back("\"Hello\"");
    return c;
}

AdvisorReport advise(const AdvisorHardware& hw) {
    AdvisorReport report;
    report.hardware = hw;
    const auto& catalog = advisor_model_catalog();
    report.all.reserve(catalog.size());
    for (const auto& spec : catalog) report.all.push_back(advise_model(spec, hw));

    double best_rate = 0.0;
    std::uint32_t best_ctx = 0;
    std::size_t fastest = 0, capable = 0, longest = 0;
    bool have_any = false;

    // "Most capable" prefers a model that actually feels fluid (>= 5 tok/s);
    // only when the whole catalogue is slower does it fall back to raw capability.
    constexpr double kFluidTokPerSec = 5.0;
    auto pick_capable = [&](bool require_fluid) {
        bool found = false;
        double best_score = -1.0;
        std::size_t best_idx = capable;
        for (std::size_t i = 0; i < report.all.size(); ++i) {
            const auto& cand = report.all[i];
            if (cand.mode == AdvisorMode::NeedsCluster) continue;
            if (require_fluid && cand.decode_tok_s < kFluidTokPerSec) continue;
            const double score = catalog[i].total_params_b;
            if (!found || score > best_score) {
                found = true;
                best_score = score;
                best_idx = i;
            }
        }
        if (found) capable = best_idx;
        return found;
    };
    const bool fluid_exists = pick_capable(true);
    if (!fluid_exists) pick_capable(false);

    for (std::size_t i = 0; i < report.all.size(); ++i) {
        const auto& c = report.all[i];
        if (c.mode == AdvisorMode::NeedsCluster) continue;
        if (!have_any) {
            fastest = longest = i;
            best_rate = c.decode_tok_s;
            best_ctx = c.safe_context;
            have_any = true;
            continue;
        }
        if (c.decode_tok_s > best_rate) {
            best_rate = c.decode_tok_s;
            fastest = i;
        }
        if (c.safe_context > best_ctx) {
            best_ctx = c.safe_context;
            longest = i;
        }
    }
    report.fastest = fastest;
    report.most_capable = capable;
    report.longest_context = longest;
    report.has_recommendation = have_any;
    return report;
}

AdvisorHardware advisor_hardware_from_profile(const HardwareProfile& profile) {
    AdvisorHardware hw;
    hw.ram_bytes = profile.host_memory.total_ram_bytes;

    // Prefer a discrete GPU; fall back to the unified-memory budget.
    if (!profile.gpu_devices.empty()) {
        const GpuDeviceReport* best = nullptr;
        for (const auto& d : profile.gpu_devices) {
            if (d.info.probe_status != ProbeStatus::Measured) continue;
            if (!best || d.compute.effective_vram_bw_gbps > best->compute.effective_vram_bw_gbps) {
                best = &d;
            }
        }
        if (best) {
            hw.device_name = best->info.name;
            hw.device_bw_gbps = best->compute.effective_vram_bw_gbps;
            hw.backend = (best->info.backend == BackendKind::Metal) ? "metal" : "cuda";
            hw.unified_memory = best->info.memory_architecture == MemoryArchitecture::Unified;
            std::uint64_t budget = best->info.safe_working_set_bytes;
            if (budget == 0) budget = best->info.total_vram_bytes;
            hw.device_budget_bytes = budget;
        }
    }
    if (hw.device_budget_bytes == 0) {
        hw.device_budget_bytes = profile.host_memory.unified_wired_limit_bytes;
        hw.backend = "cpu";
        hw.device_name = profile.cpu_topology.model_name;
        hw.device_bw_gbps = profile.cpu_compute.all_core_gemv_bw_gbps > 0.0
                                ? profile.cpu_compute.all_core_gemv_bw_gbps
                                : 20.0;
    }
    hw.cpu_bw_gbps = profile.cpu_compute.all_core_gemv_bw_gbps;
    hw.pcie_gbps = profile.pcie_crossover.h2d_pinned_gbps;
    hw.nvme_hot_kv = false;
    for (const auto& s : profile.storage_devices) {
        if (s.tier_policy == TierPolicy::HotKvAllowed) hw.nvme_hot_kv = true;
    }
    return hw;
}

namespace {

// Our serializer emits one occurrence per key per device; taking the maximum picks
// the strongest device without needing a full JSON DOM in core.
double json_number_max(std::string_view text, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    double best = 0.0;
    std::size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string_view::npos) {
        std::size_t cur = text.find(':', pos + needle.size());
        if (cur == std::string_view::npos) break;
        ++cur;
        while (cur < text.size() && (text[cur] == ' ' || text[cur] == '\t')) ++cur;
        const double v = std::strtod(std::string(text.substr(cur, 40)).c_str(), nullptr);
        if (v > best) best = v;
        pos = cur;
    }
    return best;
}

std::string json_string_first(std::string_view text, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const std::size_t pos = text.find(needle);
    if (pos == std::string_view::npos) return {};
    std::size_t cur = text.find(':', pos + needle.size());
    if (cur == std::string_view::npos) return {};
    cur = text.find('"', cur);
    if (cur == std::string_view::npos) return {};
    const std::size_t end = text.find('"', cur + 1);
    if (end == std::string_view::npos) return {};
    return std::string(text.substr(cur + 1, end - cur - 1));
}

}  // namespace

AdvisorHardware advisor_hardware_from_profile_json(std::string_view json) {
    AdvisorHardware hw;
    hw.ram_bytes = static_cast<std::uint64_t>(json_number_max(json, "total_ram_bytes"));
    const double safe_ws = json_number_max(json, "safe_working_set_bytes");
    const double wired = json_number_max(json, "unified_wired_limit_bytes");
    const double total_vram = json_number_max(json, "total_vram_bytes");
    const double budget = safe_ws > 0.0 ? safe_ws : (wired > 0.0 ? wired : total_vram);
    hw.device_budget_bytes = static_cast<std::uint64_t>(budget);
    hw.device_bw_gbps = json_number_max(json, "effective_vram_bw_gbps");
    hw.cpu_bw_gbps = json_number_max(json, "all_core_gemv_bw_gbps");
    hw.pcie_gbps = json_number_max(json, "h2d_pinned_gbps");

    auto has_backend = [&](std::string_view value) {
        std::size_t pos = 0;
        while ((pos = json.find("\"backend\"", pos)) != std::string_view::npos) {
            const std::size_t colon = json.find(':', pos);
            if (colon == std::string_view::npos) return false;
            const std::size_t q = json.find('"', colon + 1);
            if (q == std::string_view::npos) return false;
            const std::size_t e = json.find('"', q + 1);
            if (e == std::string_view::npos) return false;
            if (json.substr(q + 1, e - q - 1) == value) return true;
            pos = e;
        }
        return false;
    };
    if (has_backend("metal")) {
        hw.backend = "metal";
        hw.unified_memory = true;
    } else if (has_backend("cuda")) {
        hw.backend = "cuda";
    } else {
        hw.backend = "cpu";
    }
    hw.device_name = json_string_first(json, "name");
    if (hw.device_name.empty()) hw.device_name = hw.backend;
    hw.nvme_hot_kv = json.find("HotKvAllowed") != std::string_view::npos;
    return hw;
}


namespace {

/// Minimal JSON string escaping for report fields (device names and launch commands can
/// contain quotes, e.g. `--prompt "Hello"`).
std::string escape_json_field(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8U);
    for (const char ch : text) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20U) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out += ch;
                }
        }
    }
    return out;
}

}  // namespace

std::string advisor_report_to_json(const AdvisorReport& report, bool pretty) {
    std::string out;
    const char* nl = pretty ? "\n" : "";
    const char* pad = pretty ? "  " : "";
    char buf[640];
    out += "{";
    out += nl;
    out += pad;
    out += "\"hardware\":{";
    std::snprintf(buf, sizeof(buf),
                  "\"backend\":\"%s\",\"device\":\"%s\",\"budget_bytes\":%llu,"
                  "\"device_bw_gbps\":%.1f,\"cpu_bw_gbps\":%.1f,\"pcie_gbps\":%.1f,"
                  "\"unified_memory\":%s,\"nvme_hot_kv\":%s",
                  escape_json_field(report.hardware.backend).c_str(),
                  escape_json_field(report.hardware.device_name).c_str(),
                  static_cast<unsigned long long>(report.hardware.device_budget_bytes),
                  report.hardware.device_bw_gbps, report.hardware.cpu_bw_gbps,
                  report.hardware.pcie_gbps, report.hardware.unified_memory ? "true" : "false",
                  report.hardware.nvme_hot_kv ? "true" : "false");
    out += buf;
    out += "},";
    out += nl;
    out += pad;
    out += "\"models\":[";
    for (std::size_t i = 0; i < report.all.size(); ++i) {
        const auto& c = report.all[i];
        if (i) out += ",";
        out += nl;
        out += pad;
        out += pad;
        std::snprintf(buf, sizeof(buf),
                      "{\"id\":\"%s\",\"repo\":\"%s\",\"mode\":\"%s\",\"safe_context\":%u,"
                      "\"resident_bytes\":%llu,\"offloaded_bytes\":%llu,"
                      "\"decode_tok_s\":%.2f,\"prefill_tok_s\":%.2f}",
                      escape_json_field(c.model_id).c_str(), escape_json_field(c.hf_repo).c_str(),
                      advisor_mode_name(c.mode),
                      c.safe_context, static_cast<unsigned long long>(c.resident_bytes),
                      static_cast<unsigned long long>(c.offloaded_bytes), c.decode_tok_s,
                      c.prefill_tok_s);
        out += buf;
    }
    out += nl;
    out += pad;
    out += "],";
    out += nl;
    out += pad;
    out += "\"picks\":{";
    auto pick = [&](const char* key, std::size_t idx, bool last) {
        const auto& c = report.all[idx];
        const std::string args = join_args(c.launch_args);
        std::snprintf(buf, sizeof(buf),
                      "\"%s\":{\"id\":\"%s\",\"mode\":\"%s\",\"safe_context\":%u,"
                      "\"decode_tok_s\":%.2f,\"launch\":\"",
                      key, escape_json_field(c.model_id).c_str(), advisor_mode_name(c.mode),
                      c.safe_context, c.decode_tok_s);
        out += buf;
        out += escape_json_field(args);
        out += last ? "\"}" : "\"},";
    };
    pick("fastest", report.fastest, false);
    pick("most_capable", report.most_capable, false);
    pick("longest_context", report.longest_context, true);
    out += "}";
    out += nl;
    out += "}";
    return out;
}

}  // namespace udf::core
