#include "pp/pp_stage.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <utility>

#include "udf/backends/execution_context.hpp"
#include "udf/core/roofline.hpp"
#include "udf/core/stage_contract_io.hpp"
#include "udf/core/vram_arena.hpp"
#include "udf/pal/mapped_file.hpp"
#include "weft_commands.hpp"

namespace weft::pp {

using Clock = std::chrono::steady_clock;

double ms_since_now(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t idx = static_cast<std::size_t>(std::min<double>(
        static_cast<double>(v.size() - 1), p * static_cast<double>(v.size() - 1)));
    return v[idx];
}

double mean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}

bool split_peer(const std::string& peer, std::string& host, std::uint16_t& port) {
    const auto slash = peer.rfind(':');
    if (slash == std::string::npos) return false;
    host = peer.substr(0, slash);
    try {
        port = static_cast<std::uint16_t>(std::stoul(peer.substr(slash + 1)));
    } catch (...) {
        return false;
    }
    return !host.empty() && port != 0;
}

udf::core::PlacementPolicy placement_policy(const PpOptions& o) {
    return o.policy == "capacity" ? udf::core::PlacementPolicy::Capacity
                                  : udf::core::PlacementPolicy::Balanced;
}

std::string planned_backend(const PpOptions& o) {
    if (o.backend == "cpu" || o.backend == "metal" || o.backend == "cuda") return o.backend;
    if (udf::backends::is_cuda_device_available()) return "cuda";
    if (udf::backends::is_metal_device_available()) return "metal";
    return "cpu";
}

bool open_model(const PpOptions& o, ModelInfo& mi, std::string& err) {
    auto opener = [](const std::string& path)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(path);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };
    mi = ModelInfo(opener);
    if (std::filesystem::path(o.model_dir).extension() == ".gguf") {
        mi.is_gguf = true;
        auto region = udf::pal::open_mapped_file_ro(o.model_dir);
        if (!region.ok()) {
            err = "Failed to mmap GGUF: " + region.status().message();
            std::cerr << err << "\n";
            return false;
        }
        mi.gguf_region = std::unique_ptr<udf::core::IByteRegion>(std::move(region.value()));
        if (auto st = mi.gguf.open(mi.gguf_region->data(), mi.gguf_region->size()); !st.ok()) {
            err = "Failed to open GGUF: " + st.message();
            std::cerr << err << "\n";
            return false;
        }
        mi.total_cfg = mi.gguf.config();
        if (mi.total_cfg.num_hidden_layers < 2U) {
            err = "The model needs at least two layers for a pipeline split";
            std::cerr << err << "\n";
            return false;
        }
        mi.total_layers = mi.total_cfg.num_hidden_layers;
        mi.vocab_bytes = static_cast<std::uint64_t>(mi.total_cfg.vocab_size) *
                         mi.total_cfg.hidden_size * sizeof(std::uint16_t);
        mi.base.model_digest = udf::core::compute_model_digest(mi.total_cfg, mi.gguf);
        mi.base.tokenizer_digest = {};
        mi.base.quant_method = "gguf";
        mi.base.bits = 4;
        mi.base.group_size = 32;
        mi.base.wire_codec = 1;
        mi.base.hidden_size = mi.total_cfg.hidden_size;
        mi.base.total_layers = mi.total_layers;
        mi.base.stage_begin = 0;
        mi.base.stage_end = 0;
        std::uint64_t layer_bytes = 0;
        for (const auto& t : mi.gguf.reader().tensors()) {
            if (t.name == "token_embd.weight" || t.name == "output.weight" ||
                t.name == "output_norm.weight") {
                continue;
            }
            layer_bytes += t.byte_size;
        }
        mi.bytes_per_layer = std::max<std::uint64_t>(layer_bytes / mi.total_layers, 1ULL);
        return true;
    }
    if (auto st = mi.loader.open(o.model_dir); !st.ok()) {
        err = "Failed to open HF model: " + st.message();
        std::cerr << err << "\n";
        return false;
    }
    mi.total_cfg = mi.loader.config();
    if (mi.total_cfg.num_hidden_layers < 2U) {
        err = "The model needs at least two layers for a pipeline split";
        std::cerr << err << "\n";
        return false;
    }
    mi.total_layers = mi.total_cfg.num_hidden_layers;
    mi.vocab_bytes = static_cast<std::uint64_t>(mi.total_cfg.vocab_size) *
                     mi.total_cfg.hidden_size * sizeof(std::uint16_t);

    mi.base.model_digest = udf::core::compute_model_digest(mi.total_cfg, mi.loader.weights());
    std::string tokenizer_json;
    read_text_file(std::filesystem::path(o.model_dir) / "tokenizer.json", tokenizer_json);
    mi.base.tokenizer_digest = udf::core::compute_tokenizer_digest(tokenizer_json);
    mi.base.quant_method = mi.loader.quant_metadata().quant_method;
    mi.base.bits = mi.loader.quant_metadata().bits;
    mi.base.group_size = mi.loader.quant_metadata().group_size;
    mi.base.wire_codec = 1;
    mi.base.hidden_size = mi.total_cfg.hidden_size;
    mi.base.total_layers = mi.total_layers;
    mi.base.stage_begin = 0;
    mi.base.stage_end = 0;

    std::uint64_t layer_bytes = 0;
    for (const auto& t : mi.loader.weights().list_tensors()) {
        if (t.name == "model.embed_tokens.weight" || t.name == "lm_head.weight" ||
            t.name == "model.norm.weight") {
            continue;
        }
        layer_bytes += t.byte_size;
    }
    mi.bytes_per_layer = std::max<std::uint64_t>(layer_bytes / mi.total_layers, 1ULL);
    return true;
}

udf::core::PpNodeProfile build_local_profile(const PpOptions& o, const ModelInfo& mi,
                                             const std::string& backend,
                                             const std::string& node_id,
                                             const std::string& profile_path) {
    udf::core::PpNodeProfile p;
    p.node_id = node_id;
    p.backend = backend == "cuda" ? udf::core::PpBackendKind::Cuda
               : backend == "metal" ? udf::core::PpBackendKind::Metal
                                    : udf::core::PpBackendKind::Cpu;
    p.usable_memory_bytes = o.usable_memory_bytes;
    if (p.usable_memory_bytes == 0) p.usable_memory_bytes = o.vram_budget_bytes;
    if (p.usable_memory_bytes == 0) p.usable_memory_bytes = 1ULL << 40;
    p.vram_budget_bytes = o.vram_budget_bytes;
    p.max_concurrency = o.concurrency;
    p.wire_flags = udf::core::kPpWireFp16 | udf::core::kPpWireInt8;

    double bw_gbps = resolve_baseline_bw_gbps(profile_path, backend);
    if (!(bw_gbps > 0.0)) bw_gbps = backend == "cpu" ? 20.0 : 50.0;
    const double bytes_per_ms = bw_gbps * 1.0e6;
    p.layer_ms = o.layer_ms > 0.0 ? o.layer_ms
                                  : static_cast<double>(mi.bytes_per_layer) / bytes_per_ms;
    p.lm_head_ms = o.lm_head_ms > 0.0
                       ? o.lm_head_ms
                       : static_cast<double>(mi.vocab_bytes) / bytes_per_ms;
    p.layer_ms = std::max(p.layer_ms, 1.0e-3);
    p.lm_head_ms = std::max(p.lm_head_ms, 1.0e-3);
    p.vocab_bytes = mi.vocab_bytes;
    return p;
}

bool decide_split(const ModelInfo& mi, const udf::core::PpNodeProfile& head,
                  const udf::core::PpNodeProfile& tail, const udf::core::PpLinkProfile& link,
                  udf::core::PlacementPolicy policy, std::int32_t requested, SplitPlan& out,
                  std::string& err) {
    udf::core::PpNodeCost a{head.node_id, head.usable_memory_bytes, head.layer_ms, head.lm_head_ms,
                            head.vocab_bytes};
    udf::core::PpNodeCost b{tail.node_id, tail.usable_memory_bytes, tail.layer_ms, tail.lm_head_ms,
                            tail.vocab_bytes};
    udf::core::PpLinkCost cost;
    cost.decode_rtt_ms = link.decode_rtt_ms;
    cost.decode_bytes_per_token = link.decode_bytes_per_token;
    cost.decode_bw_bytes_per_ms = link.decode_bw_bytes_per_ms;
    cost.prefill_bytes = link.prefill_bytes;
    cost.prefill_bw_bytes_per_ms = link.prefill_bw_bytes_per_ms;
    cost.embed_ms = link.embed_ms;

    const auto plan = udf::core::plan_two_node_pp_exhaustive(
        mi.total_layers, mi.bytes_per_layer, a, b, cost, policy, requested >= 0 ? requested : -1);
    if (requested >= 0) {
        // A manual cut is a placement decision, not a search: validate it
        // directly instead of letting the oracle reorder the two hosts.
        const std::uint32_t l0 = static_cast<std::uint32_t>(requested);
        const std::uint32_t l1 = mi.total_layers - l0;
        if (l0 == 0U || l1 == 0U) {
            err = "the manual split leaves an empty stage";
            return false;
        }
        const std::uint64_t b0 =
            static_cast<std::uint64_t>(l0) * mi.bytes_per_layer + head.vocab_bytes;
        const std::uint64_t b1 =
            static_cast<std::uint64_t>(l1) * mi.bytes_per_layer + tail.vocab_bytes;
        if (b0 > head.usable_memory_bytes || b1 > tail.usable_memory_bytes) {
            err = "the manual split exceeds a node's memory budget";
            return false;
        }
        out.split = l0;
        if (plan.feasible && plan.stages.size() == 2U && plan.stages[0].node_id == head.node_id) {
            out.costs = plan;
        } else {
            udf::core::PpPlanCosts composed;
            composed.feasible = true;
            composed.stages.push_back({head.node_id, 0U, l0});
            composed.stages.push_back({tail.node_id, l0, l1});
            composed.stage0_bytes = b0;
            composed.stage1_bytes = b1;
            const double decode_comm =
                (link.decode_rtt_ms + link.decode_bytes_per_token / link.decode_bw_bytes_per_ms) *
                (1.0 + 0.05);
            const double prefill_comm =
                (link.decode_rtt_ms + link.prefill_bytes / link.prefill_bw_bytes_per_ms) *
                (1.0 + 0.13);
            const double stage_ms = static_cast<double>(l0) * head.layer_ms +
                                    static_cast<double>(l1) * tail.layer_ms + tail.lm_head_ms;
            composed.decode_ms_per_token = stage_ms + decode_comm;
            composed.prefill_ms_per_chunk = stage_ms + prefill_comm;
            out.costs = composed;
        }
        return true;
    }
    if (!plan.feasible || plan.stages.size() != 2U) {
        err = "no feasible two-stage plan for the exchanged profiles";
        return false;
    }
    if (plan.stages[0].node_id != head.node_id) {
        err = "the oracle prefers the opposite node order; swap --role on the two hosts";
        return false;
    }
    if (plan.stages[0].layer_count == 0U || plan.stages[1].layer_count == 0U) {
        err = "the oracle produced an empty stage";
        return false;
    }
    out.split = plan.stages[0].layer_count;
    out.costs = plan;
    return true;
}

std::unique_ptr<udf::backends::IExecutionSession> create_session(const PpOptions& o,
                                                                 const std::string& profile_path,
                                                                 std::string& backend) {
    auto make_cpu = [&]() {
        udf::backends::CpuSessionOptions opts;
        opts.profile_path = profile_path;
        opts.threads_override = o.threads;
        opts.max_seq_len = o.max_seq_len;
        opts.max_seqs = o.concurrency;
        return udf::backends::create_cpu_execution_session(opts);
    };
    auto make_cuda = [&]() {
        udf::backends::CudaSessionOptions opts;
        opts.profile_path = profile_path;
        opts.max_seq_len = o.max_seq_len;
        opts.max_seqs = o.concurrency;
        opts.cpu_threads_override = o.threads;
        opts.vram_budget_bytes = o.vram_budget_bytes;
        return udf::backends::create_cuda_execution_session(opts);
    };
    auto make_metal = [&]() {
        udf::backends::MetalSessionOptions opts;
        opts.profile_path = profile_path;
        opts.max_seq_len = o.max_seq_len;
        opts.max_seqs = o.concurrency;
        opts.vram_budget_bytes = o.vram_budget_bytes;
        return udf::backends::create_metal_execution_session(opts);
    };

    std::unique_ptr<udf::backends::IExecutionSession> session;
    if (o.backend == "cpu") {
        session = make_cpu();
    } else if (o.backend == "cuda") {
        if (!udf::backends::is_cuda_device_available()) {
            std::cerr << "Requested --backend cuda, but no CUDA device is available\n";
            return nullptr;
        }
        session = make_cuda();
    } else if (o.backend == "metal") {
        if (!udf::backends::is_metal_device_available()) {
            std::cerr << "Requested --backend metal, but MTLCreateSystemDefaultDevice() returned nil\n";
            return nullptr;
        }
        session = make_metal();
    } else if (udf::backends::is_cuda_device_available()) {
        session = make_cuda();
        if (!session) session = make_cpu();
    } else if (udf::backends::is_metal_device_available()) {
        session = make_metal();
        if (!session) session = make_cpu();
    } else {
        session = make_cpu();
    }
    if (session) backend = session->backend_name();
    return session;
}

bool load_stage(const PpOptions& o, ModelInfo& mi, std::uint32_t split,
                udf::core::StageRole role, StageRuntime& rt, std::string& err) {
    udf::core::LayerSliceSpec slice;
    slice.stage_begin =
        role == udf::core::StageRole::Head ? 0U : (role == udf::core::StageRole::Local ? 0U : split);
    slice.stage_end = role == udf::core::StageRole::Head ? split : mi.total_layers;
    slice.load_embed = role != udf::core::StageRole::Tail;
    slice.load_lm_head = role != udf::core::StageRole::Head;
    if (mi.is_gguf) {
        if (auto st = mi.gguf.apply_layer_slice(slice); !st.ok()) {
            err = "Failed to apply layer slice: " + st.message();
            std::cerr << err << "\n";
            return false;
        }
    } else if (auto st = mi.loader.apply_layer_slice(slice); !st.ok()) {
        err = "Failed to apply layer slice: " + st.message();
        std::cerr << err << "\n";
        return false;
    }

    const std::string profile_path = resolve_or_auto_profile(o.profile_path, true);
    rt.session = create_session(o, profile_path, rt.backend_name);
    if (!rt.session) {
        err = "Failed to create the " + o.backend + " execution session";
        std::cerr << err << "\n";
        return false;
    }
    const std::uint32_t batch_capacity = std::max(o.max_batch_tokens, 8U);
    if (auto st = mi.is_gguf
                      ? rt.session->load_from_gguf(mi.gguf.config(), mi.gguf, batch_capacity)
                      : rt.session->load_from_safetensors(mi.loader.config(), mi.loader.weights(),
                                                          batch_capacity);
        !st.ok()) {
        err = "Failed to load " + rt.backend_name + " weights: " + st.message();
        std::cerr << err << "\n";
        return false;
    }
    rt.cfg = mi.is_gguf ? mi.gguf.config() : mi.loader.config();
    if (auto st = rt.engine.initialize(rt.cfg, rt.session->model_weights(), rt.session.get(),
                                       batch_capacity, o.concurrency, o.max_seq_len);
        !st.ok()) {
        err = "Failed to initialize MvpEngine: " + st.message();
        std::cerr << err << "\n";
        return false;
    }
    rt.engine.set_stage_mode(
        role == udf::core::StageRole::Head
            ? udf::core::MvpEngine::StageMode::Head
            : (role == udf::core::StageRole::Tail ? udf::core::MvpEngine::StageMode::Tail
                                                  : udf::core::MvpEngine::StageMode::Full));
    rt.supports_int8 = rt.session->supports_int8_codec();
    rt.contract = mi.base;
    rt.contract.stage_begin = slice.stage_begin;
    rt.contract.stage_end = slice.stage_end;

    const auto stats = rt.session->weight_stats();
    std::cerr << "[pp] role="
              << (role == udf::core::StageRole::Head
                      ? "head"
                      : (role == udf::core::StageRole::Tail ? "tail" : "local"))
              << " backend=" << rt.backend_name << " layers=[" << rt.contract.stage_begin << ","
              << rt.contract.stage_end << ") of " << mi.total_layers
              << " hidden=" << rt.cfg.hidden_size << " resident_mb="
              << (static_cast<double>(stats.total_resident_weight_bytes) / (1024.0 * 1024.0))
              << " int8=" << (rt.supports_int8 ? "yes" : "no") << " concurrency=" << o.concurrency
              << " contract=" << std::hex;
    for (int i = 0; i < 4; ++i) std::cerr << static_cast<int>(rt.contract.model_digest[i]);
    std::cerr << std::dec << "\n";
    return true;
}

}  // namespace weft::pp
