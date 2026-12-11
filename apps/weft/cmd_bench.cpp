#include "weft_commands.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "udf/backends/compute_backend.hpp"
#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/roofline.hpp"
#include "udf/core/sampler.hpp"
#include "udf/core/tokenizer.hpp"
#include "udf/pal/mapped_file.hpp"
#include "udf/pal/sys_probe.hpp"

namespace weft {

namespace {

void print_bench_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --model <dir>      Optional HuggingFace model dir for E2E decode benchmark\n"
              << "  --backend <mode>   auto | cpu | metal | cuda (default: auto)\n"
              << "  --steps <N>        Decode benchmark steps (default: 64)\n"
              << "  --profile <json>   Optional profile.json (auto-probes if omitted)\n"
              << "  --help             Show this help message\n";
}

} // namespace

int cmd_bench(int argc, char** argv) {
    std::string model_dir;
    std::string backend = "auto";
    std::string profile_path;
    std::uint32_t steps = 64;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_bench_usage(argv[0]);
            return 0;
        }
        if (arg == "--model" && i + 1 < argc) { model_dir = argv[++i]; continue; }
        if (arg == "--backend" && i + 1 < argc) { backend = argv[++i]; continue; }
        if (arg == "--profile" && i + 1 < argc) { profile_path = argv[++i]; continue; }
        if (arg == "--steps" && i + 1 < argc) {
            steps = std::max<std::uint32_t>(8U, static_cast<std::uint32_t>(std::stoul(argv[++i])));
            continue;
        }
        std::cerr << "Unknown argument: " << arg << "\n";
        print_bench_usage(argv[0]);
        return 1;
    }

    profile_path = resolve_or_auto_profile(profile_path, true);

    std::string prof_txt;
    double stream_bw = 0.0;
    double cpu_w4a8_bw = 0.0;
    double gpu_bw = 0.0;
    if (!profile_path.empty() && read_text_file(profile_path, prof_txt)) {
        stream_bw = extract_json_number_field(prof_txt, "effective_stream_bw_gbps");
        cpu_w4a8_bw = extract_json_number_field(prof_txt, "all_core_gemv_bw_gbps");
        const double cu_bw = extract_gpu_vram_bw_for_backend(prof_txt, "cuda");
        const double mt_bw = extract_gpu_vram_bw_for_backend(prof_txt, "metal");
        gpu_bw = (cu_bw > 0.0) ? cu_bw : mt_bw;
    }

    std::cout << std::fixed << std::setprecision(2)
              << "=== weft bench hardware summary ===\n"
              << "profile           : " << (profile_path.empty() ? "<inline>" : profile_path) << "\n"
              << "host_stream_bw    : " << stream_bw << " GB/s\n"
              << "cpu_w4a8_bw       : " << cpu_w4a8_bw << " GB/s\n"
              << "gpu_vram_bw       : " << gpu_bw << " GB/s\n";

    if (model_dir.empty()) {
        return 0;
    }

    auto opener = [](const std::string& path)
        -> udf::core::Result<std::unique_ptr<udf::core::IByteRegion>> {
        auto r = udf::pal::open_mapped_file_ro(path);
        if (!r.ok()) return r.status();
        return std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    };
    udf::core::HfModelLoader loader(opener);
    if (auto st = loader.open(model_dir); !st.ok()) {
        std::cerr << "Model open failed: " << st.message() << "\n";
        return 1;
    }

    const std::uint32_t max_seq_len = steps + 64U;
    std::unique_ptr<udf::backends::IExecutionSession> session;
    if (backend == "cuda" || (backend == "auto" && udf::backends::is_cuda_device_available())) {
        udf::backends::CudaSessionOptions opts;
        opts.profile_path = profile_path;
        opts.max_seq_len = max_seq_len;
        opts.max_seqs = 1;
        session = udf::backends::create_cuda_execution_session(opts);
    } else if (backend == "metal" ||
               (backend == "auto" && udf::backends::is_metal_device_available())) {
        udf::backends::MetalSessionOptions opts;
        opts.profile_path = profile_path;
        opts.max_seq_len = max_seq_len;
        opts.max_seqs = 1;
        session = udf::backends::create_metal_execution_session(opts);
    } else {
        udf::backends::CpuSessionOptions opts;
        opts.profile_path = profile_path;
        opts.max_seq_len = max_seq_len;
        opts.max_seqs = 1;
        session = udf::backends::create_cpu_execution_session(opts);
    }

    if (auto st = session->load_from_safetensors(loader.config(), loader.weights(), 32U); !st.ok()) {
        std::cerr << "Backend load failed: " << st.message() << "\n";
        return 1;
    }

    udf::core::MvpEngine engine;
    if (auto st = engine.initialize(loader.config(), session->model_weights(), session.get(), 32U,
                                    1U, max_seq_len);
        !st.ok()) {
        std::cerr << "Engine init failed: " << st.message() << "\n";
        return 1;
    }

    const std::vector<std::int32_t> prompt(16, 1);
    std::vector<std::int32_t> ppos(16);
    std::vector<std::int32_t> pseq(16, 0);
    for (std::uint32_t i = 0; i < 16U; ++i) ppos[i] = static_cast<std::int32_t>(i);
    const std::int32_t last_idx = 15, z = 0;
    std::int32_t next_tok = 1;
    udf::core::SamplingParams sp;
    sp.temperature = 0.0f;

    udf::core::StepBatchInput pin{
        prompt.data(), ppos.data(), pseq.data(), 16, &last_idx, &z, 1, nullptr, nullptr};
    udf::core::StepBatchOutput pout{&next_tok, 1};
    if (auto st = engine.step(pin, sp, pout); !st.ok()) {
        std::cerr << "Prefill failed: " << st.message() << "\n";
        return 1;
    }

    // Warm up 4 decode steps (captures CUDA Graph if active).
    std::int32_t pos = 16;
    for (int w = 0; w < 4; ++w, ++pos) {
        udf::core::StepBatchInput din{&next_tok, &pos, &z, 1, &z, &z, 1, nullptr, nullptr};
        udf::core::StepBatchOutput dout{&next_tok, 1};
        (void)engine.step(din, sp, dout);
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint32_t s = 0; s < steps; ++s, ++pos) {
        udf::core::StepBatchInput din{&next_tok, &pos, &z, 1, &z, &z, 1, nullptr, nullptr};
        udf::core::StepBatchOutput dout{&next_tok, 1};
        if (auto st = engine.step(din, sp, dout); !st.ok()) {
            std::cerr << "Decode failed: " << st.message() << "\n";
            return 1;
        }
    }
    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double tpot_ms = total_ms / static_cast<double>(steps);
    const double tok_s = 1000.0 / tpot_ms;
    const double active_bytes = static_cast<double>(session->weight_stats().active_decode_weight_bytes);
    const double bw_gbps = (active_bytes / (tpot_ms * 1e-3)) / 1e9;
    const double base_bw = resolve_baseline_bw_gbps(profile_path, session->backend_name());
    const double eta_bw = (base_bw > 0.0) ? ((bw_gbps / base_bw) * 100.0) : 0.0;

    std::cout << "backend           : " << session->backend_name() << "\n"
              << "model             : " << loader.config().model_name << "\n"
              << "decode_tpot_ms    : " << tpot_ms << " ms/tok\n"
              << "decode_throughput : " << tok_s << " tok/s\n"
              << "achieved_bw_gbps  : " << bw_gbps << " GB/s\n"
              << "eta_bw            : " << eta_bw << " %\n"
              << "vram_footprint_mb : "
              << (static_cast<double>(session->allocated_device_bytes()) / (1024.0 * 1024.0))
              << " / "
              << (static_cast<double>(session->wired_budget_bytes()) / (1024.0 * 1024.0))
              << " MB\n";
    return 0;
}

} // namespace weft
