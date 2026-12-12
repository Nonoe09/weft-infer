#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "udf/core/json_writer.hpp"
#include "udf/core/profile_schema.hpp"
#include "udf/core/roofline.hpp"
#include "udf/core/stage_executor.hpp"

namespace {

void test_json_writer_safety() {
    udf::core::JsonWriter jw(false);
    jw.begin_object();
    jw.field("escaped", std::string_view("a\"b\\c\nd"));
    jw.field("nan_val", std::numeric_limits<double>::quiet_NaN());
    jw.field("inf_val", std::numeric_limits<double>::infinity());
    jw.field("ok_val", 12.345, 2);
    jw.end_object();

    const std::string out = jw.str();
    assert(out.find("\"a\\\"b\\\\c\\nd\"") != std::string::npos);
    assert(out.find("\"nan_val\":null") != std::string::npos);
    assert(out.find("\"inf_val\":null") != std::string::npos);
    assert(out.find("\"ok_val\":12.35") != std::string::npos);
}

void test_roofline_and_crossover() {
    const double ridge = udf::core::compute_ridge_point(80e12, 800e9);
    assert(std::abs(ridge - 100.0) < 1e-6);

    const std::uint64_t wbytes =
        udf::core::compute_group_int4_weight_bytes(4096, 2048, 128, 3);
    // Per matrix: 4096*2048/2 = 4194304 B packed + 65536*2 = 131072 B scales = 4325376 B; x3 = 12976128 B
    assert(wbytes == 12976128ULL);

    const double conc_bw = udf::core::effective_concurrent_cpu_bw_gbps(70.0, 22.0);
    assert(std::abs(conc_bw - 48.0) < 1e-6);

    udf::core::PcieTransferBench pcie{24.0, 22.0, 12.0, 0.0};
    udf::core::ExpertShapeReport shape{4096, 2048, 128, 3, wbytes};
    std::vector<udf::core::CrossoverBatchPoint> pts = {
        {1, 0.25, 0.70, 0.05, ""},
        {4, 0.45, 0.72, 0.06, ""},
        {8, 0.85, 0.74, 0.07, ""},
        {16, 1.50, 0.78, 0.09, ""},
    };
    auto report = udf::core::build_pcie_crossover_report(pcie, shape, pts);
    assert(report.applicable);
    assert(report.crossover_batch_size.has_value());
    assert(*report.crossover_batch_size == 8);
    assert(report.batch_curve[0].recommended_placement == "cpu_inplace");
    assert(report.batch_curve[2].recommended_placement == "gpu_stream_h2d");
}

void test_storage_tier_policy() {
    std::vector<udf::core::RandomReadSample> fast_nvme = {
        {4096, 32, 2400.0, 600000.0, 45.0, 140.0},
        {65536, 32, 4800.0, 75000.0, 320.0, 850.0},
    };
    assert(udf::core::evaluate_storage_tier_policy(
               udf::core::MediaType::Nvme, false, true, fast_nvme) ==
           udf::core::TierPolicy::HotKvAllowed);

    // HDD or failed direct IO or NasOrVirtual must downgrade to sequential snapshot only.
    assert(udf::core::evaluate_storage_tier_policy(
               udf::core::MediaType::Hdd, true, true, fast_nvme) ==
           udf::core::TierPolicy::SequentialSnapshotOnly);
    assert(udf::core::evaluate_storage_tier_policy(
               udf::core::MediaType::Nvme, false, false, fast_nvme) ==
           udf::core::TierPolicy::SequentialSnapshotOnly);
    assert(udf::core::evaluate_storage_tier_policy(
               udf::core::MediaType::NasOrVirtual, false, true, fast_nvme) ==
           udf::core::TierPolicy::SequentialSnapshotOnly);

    std::vector<udf::core::RandomReadSample> slow_flash = {
        {65536, 32, 200.0, 3000.0, 2100.0, 4800.0},
    };
    assert(udf::core::evaluate_storage_tier_policy(
               udf::core::MediaType::SataSsd, false, true, slow_flash) ==
           udf::core::TierPolicy::SequentialSnapshotOnly);
}

void test_heterogeneous_pp_policies() {
    constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    std::vector<udf::core::PpNodeSpec> nodes = {
        {"rtx4090-desktop", 20ULL * kGiB, 0.5},
        {"mac-unified", 40ULL * kGiB, 2.0},
    };

    auto cap = udf::core::plan_heterogeneous_pp_layers(
        60, 512ULL * 1024ULL * 1024ULL, nodes, udf::core::PlacementPolicy::Capacity);
    assert(cap.ok());
    assert(cap.value().size() == 2);
    // 20 GiB / 0.5 GiB = 40 layers on fast GPU, remaining 20 layers on Mac.
    assert(cap.value()[0].node_id == "rtx4090-desktop");
    assert(cap.value()[0].layer_count == 40);
    assert(cap.value()[1].node_id == "mac-unified");
    assert(cap.value()[1].layer_count == 20);

    auto bal = udf::core::plan_heterogeneous_pp_layers(
        60, 512ULL * 1024ULL * 1024ULL, nodes, udf::core::PlacementPolicy::Balanced);
    assert(bal.ok());
    // Balanced tries 4:1 ratio -> 48 vs 12, capped at 40 vs 20 because 4090 holds max 40 layers.
    assert(bal.value()[0].layer_count == 40);
    assert(bal.value()[1].layer_count == 20);

    // When memory cap doesn't bind (60 layers * 128 MiB = 7.5 GiB), balanced achieves 48 vs 12.
    auto bal_unbounded = udf::core::plan_heterogeneous_pp_layers(
        60, 128ULL * 1024ULL * 1024ULL, nodes, udf::core::PlacementPolicy::Balanced);
    assert(bal_unbounded.ok());
    assert(bal_unbounded.value()[0].layer_count == 48);
    assert(bal_unbounded.value()[1].layer_count == 12);

    // Insufficient memory must fail explicitly.
    auto oom = udf::core::plan_heterogeneous_pp_layers(
        200, 1ULL * kGiB, nodes, udf::core::PlacementPolicy::Capacity);
    assert(!oom.ok());
}

void test_profile_validation_and_serialization() {
    udf::core::HardwareProfile p;
    p.host.hostname = "unit-host";
    p.host.os = "macos";
    p.host.arch = "arm64";
    p.host.memory_architecture = udf::core::MemoryArchitecture::Unified;
    p.cpu_topology.logical_cores = 8;
    p.cpu_topology.physical_cores = 8;
    p.host_memory.total_ram_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    p.pcie_crossover.applicable = true;

    // Unified memory must reject applicable=true PCIe crossover.
    assert(!udf::core::validate_hardware_profile(p).ok());

    p.pcie_crossover.applicable = false;
    p.pcie_crossover.skip_reason = "unified_memory_architecture";
    p.roofline_summary = udf::core::summarize_roofline(p);
    assert(udf::core::validate_hardware_profile(p).ok());
    assert(!p.roofline_summary.cpu_cold_expert_offload_enabled);

    const std::string json = udf::core::serialize_profile_to_json(p, true);
    assert(json.find("\"memory_architecture\": \"unified\"") != std::string::npos);
    assert(json.find("\"schema_version\": \"1.0.0\"") != std::string::npos);
}

void test_core_header_isolation() {
#ifdef UDF_SOURCE_DIR
    const std::filesystem::path core_dir = std::filesystem::path(UDF_SOURCE_DIR) / "core";
    const std::vector<std::string> forbidden = {
        "cuda_runtime.h", "<cuda.h>", "io_uring.h", "windows.h",
        "Metal/Metal.h", "vulkan/vulkan.h", "sys/sysctl.h", "IOKit/",
    };
    for (const auto& entry : std::filesystem::recursive_directory_iterator(core_dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto ext = entry.path().extension().string();
        if (ext != ".hpp" && ext != ".cpp" && ext != ".h") {
            continue;
        }
        std::ifstream ifs(entry.path());
        std::string content((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());
        for (const auto& bad : forbidden) {
            assert(content.find(bad) == std::string::npos);
        }
    }
#endif
}

} // namespace

namespace {
// Real 5A/4B measurements: M3 has a slow lm_head (unified memory) but is cheap to
// feed a small decode frame; the 3090 is fast per layer and cheap on lm_head.
void test_pp_exhaustive_oracle() {
    udf::core::PpNodeCost m3;
    m3.node_id = "apple-m3";
    m3.usable_memory_bytes = 10ULL * 1024 * 1024 * 1024;
    m3.layer_ms = 1.55;          // 0.5B class layer on Metal
    m3.lm_head_ms = 16.0;        // 1.09 GB head over unified memory
    m3.vocab_bytes = 311ULL * 1024 * 1024;

    udf::core::PpNodeCost gpu;
    gpu.node_id = "rtx-3090";
    gpu.usable_memory_bytes = 22ULL * 1024 * 1024 * 1024;
    gpu.layer_ms = 0.55;
    gpu.lm_head_ms = 1.2;        // 1.09 GB at ~700 GB/s
    gpu.vocab_bytes = 311ULL * 1024 * 1024;

    udf::core::PpLinkCost link;  // 5A measured values
    link.decode_rtt_ms = 5.5;
    link.decode_bytes_per_token = 16384.0;
    link.decode_bw_bytes_per_ms = 1400.0;
    link.prefill_bytes = 1048576.0;
    link.prefill_bw_bytes_per_ms = 18000.0;

    const std::uint64_t layer_bytes = 200ULL * 1024 * 1024;
    for (auto policy : {udf::core::PlacementPolicy::Capacity,
                        udf::core::PlacementPolicy::Balanced}) {
        const auto plan = udf::core::plan_two_node_pp_exhaustive(
            24, layer_bytes, m3, gpu, link, policy);
        assert(plan.feasible);
        assert(plan.stages.size() == 2);
        // lm_head belongs on the fast head node, i.e. the 3090 must be last.
        assert(plan.stages.back().node_id == "rtx-3090");
        assert(plan.stages[0].start_layer == 0);
        assert(plan.stages[0].layer_count + plan.stages[1].layer_count == 24);
        assert(plan.stages[1].start_layer == plan.stages[0].layer_count);
        assert(plan.stage0_bytes <= m3.usable_memory_bytes);
        assert(plan.stage1_bytes <= gpu.usable_memory_bytes);
    }

    // Forcing the cut must be honoured exactly.
    const auto forced = udf::core::plan_two_node_pp_exhaustive(
        24, layer_bytes, m3, gpu, link, udf::core::PlacementPolicy::Capacity, 12);
    assert(forced.feasible && forced.stages.size() == 2);
    assert(forced.stages[0].layer_count == 12 && forced.stages[1].layer_count == 12);

    // A stage that cannot hold its layers must be rejected, not silently planned.
    udf::core::PpNodeCost tiny = m3;
    tiny.usable_memory_bytes = 100ULL * 1024 * 1024;  // < one layer
    const auto infeasible = udf::core::plan_two_node_pp_exhaustive(
        24, layer_bytes, tiny, gpu, link, udf::core::PlacementPolicy::Capacity, 12);
    assert(!infeasible.feasible);
}
}  // namespace


namespace {
void test_stage_contract() {
    udf::core::StageContract head;
    head.model_digest[0] = 0xA1;
    head.tokenizer_digest[0] = 0xB2;
    head.quant_method = "awq";
    head.bits = 4;
    head.group_size = 128;
    head.wire_codec = 1;
    head.hidden_size = 896;
    head.total_layers = 24;
    head.stage_begin = 0;
    head.stage_end = 12;

    udf::core::StageContract tail = head;
    tail.stage_begin = 12;
    tail.stage_end = 24;
    assert(udf::core::verify_stage_contract(head, tail).ok());

    auto mutated = tail;
    mutated.model_digest[0] ^= 0xFFU;
    assert(!udf::core::verify_stage_contract(head, mutated).ok());
    mutated = tail;
    mutated.tokenizer_digest[3] ^= 0x01U;
    assert(!udf::core::verify_stage_contract(head, mutated).ok());
    mutated = tail;
    mutated.quant_method = "gptq";
    assert(!udf::core::verify_stage_contract(head, mutated).ok());
    mutated = tail;
    mutated.bits = 8;
    assert(!udf::core::verify_stage_contract(head, mutated).ok());
    mutated = tail;
    mutated.group_size = 64;
    assert(!udf::core::verify_stage_contract(head, mutated).ok());
    mutated = tail;
    mutated.wire_codec = 2;
    assert(!udf::core::verify_stage_contract(head, mutated).ok());
    mutated = tail;
    mutated.hidden_size = 1024;
    assert(!udf::core::verify_stage_contract(head, mutated).ok());
    // A cut that does not line up must be rejected even with identical digests.
    mutated = tail;
    mutated.stage_begin = 13;
    assert(!udf::core::verify_stage_contract(head, mutated).ok());
}
}  // namespace

int main() {
    test_json_writer_safety();
    test_roofline_and_crossover();
    test_storage_tier_policy();


    test_heterogeneous_pp_policies();
    test_profile_validation_and_serialization();
    test_stage_contract();
    test_pp_exhaustive_oracle();
    test_core_header_isolation();
    std::cout << "[PASS] test_core_schema_roofline\n";
    return 0;
}
