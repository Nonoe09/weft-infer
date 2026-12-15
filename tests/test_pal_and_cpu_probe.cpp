#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <thread>
#include <vector>

#include "udf/backends/compute_backend.hpp"
#include "udf/backends/cpu_kernels.hpp"
#include "udf/pal/async_block_store.hpp"
#include "udf/pal/sys_probe.hpp"
#include "udf/pal/transport.hpp"

namespace {

void test_fp16_and_int4_simd_parity() {
    assert(std::abs(udf::backends::fp16_bits_to_f32(0x3C00) - 1.0f) < 1e-6f);
    assert(std::abs(udf::backends::fp16_bits_to_f32(0xC000) - (-2.0f)) < 1e-6f);
    assert(std::abs(udf::backends::fp16_bits_to_f32(0x0000)) < 1e-6f);

    auto sys_probe = udf::pal::create_sys_probe();
    auto topo_res = sys_probe->probe_cpu_topology();
    assert(topo_res.ok());
    const auto topo = topo_res.value();

    constexpr std::uint32_t B = 4;
    constexpr std::uint32_t M = 32;
    constexpr std::uint32_t K = 256;
    constexpr std::uint32_t G = 128;

    std::vector<std::uint8_t> packed_w(M * (K / 2));
    std::vector<std::uint16_t> scales(M * (K / G));
    std::vector<float> x(B * K);
    std::vector<float> y_w4a32_ref(B * M, 0.0f);
    std::vector<float> y_w4a8_ref(B * M, 0.0f);
    std::vector<float> y_simd(B * M, 0.0f);

    for (std::size_t i = 0; i < packed_w.size(); ++i) {
        packed_w[i] = static_cast<std::uint8_t>(((i * 7) & 0x0F) | (((i * 13) & 0x0F) << 4));
    }
    for (std::size_t i = 0; i < scales.size(); ++i) {
        // Alternate FP16 scales between 1.0 (0x3C00) and 0.5 (0x3800).
        scales[i] = (i % 2 == 0) ? 0x3C00 : 0x3800;
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.125f;
    }

    udf::backends::PreparedW4A8Input qx;
    udf::backends::prepare_w4a8_activations(x.data(), B, K, G, qx);

    udf::backends::group_int4_gemm_ref_f32(
        packed_w.data(), scales.data(), nullptr, udf::core::QuantZeroMode::Symmetric8, nullptr,
        x.data(), y_w4a32_ref.data(), B, M, K, G);
    udf::backends::group_int4_w4a8_gemm_ref_f32(
        packed_w.data(), scales.data(), nullptr, udf::core::QuantZeroMode::Symmetric8, nullptr,
        qx, y_w4a8_ref.data(), M, 0, M);

    const std::string kernel = udf::backends::group_int4_gemm_dispatch_f32(
        topo.isa, packed_w.data(), scales.data(), nullptr, udf::core::QuantZeroMode::Symmetric8,
        nullptr, x.data(), y_simd.data(), B, M, K, G, 0, M);
    assert(!kernel.empty());

    double l2_diff = 0.0;
    double l2_ref = 0.0;
    for (std::size_t i = 0; i < y_w4a8_ref.size(); ++i) {
        assert(std::abs(y_w4a8_ref[i] - y_simd[i]) < 1e-4f);
        const double d = static_cast<double>(y_w4a32_ref[i]) - static_cast<double>(y_simd[i]);
        l2_diff += d * d;
        l2_ref += static_cast<double>(y_w4a32_ref[i]) * static_cast<double>(y_w4a32_ref[i]);
    }
    const double rel_l2 = (l2_ref > 0.0) ? std::sqrt(l2_diff / l2_ref) : 0.0;
    assert(rel_l2 < 0.02);

    // AWQ asymmetric per-group qzeros + optional bias parity test.
    std::vector<std::uint8_t> qzeros(M * (K / G));
    std::vector<float> bias(M);
    for (std::size_t i = 0; i < qzeros.size(); ++i) {
        qzeros[i] = static_cast<std::uint8_t>((i * 3 + 2) & 0x0F);
    }
    for (std::uint32_t r = 0; r < M; ++r) {
        bias[r] = static_cast<float>(static_cast<int>(r % 7) - 3) * 0.25f;
    }

    std::vector<float> y_awq_ref(B * M, 0.0f);
    std::vector<float> y_awq_w4a8_ref(B * M, 0.0f);
    std::vector<float> y_awq_simd(B * M, 0.0f);

    udf::backends::group_int4_gemm_ref_f32(
        packed_w.data(), scales.data(), qzeros.data(),
        udf::core::QuantZeroMode::AsymmetricPerGroup, bias.data(),
        x.data(), y_awq_ref.data(), B, M, K, G);
    udf::backends::group_int4_w4a8_gemm_ref_f32(
        packed_w.data(), scales.data(), qzeros.data(),
        udf::core::QuantZeroMode::AsymmetricPerGroup, bias.data(),
        qx, y_awq_w4a8_ref.data(), M, 0, M);
    udf::backends::group_int4_gemm_dispatch_f32(
        topo.isa, packed_w.data(), scales.data(), qzeros.data(),
        udf::core::QuantZeroMode::AsymmetricPerGroup, bias.data(),
        x.data(), y_awq_simd.data(), B, M, K, G, 0, M);

    double awq_diff = 0.0;
    double awq_ref = 0.0;
    for (std::size_t i = 0; i < y_awq_w4a8_ref.size(); ++i) {
        assert(std::abs(y_awq_w4a8_ref[i] - y_awq_simd[i]) < 1e-4f);
        const double d = static_cast<double>(y_awq_ref[i]) - static_cast<double>(y_awq_simd[i]);
        awq_diff += d * d;
        awq_ref += static_cast<double>(y_awq_ref[i]) * static_cast<double>(y_awq_ref[i]);
    }
    assert(awq_ref > 0.0);
    assert(std::sqrt(awq_diff / awq_ref) < 0.02);
}

void test_sys_probe_and_cpu_bench() {
    auto sys_probe = udf::pal::create_sys_probe();
    assert(sys_probe != nullptr);

    auto host = sys_probe->probe_host_info();
    auto topo = sys_probe->probe_cpu_topology();
    auto mem = sys_probe->probe_host_memory();
    assert(host.ok() && topo.ok() && mem.ok());
    assert(topo.value().logical_cores >= 1);
    assert(mem.value().total_ram_bytes > 0);
    if (host.value().memory_architecture == udf::core::MemoryArchitecture::Unified) {
        assert(mem.value().unified_wired_limit_bytes > 0);
        assert(mem.value().unified_wired_limit_bytes < mem.value().total_ram_bytes);
        const double ratio = static_cast<double>(mem.value().unified_wired_limit_bytes) /
                             static_cast<double>(mem.value().total_ram_bytes);
        assert(ratio >= 0.60 && ratio <= 0.85);
    }

    auto cpu = udf::backends::create_cpu_backend();
    auto bw = cpu->benchmark_host_stream_bw_gbps(topo.value(), 8ULL * 1024ULL * 1024ULL);
    assert(bw.ok());
    assert(bw.value() > 0.0);
    // A tiny caller hint must not shrink the probe into L3; the implementation enforces a
    // large working set so calibration reflects real main-memory bandwidth.
    auto bw_large = cpu->benchmark_host_stream_bw_gbps(topo.value(), 0ULL);
    assert(bw_large.ok() && bw_large.value() > 0.0);

    udf::backends::ExpertMatrixSpec spec{1024, 512, 128, 3};
    udf::backends::CpuBenchOptions opts;
    opts.working_set_bytes = 8ULL * 1024ULL * 1024ULL;
    opts.iterations = 2;
    auto gemv = cpu->benchmark_cpu_group_int4(topo.value(), spec, opts);
    assert(gemv.ok());
    assert(gemv.value().p_core_only_gemv_bw_gbps > 0.0);
}

void test_async_block_store_roundtrip() {
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / "udf_test_block_store.bin";
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    constexpr std::size_t kSize = 65536;
#if defined(_WIN32)
    auto* wbuf = static_cast<std::uint8_t*>(_aligned_malloc(kSize, 4096));
    auto* rbuf = static_cast<std::uint8_t*>(_aligned_malloc(kSize, 4096));
#else
    auto* wbuf = static_cast<std::uint8_t*>(std::aligned_alloc(4096, kSize));
    auto* rbuf = static_cast<std::uint8_t*>(std::aligned_alloc(4096, kSize));
#endif
    assert(wbuf && rbuf);
    for (std::size_t i = 0; i < kSize; ++i) {
        wbuf[i] = static_cast<std::uint8_t>((i * 31 + 7) & 0xFF);
        rbuf[i] = 0;
    }

    auto store = udf::pal::create_async_block_store();
    udf::pal::BlockStoreConfig cfg;
    cfg.target_file_path = tmp.string();
    cfg.create_if_missing = true;
    cfg.require_direct_io = true;
    cfg.queue_depth = 8;
    assert(store->open(cfg).ok());

    // Unaligned request must be rejected.
    auto bad = store->submit_batch({{1, udf::pal::BlockIoOp::Write, 123, 4096, wbuf}});
    assert(!bad.ok());

    assert(store->submit_batch({{2, udf::pal::BlockIoOp::Write, 0, kSize, wbuf}}).ok());
    auto wc = store->poll_completions(1, 5000);
    assert(wc.ok() && wc.value().size() == 1 && wc.value()[0].status.ok());

    assert(store->submit_batch({{3, udf::pal::BlockIoOp::Read, 0, kSize, rbuf}}).ok());
    auto rc = store->poll_completions(1, 5000);
    assert(rc.ok() && rc.value().size() == 1 && rc.value()[0].status.ok());
    assert(std::memcmp(wbuf, rbuf, kSize) == 0);

    store->close();
    std::filesystem::remove(tmp, ec);
#if defined(_WIN32)
    _aligned_free(wbuf);
    _aligned_free(rbuf);
#else
    std::free(wbuf);
    std::free(rbuf);
#endif
}

void test_tcp_loopback_transport() {
    auto server = udf::pal::create_tcp_transport();
    constexpr std::uint16_t kPort = 39481;
    if (!server->listen(kPort).ok()) {
        // Skip only if sandbox forbids listening sockets.
        return;
    }

    std::thread srv_thread([&]() {
        if (!server->accept_once(3000).ok()) {
            return;
        }
        std::uint8_t buf[16] = {};
        if (server->recv_bytes(buf, sizeof(buf)).ok()) {
            server->send_bytes(buf, sizeof(buf));
        }
        server->close();
    });

    auto client = udf::pal::create_tcp_transport();
    if (client->connect({"127.0.0.1", kPort}, 3000).ok()) {
        std::uint8_t msg[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        std::uint8_t echo[16] = {};
        assert(client->send_bytes(msg, sizeof(msg)).ok());
        assert(client->recv_bytes(echo, sizeof(echo)).ok());
        assert(std::memcmp(msg, echo, sizeof(msg)) == 0);
        client->close();
    }
    srv_thread.join();
}

} // namespace

int main() {
    test_fp16_and_int4_simd_parity();
    test_sys_probe_and_cpu_bench();
    test_async_block_store_roundtrip();
    test_tcp_loopback_transport();
    std::cout << "[PASS] test_pal_and_cpu_probe\n";
    return 0;
}
