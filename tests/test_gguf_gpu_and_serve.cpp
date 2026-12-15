// Checkpoint 3B: GPU GGUF kernels (Metal/CUDA) against the CPU reference, plus
// a real loopback `weft serve` .gguf hot-swap integration test.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "gguf_test_support.hpp"

#include "udf/backends/execution_context.hpp"
#include "udf/core/forward_graph.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/gguf_quant.hpp"
#include "serve/http_handler.hpp"
#include "serve/model_supervisor.hpp"
#include "udf/pal/http_server.hpp"
#include "udf/pal/mapped_file.hpp"

namespace {

using udf::core::GgmlType;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::abort();
    }
}

float deterministic_float(std::uint64_t& seed, float scale) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::int32_t centered = static_cast<std::int32_t>((seed >> 33) % 2001ULL) - 1000;
    return static_cast<float>(centered) * (scale / 1000.0f);
}

std::vector<std::string> tiny_tokens() {
    return {"<s>", "</s>", "<|im_start|>", "<|im_end|>", "h", "e", "l", "o", "he",
            "hel", "hell", "hello", "\xC4\xA0", "w", "orld", "world", "\xC4\xA0world",
            "a", "b", "c", "d", "f", "g", "i", "j", "k", "m", "n", "p", "q", "r",
            "s", "t", "u", "v", "x", "y", "z", ".", ",", "!", "?", ":", ";", "-",
            "+", "=", "/", "or", "orl"};
}
std::vector<std::int32_t> tiny_types() {
    std::vector<std::int32_t> t(tiny_tokens().size(), 1);
    t[0] = t[1] = t[2] = t[3] = 3;
    return t;
}
std::vector<std::string> tiny_merges() {
    return {"h e", "he l", "hel l", "hell o", "w orld", "\xC4\xA0 world", "o r", "or l",
            "orl d"};
}

struct RefLayer {
    std::vector<float> input_norm, q, k, v, o, post_norm, gate, up, down;
};
struct RefModel {
    // Mixed quant types across multiple 256-element K blocks and an unaligned vocab tail
    // (50 rows is not a multiple of 8/256).
    std::uint32_t hidden = 512, heads = 16, kv_heads = 8, head_dim = 32, layers = 1,
                 inter = 768;
    std::uint32_t vocab = static_cast<std::uint32_t>(tiny_tokens().size());
    std::vector<float> embed, final_norm, lm_head;
    std::vector<RefLayer> layer;
};

RefModel build_ref_model() {
    RefModel m;
    std::uint64_t seed = 0xC0FFEE1234ULL;
    const auto q_dim = m.heads * m.head_dim;
    const auto kv_dim = m.kv_heads * m.head_dim;
    m.embed.resize(static_cast<std::size_t>(m.vocab) * m.hidden);
    for (auto& v : m.embed) v = deterministic_float(seed, 0.12f);
    m.final_norm.resize(m.hidden);
    for (auto& v : m.final_norm) v = 1.0f + deterministic_float(seed, 0.02f);
    m.lm_head.resize(static_cast<std::size_t>(m.vocab) * m.hidden);
    for (auto& v : m.lm_head) v = deterministic_float(seed, 0.25f);
    m.layer.resize(m.layers);
    for (auto& l : m.layer) {
        auto fill = [&](std::vector<float>& out, std::size_t rows, std::size_t cols,
                        float scale) {
            out.resize(rows * cols);
            for (auto& v : out) v = deterministic_float(seed, scale);
        };
        fill(l.input_norm, m.hidden, 1, 0.02f);
        for (auto& v : l.input_norm) v = 1.0f + v;
        fill(l.q, q_dim, m.hidden, 0.18f);
        fill(l.k, kv_dim, m.hidden, 0.18f);
        fill(l.v, kv_dim, m.hidden, 0.18f);
        fill(l.o, m.hidden, q_dim, 0.18f);
        fill(l.post_norm, m.hidden, 1, 0.02f);
        for (auto& v : l.post_norm) v = 1.0f + v;
        fill(l.gate, m.inter, m.hidden, 0.16f);
        fill(l.up, m.inter, m.hidden, 0.16f);
        fill(l.down, m.hidden, m.inter, 0.16f);
    }
    return m;
}

void add_tokenizer(gguf_test::Builder& b) {
    b.kv_string("tokenizer.ggml.model", "gpt2");
    b.kv_array_string("tokenizer.ggml.tokens", tiny_tokens());
    b.kv_array_i32("tokenizer.ggml.token_type", tiny_types());
    b.kv_array_string("tokenizer.ggml.merges", tiny_merges());
    b.kv_u32("tokenizer.ggml.bos_token_id", 0);
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);
}

std::vector<std::uint8_t> build_gguf(const RefModel& m, bool with_output = true,
                                     bool use_q5k = false) {
    gguf_test::Builder b(3);
    b.kv_string("general.architecture", "qwen2");
    b.kv_u32("qwen2.block_count", m.layers);
    b.kv_u32("qwen2.embedding_length", m.hidden);
    b.kv_u32("qwen2.attention.head_count", m.heads);
    b.kv_u32("qwen2.attention.head_count_kv", m.kv_heads);
    b.kv_u32("qwen2.feed_forward_length", m.inter);
    b.kv_u32("qwen2.context_length", 128);
    b.kv_f32("qwen2.rope.freq_base", 10000.0f);
    b.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    add_tokenizer(b);
    const auto q_dim = m.heads * m.head_dim;
    const auto kv_dim = m.kv_heads * m.head_dim;
    auto add = [&](const std::string& name, GgmlType type, std::size_t in, std::size_t out,
                   const std::vector<float>& values) {
        b.tensor(name, static_cast<std::uint32_t>(type), {in, out},
                 gguf_test::pack_rows(type, values, out, in));
    };
    b.tensor("token_embd.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {m.hidden, m.vocab}, gguf_test::f16_bytes(m.embed));
    for (std::uint32_t i = 0; i < m.layers; ++i) {
        const auto& l = m.layer[i];
        const std::string p = "blk." + std::to_string(i) + ".";
        b.tensor(p + "attn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
                 {m.hidden}, gguf_test::f16_bytes(l.input_norm));
        add(p + "attn_q.weight", GgmlType::Q8_0, m.hidden, q_dim, l.q);
        add(p + "attn_k.weight", GgmlType::Q4_0, m.hidden, kv_dim, l.k);
        add(p + "attn_v.weight", GgmlType::Q6_K, m.hidden, kv_dim, l.v);
        add(p + "attn_o.weight", use_q5k ? GgmlType::Q5_K : GgmlType::Q8_0, q_dim, m.hidden,
            l.o);
        b.tensor(p + "ffn_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
                 {m.hidden}, gguf_test::f16_bytes(l.post_norm));
        add(p + "ffn_gate.weight", GgmlType::Q5_0, m.hidden, m.inter, l.gate);
        add(p + "ffn_up.weight", GgmlType::F16, m.hidden, m.inter, l.up);
        add(p + "ffn_down.weight", GgmlType::Q4_K, m.inter, m.hidden, l.down);
    }
    b.tensor("output_norm.weight", static_cast<std::uint32_t>(GgmlType::F16),
             {m.hidden}, gguf_test::f16_bytes(m.final_norm));
    if (with_output) add("output.weight", GgmlType::Q6_K, m.hidden, m.vocab, m.lm_head);
    return b.build();
}

std::string gpu_backend() {
    if (udf::backends::is_cuda_device_available()) return "cuda";
    if (udf::backends::is_metal_device_available()) return "metal";
    return "";
}

std::unique_ptr<udf::backends::IExecutionSession> make_session(const std::string& backend) {
    if (backend == "cuda") {
        udf::backends::CudaSessionOptions o;
        o.max_seq_len = 128;
        o.max_seqs = 1;
        o.enable_cuda_graphs = false;
        return udf::backends::create_cuda_execution_session(o);
    }
    if (backend == "metal") {
        udf::backends::MetalSessionOptions o;
        o.max_seq_len = 128;
        o.max_seqs = 1;
        return udf::backends::create_metal_execution_session(o);
    }
    udf::backends::CpuSessionOptions o;
    o.max_seq_len = 128;
    o.max_seqs = 1;
    return udf::backends::create_cpu_execution_session(o);
}

struct Mapped {
    std::unique_ptr<udf::core::IByteRegion> region;
    udf::core::GgufModelLoader loader;
};

Mapped map_model(const std::filesystem::path& path) {
    Mapped m;
    auto r = udf::pal::open_mapped_file_ro(path.string());
    expect(r.ok(), "mmap gguf");
    m.region = std::unique_ptr<udf::core::IByteRegion>(std::move(r.value()));
    expect(m.loader.open(m.region->data(), m.region->size()).ok(), "open gguf");
    return m;
}

float half_to_f32(std::uint16_t h) { return udf::core::gguf_fp16_to_f32(h); }

void check_linear_gpu(udf::backends::IExecutionSession& session,
                      const udf::core::GgufModelLoader& loader,
                      const udf::core::QuantLinearHandle& handle, const std::string& name) {
    const std::uint32_t in = handle.in_features;
    const std::uint32_t out = handle.out_features;
    udf::core::GgufTensorInfo info;
    auto view = loader.tensor_view(name, &info);
    expect(view.ok(), "tensor view");
    std::vector<float> w(info.element_count);
    expect(udf::core::dequantize_row(info.type, view.value(), w.data(), w.size()),
           "dequant reference");
    for (std::uint32_t batch : {1U, 4U, 17U, 64U, 256U}) {
        std::vector<std::uint16_t> x(static_cast<std::size_t>(batch) * in);
        for (std::uint32_t b = 0; b < batch; ++b) {
            for (std::uint32_t j = 0; j < in; ++j) {
                x[static_cast<std::size_t>(b) * in + j] =
                    udf::core::gguf_f32_to_fp16(0.1f * std::sin(0.01f * (j + 1 + b)));
            }
        }
        std::vector<std::uint16_t> y(static_cast<std::size_t>(batch) * out);
        auto st = session.linear_quant(x.data(), handle, y.data(), batch);
        expect(st.ok(), "gpu linear");
        float max_err = 0.0f;
        for (std::uint32_t b = 0; b < batch; ++b) {
            const std::uint16_t* xb = x.data() + static_cast<std::size_t>(b) * in;
            for (std::uint32_t r = 0; r < out; ++r) {
                double ref = 0.0;
                const float* wr = w.data() + static_cast<std::size_t>(r) * in;
                for (std::uint32_t j = 0; j < in; ++j) {
                    ref += static_cast<double>(wr[j]) * half_to_f32(xb[j]);
                }
                const float got = half_to_f32(y[static_cast<std::size_t>(b) * out + r]);
                max_err = std::max(max_err, std::fabs(static_cast<float>(ref) - got));
            }
        }
        expect(max_err < 1e-3f, "gpu linear within 1e-3");
    }
}

std::vector<float> cpu_logits(const udf::core::GgufModelLoader& loader,
                              const std::vector<std::uint16_t>& hidden) {
    udf::core::GgufTensorInfo info;
    auto view = loader.tensor_view("lm_head.weight", &info);
    expect(view.ok(), "lm head view");
    std::vector<float> w(info.element_count);
    expect(udf::core::dequantize_row(info.type, view.value(), w.data(), w.size()),
           "lm head dequant");
    const std::uint32_t vocab = static_cast<std::uint32_t>(info.dims[1]);
    const std::uint32_t cols = static_cast<std::uint32_t>(info.dims[0]);
    std::vector<float> out(vocab);
    for (std::uint32_t r = 0; r < vocab; ++r) {
        double acc = 0.0;
        for (std::uint32_t j = 0; j < cols; ++j) {
            acc += static_cast<double>(w[static_cast<std::size_t>(r) * cols + j]) *
                   half_to_f32(hidden[j]);
        }
        out[r] = static_cast<float>(acc);
    }
    return out;
}

// --------------------------- loopback HTTP ---------------------------

int http_request(std::uint16_t port, const std::string& method, const std::string& path,
                 const std::string& body, std::string& response) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" +
                      "Connection: close\r\nContent-Type: application/json\r\n" +
                      "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    (void)::send(fd, req.data(), req.size(), 0);
    response.clear();
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        response.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return 0;
}



void test_serve(std::uint16_t /*port*/, const std::filesystem::path& model_path,
                const std::string& backend) {
    auto server = udf::pal::create_http_server();
    expect(server != nullptr, "http server");
    expect(server->bind_and_listen("127.0.0.1", 0).ok(), "bind loopback");
    const std::uint16_t port = server->bound_port();
    weft::ServeCliOptions opts;
    opts.models_dir = std::filesystem::absolute(model_path.parent_path()).string();
    opts.backend = backend;
    opts.max_concurrency = 1;
    opts.max_seq_len = 128;
    opts.prefill_chunk = 32;
    weft::ModelSupervisor supervisor(opts, server.get());
    weft::WeftServeHandler handler(supervisor, server.get());
    std::thread loop([&]() { (void)server->run_loop(&handler); });
    bool up = false;
    for (int i = 0; i < 100; ++i) {
        std::string h;
        if (http_request(port, "GET", "/health", "", h) == 0) { up = true; break; }
        ::usleep(50000);
    }
    expect(up, "serve up");
    std::string response;
    expect(http_request(port, "GET", "/v1/models/local", "", response) == 0, "list models");
    expect(response.find("model.gguf") != std::string::npos, "scan sees .gguf");
    expect(response.find("\"quant\":\"Q4_K_M\"") != std::string::npos, "quant inferred");
    expect(http_request(port, "POST", "/v1/models/load",
                        "{\"model_dir\":\"model.gguf\"}", response) == 0,
           "load request");
    expect(response.find("loading") != std::string::npos, "load is async");
    for (int i = 0; i < 100; ++i) {
        std::string st;
        (void)http_request(port, "GET", "/v1/system/telemetry", "", st);
        if (st.find("\"phase\":\"ready\"") != std::string::npos) break;
        ::usleep(100000);
    }
    const std::string chat =
        "{\"model\":\"model.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],"
        "\"max_tokens\":1,\"temperature\":0}";
    expect(http_request(port, "POST", "/v1/chat/completions", chat, response) == 0,
           "chat request");
    expect(response.find("assistant") != std::string::npos, "chat produces content");
    expect(http_request(port, "POST", "/v1/models/unload", "{}", response) == 0, "unload");
    for (int i = 0; i < 50; ++i) {
        std::string st;
        (void)http_request(port, "GET", "/v1/system/telemetry", "", st);
        if (st.find("\"phase\":\"empty\"") != std::string::npos) break;
        ::usleep(100000);
    }
    expect(http_request(port, "POST", "/v1/chat/completions", chat, response) == 0,
           "chat after unload");
    expect(response.find("503") != std::string::npos ||
               response.find("no model") != std::string::npos,
           "unloaded serve returns 503");
    server->stop();
    loop.join();
}

} // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() / "udf_gguf_gpu_serve";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "models");
    const RefModel ref = build_ref_model();
    const std::string backend = gpu_backend();
    // CUDA covers Q5_K through its MMVQ kernel; Metal's GGUF kernel does not
    // implement Q5_K yet, so its O-projection keeps the original Q8_0 weight.
    const auto bytes = build_gguf(ref, true, backend == "cuda");
    const auto path = root / "models" / "model.gguf";
    {
        std::ofstream ofs(path, std::ios::binary);
        expect(ofs.is_open(), "write gguf");
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        ofs.close();
    }

    // CPU-only builds still exercise the full single-file serve path.
    test_serve(18090, path, backend.empty() ? "cpu" : backend);
    if (!backend.empty()) {
        Mapped mapped = map_model(path);
        auto gpu = make_session(backend);
        expect(gpu && gpu->load_from_gguf(mapped.loader.config(), mapped.loader, 8).ok(),
               "gpu session load");
        // Use the GPU session's own handles so Metal/CUDA path selection matches.
        const auto& layers = gpu->model_weights().layers;
        check_linear_gpu(*gpu, mapped.loader, layers[0].q_proj,
                         "model.layers.0.self_attn.q_proj.weight");
        check_linear_gpu(*gpu, mapped.loader, layers[0].v_proj,
                         "model.layers.0.self_attn.v_proj.weight");
        check_linear_gpu(*gpu, mapped.loader, layers[0].k_proj,
                         "model.layers.0.self_attn.k_proj.weight");
        check_linear_gpu(*gpu, mapped.loader, layers[0].o_proj,
                         "model.layers.0.self_attn.o_proj.weight");
        check_linear_gpu(*gpu, mapped.loader, layers[0].gate_proj,
                         "model.layers.0.mlp.gate_proj.weight");
        check_linear_gpu(*gpu, mapped.loader, layers[0].up_proj,
                         "model.layers.0.mlp.up_proj.weight");
        check_linear_gpu(*gpu, mapped.loader, layers[0].down_proj,
                         "model.layers.0.mlp.down_proj.weight");
        // lm_head (Q6_K) against the CPU dequant reference.
        std::vector<std::uint16_t> hidden(ref.hidden);
        for (std::uint32_t j = 0; j < ref.hidden; ++j) {
            hidden[j] = udf::core::gguf_f32_to_fp16(0.2f * std::cos(0.01f * (j + 1)));
        }
        std::vector<float> got(ref.vocab);
        auto st = gpu->lm_head_logits(hidden.data(), gpu->model_weights().lm_head_w,
                                      got.data(), 1, ref.hidden, ref.vocab);
        expect(st.ok(), "gpu lm_head");
        const auto ref_logits = cpu_logits(mapped.loader, hidden);
        float max_err = 0.0f;
        for (std::uint32_t v = 0; v < ref.vocab; ++v)
            max_err = std::max(max_err, std::fabs(got[v] - ref_logits[v]));
        expect(max_err < 1e-3f, "gpu lm_head within 1e-3");
    }
    if (backend == "cuda") {
        // SparseMoE GGUF metadata without the packed expert tensors fails explicitly
        // instead of misreading GGUF handles as AWQ weights; full loaded/migrated MoE
        // parity lives in test_cuda_hybrid.
        gguf_test::Builder mb(3);
        mb.kv_string("general.architecture", "qwen3moe");
        mb.kv_u32("qwen3moe.block_count", 1);
        mb.kv_u32("qwen3moe.embedding_length", 256);
        mb.kv_u32("qwen3moe.attention.head_count", 8);
        mb.kv_u32("qwen3moe.attention.head_count_kv", 4);
        mb.kv_u32("qwen3moe.feed_forward_length", 512);
        mb.kv_u32("qwen3moe.expert_count", 4);
        mb.kv_u32("qwen3moe.expert_used_count", 2);
        mb.kv_u32("qwen3moe.expert_feed_forward_length", 128);
        mb.kv_u32("qwen3moe.expert_shared_feed_forward_length", 64);
        mb.kv_u32("qwen3moe.context_length", 1024);
        const auto moe_bytes = mb.build();
        udf::core::GgufModelLoader moe_loader;
        expect(moe_loader.open(moe_bytes.data(), moe_bytes.size()).ok(),
               "cuda gguf moe fixture opens");
        auto moe_gpu = make_session("cuda");
        expect(moe_gpu != nullptr, "cuda moe session created");
        auto moe_st = moe_gpu->load_from_gguf(moe_loader.config(), moe_loader, 8);
        expect(!moe_st.ok(), "cuda GGUF SparseMoE without expert tensors fails cleanly");
        expect(moe_st.message().find("experts") != std::string::npos ||
                   moe_st.message().find("MoE") != std::string::npos,
               "cuda GGUF SparseMoE failure names the missing expert tensors");
    }

    std::filesystem::remove_all(root);
    std::cout << "test_gguf_gpu_and_serve: all checks passed\n";
    return 0;
}
