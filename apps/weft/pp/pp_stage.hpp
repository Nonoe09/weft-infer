#pragma once

// Shared stage machinery for both pipeline roles: checkpoint inspection, backend
// session creation, layer slicing, the auto-placement oracle, the sealed-frame
// transport helpers and the versioned handshake. `weft pp` and the serve cluster
// control plane drive exactly the same code, so a placement decided by the CLI and
// one decided by the HTTP control plane can never diverge.

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pp/pp_options.hpp"
#include "udf/core/cluster_protocol.hpp"
#include "udf/core/forward_graph.hpp"
#include "gguf_split_support.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/hf_model_loader.hpp"
#include "udf/core/pp_negotiation.hpp"
#include "udf/core/pp_recovery.hpp"
#include "udf/core/roofline.hpp"
#include "udf/core/stage_executor.hpp"
#include "udf/pal/async_transport.hpp"

namespace udf::backends {
class IExecutionSession;
}

namespace weft::pp {

inline constexpr std::size_t kMaxFrameBytes = 64U * 1024U * 1024U;

struct ModelInfo {
    explicit ModelInfo(udf::core::ByteRegionOpener opener) : loader(std::move(opener)) {}

    udf::core::HfModelLoader loader;
    udf::core::GgufModelLoader gguf;
    MappedGgufSet gguf_set;
    bool is_gguf = false;
    udf::core::ModelConfig total_cfg{};
    udf::core::StageContract base{};
    std::uint64_t bytes_per_layer = 1;
    std::uint64_t vocab_bytes = 0;
    std::uint32_t total_layers = 0;
};

/// Opens the checkpoint, derives the stage contract and the per-layer footprint.
bool open_model(const PpOptions& o, ModelInfo& mi, std::string& err);

udf::core::PlacementPolicy placement_policy(const PpOptions& o);
std::string planned_backend(const PpOptions& o);

udf::core::PpNodeProfile build_local_profile(const PpOptions& o, const ModelInfo& mi,
                                             const std::string& backend,
                                             const std::string& node_id,
                                             const std::string& profile_path);

struct SplitPlan {
    std::uint32_t split = 0;
    udf::core::PpPlanCosts costs{};
};

bool decide_split(const ModelInfo& mi, const udf::core::PpNodeProfile& head,
                  const udf::core::PpNodeProfile& tail, const udf::core::PpLinkProfile& link,
                  udf::core::PlacementPolicy policy, std::int32_t requested, SplitPlan& out,
                  std::string& err);

struct StageRuntime {
    std::unique_ptr<udf::backends::IExecutionSession> session;
    udf::core::MvpEngine engine;
    udf::core::StageContract contract{};
    udf::core::ModelConfig cfg{};
    std::string backend_name;
    bool supports_int8 = false;
};

std::unique_ptr<udf::backends::IExecutionSession> create_session(const PpOptions& o,
                                                                 const std::string& profile_path,
                                                                 std::string& backend);

bool load_stage(const PpOptions& o, ModelInfo& mi, std::uint32_t split,
                udf::core::StageRole role, StageRuntime& rt, std::string& err);

struct Received {
    udf::core::WeftFrameHeader header{};
    std::vector<std::uint8_t> bytes;
    const std::uint8_t* payload = nullptr;
    double open_ms = 0.0;
};

bool send_message(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk,
                  udf::core::FrameType type, std::uint32_t epoch, std::uint32_t seq,
                  const udf::core::WeftFrameHeader& base, const void* payload,
                  std::uint32_t bytes);
bool send_fin(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, std::uint32_t seq);
bool recv_checked(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, Received& out,
                  std::uint32_t timeout_ms, std::string& err);
udf::core::PpSignal signal_from_io(udf::pal::IoStatus status);

/// head hello -> tail hello -> head ack; both sides recompute the cut and reject a
/// disagreement before a single weight is loaded.
bool handshake_head(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, ModelInfo& mi,
                    const udf::core::PpNodeProfile& self,
                    const udf::core::PpLinkProfile& link, udf::core::PlacementPolicy policy,
                    std::int32_t requested, SplitPlan& plan, udf::core::PpNodeProfile& peer,
                    std::string& err);
bool handshake_tail(udf::pal::IAsyncTransport& t, const udf::core::Psk& psk, ModelInfo& mi,
                    const udf::core::PpNodeProfile& self, SplitPlan& plan,
                    udf::core::PpNodeProfile& head, udf::core::PpLinkProfile& link,
                    std::string& err);

/// Full-model footprint for the post-fault capacity decision.
struct CapacityEstimate {
    std::uint64_t weights = 0;
    std::uint64_t kv = 0;
    std::uint64_t scratch = 0;
    std::uint64_t total = 0;
};

bool estimate_full_model(const PpOptions& o, CapacityEstimate& est);

/// Splits "host:port" into its two halves; false when the shape is wrong.
bool split_peer(const std::string& peer, std::string& host, std::uint16_t& port);

double ms_since_now(const std::chrono::steady_clock::time_point& t0);
double percentile(std::vector<double> v, double p);
double mean(const std::vector<double>& v);

}  // namespace weft::pp
