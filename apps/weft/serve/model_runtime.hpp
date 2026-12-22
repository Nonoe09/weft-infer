#pragma once

// One loaded model: execution session, engine, scheduler, tokenizer and the engine
// thread that drives them. A runtime is reference counted so an in-flight request can
// keep its model alive while the supervisor swaps in another one; the engine thread is
// joined by the destructor, which is what makes hot swap RAII-safe.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gguf_split_support.hpp"
#include "serve/context_window.hpp"
#include "serve/serve_options.hpp"
#include "serve/serve_types.hpp"
#include "speculative_support.hpp"
#include "udf/core/chat_template.hpp"
#include "udf/core/fidelity.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/core/tokenizer.hpp"
#include "udf/core/vision.hpp"

namespace udf::backends {
class IExecutionSession;
}
namespace udf::core {
class MvpEngine;
class IByteRegion;
struct VisionModel;
class IVisionRuntime;
struct ImageGrid;
}
namespace udf::pal {
class IHttpServer;
}

namespace weft {

class LoadedModelRuntime {
public:
    LoadedModelRuntime();
    ~LoadedModelRuntime();
    LoadedModelRuntime(const LoadedModelRuntime&) = delete;
    LoadedModelRuntime& operator=(const LoadedModelRuntime&) = delete;

    /// Loads `model_dir` and starts the engine thread. Returns nullptr with `err` set.
    using StageCallback = std::function<void(std::string_view)>;
    using ProgressCallback = std::function<void(std::string_view, int)>;

    static std::shared_ptr<LoadedModelRuntime> create(const ServeCliOptions& opts,
                                                      std::string model_dir,
                                                      udf::pal::IHttpServer* server,
                                                      std::string& err,
                                                      const StageCallback& stage = {},
                                                      const ProgressCallback& progress = {});

    // ---- queue surface (HTTP thread -> engine thread) ----
    [[nodiscard]] std::int32_t acquire_payload_slot();
    void release_payload_slot(std::size_t slot);
    [[nodiscard]] InboundPayloadSlot& payload(std::size_t slot);
    [[nodiscard]] bool push_enqueue(std::uint64_t rid, std::uint32_t slot);
    void push_abort(std::uint64_t rid);
    void push_tool_hint(std::uint64_t rid, std::uint32_t hint);
    void wake_engine();
    [[nodiscard]] bool pop_event(ServeOutboundEv& ev);

    // ---- request bookkeeping for drain ----
    void register_request(std::uint64_t rid);
    void unregister_request(std::uint64_t rid);
    /// Rejects new work and aborts everything in flight; the engine emits Aborted.
    void drain();
    [[nodiscard]] bool draining() const { return draining_.load(std::memory_order_acquire); }

    // ---- identity / config (immutable after create) ----
    [[nodiscard]] const std::string& model_id() const { return model_id_; }
    [[nodiscard]] const std::string& model_dir() const { return model_dir_; }
    [[nodiscard]] const std::string& profile_json() const { return profile_json_; }
    [[nodiscard]] udf::core::ChatTemplateKind chat_kind() const { return chat_kind_; }
    [[nodiscard]] bool has_thinking() const noexcept { return thinking_model_; }
    /// Load-time default overrides for thinking (off -> false, on -> true, auto -> nullopt).
    [[nodiscard]] std::optional<bool> default_enable_thinking() const {
        return default_enable_thinking_;
    }
    [[nodiscard]] bool thinking_default_enabled() const noexcept {
        return thinking_model_ &&
               !(default_enable_thinking_.has_value() && !default_enable_thinking_.value());
    }
    [[nodiscard]] const udf::core::BpeTokenizer& tokenizer() const { return *tokenizer_; }
    [[nodiscard]] const udf::core::FidelityState& fidelity() const { return fidelity_; }
    [[nodiscard]] HealthSnapshot& health() { return health_; }
    /// Context window actually in effect (auto-selected unless the caller pinned one).
    [[nodiscard]] const ContextWindowPlan& context() const { return context_; }
    [[nodiscard]] bool has_vision() const noexcept {
        return vision_model_ != nullptr && vision_runtime_ != nullptr;
    }
    [[nodiscard]] std::uint32_t vision_out_hidden() const noexcept;
    [[nodiscard]] std::uint32_t vision_spatial_merge() const noexcept;
    /// Decodes a data:image/... URL, runs the vision tower and returns merged
    /// features [merged_tokens, vision_out_hidden()] plus grid and pixel hash.
    [[nodiscard]] udf::core::Status encode_image_data_url(
        const std::string& data_url, std::vector<float>& features, udf::core::ImageGrid& grid,
        std::uint64_t& hash, double& encode_ms);

private:
    void start_engine(udf::pal::IHttpServer* server);

    std::uint32_t engine_max_seqs_ = 1;

    std::string model_id_;
    std::string model_dir_;
    std::string profile_json_;
    udf::core::ChatTemplateKind chat_kind_ = udf::core::ChatTemplateKind::ChatML;
    bool thinking_model_ = false;
    std::optional<bool> default_enable_thinking_;
    udf::core::FidelityState fidelity_;

    std::unique_ptr<udf::core::BpeTokenizer> tokenizer_;
    MappedGgufSet gguf_set_;
    std::unique_ptr<udf::backends::IExecutionSession> session_;
    std::unique_ptr<udf::core::MvpEngine> engine_;
    std::unique_ptr<udf::core::ContinuousScheduler> scheduler_;
    std::unique_ptr<DraftRuntime> draft_;
    std::unique_ptr<udf::core::IByteRegion> mmproj_region_;
    std::unique_ptr<udf::core::VisionModel> vision_model_;
    std::unique_ptr<udf::core::IVisionRuntime> vision_runtime_;
    std::string mmproj_path_;
    std::string vision_backend_;
    std::mutex vision_mu_;
    struct VisionCacheEntry {
        std::vector<float> features;
        udf::core::ImageGrid grid{};
        std::uint64_t hash = 0;
        std::uint64_t stamp = 0;
    };
    std::unordered_map<std::uint64_t, VisionCacheEntry> vision_cache_;
    std::size_t vision_cache_bytes_ = 0;
    std::uint64_t vision_cache_clock_ = 0;

    HealthSnapshot health_;
    ContextWindowPlan context_;
    udf::core::SpscRingBuffer<ServeInboundCmd, 256> req_ring_;
    udf::core::SpscRingBuffer<ServeOutboundEv, 1024> ev_ring_;
    std::vector<InboundPayloadSlot> payload_pool_;
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    std::atomic<bool> stop_engine_{false};
    std::atomic<bool> draining_{false};
    std::thread engine_thread_;

    std::mutex live_mu_;
    std::unordered_set<std::uint64_t> live_requests_;
};

}  // namespace weft
