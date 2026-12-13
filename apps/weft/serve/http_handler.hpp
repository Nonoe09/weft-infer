#pragma once

// HTTP request handler for `weft serve`: route dispatch, SSE streaming and completion
// finalisation. Header-only on purpose so the class and its small helpers stay together;
// protocol parsing lives in protocol_openai.cpp and the wire framing in http_wire.cpp.

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "serve/http_wire.hpp"
#include "serve/json_util.hpp"
#include "serve/protocol_openai.hpp"
#include "serve/serve_types.hpp"
#include "serve/sse_codec.hpp"
#include "serve_system_api.hpp"
#include "udf/core/chat_template.hpp"
#include "udf/core/model_advisor.hpp"
#include "udf/core/scheduler.hpp"
#include "udf/pal/http_server.hpp"

namespace weft {

class WeftServeHandler final : public udf::pal::IHttpServerHandler {
public:
    static constexpr std::size_t kPayloadSlots = 256;

    WeftServeHandler(const std::string& model_id,
                     const udf::core::BpeTokenizer& tokenizer,
                     udf::core::ChatTemplateKind chat_kind,
                     std::string profile_json,
                     udf::pal::IHttpServer* server,
                     HealthSnapshot& health,
                     udf::core::SpscRingBuffer<ServeInboundCmd, 256>& req_ring,
                     udf::core::SpscRingBuffer<ServeOutboundEv, 1024>& ev_ring,
                     std::vector<InboundPayloadSlot>& payload_pool,
                     std::mutex& engine_wake_mu,
                     std::condition_variable& engine_wake_cv)
        : model_id_(model_id),
          chat_kind_(chat_kind),
          profile_json_(std::move(profile_json)),
          tokenizer_(tokenizer),
          server_(server),
          health_(health),
          req_ring_(req_ring),
          ev_ring_(ev_ring),
          payload_pool_(payload_pool),
          engine_wake_mu_(engine_wake_mu),
          engine_wake_cv_(engine_wake_cv) {}

    void on_http_request(const udf::pal::HttpRequest& req) override {
        const std::string_view path =
            std::string_view(req.target).substr(0, req.target.find('?'));

        if (req.method == "GET" && path == "/health") {
            const std::string body = build_health_json(snapshot_telemetry());
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(200, "OK", body, req.keep_alive),
                !req.keep_alive);
            return;
        }

        if (req.method == "GET" && path == "/v1/system/telemetry") {
            const std::string body = build_telemetry_json(snapshot_telemetry());
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(200, "OK", body, req.keep_alive),
                !req.keep_alive);
            return;
        }

        // The dashboard ships inside the binary: a headless server needs no asset
        // directory and no network.
        if (req.method == "GET" && (path == "/" || path == "/index.html")) {
            std::string page = make_http_response(200, "OK", kHtmlContentType,
                                                  std::string_view(ui_index_html(),
                                                                   ui_index_html_size()),
                                                  req.keep_alive);
            server_->send_response_bytes(req.conn_id, page, !req.keep_alive);
            return;
        }

        if (req.method == "GET" && path == "/v1/models") {
            const std::string body =
                "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_id_) +
                "\",\"object\":\"model\",\"owned_by\":\"weft\"}]}";
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(200, "OK", body, req.keep_alive),
                !req.keep_alive);
            return;
        }

        if (req.method == "GET" && path == "/v1/system/recommend") {
            const auto hw = udf::core::advisor_hardware_from_profile_json(profile_json_);
            const auto report = udf::core::advise(hw);
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(200, "OK",
                                        udf::core::advisor_report_to_json(report, false),
                                        req.keep_alive),
                !req.keep_alive);
            return;
        }

        const bool is_chat = (req.method == "POST" && path == "/v1/chat/completions");
        const bool is_cmpl = (req.method == "POST" && path == "/v1/completions");
        if (!is_chat && !is_cmpl) {
            const std::string err = "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}";
            server_->send_response_bytes(
                req.conn_id, make_http_json_response(404, "Not Found", err, req.keep_alive),
                !req.keep_alive);
            return;
        }

        ParsedOpenAiRequest parsed;
        if (!parse_openai_request(req.body, is_chat, chat_kind_, parsed)) {
            const std::string err =
                "{\"error\":{\"message\":\"" + json_escape(parsed.error_msg) +
                "\",\"type\":\"invalid_request_error\"}}";
            server_->send_response_bytes(
                req.conn_id, make_http_json_response(400, "Bad Request", err, req.keep_alive),
                !req.keep_alive);
            return;
        }

        auto enc = tokenizer_.encode(parsed.prompt_text, true);
        if (!enc.ok() || enc.value().empty()) {
            const std::string err =
                "{\"error\":{\"message\":\"Failed to tokenize prompt\",\"type\":\"invalid_request_error\"}}";
            server_->send_response_bytes(
                req.conn_id, make_http_json_response(400, "Bad Request", err, req.keep_alive),
                !req.keep_alive);
            return;
        }

        std::int32_t free_pool = -1;
        for (std::size_t i = 0; i < payload_pool_.size(); ++i) {
            if (!payload_pool_[i].in_use.load(std::memory_order_acquire)) {
                free_pool = static_cast<std::int32_t>(i);
                break;
            }
        }
        if (free_pool < 0) {
            const std::string err =
                "{\"error\":{\"message\":\"Server queue full\",\"type\":\"rate_limit_error\"}}";
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(429, "Too Many Requests", err, req.keep_alive),
                !req.keep_alive);
            return;
        }

        const std::uint64_t rid = next_req_id_++;
        auto& slot = payload_pool_[static_cast<std::size_t>(free_pool)];
        slot.spec.request_id = rid;
        slot.spec.prompt_tokens = std::move(enc.value());
        slot.spec.max_new_tokens = parsed.max_tokens;
        slot.spec.sampling.temperature = parsed.temperature;
        slot.spec.sampling.top_k = parsed.top_k;
        slot.spec.sampling.top_p = parsed.top_p;
        slot.spec.sampling.repetition_penalty = parsed.rep_penalty;
        slot.spec.sampling.seed = parsed.seed;
        slot.spec.sampling.vocab_limit = static_cast<std::uint32_t>(tokenizer_.vocab_id_limit());
        slot.spec.stop_token_ids.clear();
        slot.in_use.store(true, std::memory_order_release);

        ServeInboundCmd cmd{
            InboundCmdKind::Enqueue, static_cast<std::uint32_t>(free_pool), rid};
        if (!req_ring_.try_push(cmd)) {
            slot.in_use.store(false, std::memory_order_release);
            const std::string err =
                "{\"error\":{\"message\":\"Engine ring full\",\"type\":\"server_error\"}}";
            server_->send_response_bytes(
                req.conn_id,
                make_http_json_response(503, "Service Unavailable", err, req.keep_alive),
                !req.keep_alive);
            return;
        }

        ActiveHttpConnRequest active;
        active.request_id = rid;
        active.conn_id = req.conn_id;
        active.is_chat = is_chat;
        active.stream = parsed.stream;
        active.keep_alive = req.keep_alive;
        active.created_ts = static_cast<std::uint64_t>(std::time(nullptr));
        active.stop_strings = std::move(parsed.stop_strings);
        for (const auto& st : active.stop_strings) {
            active.max_stop_len = std::max(active.max_stop_len, st.size());
        }
        active.decoder = udf::core::BpeTokenizer::StreamingDecoder(&tokenizer_, true);
        active_reqs_[rid] = std::move(active);
        active_reqs_[rid].started_ms = now_ms();
        conn_to_req_[req.conn_id] = rid;

        if (parsed.stream) {
            server_->send_response_bytes(req.conn_id, make_http_sse_headers(req.keep_alive), false);
            if (is_chat) {
                emit_sse_delta(active_reqs_[rid], "", /*role=*/true, nullptr);
            }
        }

        {
            std::lock_guard<std::mutex> lk(engine_wake_mu_);
        }
        engine_wake_cv_.notify_one();
    }

    void on_connection_closed(std::uint64_t conn_id) override {
        auto it = conn_to_req_.find(conn_id);
        if (it == conn_to_req_.end()) {
            return;
        }
        const std::uint64_t rid = it->second;
        conn_to_req_.erase(it);
        auto rit = active_reqs_.find(rid);
        if (rit != active_reqs_.end()) {
            rit->second.aborted = true;
            active_reqs_.erase(rit);
        }
        ServeInboundCmd cmd{InboundCmdKind::Abort, 0U, rid};
        (void)req_ring_.try_push(cmd);
        engine_wake_cv_.notify_one();
    }

    void on_reactor_tick() override {
        ServeOutboundEv ev;
        while (ev_ring_.try_pop(ev)) {
            auto rit = active_reqs_.find(ev.request_id);
            if (rit == active_reqs_.end()) {
                continue;
            }
            auto& ar = rit->second;
            if (ev.kind == udf::core::StepEventKind::Token) {
                if (ar.first_token_ms <= 0.0) ar.first_token_ms = now_ms();
                ++ar.emitted;
                const std::string piece = ar.decoder.push_token(ev.token_id);
                handle_text_piece(ar, piece);
                if (ar.aborted) {
                    finalize_connection(rit, "stop", ev);
                }
            } else if (ev.kind == udf::core::StepEventKind::Finished) {
                const std::string tail = ar.decoder.flush();
                handle_text_piece(ar, tail);
                if (!ar.stop_pending.empty() && !ar.aborted) {
                    emit_output_fragment(ar, ar.stop_pending);
                    ar.stop_pending.clear();
                }
                const char* reason = (ev.stopped_by_eos || ar.aborted) ? "stop" : "length";
                record_request_perf(ar);
                finalize_connection(rit, reason, ev);
            } else if (ev.kind == udf::core::StepEventKind::Aborted) {
                conn_to_req_.erase(ar.conn_id);
                active_reqs_.erase(rit);
            } else if (ev.kind == udf::core::StepEventKind::Error) {
                if (!ar.stream) {
                    const std::string err =
                        "{\"error\":{\"message\":\"" + json_escape(ev.error_msg) +
                        "\",\"type\":\"server_error\"}}";
                    server_->send_response_bytes(
                        ar.conn_id,
                        make_http_json_response(500, "Internal Server Error", err, false), true);
                } else {
                    server_->send_response_bytes(ar.conn_id, wrap_http_chunk("data: [DONE]\n\n") + "0\r\n\r\n", true);
                }
                conn_to_req_.erase(ar.conn_id);
                active_reqs_.erase(rit);
            }
        }
    }

private:
    [[nodiscard]] SystemTelemetry snapshot_telemetry() const {
        SystemTelemetry t;
        {
            std::lock_guard<std::mutex> lk(health_.mu);
            t.backend = health_.backend;
            t.model = health_.model;
            t.chat_template = health_.chat_template;
            t.device_name = health_.device_name;
            t.device_kind = health_.device_kind;
            t.device_bw_gbps = health_.device_bw_gbps;
            t.active_step_mb = health_.active_step_mb;
            t.vram_used_mb = health_.vram_used_mb;
            t.vram_budget_mb = health_.vram_budget_mb;
            t.kv_blocks_free = health_.kv_blocks_free;
            t.kv_blocks_total = health_.kv_blocks_total;
            t.kv_tiering_active = health_.kv_tiering_active;
            t.kv_sparse_active = health_.kv_sparse_active;
            t.kv_disk_read_bytes = health_.kv_disk_read_bytes;
            t.kv_swaps_out = health_.kv_swaps_out;
            t.kv_swaps_in = health_.kv_swaps_in;
            t.radix_cached_blocks = health_.sched.radix.cached_blocks;
            t.radix_prefix_hits = health_.sched.radix.prefix_hits;
            t.radix_tokens_reused = health_.sched.radix.cached_tokens_reused;
            t.radix_evictions = health_.sched.radix.evictions;
            t.scheduler_steps = health_.sched.total_steps;
            t.decode_steps = health_.sched.total_decode_steps;
            t.spec_mean_accepted = health_.sched.mean_accepted;
            t.spec_acceptance = health_.sched.acceptance;
            t.last_ttft_ms = health_.last_ttft_ms;
            t.last_tok_s = health_.last_tok_s;
            t.last_achieved_bw_gbps = health_.last_achieved_bw_gbps;
            t.last_eta_bw = health_.last_eta_bw;
            t.ram_bytes = health_.ram_bytes;
            t.usable_ram_bytes = health_.usable_ram_bytes;
        }
        return t;
    }

    // Records the completed request's latency and bandwidth efficiency so the
    // dashboard has live numbers without recomputing anything on the page.
    void record_request_perf(const ActiveHttpConnRequest& ar) {
        const double now = now_ms();
        if (ar.started_ms <= 0.0) return;
        std::lock_guard<std::mutex> lk(health_.mu);
        if (ar.first_token_ms > 0.0) health_.last_ttft_ms = ar.first_token_ms - ar.started_ms;
        const double decode_ms = now - (ar.first_token_ms > 0.0 ? ar.first_token_ms : ar.started_ms);
        if (ar.emitted > 0U && decode_ms > 1.0) {
            const double tps = static_cast<double>(ar.emitted) * 1000.0 / decode_ms;
            health_.last_tok_s = tps;
            // Per-token weight traffic approximates the achieved device bandwidth.
            const double step_gb = health_.active_step_mb / 1024.0;
            health_.last_achieved_bw_gbps = tps * step_gb;
            health_.last_eta_bw = health_.device_bw_gbps > 0.0
                                      ? std::min(1.0, health_.last_achieved_bw_gbps /
                                                          health_.device_bw_gbps)
                                      : 0.0;
        }
    }

    void emit_sse_delta(const ActiveHttpConnRequest& ar,
                        std::string_view text,
                        bool include_role,
                        const char* finish_reason) {
        std::ostringstream oss;
        oss << "data: {\"id\":\"weft-" << ar.request_id
            << "\",\"object\":\"" << (ar.is_chat ? "chat.completion.chunk" : "text_completion")
            << "\",\"created\":" << ar.created_ts
            << ",\"model\":\"" << json_escape(model_id_)
            << "\",\"choices\":[{\"index\":0,";
        if (ar.is_chat) {
            oss << "\"delta\":{";
            bool any = false;
            if (include_role) {
                oss << "\"role\":\"assistant\"";
                any = true;
            }
            if (!text.empty()) {
                if (any) oss << ",";
                oss << "\"content\":\"" << json_escape(text) << "\"";
            }
            oss << "}";
        } else {
            oss << "\"text\":\"" << json_escape(text) << "\"";
        }
        oss << ",\"finish_reason\":";
        if (finish_reason) {
            oss << "\"" << finish_reason << "\"";
        } else {
            oss << "null";
        }
        oss << "}]}\n\n";
        server_->send_response_bytes(ar.conn_id, wrap_http_chunk(oss.str()), false);
    }

    void emit_output_fragment(ActiveHttpConnRequest& ar, std::string_view frag) {
        if (frag.empty()) {
            return;
        }
        if (ar.stream) {
            emit_sse_delta(ar, frag, false, nullptr);
        } else {
            ar.full_text.append(frag);
        }
    }

    void handle_text_piece(ActiveHttpConnRequest& ar, const std::string& piece) {
        if (piece.empty() || ar.aborted) {
            return;
        }
        if (ar.stop_strings.empty()) {
            emit_output_fragment(ar, piece);
            return;
        }
        ar.stop_pending.append(piece);
        std::size_t best_pos = std::string::npos;
        for (const auto& s : ar.stop_strings) {
            const std::size_t pos = ar.stop_pending.find(s);
            if (pos != std::string::npos && pos < best_pos) {
                best_pos = pos;
            }
        }
        if (best_pos != std::string::npos) {
            emit_output_fragment(ar, std::string_view(ar.stop_pending.data(), best_pos));
            ar.stop_pending.clear();
            ar.aborted = true;
            ServeInboundCmd abort_cmd{InboundCmdKind::Abort, 0U, ar.request_id};
            (void)req_ring_.try_push(abort_cmd);
            engine_wake_cv_.notify_one();
            return;
        }
        const std::size_t hold = (ar.max_stop_len > 0) ? (ar.max_stop_len - 1U) : 0U;
        if (ar.stop_pending.size() > hold) {
            std::size_t safe = ar.stop_pending.size() - hold;
            // Do not split a multi-byte UTF-8 sequence when holding tail bytes.
            while (safe > 0 && (static_cast<unsigned char>(ar.stop_pending[safe]) & 0xC0U) == 0x80U) {
                --safe;
            }
            if (safe > 0) {
                emit_output_fragment(ar, std::string_view(ar.stop_pending.data(), safe));
                ar.stop_pending.erase(0, safe);
            }
        }
    }

    void finalize_connection(std::unordered_map<std::uint64_t, ActiveHttpConnRequest>::iterator rit,
                             const char* finish_reason,
                             const ServeOutboundEv& ev) {
        auto& ar = rit->second;
        if (ar.stream) {
            emit_sse_delta(ar, "", false, finish_reason);
            const std::string tail = wrap_http_chunk("data: [DONE]\n\n") + "0\r\n\r\n";
            server_->send_response_bytes(ar.conn_id, tail, !ar.keep_alive);
        } else {
            std::ostringstream oss;
            oss << "{\"id\":\"weft-" << ar.request_id
                << "\",\"object\":\"" << (ar.is_chat ? "chat.completion" : "text_completion")
                << "\",\"created\":" << ar.created_ts
                << ",\"model\":\"" << json_escape(model_id_)
                << "\",\"choices\":[{\"index\":0,";
            if (ar.is_chat) {
                oss << "\"message\":{\"role\":\"assistant\",\"content\":\""
                    << json_escape(ar.full_text) << "\"}";
            } else {
                oss << "\"text\":\"" << json_escape(ar.full_text) << "\"";
            }
            oss << ",\"finish_reason\":\"" << finish_reason << "\"}],"
                << "\"usage\":{\"prompt_tokens\":" << ev.prompt_tokens
                << ",\"completion_tokens\":" << ev.generated_tokens
                << ",\"cached_tokens\":" << ev.prefix_cached_tokens
                << ",\"total_tokens\":" << (ev.prompt_tokens + ev.generated_tokens) << "}}";
            server_->send_response_bytes(
                ar.conn_id,
                make_http_json_response(200, "OK", oss.str(), ar.keep_alive),
                !ar.keep_alive);
        }
        conn_to_req_.erase(ar.conn_id);
        active_reqs_.erase(rit);
    }

    std::string model_id_;
    udf::core::ChatTemplateKind chat_kind_ = udf::core::ChatTemplateKind::ChatML;
    std::string profile_json_;
    const udf::core::BpeTokenizer& tokenizer_;
    udf::pal::IHttpServer* server_ = nullptr;
    HealthSnapshot& health_;
    udf::core::SpscRingBuffer<ServeInboundCmd, 256>& req_ring_;
    udf::core::SpscRingBuffer<ServeOutboundEv, 1024>& ev_ring_;
    std::vector<InboundPayloadSlot>& payload_pool_;
    std::mutex& engine_wake_mu_;
    std::condition_variable& engine_wake_cv_;

    std::uint64_t next_req_id_ = 1;
    std::unordered_map<std::uint64_t, ActiveHttpConnRequest> active_reqs_;
    std::unordered_map<std::uint64_t, std::uint64_t> conn_to_req_;
};

}  // namespace weft
