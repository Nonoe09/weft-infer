#include "serve/http_handler.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <vector>

#include "serve/api_download.hpp"
#include "serve/calibration.hpp"
#include "udf/core/vision.hpp"

namespace weft {

namespace {

/// Names the request declared; the salvage stage promotes nothing outside this list.
std::int32_t synthetic_image_token(std::uint64_t hash, std::size_t image_idx, std::size_t k) {
    std::uint64_t x = hash ^ (static_cast<std::uint64_t>(image_idx) << 32U) ^
                      (static_cast<std::uint64_t>(k + 1U) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 33U;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33U;
    x *= 0xC4CEB9FE1A85EC53ULL;
    x ^= x >> 33U;
    return static_cast<std::int32_t>(1000000ULL + (x % 1500000000ULL));
}

std::vector<std::string> tool_whitelist(const ParsedOpenAiRequest& parsed) {
    std::vector<std::string> names;
    names.reserve(parsed.tools.size());
    for (const auto& def : parsed.tools) {
        if (!def.name.empty()) names.push_back(def.name);
    }
    return names;
}

std::string first_schema_property(std::string_view schema) {
    const auto pos = schema.find("\"properties\"");
    if (pos == std::string_view::npos) return {};
    auto p = schema.find('{', pos);
    if (p == std::string_view::npos) return {};
    ++p;
    while (p < schema.size() && (schema[p] == ' ' || schema[p] == '\n' || schema[p] == '\t' ||
                                 schema[p] == '\r' || schema[p] == ',')) {
        ++p;
    }
    if (p >= schema.size() || schema[p] != '"') return {};
    ++p;
    std::string key;
    while (p < schema.size() && schema[p] != '"') {
        if (schema[p] == '\\' && p + 1 < schema.size()) {
            ++p;
            key.push_back(schema[p++]);
        } else {
            key.push_back(schema[p++]);
        }
    }
    return key;
}

std::vector<udf::core::DeterministicDraftRule> build_tool_draft_rules(
    const udf::core::BpeTokenizer& tok, const std::vector<ParsedToolDef>& tools) {
    std::vector<udf::core::DeterministicDraftRule> rules;
    if (tools.empty()) return rules;
    auto enc = [&](const std::string& text) -> std::vector<std::int32_t> {
        auto r = tok.encode(text, true);
        return r.ok() ? std::move(r.value()) : std::vector<std::int32_t>{};
    };
    auto add = [&](const std::string& trigger, const std::string& draft) {
        auto t = enc(trigger);
        auto d = enc(draft);
        if (t.empty() || d.empty()) return;
        udf::core::DeterministicDraftRule rule;
        rule.trigger = std::move(t);
        rule.draft = std::move(d);
        rules.push_back(std::move(rule));
    };
    add("<tool_call>\n", "{\"name\": \"");
    add("<tool_call>", "\n{\"name\": \"");
    for (const auto& def : tools) {
        if (def.name.empty()) continue;
        add("<tool_call>\n{\"name\": \"" + def.name + "\"", ", \"arguments\": {");
        add("<tool_call>\n{\"name\":\"" + def.name + "\"", ",\"arguments\":{");
        const std::string key = first_schema_property(def.input_schema);
        if (!key.empty()) {
            add("<tool_call>\n{\"name\": \"" + def.name + "\", \"arguments\": {",
                "\"" + key + "\": ");
            add("<tool_call>\n{\"name\":\"" + def.name + "\",\"arguments\":{",
                "\"" + key + "\":");
        }
    }
    return rules;
}

}  // namespace

namespace {

const char* priority_name(udf::core::RequestPriority p) {
    switch (p) {
        case udf::core::RequestPriority::Interactive: return "interactive";
        case udf::core::RequestPriority::Background: return "background";
        case udf::core::RequestPriority::Agent: break;
    }
    return "agent";
}

}  // namespace

WeftServeHandler::WeftServeHandler(ModelSupervisor& supervisor, udf::pal::IHttpServer* server,
                                   std::string api_key)
    : supervisor_(supervisor), server_(server), api_key_(std::move(api_key)) {
    models_dir_ = supervisor_.models_root();
    if (models_dir_.empty()) {
        std::error_code ec;
        const auto cwd = std::filesystem::current_path(ec);
        if (!ec) models_dir_ = cwd.string();
    }
    downloader_ = std::make_unique<ModelDownloader>(models_dir_);
}

WeftServeHandler::~WeftServeHandler() { shutdown(); }

void WeftServeHandler::shutdown() {
    if (downloader_) downloader_->shutdown();
}

void WeftServeHandler::send_json(std::uint64_t conn_id, int code, std::string_view status_text,
                                 const std::string& body, bool keep_alive) {
    server_->send_response_bytes(conn_id,
                                 make_http_json_response(code, status_text, body, keep_alive),
                                 !keep_alive);
}

void WeftServeHandler::send_error(std::uint64_t conn_id, int code, std::string_view status_text,
                                  std::string_view message, const char* type, bool keep_alive) {
    send_json(conn_id, code, status_text, error_json(message, type), keep_alive);
}

bool WeftServeHandler::reject_context_overflow(const udf::pal::HttpRequest& req,
                                               std::size_t prompt_tokens,
                                               std::uint32_t limit) {
    if (limit == 0 || prompt_tokens + 1U <= limit) return false;
    std::string body = "{\"error\":{\"message\":\"prompt has ";
    body += std::to_string(prompt_tokens);
    body += " tokens but the served context window is ";
    body += std::to_string(limit);
    body += " (prompt + 1 generated token must fit); raise max_seq_len or shorten the "
            "prompt\",\"type\":\"invalid_request_error\",\"code\":"
            "\"context_length_exceeded\",\"param\":\"messages\",\"prompt_tokens\":";
    body += std::to_string(prompt_tokens);
    body += ",\"context_length\":";
    body += std::to_string(limit);
    body += "}}";
    send_json(req.conn_id, 400, "Bad Request", body, req.keep_alive);
    return true;
}

namespace {

bool constant_time_equal(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
}

}  // namespace

bool WeftServeHandler::authorized(const udf::pal::HttpRequest& req) const {
    if (api_key_.empty()) return true;
    const std::string_view bearer = req.header("authorization");
    if (bearer.size() > 7 && bearer.substr(0, 7) == "Bearer ") {
        if (constant_time_equal(bearer.substr(7), api_key_)) return true;
    }
    return constant_time_equal(req.header("x-api-key"), api_key_);
}

void WeftServeHandler::handle_preflight(const udf::pal::HttpRequest& req) {
    server_->send_response_bytes(
        req.conn_id,
        "HTTP/1.1 204 No Content\r\n" + std::string(kCorsHeaders) +
            "Content-Length: 0\r\nConnection: " +
            std::string(req.keep_alive ? "keep-alive" : "close") + "\r\n\r\n",
        !req.keep_alive);
}

void WeftServeHandler::on_http_request(const udf::pal::HttpRequest& req) {
    const std::string_view path =
        std::string_view(req.target).substr(0, req.target.find('?'));

    if (req.method == "OPTIONS") {
        handle_preflight(req);
        return;
    }

    // `/` and `/health` stay public: the console page itself cannot carry a header, and a
    // probe must work before credentials are configured.
    const bool protected_path = path.rfind("/v1/", 0) == 0;
    if (protected_path && !authorized(req)) {
        send_error(req.conn_id, 401, "Unauthorized", "Missing or invalid API key",
                   "authentication_error", req.keep_alive);
        return;
    }

    if (req.method == "GET" && (path == "/" || path == "/index.html")) {
        server_->send_response_bytes(
            req.conn_id,
            build_ui_html_response(req.header("accept-encoding"), req.keep_alive),
            !req.keep_alive);
        return;
    }

    if (req.method == "GET" && path == "/health") {
        send_json(req.conn_id, 200, "OK", build_health_json(snapshot_telemetry()),
                  req.keep_alive);
        return;
    }

    if (req.method == "GET" && path == "/v1/system/telemetry") {
        send_json(req.conn_id, 200, "OK", build_telemetry_json(snapshot_telemetry()),
                  req.keep_alive);
        return;
    }

    if (req.method == "GET" && path == "/v1/models") {
        std::uint32_t context_length = 0;
        std::uint32_t max_model_len = 0;
        bool vision = false;
        bool thinking = false;
        const std::string loaded_id = supervisor_.current_model_id();
        if (auto rt = supervisor_.current()) {
            context_length = rt->context().max_seq_len;
            max_model_len = rt->context().model_max_context;
            vision = rt->has_vision();
            thinking = rt->has_thinking();
        }
        std::string out = "{\"object\":\"list\",\"models_dir\":\"" +
                          json_escape(models_dir_) + "\",\"disk_free_bytes\":" +
                          std::to_string(downloader_ ? downloader_->disk_free_bytes() : 0) +
                          ",\"data\":[";
        bool first = true;
        if (!loaded_id.empty()) {
            out += "{\"id\":\"" + json_escape(loaded_id) +
                   "\",\"object\":\"model\",\"owned_by\":\"weft\",\"context_length\":" +
                   std::to_string(context_length) + ",\"max_model_len\":" +
                   std::to_string(max_model_len) + ",\"vision\":" +
                   (vision ? "true" : "false") + ",\"thinking\":" +
                   (thinking ? "true" : "false") + "}";
            first = false;
        }
        for (const auto& ref : list_local_model_refs(supervisor_)) {
            if (ref.id == loaded_id) continue;
            if (!first) out += ',';
            first = false;
            out += "{\"id\":\"" + json_escape(ref.id) +
                   "\",\"object\":\"model\",\"owned_by\":\"weft\",\"path\":\"" +
                   json_escape(ref.path) + "\",\"vision\":" +
                   (ref.mmproj.empty() ? "false" : "true") + ",\"downloaded\":true}";
        }
        out += "]}";
        send_json(req.conn_id, 200, "OK", out, req.keep_alive);
        return;
    }

    if (req.method == "GET" && path == "/v1/system/hardware") {
        const auto hw = advisor_hardware_for(supervisor_);
        const std::uint64_t usable_ram = (hw.ram_bytes / 10U) * 8U;
        send_json(req.conn_id, 200, "OK", build_hardware_json(hw, usable_ram), req.keep_alive);
        return;
    }

    if (req.method == "GET" &&
        (path == "/v1/system/recommend" || path == "/v1/models/advisor" ||
         path == "/v1/advisor")) {
        auto hw = advisor_hardware_for(supervisor_);
        // Optional `?vram_budget_mib=N` lets the dashboard/API preview a tighter budget
        // (e.g. 12288 for a 12 GB workstation) against the same live hardware profile.
        const std::string_view query =
            req.target.size() > path.size() ? std::string_view(req.target).substr(path.size()) : "";
        const std::string_view key = "vram_budget_mib=";
        if (const auto qp = query.find(key); qp != std::string_view::npos) {
            const char* begin = query.data() + qp + key.size();
            char* end = nullptr;
            const unsigned long long mib = std::strtoull(begin, &end, 10);
            if (end != begin && mib > 0ULL) {
                hw.device_budget_bytes = static_cast<std::uint64_t>(mib) * 1024ULL * 1024ULL;
            }
        }
        const auto report = udf::core::advise(hw);
        send_json(req.conn_id, 200, "OK", udf::core::advisor_report_to_json(report, false),
                  req.keep_alive);
        return;
    }

    if (req.method == "POST" && path == "/v1/tokenize") {
        handle_tokenize(req);
        return;
    }

    if (downloader_) {
        if (const auto dl = handle_download_request(req, *downloader_); dl.handled) {
            send_json(req.conn_id, dl.code, dl.status_text, dl.body, req.keep_alive);
            return;
        }
    }

    if (const auto cluster = handle_cluster_request(req, supervisor_); cluster.handled) {
        send_json(req.conn_id, cluster.code, cluster.status_text, cluster.body, req.keep_alive);
        return;
    }

    if (const auto control = handle_control_request(req, supervisor_); control.handled) {
        send_json(req.conn_id, control.code, control.status_text, control.body, req.keep_alive);
        return;
    }

    handle_inference(req, path);
}

void WeftServeHandler::handle_inference(const udf::pal::HttpRequest& req,
                                        std::string_view path) {
    if (req.method != "POST") {
        send_error(req.conn_id, 404, "Not Found", "Not found", "not_found", req.keep_alive);
        return;
    }

    auto rt = supervisor_.current();
    auto cluster = supervisor_.cluster();
    const auto chat_kind = rt ? rt->chat_kind()
                              : (cluster ? cluster->chat_kind()
                                         : udf::core::ChatTemplateKind::ChatML);
    const bool thinking_model = rt && rt->has_thinking();
    const std::optional<bool> default_thinking =
        rt ? rt->default_enable_thinking() : std::nullopt;
    ServeProtocol proto = ServeProtocol::OpenAiChat;
    ParsedOpenAiRequest parsed;
    bool ok = false;

    if (path == "/v1/chat/completions") {
        proto = ServeProtocol::OpenAiChat;
        ok = parse_openai_request(req.body, true, chat_kind, parsed, thinking_model,
                                  default_thinking);
    } else if (path == "/v1/completions") {
        proto = ServeProtocol::OpenAiCompletion;
        ok = parse_openai_request(req.body, false, chat_kind, parsed, thinking_model,
                                  default_thinking);
    } else if (path == "/v1/messages") {
        proto = ServeProtocol::AnthropicMessages;
        ok = parse_anthropic_request(req.body, chat_kind, parsed, thinking_model,
                                     default_thinking);
    } else if (path == "/v1/responses") {
        proto = ServeProtocol::Responses;
        ok = parse_responses_request(req.body, chat_kind, parsed, thinking_model,
                                     default_thinking);
    } else {
        send_error(req.conn_id, 404, "Not Found", "Not found", "not_found", req.keep_alive);
        return;
    }

    if (!ok) {
        send_error(req.conn_id, 400, "Bad Request",
                   parsed.error_msg.empty() ? "Invalid request" : parsed.error_msg,
                   "invalid_request_error", req.keep_alive);
        return;
    }

    if (!rt && !cluster) {
        const ModelState state = supervisor_.state();
        const char* message = state == ModelState::Loading ? "model loading"
                              : state == ModelState::Failed
                                  ? "model failed to load; see /v1/system/telemetry"
                                  : "no model loaded; POST /v1/models/load first";
        send_error(req.conn_id, 503, "Service Unavailable", message, "service_unavailable",
                   req.keep_alive);
        return;
    }
    if (parsed.has_images) {
        if (cluster) {
            send_error(req.conn_id, 400, "Bad Request",
                       "Vision input is not supported in cluster mode",
                       "invalid_request_error", req.keep_alive);
            return;
        }
        if (!rt || !rt->has_vision()) {
            send_error(req.conn_id, 400, "Bad Request",
                       "Current model is a text-only model and does not support vision input. "
                       "Load a multimodal VLM model with a companion mmproj vision encoder "
                       "(for example Qwen2.5-VL) or wait for engine VLM support.",
                       "invalid_request_error", req.keep_alive);
            return;
        }
    }
    if (cluster) {
        submit_cluster(req, cluster, proto, parsed);
        return;
    }
    submit(req, rt, proto, parsed);
}

void WeftServeHandler::submit(const udf::pal::HttpRequest& req,
                              const std::shared_ptr<LoadedModelRuntime>& rt,
                              ServeProtocol proto, const ParsedOpenAiRequest& parsed) {
    auto enc = rt->tokenizer().encode(parsed.prompt_text, true);
    if (!enc.ok() || enc.value().empty()) {
        send_error(req.conn_id, 400, "Bad Request", "Failed to tokenize prompt",
                   "invalid_request_error", req.keep_alive);
        return;
    }
    std::vector<std::int32_t> prompt_tokens = std::move(enc.value());
    std::vector<std::int32_t> radix_tokens;
    std::vector<float> vision_features;
    std::uint32_t vision_dim = 0;
    std::vector<std::int32_t> vision_positions;
    std::vector<std::int32_t> mrope_t, mrope_h, mrope_w;
    std::int32_t mrope_delta = 0;

    if (parsed.has_images) {
        if (!rt->has_vision()) {
            send_error(req.conn_id, 400, "Bad Request",
                       "Current model is a text-only model and does not support vision input",
                       "invalid_request_error", req.keep_alive);
            return;
        }
        const std::int32_t image_pad = rt->tokenizer().token_id("<|image_pad|>");
        const std::int32_t vision_start = rt->tokenizer().token_id("<|vision_start|>");
        const std::int32_t vision_end = rt->tokenizer().token_id("<|vision_end|>");
        if (image_pad < 0 || vision_start < 0 || vision_end < 0) {
            send_error(req.conn_id, 400, "Bad Request",
                       "Tokenizer does not define Qwen2.5-VL vision special tokens",
                       "invalid_request_error", req.keep_alive);
            return;
        }
        std::size_t placeholders = 0;
        for (const auto tok : prompt_tokens) {
            if (tok == image_pad) ++placeholders;
        }
        if (placeholders != parsed.image_urls.size()) {
            send_error(req.conn_id, 400, "Bad Request",
                       "Image markers in the prompt do not match the number of images",
                       "invalid_request_error", req.keep_alive);
            return;
        }
        vision_dim = rt->vision_out_hidden();
        const std::uint32_t merge = rt->vision_spatial_merge();
        std::vector<udf::core::ImageGrid> grids;
        std::vector<std::int32_t> expanded;
        expanded.reserve(prompt_tokens.size() + 1024U);
        radix_tokens.reserve(prompt_tokens.size() + 1024U);
        std::size_t image_idx = 0;
        for (const auto tok : prompt_tokens) {
            if (tok != image_pad) {
                expanded.push_back(tok);
                radix_tokens.push_back(tok);
                continue;
            }
            if (image_idx >= parsed.image_urls.size()) {
                send_error(req.conn_id, 400, "Bad Request", "Too many image markers",
                           "invalid_request_error", req.keep_alive);
                return;
            }
            std::vector<float> feats;
            udf::core::ImageGrid grid{};
            std::uint64_t hash = 0;
            double encode_ms = 0.0;
            const auto st = rt->encode_image_data_url(parsed.image_urls[image_idx], feats, grid,
                                                      hash, encode_ms);
            if (!st.ok()) {
                send_error(req.conn_id, 400, "Bad Request",
                           "Failed to process image: " + st.message(),
                           "invalid_request_error", req.keep_alive);
                return;
            }
            const std::uint64_t n_llm =
                static_cast<std::uint64_t>(grid.t) * (grid.h / merge) * (grid.w / merge);
            if (n_llm == 0 || feats.size() != n_llm * vision_dim) {
                send_error(req.conn_id, 400, "Bad Request",
                           "Vision features do not match the image grid",
                           "invalid_request_error", req.keep_alive);
                return;
            }
            grids.push_back(grid);
            for (std::uint64_t k = 0; k < n_llm; ++k) {
                expanded.push_back(image_pad);
                vision_positions.push_back(static_cast<std::int32_t>(expanded.size() - 1U));
                const float* src = feats.data() + k * vision_dim;
                vision_features.insert(vision_features.end(), src, src + vision_dim);
                radix_tokens.push_back(synthetic_image_token(hash, image_idx,
                                                             static_cast<std::size_t>(k)));
            }
            ++image_idx;
        }
        prompt_tokens = std::move(expanded);
        auto mrope = udf::core::build_mrope_positions(prompt_tokens, image_pad, vision_start,
                                                      grids, merge);
        mrope_t = std::move(mrope.t);
        mrope_h = std::move(mrope.h);
        mrope_w = std::move(mrope.w);
        mrope_delta = mrope.delta;
    }
    if (reject_context_overflow(req, prompt_tokens.size(), rt->context().max_seq_len)) return;

    const std::int32_t slot = rt->acquire_payload_slot();
    if (slot < 0) {
        send_error(req.conn_id, 503, "Service Unavailable",
                   "Server queue full or model draining", "rate_limit_error", req.keep_alive);
        return;
    }

    const std::uint64_t rid = next_req_id_++;
    const std::uint32_t prompt_count = static_cast<std::uint32_t>(prompt_tokens.size());
    auto& payload = rt->payload(static_cast<std::size_t>(slot));
    payload.spec.request_id = rid;
    payload.spec.prompt_tokens = std::move(prompt_tokens);
    payload.spec.radix_tokens = std::move(radix_tokens);
    payload.spec.vision_features = std::move(vision_features);
    payload.spec.vision_feature_dim = vision_dim;
    payload.spec.vision_token_positions = std::move(vision_positions);
    payload.spec.mrope_t = std::move(mrope_t);
    payload.spec.mrope_h = std::move(mrope_h);
    payload.spec.mrope_w = std::move(mrope_w);
    payload.spec.mrope_delta = mrope_delta;
    payload.spec.max_new_tokens = parsed.max_tokens;
    if (parsed.max_thinking_tokens.has_value()) {
        payload.spec.max_thinking_tokens = parsed.max_thinking_tokens.value();
        payload.spec.max_thinking_tokens_set = true;
    }
    payload.spec.sampling.temperature = parsed.temperature;
    payload.spec.sampling.top_k = parsed.top_k;
    payload.spec.sampling.top_p = parsed.top_p;
    payload.spec.sampling.repetition_penalty = parsed.rep_penalty;
    payload.spec.sampling.seed = parsed.seed;
    payload.spec.sampling.vocab_limit =
        static_cast<std::uint32_t>(rt->tokenizer().vocab_id_limit());
    payload.spec.stop_token_ids.clear();
    payload.spec.priority = parsed.priority;
    payload.deterministic_drafts = build_tool_draft_rules(rt->tokenizer(), parsed.tools);

    rt->register_request(rid);
    if (!rt->push_enqueue(rid, static_cast<std::uint32_t>(slot))) {
        rt->unregister_request(rid);
        rt->release_payload_slot(static_cast<std::size_t>(slot));
        send_error(req.conn_id, 503, "Service Unavailable", "Engine ring full", "server_error",
                   req.keep_alive);
        return;
    }

    ActiveRequest ar;
    ar.rt = rt;
    ar.proto = proto;
    ar.request_id = rid;
    ar.conn_id = req.conn_id;
    ar.created_ts = static_cast<std::uint64_t>(std::time(nullptr));
    ar.stream = parsed.stream;
    ar.keep_alive = req.keep_alive;
    ar.priority = parsed.priority;
    ar.include_usage = parsed.include_usage;
    ar.prompt_tokens = prompt_count;
    ar.last_emit_ms = now_ms();
    ar.stop_strings = parsed.stop_strings;
    for (const auto& s : ar.stop_strings) {
        ar.max_stop_len = std::max(ar.max_stop_len, s.size());
    }
    ar.decoder = udf::core::BpeTokenizer::StreamingDecoder(&rt->tokenizer(), true);
    ar.think_open_id = rt->tokenizer().token_id("<think>");
    ar.think_close_id = rt->tokenizer().token_id("</think>");
    if (proto == ServeProtocol::OpenAiChat || proto == ServeProtocol::AnthropicMessages ||
        proto == ServeProtocol::Responses) {
        ar.reasoner.reset(udf::core::ReasoningMarkers::ThinkTag);
        if (parsed.tools_requested) {
            ar.tools_enabled = true;
            switch (rt->chat_kind()) {
                case udf::core::ChatTemplateKind::Llama3:
                    ar.tool_splitter.reset(udf::core::ToolMarkerKind::LlamaPythonTag);
                    break;
                case udf::core::ChatTemplateKind::Mistral:
                    ar.tool_splitter.reset(udf::core::ToolMarkerKind::MistralToolCalls);
                    break;
                case udf::core::ChatTemplateKind::ChatML:
                case udf::core::ChatTemplateKind::Raw:
                    ar.tool_splitter.reset(udf::core::ToolMarkerKind::QwenToolCall);
                    break;
            }
            // Fenced / bare JSON is only promoted when its name is declared here.
            ar.salvage.reset(tool_whitelist(parsed));
        }
    }
    ar.message_id = (proto == ServeProtocol::AnthropicMessages ? "msg_" : "resp_") +
                    std::to_string(rid);
    ar.started_ms = now_ms();
    active_reqs_[rid] = std::move(ar);
    conn_to_req_[req.conn_id] = rid;

    StreamIds ids;
    ids.request_id = rid;
    ids.created_ts = active_reqs_[rid].created_ts;
    ids.model = rt->model_id();
    ids.message_id = active_reqs_[rid].message_id;
    ids.is_chat = (proto == ServeProtocol::OpenAiChat);

    if (parsed.stream) {
        const std::string headers = stream_headers(*rt, static_cast<std::uint8_t>(parsed.priority));
        server_->send_response_bytes(req.conn_id, headers, false);
        std::string opening;
        switch (proto) {
            case ServeProtocol::OpenAiChat:
                opening = sse_event(openai_stream_chunk(ids, "", true, nullptr));
                break;
            case ServeProtocol::OpenAiCompletion:
                break;
            case ServeProtocol::AnthropicMessages:
                opening = anthropic_stream_start(ids, static_cast<std::uint32_t>(
                                                           payload.spec.prompt_tokens.size()));
                break;
            case ServeProtocol::Responses:
                opening = responses_stream_start(ids, static_cast<std::uint32_t>(
                                                           payload.spec.prompt_tokens.size()));
                break;
        }
        if (!opening.empty()) {
            server_->send_response_bytes(req.conn_id, wrap_http_chunk(opening), false);
        }
    }
    rt->wake_engine();
}

std::string WeftServeHandler::stream_headers(const LoadedModelRuntime& rt,
                                             std::uint8_t priority) const {
    std::string extra = "X-Weft-Fidelity: ";
    extra += udf::core::fidelity_mode_name(rt.fidelity().mode);
    extra += "\r\nX-Weft-Priority: ";
    extra += priority_name(static_cast<udf::core::RequestPriority>(priority));
    extra += "\r\nX-Weft-Cluster-Mode: single\r\n";
    return make_http_sse_headers(true, extra);
}

void WeftServeHandler::on_reactor_tick() {
    for (const auto& rt : supervisor_.runtimes()) {
        ServeOutboundEv ev;
        while (rt->pop_event(ev)) {
            handle_event(rt, ev);
        }
    }
    if (auto cluster = supervisor_.cluster()) {
        ServeOutboundEv ev;
        while (cluster->pop_event(ev)) {
            handle_event(nullptr, ev);
        }
    }

    // Keep proxies and browsers from timing out during a long prefill: one SSE comment
    // frame every 5 s on every open stream that produced nothing.
    const double now = now_ms();
    for (auto& entry : active_reqs_) {
        ActiveRequest& ar = entry.second;
        if (!ar.stream || ar.conn_id == 0) continue;
        if (now - ar.last_emit_ms < 5000.0) continue;
        server_->send_response_bytes(ar.conn_id, wrap_http_chunk(": ping\n\n"), false);
        ar.last_emit_ms = now;
    }
}

void WeftServeHandler::on_connection_closed(std::uint64_t conn_id) {
    auto it = conn_to_req_.find(conn_id);
    if (it == conn_to_req_.end()) return;
    const std::uint64_t rid = it->second;
    conn_to_req_.erase(it);
    auto rit = active_reqs_.find(rid);
    if (rit == active_reqs_.end()) return;
    auto& ar = rit->second;
    if (ar.rt) {
        ar.rt->push_abort(rid);
        ar.rt->wake_engine();
    } else if (auto cluster = supervisor_.cluster()) {
        cluster->abort(rid);
    }
    erase_active(rit);
}

void WeftServeHandler::erase_active(
    std::unordered_map<std::uint64_t, ActiveRequest>::iterator it) {
    const std::uint64_t rid = it->first;
    const std::uint64_t conn = it->second.conn_id;
    if (it->second.rt) it->second.rt->unregister_request(rid);
    conn_to_req_.erase(conn);
    active_reqs_.erase(it);
}

void WeftServeHandler::handle_event(const std::shared_ptr<LoadedModelRuntime>& rt,
                                    const ServeOutboundEv& ev) {
    auto rit = active_reqs_.find(ev.request_id);
    if (rit == active_reqs_.end()) return;
    auto& ar = rit->second;

    if (ev.kind == udf::core::StepEventKind::Token) {
        if (ar.first_token_ms <= 0.0) ar.first_token_ms = now_ms();
        ++ar.emitted;
        std::string piece;
        if (ar.reasoner.enabled() && ar.think_open_id >= 0 && ev.token_id == ar.think_open_id) {
            piece = "<think>";
        } else if (ar.reasoner.enabled() && ar.think_close_id >= 0 &&
                   ev.token_id == ar.think_close_id) {
            piece = "</think>";
        } else {
            piece = ar.decoder.push_token(ev.token_id);
        }
        handle_text_piece(ar, piece);
        if (ar.aborted) finish_stream(ar, "stop", ev);
        return;
    }
    if (ev.kind == udf::core::StepEventKind::Finished) {
        handle_text_piece(ar, ar.decoder.flush());
        if (!ar.stop_pending.empty() && !ar.aborted) {
            emit_fragment(ar, ar.stop_pending);
            ar.stop_pending.clear();
        }
        record_perf(ar);
        const char* reason = (ev.stopped_by_eos || ar.aborted) ? "stop" : "length";
        finish_stream(ar, reason, ev);
        return;
    }
    if (ev.kind == udf::core::StepEventKind::Aborted) {
        erase_active(rit);
        return;
    }
    if (ev.kind == udf::core::StepEventKind::Error) {
        std::fprintf(stderr,
                     "[weft serve] request id=%llu error=\"%s\" prompt_tokens=%u\n",
                     static_cast<unsigned long long>(ar.request_id), ev.error_msg,
                     ar.prompt_tokens);
        std::fflush(stderr);
        if (ar.stream) {
            server_->send_response_bytes(ar.conn_id,
                                         wrap_http_chunk("data: [DONE]\n\n") + "0\r\n\r\n", true);
        } else {
            send_error(ar.conn_id, 500, "Internal Server Error", ev.error_msg, "server_error",
                       false);
        }
        erase_active(rit);
        return;
    }
    (void)rt;
}

void WeftServeHandler::handle_text_piece(ActiveRequest& ar, const std::string& piece) {
    if (piece.empty() || ar.aborted) return;
    if (ar.stop_strings.empty()) {
        route_piece(ar, piece);
        return;
    }
    ar.stop_pending.append(piece);
    std::size_t best_pos = std::string::npos;
    for (const auto& s : ar.stop_strings) {
        const std::size_t pos = ar.stop_pending.find(s);
        if (pos != std::string::npos && pos < best_pos) best_pos = pos;
    }
    if (best_pos != std::string::npos) {
        route_piece(ar, std::string_view(ar.stop_pending.data(), best_pos));
        ar.stop_pending.clear();
        ar.aborted = true;
        if (ar.rt) {
            ar.rt->push_abort(ar.request_id);
            ar.rt->wake_engine();
        }
        return;
    }
    const std::size_t hold = (ar.max_stop_len > 0) ? (ar.max_stop_len - 1U) : 0U;
    if (ar.stop_pending.size() <= hold) return;
    std::size_t safe = ar.stop_pending.size() - hold;
    // Do not split a multi-byte UTF-8 sequence when holding tail bytes.
    while (safe > 0 &&
           (static_cast<unsigned char>(ar.stop_pending[safe]) & 0xC0U) == 0x80U) {
        --safe;
    }
    if (safe > 0) {
        route_piece(ar, std::string_view(ar.stop_pending.data(), safe));
        ar.stop_pending.erase(0, safe);
    }
}

void WeftServeHandler::record_perf(const ActiveRequest& ar) {
    if (ar.started_ms <= 0.0) return;
    const double now = now_ms();
    const double ttft = ar.first_token_ms > 0.0 ? ar.first_token_ms - ar.started_ms : 0.0;
    const double decode_ms = now - (ar.first_token_ms > 0.0 ? ar.first_token_ms : ar.started_ms);
    double tps = 0.0;
    double bw = 0.0;
    if (ar.emitted > 0U && decode_ms > 1.0) {
        tps = static_cast<double>(ar.emitted) * 1000.0 / decode_ms;
        if (ar.rt) {
            std::lock_guard<std::mutex> lk(ar.rt->health().mu);
            const auto& h = ar.rt->health();
            bw = tps * (h.active_step_mb / 1024.0);
            if (ar.emitted >= 16U && tps > 0.0 && h.device_bw_gbps > 0.0 &&
                h.active_step_mb > 0.0) {
                const double traffic_gb = h.active_step_mb / 1024.0;
                const double theoretical = h.device_bw_gbps / traffic_gb;
                if (theoretical > 0.0) {
                    HardwareCalibration::instance().record(
                        h.backend, quant_family_from_model_name(ar.rt->model_id()),
                        tps / theoretical);
                }
            }
        }
    }
    supervisor_.record_request(ttft, tps, bw);
}

}  // namespace weft
