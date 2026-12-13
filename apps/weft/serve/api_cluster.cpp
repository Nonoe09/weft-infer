#include "serve/api_cluster.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>

#include "serve/json_util.hpp"
#include "serve/sse_codec.hpp"

namespace weft {

namespace {

struct NumberField {
    bool present = false;
    double value = 0.0;
};

/// First string field among `key` in a flat JSON object.
std::string string_field(std::string_view body, std::string_view key) {
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') return {};
    ++p;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] == '}') break;
        if (body[p] == ',') {
            ++p;
            continue;
        }
        std::string name;
        if (!parse_json_string(body, p, name)) break;
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') break;
        p = skip_ws(body, p + 1);
        const std::size_t end = skip_json_value(body, p);
        if (name == key) {
            std::string out;
            if (body[p] == '"' && parse_json_string(body, p, out)) return out;
            return {};
        }
        p = end;
    }
    return {};
}

NumberField number_field_opt(std::string_view body, std::string_view key) {
    NumberField out;
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') return out;
    ++p;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] == '}') break;
        if (body[p] == ',') {
            ++p;
            continue;
        }
        std::string name;
        if (!parse_json_string(body, p, name)) break;
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') break;
        p = skip_ws(body, p + 1);
        const std::size_t end = skip_json_value(body, p);
        if (name == key) {
            const std::string text(body.substr(p, end - p));
            char* stop = nullptr;
            const double v = std::strtod(text.c_str(), &stop);
            if (stop != text.c_str()) {
                out.present = true;
                out.value = v;
            }
            return out;
        }
        p = end;
    }
    return out;
}

ControlResult bad_request(std::string message) {
    ControlResult r;
    r.handled = true;
    r.code = 400;
    r.status_text = "Bad Request";
    r.body = error_json(message, "invalid_request_error");
    return r;
}

/// Same containment rule as /v1/models/load: absolute paths and `models/<name>` are
/// accepted, but the canonical target must stay inside --models-dir.
bool resolve_model_dir(const ModelSupervisor& sup, const std::string& requested,
                       std::string& out, std::string& err) {
    const std::string root = sup.models_root();
    std::error_code probe_ec;
    std::filesystem::path candidate;
    if (std::filesystem::path(requested).is_absolute()) {
        candidate = std::filesystem::path(requested);
    } else {
        candidate = std::filesystem::current_path(probe_ec) / requested;
        if (probe_ec || !std::filesystem::exists(candidate)) {
            candidate = root.empty() ? std::filesystem::path(requested)
                                     : std::filesystem::path(root) / requested;
        }
    }
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(candidate, ec);
    if (ec) {
        err = "Cannot resolve model directory";
        return false;
    }
    const std::string canon_str = canon.string();
    if (!root.empty()) {
        const std::string prefix = root.back() == '/' ? root : root + "/";
        if (canon_str != root && canon_str.rfind(prefix, 0) != 0) {
            err = "Model directory escapes --models-dir";
            return false;
        }
    }
    const bool is_gguf = std::filesystem::is_regular_file(canon, ec) &&
                         canon.extension() == ".gguf";
    if (!is_gguf &&
        (!std::filesystem::is_directory(canon, ec) ||
         !std::filesystem::exists(canon / "config.json", ec))) {
        err = "Not a HuggingFace model directory or .gguf file";
        return false;
    }
    out = canon_str;
    return true;
}

const char* mode_name(const ModelSupervisor& sup) {
    const auto stats = sup.cluster() ? sup.cluster()->stats() : pp::PpHeadStats{};
    if (sup.mode() != RuntimeMode::ClusterHead) return "single_node";
    return stats.degraded ? "degraded_local" : "hetero_pp_active";
}

}  // namespace

std::string build_cluster_json(const ModelSupervisor& sup) {
    const auto cluster = sup.cluster();
    const pp::PpHeadStats st = cluster ? cluster->stats() : pp::PpHeadStats{};
    const ModelState state = sup.state();
    char buf[512];

    std::string out = "{\"mode\":\"";
    out += mode_name(sup);
    out += "\",\"state\":\"";
    out += state == ModelState::Ready ? "ready"
           : state == ModelState::Loading ? "loading"
           : state == ModelState::Failed ? "failed"
                                         : "empty";
    out += "\",\"loading_stage\":\"" + json_escape(sup.loading_stage()) + "\",";
    out += "\"model\":\"" + json_escape(sup.current_model_id()) + "\",";
    out += "\"model_dir\":\"" + json_escape(st.model_dir) + "\",";
    out += "\"session_epoch\":" + std::to_string(st.session_epoch) + ",";
    out += "\"split\":" + std::to_string(st.split) + ",";
    out += "\"policy\":\"" +
           json_escape(cluster ? cluster->options().policy : std::string("balanced")) + "\",";
    out += "\"wire_codec\":\"" + json_escape(st.wire_codec) + "\",";

    // Local stage: the head keeps embed + [0, split) and never the lm_head. In
    // single-node mode there is no cluster session, so fall back to the loaded
    // runtime's own health record instead of inventing numbers.
    std::string local_backend = st.backend;
    double local_vram = st.vram_used_mb;
    if (auto rt = sup.current()) {
        std::lock_guard<std::mutex> lk(rt->health().mu);
        local_backend = rt->health().backend;
        local_vram = rt->health().vram_used_mb;
    }
    out += "\"local_node\":{";
    out += "\"device\":\"" + json_escape(local_backend) + "\",";
    out += "\"backend\":\"" + json_escape(local_backend) + "\",";
    out += "\"layer_begin\":" + std::to_string(st.local_begin) + ",";
    out += "\"layer_end\":" + std::to_string(st.local_end) + ",";
    out += "\"total_layers\":" + std::to_string(st.total_layers) + ",";
    out += "\"has_embed\":";
    out += st.local_has_embed ? "true" : "false";
    out += ",\"has_lm_head\":";
    out += st.local_has_lm_head ? "true" : "false";
    std::snprintf(buf, sizeof(buf), ",\"vram_used_mb\":%.1f,\"step_ms\":%.3f}", local_vram,
                  st.step_ms);
    out += buf;

    out += ",\"peer_node\":";
    if (!st.peer_host.empty()) {
        out += "{";
        out += "\"host\":\"" + json_escape(st.peer_host) + "\",";
        out += "\"port\":" + std::to_string(st.peer_port) + ",";
        out += "\"device\":\"" + json_escape(st.peer_backend) + "\",";
        out += "\"backend\":\"" + json_escape(st.peer_backend) + "\",";
        out += "\"layer_begin\":" + std::to_string(st.peer_begin) + ",";
        out += "\"layer_end\":" + std::to_string(st.peer_end) + ",";
        out += "\"has_embed\":";
        out += st.peer_has_embed ? "true" : "false";
        out += ",\"has_lm_head\":";
        out += st.peer_has_lm_head ? "true" : "false";
        std::snprintf(buf, sizeof(buf), ",\"tail_step_ms\":%.3f,\"alive\":%s}", st.step_ms,
                      (state == ModelState::Ready && !st.degraded) ? "true" : "false");
        out += buf;
    } else {
        out += "null";
    }

    out += ",\"link\":{";
    std::snprintf(buf, sizeof(buf),
                  "\"bandwidth_mbps\":%.3f,\"rtt_p50_ms\":%.3f,\"rtt_p95_ms\":%.3f",
                  st.link_bandwidth_mbps, st.rtt_p50_ms, st.rtt_p95_ms);
    out += buf;
    out += ",\"active_codec\":\"" + json_escape(st.wire_codec) + "\",";
    out += "\"last_payload_bytes\":" + std::to_string(st.last_payload_bytes) + ",";
    std::snprintf(buf, sizeof(buf), "\"int8_saved_ratio\":%.4f,\"hmac_ms\":%.4f}",
                  st.int8_saved_ratio, st.hmac_ms);
    out += buf;

    out += ",\"recovery\":{\"last_fault\":\"" + json_escape(st.last_fault) + "\",";
    std::snprintf(buf, sizeof(buf), "\"recovery_ms\":%.3f,\"replayed_tokens\":%u,\"degraded\":%s}",
                  st.recovery_ms, st.replayed_tokens, st.degraded ? "true" : "false");
    out += buf;
    out += "}";
    return out;
}

ControlResult handle_cluster_request(const udf::pal::HttpRequest& req,
                                     ModelSupervisor& supervisor) {
    const std::string_view path =
        std::string_view(req.target).substr(0, req.target.find('?'));

    if (req.method == "GET" && path == "/v1/system/cluster") {
        ControlResult r;
        r.handled = true;
        r.body = build_cluster_json(supervisor);
        return r;
    }

    if (req.method == "POST" && path == "/v1/cluster/connect") {
        const std::string requested =
            string_field(req.body, "model_dir").empty() ? string_field(req.body, "model")
                                                        : string_field(req.body, "model_dir");
        if (requested.empty()) return bad_request("Missing 'model_dir'");
        const std::string peer_host = string_field(req.body, "peer_host");
        if (peer_host.empty()) return bad_request("Missing 'peer_host'");
        const auto peer_port = number_field_opt(req.body, "peer_port");
        if (!peer_port.present || peer_port.value < 1 || peer_port.value > 65535) {
            return bad_request("'peer_port' must be 1..65535");
        }
        const std::string psk = string_field(req.body, "psk");
        if (psk.size() < 8) return bad_request("'psk' must be at least 8 bytes");

        ClusterConnectOptions cfg;
        {
            std::string resolved;
            std::string why;
            if (!resolve_model_dir(supervisor, requested, resolved, why)) return bad_request(why);
            cfg.model_dir = resolved;
        }
        cfg.peer_host = peer_host;
        cfg.peer_port = static_cast<std::uint16_t>(peer_port.value);
        cfg.psk = psk;
        const std::string split = string_field(req.body, "split");
        if (!split.empty()) {
            if (split != "auto") {
                char* stop = nullptr;
                const unsigned long v = std::strtoul(split.c_str(), &stop, 10);
                if (stop == split.c_str() || v < 1 || v > 512) {
                    return bad_request("'split' must be auto or a layer count");
                }
            }
            cfg.split = split;
        }
        const std::string policy = string_field(req.body, "policy");
        if (policy == "balanced" || policy == "capacity") cfg.policy = policy;
        else if (!policy.empty()) return bad_request("'policy' must be balanced or capacity");
        const std::string codec = string_field(req.body, "wire_codec");
        if (codec == "auto" || codec == "fp16" || codec == "int8") cfg.wire_codec = codec;
        else if (!codec.empty()) return bad_request("'wire_codec' must be auto, fp16 or int8");
        const std::string backend = string_field(req.body, "backend");
        if (backend == "auto" || backend == "cpu" || backend == "metal" || backend == "cuda") {
            cfg.backend = backend;
        } else if (!backend.empty()) {
            return bad_request("'backend' must be auto, cpu, metal or cuda");
        }
        if (const auto v = number_field_opt(req.body, "vram_budget_mib"); v.present) {
            cfg.vram_budget_bytes = static_cast<std::uint64_t>(v.value) * 1024ULL * 1024ULL;
        }
        if (const auto v = number_field_opt(req.body, "max_seq_len"); v.present && v.value >= 64) {
            cfg.max_seq_len = static_cast<std::uint32_t>(v.value);
        }
        if (const auto v = number_field_opt(req.body, "max_batch_tokens");
            v.present && v.value >= 8) {
            cfg.max_batch_tokens = static_cast<std::uint32_t>(v.value);
        }
        if (const auto v = number_field_opt(req.body, "max_tokens"); v.present && v.value >= 1) {
            cfg.max_tokens = static_cast<std::uint32_t>(v.value);
        }
        if (const auto v = number_field_opt(req.body, "recv_timeout_ms"); v.present && v.value >= 1) {
            cfg.recv_timeout_ms = static_cast<std::uint32_t>(v.value);
        }

        std::string err;
        if (!supervisor.begin_cluster_connect(cfg, err)) {
            ControlResult r;
            r.handled = true;
            r.code = 409;
            r.status_text = "Conflict";
            r.body = error_json(err, "conflict_error");
            return r;
        }
        ControlResult r;
        r.handled = true;
        r.code = 202;
        r.status_text = "Accepted";
        r.body = "{\"status\":\"connecting\",\"model_dir\":\"" + json_escape(cfg.model_dir) +
                 "\",\"peer\":\"" + json_escape(cfg.peer_host) + "\"}";
        return r;
    }

    if (req.method == "POST" && path == "/v1/cluster/disconnect") {
        std::string err;
        if (!supervisor.begin_cluster_disconnect(err)) {
            ControlResult r;
            r.handled = true;
            r.code = 409;
            r.status_text = "Conflict";
            r.body = error_json(err, "conflict_error");
            return r;
        }
        ControlResult r;
        r.handled = true;
        r.code = 202;
        r.status_text = "Accepted";
        r.body = "{\"status\":\"disconnecting\"}";
        return r;
    }

    return {};
}

}  // namespace weft
