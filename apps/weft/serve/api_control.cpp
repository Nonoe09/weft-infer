#include "serve/api_control.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <system_error>
#include <vector>

#include "serve/json_util.hpp"
#include "udf/core/chat_template.hpp"
#include "serve/model_supervisor.hpp"
#include "serve/sse_codec.hpp"

namespace weft {

namespace {

/// Pulls the first present string field among `keys` out of a flat JSON object.
std::string extract_string_field(std::string_view body, std::initializer_list<const char*> keys) {
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') return {};
    ++p;
    std::string found;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] == '}') break;
        if (body[p] == ',') {
            ++p;
            continue;
        }
        std::string key;
        if (!parse_json_string(body, p, key)) break;
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') break;
        p = skip_ws(body, p + 1);
        const bool wanted =
            std::any_of(keys.begin(), keys.end(), [&](const char* k) { return key == k; });
        if (wanted && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, found);
            return found;
        }
        p = skip_json_value(body, p);
    }
    return found;
}

struct NumberField {
    bool present = false;
    std::uint64_t value = 0;
};

/// Reads one numeric field out of a flat JSON object (absent or non-numeric => not set).
NumberField extract_number_field(std::string_view body, std::string_view wanted) {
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
        std::string key;
        if (!parse_json_string(body, p, key)) break;
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') break;
        p = skip_ws(body, p + 1);
        const std::size_t end = skip_json_value(body, p);
        if (key == wanted) {
            const std::string text(body.substr(p, end - p));
            char* stop = nullptr;
            const unsigned long long parsed = std::strtoull(text.c_str(), &stop, 10);
            if (stop != text.c_str()) {
                out.present = true;
                out.value = parsed;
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

std::string read_whole_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

/// Finds `"key"` at any depth and reads the following JSON value as text.
std::string_view value_after(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    const std::size_t at = json.find(needle);
    if (at == std::string_view::npos) return {};
    std::size_t p = skip_ws(json, at + needle.size());
    if (p >= json.size() || json[p] != ':') return {};
    p = skip_ws(json, p + 1);
    const std::size_t end = skip_json_value(json, p);
    if (end <= p) return {};
    return json.substr(p, end - p);
}

std::string string_field(std::string_view json, std::string_view key) {
    const std::string_view v = value_after(json, key);
    if (v.empty() || v.front() != '"') return {};
    std::size_t p = 0;
    std::string out;
    return parse_json_string(v, p, out) ? out : std::string();
}

std::uint64_t number_field(std::string_view json, std::string_view key) {
    const std::string_view v = value_after(json, key);
    if (v.empty()) return 0;
    return std::strtoull(std::string(v).c_str(), nullptr, 10);
}

std::uint64_t directory_size_bytes(const std::filesystem::path& dir) {
    std::uint64_t total = 0;
    std::error_code ec;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        const auto sz = entry.file_size(ec);
        if (!ec) total += static_cast<std::uint64_t>(sz);
    }
    return total;
}

/// Real metadata for one checkpoint, read from the directory itself (never invented).
std::string model_entry_json(const std::filesystem::path& dir, const std::string& name,
                             const std::string& loaded) {
    const std::string cfg = read_whole_file(dir / "config.json");
    const std::string model_type = string_field(cfg, "model_type");
    const std::string quant_method = string_field(cfg, "quant_method");
    const std::uint64_t quant_bits = number_field(cfg, "bits");
    const std::string quant =
        quant_method.empty() ? std::string("none")
                             : quant_method + (quant_bits ? " " + std::to_string(quant_bits) + "bit" : "");
    const std::string chat_template =
        model_type.empty()
            ? std::string("raw")
            : std::string(udf::core::chat_template_name(
                  udf::core::detect_chat_template(model_type, {})));

    std::string out = "{\"id\":\"" + json_escape(name) + "\",\"path\":\"" +
                      json_escape(dir.string()) + "\",\"loaded\":" +
                      (name == loaded ? "true" : "false") + ",\"model_type\":\"" +
                      json_escape(model_type) + "\",\"chat_template\":\"" +
                      json_escape(chat_template) + "\",\"quant\":\"" + json_escape(quant) +
                      "\",\"size_bytes\":" + std::to_string(directory_size_bytes(dir)) +
                      ",\"hidden_size\":" + std::to_string(number_field(cfg, "hidden_size")) +
                      ",\"num_layers\":" + std::to_string(number_field(cfg, "num_hidden_layers")) +
                      ",\"num_attention_heads\":" +
                      std::to_string(number_field(cfg, "num_attention_heads")) +
                      ",\"num_key_value_heads\":" +
                      std::to_string(number_field(cfg, "num_key_value_heads")) +
                      ",\"vocab_size\":" + std::to_string(number_field(cfg, "vocab_size")) +
                      ",\"config_ok\":" + (cfg.empty() ? "false" : "true") + "}";
    return out;
}

std::string list_local_models(const ModelSupervisor& sup) {
    const std::string root = sup.models_root();
    const std::string loaded = sup.current_model_id();
    std::string out = "{\"object\":\"list\",\"root\":\"" + json_escape(root) + "\",\"data\":[";
    if (!root.empty()) {
        std::error_code ec;
        std::vector<std::string> names;
        for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
            if (ec) break;
            if (!entry.is_directory()) continue;
            if (!std::filesystem::exists(entry.path() / "config.json")) continue;
            names.push_back(entry.path().filename().string());
        }
        std::sort(names.begin(), names.end());
        bool first = true;
        for (const auto& name : names) {
            if (!first) out += ',';
            first = false;
            out += model_entry_json(std::filesystem::path(root) / name, name, loaded);
        }
    }
    out += "]}";
    return out;
}

std::string cluster_json(const ModelSupervisor& sup) {
    const auto rt = sup.current();
    const auto& opts = sup.options();
    std::uint64_t usable = 0;
    std::uint64_t vram_budget = opts.vram_budget_bytes;
    std::string backend = opts.backend;
    std::uint32_t max_concurrency = opts.max_concurrency;
    if (rt) {
        std::lock_guard<std::mutex> lk(rt->health().mu);
        usable = rt->health().usable_ram_bytes;
        backend = rt->health().backend;
    }
    std::string out = "{\"mode\":\"single\",\"nodes\":[{";
    out += "\"node_id\":\"local\",\"role\":\"both\",\"backend\":\"" + json_escape(backend) + "\",";
    out += "\"usable_memory_bytes\":" + std::to_string(usable) + ",";
    out += "\"vram_budget_bytes\":" + std::to_string(vram_budget) + ",";
    out += "\"max_concurrency\":" + std::to_string(max_concurrency) + ",";
    out += "\"stage_begin\":0,\"stage_end\":0}],";
    out += "\"model\":\"" + json_escape(sup.current_model_id()) + "\"}";
    return out;
}

}  // namespace

ControlResult handle_control_request(const udf::pal::HttpRequest& req,
                                     ModelSupervisor& supervisor) {
    const std::string_view path =
        std::string_view(req.target).substr(0, req.target.find('?'));

    if (req.method == "GET" && path == "/v1/models/local") {
        ControlResult r;
        r.handled = true;
        r.body = list_local_models(supervisor);
        return r;
    }

    if (req.method == "GET" && path == "/v1/system/cluster") {
        ControlResult r;
        r.handled = true;
        r.body = cluster_json(supervisor);
        return r;
    }

    if (req.method == "POST" && path == "/v1/models/load") {
        const std::string requested =
            extract_string_field(req.body, {"model_dir", "model", "path"});
        if (requested.empty()) return bad_request("Missing 'model_dir'");
        if (supervisor.state() == ModelState::Loading) {
            ControlResult r;
            r.handled = true;
            r.code = 409;
            r.status_text = "Conflict";
            r.body = error_json("A model load is already in progress", "conflict_error");
            return r;
        }

        const std::string root = supervisor.models_root();
        std::error_code probe_ec;
        std::filesystem::path candidate;
        if (std::filesystem::path(requested).is_absolute()) {
            candidate = std::filesystem::path(requested);
        } else {
            // Accept both `models/<name>` (relative to the process CWD, as in the CLI)
            // and a bare `<name>` (relative to --models-dir).
            candidate = std::filesystem::current_path(probe_ec) / requested;
            if (probe_ec || !std::filesystem::exists(candidate)) {
                candidate = root.empty() ? std::filesystem::path(requested)
                                         : std::filesystem::path(root) / requested;
            }
        }

        std::error_code ec;
        const auto canon = std::filesystem::weakly_canonical(candidate, ec);
        if (ec) return bad_request("Cannot resolve model directory");
        const std::string canon_str = canon.string();
        if (!root.empty()) {
            const std::string root_prefix =
                root.back() == '/' ? root : root + "/";
            if (canon_str != root && canon_str.rfind(root_prefix, 0) != 0) {
                return bad_request("Model directory escapes --models-dir");
            }
        }
        if (!std::filesystem::is_directory(canon, ec) ||
            !std::filesystem::exists(canon / "config.json", ec)) {
            return bad_request("Not a HuggingFace model directory (no config.json)");
        }

        // Optional per-load knobs: applied to this load only, never persisted.
        ServeCliOptions overrides = supervisor.options();
        bool overridden = false;
        if (const auto budget = extract_number_field(req.body, "vram_budget_mib"); budget.present) {
            overrides.vram_budget_bytes = budget.value * 1024ULL * 1024ULL;
            overridden = true;
        }
        if (const auto conc = extract_number_field(req.body, "max_concurrency"); conc.present) {
            overrides.max_concurrency = static_cast<std::uint32_t>(
                std::clamp<std::uint64_t>(conc.value, 1U, 16U));
            overridden = true;
        }
        const std::string sparse = extract_string_field(req.body, {"kv_sparse_offload"});
        if (!sparse.empty()) {
            auto parsed = udf::core::parse_kv_sparse_offload_string(sparse);
            if (!parsed.ok()) return bad_request(parsed.status().message());
            overrides.kv_sparse_offload = parsed.value();
            overridden = true;
        }

        std::string err;
        if (!supervisor.begin_load(canon_str, overridden ? &overrides : nullptr, err)) {
            ControlResult r;
            r.handled = true;
            r.code = 409;
            r.status_text = "Conflict";
            r.body = error_json(err, "conflict_error");
            return r;
        }

        // 202: the swap runs on the supervisor's worker thread; progress is visible in
        // /v1/system/telemetry (state.loading_stage).
        ControlResult r;
        r.handled = true;
        r.code = 202;
        r.status_text = "Accepted";
        r.body = "{\"status\":\"loading\",\"model_dir\":\"" + json_escape(canon_str) + "\"}";
        return r;
    }

    if (req.method == "POST" && path == "/v1/models/unload") {
        std::string err;
        if (!supervisor.begin_unload(err)) {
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
        r.body = "{\"status\":\"unloading\"}";
        return r;
    }

    return {};
}

}  // namespace weft
