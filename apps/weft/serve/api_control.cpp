#include "serve/api_control.hpp"

#include <algorithm>
#include <filesystem>
#include <initializer_list>
#include <system_error>
#include <vector>

#include "serve/json_util.hpp"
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

ControlResult bad_request(std::string message) {
    ControlResult r;
    r.handled = true;
    r.code = 400;
    r.status_text = "Bad Request";
    r.body = error_json(message, "invalid_request_error");
    return r;
}

ControlResult internal_error(std::string message) {
    ControlResult r;
    r.handled = true;
    r.code = 500;
    r.status_text = "Internal Server Error";
    r.body = error_json(message, "server_error");
    return r;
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
            out += "{\"id\":\"" + json_escape(name) + "\",\"path\":\"" +
                   json_escape((std::filesystem::path(root) / name).string()) +
                   "\",\"loaded\":" + (name == loaded ? "true" : "false") + "}";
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
        const std::filesystem::path candidate =
            std::filesystem::path(requested).is_absolute() || root.empty()
                ? std::filesystem::path(requested)
                : std::filesystem::path(root) / requested;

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

        std::string err;
        if (!supervisor.load(canon_str, err)) return internal_error(err);

        ControlResult r;
        r.handled = true;
        r.body = "{\"status\":\"ready\",\"model\":\"" +
                 json_escape(supervisor.current_model_id()) + "\"}";
        return r;
    }

    if (req.method == "POST" && path == "/v1/models/unload") {
        std::string err;
        (void)supervisor.unload(err);
        ControlResult r;
        r.handled = true;
        r.body = "{\"status\":\"empty\"}";
        return r;
    }

    return {};
}

}  // namespace weft
