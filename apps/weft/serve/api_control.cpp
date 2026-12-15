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
#include "udf/core/gguf_model.hpp"
#include "udf/pal/mapped_file.hpp"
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

struct BoolField {
    bool present = false;
    bool value = false;
};

/// Reads one boolean field (`true` / `false` / `"true"` / `"false"`).
BoolField extract_bool_field(std::string_view body, std::string_view wanted) {
    BoolField out;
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
            std::string text(body.substr(p, end - p));
            text.erase(std::remove_if(text.begin(), text.end(), [](char c) {
                           return c == '"' || std::isspace(static_cast<unsigned char>(c)) != 0;
                       }),
                       text.end());
            if (text == "true" || text == "1") {
                out.present = true;
                out.value = true;
            } else if (text == "false" || text == "0") {
                out.present = true;
                out.value = false;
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

std::string lower_ascii_copy(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

/// Adapters (LoRA) and standalone mmproj projection files are not base checkpoints.
/// Prefer GGUF metadata (`general.type` / `adapter.type`) with a filename fallback.
bool is_non_base_gguf_file(const std::filesystem::path& path) {
    const std::string name_low = lower_ascii_copy(path.filename().string());
    if (name_low.find("mmproj") != std::string::npos ||
        name_low.find("lora") != std::string::npos ||
        name_low.find("adapter") != std::string::npos) {
        return true;
    }
    auto region = udf::pal::open_mapped_file_ro(path.string());
    if (!region.ok()) return false;
    udf::core::GgufReader reader;
    if (!reader.open(region.value()->data(), region.value()->size()).ok()) return false;
    std::string general_type;
    if (reader.meta_string("general.type", general_type)) {
        const std::string low = lower_ascii_copy(general_type);
        if (low == "adapter" || low == "lora" || low == "mmproj" ||
            low.find("adapter") != std::string::npos ||
            low.find("projector") != std::string::npos) {
            return true;
        }
    }
    std::string adapter_type;
    if (reader.meta_string("adapter.type", adapter_type) && !adapter_type.empty()) {
        return true;
    }
    std::string architecture;
    if (reader.meta_string("general.architecture", architecture)) {
        const std::string low = lower_ascii_copy(architecture);
        if (low == "clip" || low.find("mmproj") != std::string::npos ||
            low.find("projector") != std::string::npos) {
            return true;
        }
    }
    return false;
}

/// Scans `dir` for a companion vision projector (filename containing "mmproj").
std::string find_mmproj_name(const std::filesystem::path& dir) {
    std::error_code ec;
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        const std::string fn = entry.path().filename().string();
        const std::string low = lower_ascii_copy(fn);
        if (low.find("mmproj") == std::string::npos) continue;
        if (entry.path().extension() != ".gguf" && entry.path().extension() != ".bin") continue;
        names.push_back(fn);
    }
    if (names.empty()) return {};
    std::sort(names.begin(), names.end(), [](const std::string& a, const std::string& b) {
        const std::string al = lower_ascii_copy(a), bl = lower_ascii_copy(b);
        const bool af = al.find("f16") != std::string::npos;
        const bool bf = bl.find("f16") != std::string::npos;
        if (af != bf) return af;
        return al < bl;
    });
    return names.front();
}

std::string gguf_entry_json(const std::filesystem::path& path, const std::string& name,
                            const std::string& loaded) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    std::string model_type = "gguf";
    std::string chat_template = "raw";
    std::string quant = "GGUF";
    std::uint64_t hidden = 0, layers = 0, heads = 0, kv_heads = 0, vocab = 0;
    bool ok = false;
    auto region = udf::pal::open_mapped_file_ro(path.string());
    if (region.ok()) {
        udf::core::GgufModelLoader loader;
        if (loader.open(region.value()->data(), region.value()->size()).ok()) {
            const auto& cfg = loader.config();
            model_type = cfg.model_name;
            chat_template = udf::core::chat_template_name(loader.chat_template_kind());
            hidden = cfg.hidden_size;
            layers = cfg.num_hidden_layers;
            heads = cfg.num_attention_heads;
            kv_heads = cfg.num_key_value_heads;
            vocab = cfg.vocab_size;
            bool q4k = false, q6k = false, q5_0 = false, q4_0 = false, q8_0 = false;
            for (const auto& t : loader.reader().tensors()) {
                if (t.name.find("weight") == std::string::npos) continue;
                if (t.type == udf::core::GgmlType::Q4_K) q4k = true;
                else if (t.type == udf::core::GgmlType::Q6_K) q6k = true;
                else if (t.type == udf::core::GgmlType::Q5_0) q5_0 = true;
                else if (t.type == udf::core::GgmlType::Q4_0) q4_0 = true;
                else if (t.type == udf::core::GgmlType::Q8_0) q8_0 = true;
            }
            if (q4k && q6k) quant = "Q4_K_M";
            else if (q4k) quant = "Q4_K";
            else if (q6k) quant = "Q6_K";
            else if (q5_0) quant = "Q5_0";
            else if (q4_0) quant = "Q4_0";
            else if (q8_0) quant = "Q8_0";
            ok = true;
        }
    }
    const std::string mmproj = find_mmproj_name(path.parent_path());
    const bool has_mmproj = !mmproj.empty();
    return "{\"id\":\"" + json_escape(name) + "\",\"path\":\"" +
           json_escape(path.string()) + "\",\"loaded\":" +
           (name == loaded ? "true" : "false") + ",\"model_type\":\"" +
           json_escape(model_type) + "\",\"chat_template\":\"" +
           json_escape(chat_template) + "\",\"quant\":\"" + json_escape(quant) +
           "\",\"size_bytes\":" + std::to_string(ec ? 0ULL : size) +
           ",\"hidden_size\":" + std::to_string(hidden) +
           ",\"num_layers\":" + std::to_string(layers) +
           ",\"num_attention_heads\":" + std::to_string(heads) +
           ",\"num_key_value_heads\":" + std::to_string(kv_heads) +
           ",\"vocab_size\":" + std::to_string(vocab) +
           ",\"vision\":" + (has_mmproj ? "true" : "false") +
           ",\"has_mmproj\":" + (has_mmproj ? "true" : "false") +
           ",\"mmproj\":\"" + json_escape(mmproj) + "\"" +
           ",\"config_ok\":" + (ok ? "true" : "false") + "}";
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

    const std::string mmproj = find_mmproj_name(dir);
    const bool has_mmproj = !mmproj.empty();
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
                      ",\"vision\":" + (has_mmproj ? "true" : "false") +
                      ",\"has_mmproj\":" + (has_mmproj ? "true" : "false") +
                      ",\"mmproj\":\"" + json_escape(mmproj) + "\"" +
                      ",\"config_ok\":" + (cfg.empty() ? "false" : "true") + "}";
    return out;
}

std::vector<LocalModelRef> scan_local_model_refs(const ModelSupervisor& sup) {
    std::vector<LocalModelRef> out;
    const std::string root = sup.models_root();
    if (root.empty()) return out;
    std::error_code ec;
    std::vector<std::pair<std::string, std::filesystem::path>> entries;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) break;
        if (entry.is_directory()) {
            if (std::filesystem::exists(entry.path() / "config.json")) {
                entries.push_back({entry.path().filename().string(), entry.path()});
            } else {
                std::error_code sub_ec;
                for (const auto& sub : std::filesystem::directory_iterator(entry.path(), sub_ec)) {
                    if (sub_ec) break;
                    if (!sub.is_regular_file()) continue;
                    if (sub.path().extension() != ".gguf") continue;
                    if (is_non_base_gguf_file(sub.path())) continue;
                    entries.push_back({entry.path().filename().string() + "/" +
                                           sub.path().filename().string(),
                                       sub.path()});
                }
            }
            continue;
        }
        if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
            if (is_non_base_gguf_file(entry.path())) continue;
            entries.push_back({entry.path().filename().string(), entry.path()});
        }
    }
    std::sort(entries.begin(), entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    out.reserve(entries.size());
    for (const auto& [id, path] : entries) {
        LocalModelRef ref;
        ref.id = id;
        ref.path = path.string();
        ref.is_gguf = path.extension() == ".gguf";
        ref.mmproj = find_mmproj_name(ref.is_gguf ? path.parent_path() : path);
        out.push_back(std::move(ref));
    }
    return out;
}

std::string list_local_models(const ModelSupervisor& sup) {
    const std::string root = sup.models_root();
    const std::string loaded = sup.current_model_id();
    std::string out = "{\"object\":\"list\",\"root\":\"" + json_escape(root) + "\",\"data\":[";
    const auto refs = scan_local_model_refs(sup);
    bool first = true;
    for (const auto& ref : refs) {
        if (!first) out += ',';
        first = false;
        if (ref.is_gguf) {
            out += gguf_entry_json(ref.path, ref.id, loaded);
        } else {
            out += model_entry_json(ref.path, ref.id, loaded);
        }
    }
    out += "]}";
    return out;
}

}  // namespace

std::vector<LocalModelRef> list_local_model_refs(const ModelSupervisor& sup) {
    return scan_local_model_refs(sup);
}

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
        const bool is_gguf = std::filesystem::is_regular_file(canon, ec) &&
                             canon.extension() == ".gguf";
        if (!is_gguf &&
            (!std::filesystem::is_directory(canon, ec) ||
             !std::filesystem::exists(canon / "config.json", ec))) {
            return bad_request("Not a HuggingFace model directory or .gguf file");
        }

        // Optional per-load knobs: applied to this load only, never persisted.
        ServeCliOptions overrides = supervisor.options();
        overrides.mmproj_path.clear();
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
        if (const auto gl = extract_number_field(req.body, "gpu_layers"); gl.present) {
            const bool minus_one = gl.value == ~0ULL;
            if (!minus_one && gl.value > 4096ULL) {
                return bad_request("gpu_layers must be -1 (auto) or between 0 and 4096");
            }
            overrides.gpu_layers =
                minus_one ? -1 : static_cast<std::int32_t>(gl.value);
            overridden = true;
        }
        if (const auto seq = extract_number_field(req.body, "max_seq_len"); seq.present) {
            if (seq.value < 64 || seq.value > (1ULL << 20)) {
                return bad_request("max_seq_len must be between 64 and 1048576");
            }
            overrides.max_seq_len = static_cast<std::uint32_t>(seq.value);
            overrides.max_seq_len_set = true;
            overridden = true;
        }
        if (const auto tiered = extract_bool_field(req.body, "kv_tiered"); tiered.present) {
            overrides.kv_tiered = tiered.value;
            overridden = true;
        }
        if (const auto blocks = extract_number_field(req.body, "kv_tier0_blocks"); blocks.present) {
            overrides.kv_tier0_blocks = static_cast<std::uint32_t>(blocks.value);
            overrides.kv_tier0_blocks_set = true;
            overridden = true;
        }
        if (const auto ram = extract_number_field(req.body, "ram_kv_budget_mb"); ram.present) {
            overrides.ram_kv_budget_bytes = ram.value * 1024ULL * 1024ULL;
            overridden = true;
        }
        if (const auto hot = extract_number_field(req.body, "hot_experts"); hot.present) {
            overrides.hot_expert_slots = static_cast<std::uint32_t>(hot.value);
            overrides.hot_expert_slots_set = true;
            overridden = true;
        }
        const std::string mmproj_req = extract_string_field(req.body, {"mmproj_path", "mmproj"});
        if (!mmproj_req.empty()) {
            std::error_code m_ec;
            std::filesystem::path mp = std::filesystem::path(mmproj_req);
            if (mp.is_relative()) {
                std::filesystem::path cand = std::filesystem::current_path(m_ec) / mp;
                if (!std::filesystem::exists(cand, m_ec)) {
                    cand = root.empty() ? mp : std::filesystem::path(root) / mp;
                }
                if (!std::filesystem::exists(cand, m_ec)) {
                    cand = canon.parent_path() / mp;
                }
                mp = cand;
            }
            const auto mcanon = std::filesystem::weakly_canonical(mp, m_ec);
            if (m_ec) return bad_request("Cannot resolve mmproj_path");
            const std::string ms = mcanon.string();
            if (!root.empty()) {
                const std::string root_prefix = root.back() == '/' ? root : root + "/";
                if (ms != root && ms.rfind(root_prefix, 0) != 0) {
                    return bad_request("mmproj_path escapes --models-dir");
                }
            }
            if (!std::filesystem::is_regular_file(mcanon, m_ec) || mcanon.extension() != ".gguf") {
                return bad_request("mmproj_path must be an existing .gguf file");
            }
            overrides.mmproj_path = ms;
            overridden = true;
        }
        const std::string kv_type_req = extract_string_field(req.body, {"kv_type", "kv_quant"});
        if (!kv_type_req.empty()) {
            if (kv_type_req != "auto" && kv_type_req != "fp16" && kv_type_req != "q8_0" &&
                kv_type_req != "q8") {
                return bad_request("Invalid kv_type (expected auto|fp16|q8_0)");
            }
            overrides.kv_type = kv_type_req;
            overridden = true;
        }
        const std::string kv_dir = extract_string_field(req.body, {"kv_cache_dir"});
        if (!kv_dir.empty()) {
            overrides.kv_cache_dir = kv_dir;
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
