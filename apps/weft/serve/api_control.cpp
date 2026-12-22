#include "serve/api_control.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <mutex>
#include <sstream>
#include <system_error>
#include <unordered_set>
#include <vector>

#include "gguf_split_support.hpp"
#include "serve/json_util.hpp"
#include "serve/load_plan.hpp"
#include "udf/core/chat_template.hpp"
#include "udf/core/gguf_model.hpp"
#include "udf/core/multi_gpu_topology.hpp"
#include "udf/pal/mapped_file.hpp"
#include "serve/model_supervisor.hpp"
#include "serve/sse_codec.hpp"

namespace weft {

namespace {

/// Pulls the first present string field among `keys` out of a flat JSON object.
struct StringField {
    bool present = false;
    bool ok = false;
    std::string value;
};

StringField extract_string_field(std::string_view body, std::initializer_list<const char*> keys) {
    StringField out;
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
        const bool wanted =
            std::any_of(keys.begin(), keys.end(), [&](const char* k) { return key == k; });
        if (wanted) {
            out.present = true;
            if (p < body.size() && body[p] == '"') {
                std::string parsed;
                if (parse_json_string(body, p, parsed)) {
                    out.ok = true;
                    out.value = std::move(parsed);
                }
            }
            return out;
        }
        p = skip_json_value(body, p);
    }
    return out;
}

struct NumberField {
    bool present = false;
    bool ok = false;
    bool negative = false;
    std::uint64_t value = 0;
};

/// Reads one integer field; records `present` even for malformed values so callers never
/// silently drop a supplied option.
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
            out.present = true;
            const std::string text(body.substr(p, end - p));
            std::size_t b = 0, e = text.size();
            while (b < e && std::isspace(static_cast<unsigned char>(text[b])) != 0) ++b;
            while (e > b && std::isspace(static_cast<unsigned char>(text[e - 1])) != 0) --e;
            if (b >= e) return out;
            if (text[b] == '-') {
                out.negative = true;
                ++b;
            }
            if (b >= e) return out;
            std::uint64_t value = 0;
            for (; b < e; ++b) {
                const char c = text[b];
                if (c < '0' || c > '9') return out;
                const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
                if (value > (~0ULL - digit) / 10ULL) return out;
                value = value * 10ULL + digit;
            }
            out.ok = true;
            out.value = value;
            return out;
        }
        p = end;
    }
    return out;
}

struct BoolField {
    bool present = false;
    bool ok = false;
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
            out.present = true;
            std::string text(body.substr(p, end - p));
            text.erase(std::remove_if(text.begin(), text.end(), [](char c) {
                           return c == '"' || std::isspace(static_cast<unsigned char>(c)) != 0;
                       }),
                       text.end());
            if (text == "true") {
                out.ok = true;
                out.value = true;
            } else if (text == "false") {
                out.ok = true;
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
    const GgufShardPlan plan = resolve_gguf_shard_paths(path.string());
    const std::uint64_t size = gguf_shard_plan_total_bytes(plan);
    std::string model_type = "gguf";
    std::string chat_template = "raw";
    std::string quant = "GGUF";
    std::string error_msg;
    std::uint64_t hidden = 0, layers = 0, heads = 0, kv_heads = 0, vocab = 0, max_context = 0;
    bool ok = false;
    bool thinking = false;
    if (!plan.missing_paths.empty()) {
        error_msg = "Missing shard(s): ";
        for (std::size_t i = 0; i < plan.missing_paths.size(); ++i) {
            if (i > 0) error_msg += ", ";
            error_msg += plan.missing_paths[i];
        }
    } else {
        MappedGgufSet gguf_set;
        if (auto st = map_gguf_set_ro(plan.primary_path, gguf_set, /*log_redirect=*/false);
            st.ok()) {
            udf::core::GgufModelLoader loader;
            if (auto lst = open_gguf_model_from_set(gguf_set, loader, /*log_skipped=*/false);
                lst.ok()) {
                const auto& cfg = loader.config();
                model_type = cfg.model_name;
                chat_template = udf::core::chat_template_name(loader.chat_template_kind());
                hidden = cfg.hidden_size;
                layers = cfg.num_hidden_layers;
                heads = cfg.num_attention_heads;
                kv_heads = cfg.num_key_value_heads;
                vocab = cfg.vocab_size;
                max_context = cfg.max_position_embeddings;
                thinking = udf::core::detect_thinking_model(cfg.model_name, name, "", false);
                bool q2k = false, q3k = false, iq4xs = false;
                bool q4k = false, q6k = false, q5_0 = false, q4_0 = false, q8_0 = false;
                for (const auto& t : loader.reader().tensors()) {
                    if (t.name.find("weight") == std::string::npos) continue;
                    if (t.type == udf::core::GgmlType::Q2_K) q2k = true;
                    else if (t.type == udf::core::GgmlType::Q3_K) q3k = true;
                    else if (t.type == udf::core::GgmlType::IQ4_XS) iq4xs = true;
                    else if (t.type == udf::core::GgmlType::Q4_K) q4k = true;
                    else if (t.type == udf::core::GgmlType::Q6_K) q6k = true;
                    else if (t.type == udf::core::GgmlType::Q5_0) q5_0 = true;
                    else if (t.type == udf::core::GgmlType::Q4_0) q4_0 = true;
                    else if (t.type == udf::core::GgmlType::Q8_0) q8_0 = true;
                }
                if (q2k) quant = "Q2_K";
                else if (q3k) quant = "Q3_K";
                else if (iq4xs) quant = "IQ4_XS";
                else if (q4k && q6k) quant = "Q4_K_M";
                else if (q4k) quant = "Q4_K";
                else if (q6k) quant = "Q6_K";
                else if (q5_0) quant = "Q5_0";
                else if (q4_0) quant = "Q4_0";
                else if (q8_0) quant = "Q8_0";
                ok = true;
            } else {
                error_msg = lst.message();
            }
        } else {
            error_msg = st.message();
        }
    }
    const std::string mmproj = find_mmproj_name(path.parent_path());
    const bool has_mmproj = !mmproj.empty();
    std::string out = "{\"id\":\"" + json_escape(name) + "\",\"path\":\"" +
                      json_escape(plan.primary_path) + "\",\"loaded\":" +
                      (name == loaded ? "true" : "false") + ",\"model_type\":\"" +
                      json_escape(model_type) + "\",\"chat_template\":\"" +
                      json_escape(chat_template) + "\",\"quant\":\"" + json_escape(quant) +
                      "\",\"size_bytes\":" + std::to_string(size) +
                      ",\"hidden_size\":" + std::to_string(hidden) +
                      ",\"num_layers\":" + std::to_string(layers) +
                      ",\"num_attention_heads\":" + std::to_string(heads) +
                      ",\"num_key_value_heads\":" + std::to_string(kv_heads) +
                      ",\"vocab_size\":" + std::to_string(vocab) +
                      ",\"max_context\":" + std::to_string(max_context) +
                      ",\"thinking\":" + (thinking ? "true" : "false") +
                      ",\"vision\":" + (has_mmproj ? "true" : "false") +
                      ",\"has_mmproj\":" + (has_mmproj ? "true" : "false") +
                      ",\"mmproj\":\"" + json_escape(mmproj) + "\"" +
                      ",\"config_ok\":" + (ok ? "true" : "false");
    if (plan.is_split) {
        out += ",\"shard_count\":" + std::to_string(plan.expected_count);
    }
    if (!error_msg.empty()) {
        out += ",\"error\":\"" + json_escape(error_msg) + "\"";
    }
    out += "}";
    return out;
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
                      ",\"max_context\":" +
                      std::to_string(number_field(cfg, "max_position_embeddings")) +
                      ",\"thinking\":" +
                      (udf::core::detect_thinking_model(model_type, name, "", false) ? "true"
                                                                                      : "false") +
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
    std::unordered_set<std::string> seen_split_groups;
    auto push_gguf_entry = [&](const std::string& display_prefix,
                               const std::filesystem::path& file_path) {
        if (is_non_base_gguf_file(file_path)) return;
        const std::string fname = file_path.filename().string();
        udf::core::GgufSplitFilename sf;
        if (udf::core::parse_gguf_split_filename(fname, sf)) {
            const std::string group_key =
                file_path.parent_path().string() + "\n" + sf.prefix + "\n" +
                std::to_string(sf.count) + "\n" + sf.suffix;
            if (!seen_split_groups.insert(group_key).second) return;
            const std::string shard1_name = udf::core::format_gguf_split_filename(sf, 1U);
            const std::filesystem::path shard1_path = file_path.parent_path() / shard1_name;
            entries.push_back({display_prefix + shard1_name, shard1_path});
            return;
        }
        entries.push_back({display_prefix + fname, file_path});
    };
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
                    push_gguf_entry(entry.path().filename().string() + "/", sub.path());
                }
            }
            continue;
        }
        if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
            push_gguf_entry("", entry.path());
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
        const auto model_req = extract_string_field(req.body, {"model_dir", "model", "path"});
        if (model_req.present && !model_req.ok) return bad_request("model_dir must be a string");
        const std::string requested = model_req.value;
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
        const auto budget = extract_number_field(req.body, "vram_budget_mib");
        if (budget.present) {
            if (!budget.ok || budget.negative || budget.value > (1ULL << 20)) {
                return bad_request("vram_budget_mib must be an integer between 0 and 1048576");
            }
            overrides.vram_budget_bytes = budget.value * 1024ULL * 1024ULL;
            overridden = true;
        }
        const auto conc = extract_number_field(req.body, "max_concurrency");
        if (conc.present) {
            if (!conc.ok || conc.negative || conc.value < 1ULL || conc.value > 16ULL) {
                return bad_request("max_concurrency must be between 1 and 16");
            }
            overrides.max_concurrency = static_cast<std::uint32_t>(conc.value);
            overridden = true;
        }
        const auto gl = extract_number_field(req.body, "gpu_layers");
        if (gl.present) {
            if (!gl.ok || (gl.negative && gl.value != 1ULL) ||
                (!gl.negative && gl.value > 4096ULL)) {
                return bad_request("gpu_layers must be -1 (auto) or between 0 and 4096");
            }
            overrides.gpu_layers = gl.negative ? -1 : static_cast<std::int32_t>(gl.value);
            overridden = true;
        }
        const auto seq = extract_number_field(req.body, "max_seq_len");
        if (seq.present) {
            if (!seq.ok || seq.negative || seq.value < 64ULL || seq.value > (1ULL << 20)) {
                return bad_request("max_seq_len must be between 64 and 1048576");
            }
            overrides.max_seq_len = static_cast<std::uint32_t>(seq.value);
            overrides.max_seq_len_set = true;
            overridden = true;
        }
        const auto tiered = extract_bool_field(req.body, "kv_tiered");
        if (tiered.present) {
            if (!tiered.ok) return bad_request("kv_tiered must be true or false");
            overrides.kv_tiered = tiered.value;
            overridden = true;
        }
        const auto blocks = extract_number_field(req.body, "kv_tier0_blocks");
        if (blocks.present) {
            if (!blocks.ok || blocks.negative || blocks.value > (1ULL << 20)) {
                return bad_request("kv_tier0_blocks must be an integer between 0 and 1048576");
            }
            overrides.kv_tier0_blocks = static_cast<std::uint32_t>(blocks.value);
            overrides.kv_tier0_blocks_set = blocks.value > 0;
            overridden = true;
        }
        const auto ram = extract_number_field(req.body, "ram_kv_budget_mb");
        if (ram.present) {
            if (!ram.ok || ram.negative || ram.value > (1ULL << 24)) {
                return bad_request("ram_kv_budget_mb must be an integer between 0 and 16777216");
            }
            overrides.ram_kv_budget_bytes = ram.value * 1024ULL * 1024ULL;
            overridden = true;
        }
        const auto hot = extract_number_field(req.body, "hot_experts");
        if (hot.present) {
            if (!hot.ok || hot.negative || hot.value > 65536ULL) {
                return bad_request("hot_experts must be an integer between 0 and 65536");
            }
            overrides.hot_expert_slots = static_cast<std::uint32_t>(hot.value);
            overrides.hot_expert_slots_set = hot.value > 0;
            overridden = true;
        }
        const auto topk = extract_number_field(req.body, "kv_sparse_topk");
        if (topk.present) {
            if (!topk.ok || topk.negative || topk.value < 1ULL || topk.value > 4096ULL) {
                return bad_request("kv_sparse_topk must be between 1 and 4096");
            }
            overrides.kv_sparse_topk = static_cast<std::uint32_t>(topk.value);
            overridden = true;
        }
        const auto gpus_req = extract_string_field(req.body, {"gpus"});
        if (gpus_req.present) {
            if (!gpus_req.ok || gpus_req.value.empty()) {
                return bad_request("gpus must be 'auto' or comma-separated device IDs");
            }
            overrides.gpus = gpus_req.value;
            overridden = true;
        }
        const auto split_req = extract_string_field(req.body, {"tensor_split"});
        if (split_req.present) {
            if (!split_req.ok) return bad_request("tensor_split must be a comma-separated string");
            overrides.tensor_split = split_req.value;
            overridden = true;
        }
        const auto dp2p = extract_bool_field(req.body, "disable_p2p");
        if (dp2p.present) {
            if (!dp2p.ok) return bad_request("disable_p2p must be true or false");
            overrides.disable_p2p = dp2p.value;
            overridden = true;
        }
        auto mgpu_check = udf::core::parse_multi_gpu_cli_policy(
            overrides.gpus, overrides.tensor_split, overrides.disable_p2p);
        if (!mgpu_check.ok()) {
            return bad_request(mgpu_check.status().message());
        }
        const auto mmproj_req = extract_string_field(req.body, {"mmproj_path", "mmproj"});
        if (mmproj_req.present && !mmproj_req.ok) {
            return bad_request("mmproj_path must be a string");
        }
        if (!mmproj_req.value.empty()) {
            std::error_code m_ec;
            std::filesystem::path mp = std::filesystem::path(mmproj_req.value);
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
        const auto kv_type_req = extract_string_field(req.body, {"kv_type", "kv_quant"});
        if (kv_type_req.present) {
            if (!kv_type_req.ok ||
                (kv_type_req.value != "auto" && kv_type_req.value != "fp16" &&
                 kv_type_req.value != "q8_0" && kv_type_req.value != "q8" &&
                 kv_type_req.value != "k8v4" && kv_type_req.value != "q8q4" &&
                 kv_type_req.value != "q4_0" && kv_type_req.value != "q4")) {
                return bad_request("Invalid kv_type (expected auto|fp16|q8_0|k8v4|q4_0)");
            }
            overrides.kv_type = kv_type_req.value;
            overridden = true;
        }
        const auto kv_dir = extract_string_field(req.body, {"kv_cache_dir"});
        if (kv_dir.present) {
            if (!kv_dir.ok) return bad_request("kv_cache_dir must be a string");
            if (!kv_dir.value.empty()) {
                overrides.kv_cache_dir = kv_dir.value;
                overridden = true;
            }
        }
        const auto sparse = extract_string_field(req.body, {"kv_sparse_offload"});
        if (sparse.present) {
            if (!sparse.ok) return bad_request("kv_sparse_offload must be a string");
            if (!sparse.value.empty()) {
                auto parsed = udf::core::parse_kv_sparse_offload_string(sparse.value);
                if (!parsed.ok()) return bad_request(parsed.status().message());
                overrides.kv_sparse_offload = parsed.value();
                overridden = true;
            }
        }
        const auto ext = extract_bool_field(req.body, "allow_extended_context");
        if (ext.present) {
            if (!ext.ok) return bad_request("allow_extended_context must be true or false");
            overrides.allow_extended_context = ext.value;
            overridden = true;
        }
        const auto rope = extract_string_field(req.body, {"rope_scaling"});
        if (rope.present) {
            if (!rope.ok ||
                (rope.value != "auto" && rope.value != "yarn" && rope.value != "linear" &&
                 rope.value != "off" && rope.value != "none")) {
                return bad_request("rope_scaling must be auto, yarn, linear or off");
            }
            overrides.rope_scaling = rope.value == "none" ? "off" : rope.value;
            overridden = true;
        }
        const auto spec = extract_string_field(req.body, {"speculative"});
        if (spec.present) {
            if (!spec.ok || (spec.value != "auto" && spec.value != "off" &&
                             spec.value != "ngram")) {
                return bad_request("speculative must be auto, off or ngram");
            }
            overrides.speculative.mode = spec.value;
            overridden = true;
        }
        {
            const auto tb = extract_bool_field(req.body, "thinking");
            const auto ts = extract_string_field(req.body, {"thinking"});
            const auto eb = extract_bool_field(req.body, "enable_thinking");
            const auto es = extract_string_field(req.body, {"enable_thinking"});
            auto parse_thinking_word = [](std::string raw, std::string& mode) -> bool {
                for (char& c : raw) {
                    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                }
                if (raw == "auto") mode = "auto";
                else if (raw == "on" || raw == "true" || raw == "enabled" || raw == "enable" ||
                         raw == "1") mode = "on";
                else if (raw == "off" || raw == "false" || raw == "disabled" ||
                         raw == "disable" || raw == "0") mode = "off";
                else return false;
                return true;
            };
            bool handled = false;
            std::string mode;
            if (tb.present) {
                if (tb.ok) { mode = tb.value ? "on" : "off"; handled = true; }
                else if (ts.present && ts.ok && parse_thinking_word(ts.value, mode)) handled = true;
                else return bad_request("thinking must be true, false, auto, on or off");
            } else if (ts.present) {
                if (!ts.ok || !parse_thinking_word(ts.value, mode)) {
                    return bad_request("thinking must be true, false, auto, on or off");
                }
                handled = true;
            }
            if (!handled) {
                if (eb.present) {
                    if (eb.ok) { mode = eb.value ? "on" : "off"; handled = true; }
                    else if (es.present && es.ok && parse_thinking_word(es.value, mode)) handled = true;
                    else return bad_request("enable_thinking must be true or false");
                } else if (es.present) {
                    if (!es.ok || !parse_thinking_word(es.value, mode)) {
                        return bad_request("enable_thinking must be true or false");
                    }
                    handled = true;
                }
            }
            if (handled) {
                overrides.thinking_mode = mode;
                overridden = true;
            }
        }

        // Validate conflicts and compute the same transparent receipt the worker applies.
        std::uint64_t reclaimed = 0;
        if (auto current = supervisor.current()) {
            std::lock_guard<std::mutex> lk(current->health().mu);
            const auto& h = current->health();
            if (h.vram_used_mb > 0.0) {
                reclaimed = static_cast<std::uint64_t>(h.vram_used_mb * 1024.0 * 1024.0);
            }
        }
        const LoadReceipt receipt = preview_load_receipt(overrides, canon_str, reclaimed);
        if (!receipt.ok) {
            return bad_request(receipt.error.empty() ? "invalid load options" : receipt.error);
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
        // /v1/system/telemetry (state.loading_stage). The body carries the decision receipt.
        char vram_buf[32];
        std::snprintf(vram_buf, sizeof(vram_buf), "%.1f",
                      static_cast<double>(receipt.effective_vram_budget_bytes) /
                          (1024.0 * 1024.0));
        std::string body = "{\"status\":\"loading\",\"model_dir\":\"" + json_escape(canon_str) + "\"";
        body += ",\"backend\":\"" + json_escape(receipt.backend) + "\"";
        body += ",\"requested_max_seq_len\":" + std::to_string(receipt.requested_max_seq_len);
        body += ",\"effective_max_seq_len\":" + std::to_string(receipt.effective_max_seq_len);
        body += ",\"model_native_max_seq_len\":" + std::to_string(receipt.model_native_max_seq_len);
        body += ",\"max_concurrency\":" + std::to_string(receipt.max_concurrency);
        body += ",\"kv_quant\":\"" + json_escape(receipt.kv_quant) + "\"";
        body += ",\"kv_tiered\":";
        body += receipt.kv_tiered ? "true" : "false";
        body += ",\"kv_tier0_blocks\":" + std::to_string(receipt.kv_tier0_blocks);
        body += ",\"rope_extended\":";
        body += receipt.rope_extended ? "true" : "false";
        body += ",\"thinking_mode\":\"" + json_escape(receipt.thinking_mode) + "\"";
        body += ",\"thinking_default\":";
        body += receipt.thinking_default ? "true" : "false";
        body += ",\"vram_budget_mib\":" + std::string(vram_buf);
        body += ",\"adjustments\":" + load_adjustments_json(receipt.adjustments);
        body += "}";
        ControlResult r;
        r.handled = true;
        r.code = 202;
        r.status_text = "Accepted";
        r.body = std::move(body);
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
