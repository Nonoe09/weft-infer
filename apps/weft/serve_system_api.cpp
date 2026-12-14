#include "serve_system_api.hpp"

#include <cstdio>
#include <cstring>
#include <string_view>

#include "ui/weft_ui_embedded.hpp"

namespace weft {

namespace {

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const char ch : text) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out += ch;
                }
        }
    }
    return out;
}

void append_kv(std::string& out, const char* key, const std::string& value) {
    out += '"';
    out += key;
    out += "\":\"";
    out += json_escape(value);
    out += '"';
}

void append_num(std::string& out, const char* key, double value, int digits = 2) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s:%.*f", "", digits, value);
    out += '"';
    out += key;
    out += "\":";
    std::snprintf(buf, sizeof(buf), "%.*f", digits, value);
    out += buf;
}

void append_u64(std::string& out, const char* key, std::uint64_t value) {
    out += '"';
    out += key;
    out += "\":";
    out += std::to_string(value);
}

void append_bool(std::string& out, const char* key, bool value) {
    out += '"';
    out += key;
    out += "\":";
    out += value ? "true" : "false";
}

}  // namespace

std::string build_health_json(const SystemTelemetry& t) {
    std::string out = "{";
    append_kv(out, "status", "ok");
    out += ',';
    append_kv(out, "backend", t.backend);
    out += ',';
    append_kv(out, "model", t.model);
    out += ',';
    append_num(out, "vram_used_mb", t.vram_used_mb, 1);
    out += ',';
    append_num(out, "vram_budget_mb", t.vram_budget_mb, 1);
    out += ',';
    append_u64(out, "kv_blocks_free", t.kv_blocks_free);
    out += ',';
    append_u64(out, "kv_blocks_total", t.kv_blocks_total);
    out += ',';
    append_bool(out, "kv_tiering_active", t.kv_tiering_active);
    out += ',';
    append_u64(out, "max_seq_len", t.max_seq_len);
    out += ',';
    append_bool(out, "auth_required", t.auth_required);
    out += ',';
    append_bool(out, "vision", t.vision);
    out += ',';
    append_bool(out, "thinking", t.thinking);
    out += ',';
    append_kv(out, "vision_backend", t.vision_backend);
    out += ',';
    append_num(out, "vision_encode_ms", t.vision_encode_ms, 1);
    out += ',';
    append_kv(out, "cluster_mode", t.cluster_mode);
    out += ',';
    append_bool(out, "kv_sparse_active", t.kv_sparse_active);
    out += ',';
    append_u64(out, "kv_disk_read_bytes", t.kv_disk_read_bytes);
    out += ',';
    append_u64(out, "kv_swaps_out", t.kv_swaps_out);
    out += ',';
    append_u64(out, "kv_swaps_in", t.kv_swaps_in);
    out += ',';
    append_u64(out, "radix_cached_blocks", t.radix_cached_blocks);
    out += ',';
    append_u64(out, "radix_prefix_hits", t.radix_prefix_hits);
    out += ',';
    append_u64(out, "radix_tokens_reused", t.radix_tokens_reused);
    out += ',';
    append_u64(out, "radix_evictions", t.radix_evictions);
    out += ',';
    append_u64(out, "scheduler_steps", t.scheduler_steps);
    out += ',';
    append_u64(out, "decode_steps", t.decode_steps);
    out += ',';
    append_num(out, "spec_mean_accepted_len", t.spec_mean_accepted, 3);
    out += ',';
    append_num(out, "spec_acceptance_rate", t.spec_acceptance, 4);
    out += '}';
    return out;
}

std::string build_telemetry_json(const SystemTelemetry& t) {
    std::string out = "{";
    append_kv(out, "status", "ok");
    out += ',';
    append_kv(out, "backend", t.backend);
    out += ',';
    append_kv(out, "model", t.model);
    out += ',';
    append_kv(out, "template", t.chat_template);
    out += ',';
    append_bool(out, "auth_required", t.auth_required);
    out += ',';
    append_bool(out, "vision", t.vision);
    out += ',';
    append_bool(out, "thinking", t.thinking);
    out += ',';
    append_kv(out, "vision_backend", t.vision_backend);
    out += ',';
    append_num(out, "vision_encode_ms", t.vision_encode_ms, 1);
    out += ',';
    append_num(out, "vision_peak_mb", t.vision_peak_mb, 1);

    out += ",\"state\":{";
    append_bool(out, "loaded", t.loaded);
    out += ',';
    append_kv(out, "phase", t.state.empty() ? "empty" : t.state);
    out += ',';
    append_kv(out, "message", t.state_message);
    out += ',';
    append_kv(out, "loading_stage", t.loading_stage.empty() ? "empty" : t.loading_stage);
    out += ',';
    append_kv(out, "last_error", t.last_error);
    out += '}';

    out += ",\"fidelity\":{";
    append_kv(out, "mode", t.fidelity);
    out += ',';
    append_kv(out, "reasons", t.fidelity_reasons);
    out += '}';

    out += ",\"priority_queue\":{";
    append_u64(out, "interactive", t.waiting_interactive);
    out += ',';
    append_u64(out, "agent", t.waiting_agent);
    out += ',';
    append_u64(out, "background", t.waiting_background);
    out += ',';
    append_u64(out, "waiting", static_cast<std::uint64_t>(t.waiting_interactive) +
                                   t.waiting_agent + t.waiting_background);
    out += '}';

    out += ",\"device\":{";
    append_kv(out, "name", t.device_name);
    out += ',';
    append_kv(out, "kind", t.device_kind);
    out += ',';
    append_num(out, "bw_gbps", t.device_bw_gbps, 1);
    out += '}';

    out += ",\"memory\":{";
    append_u64(out, "ram_bytes", t.ram_bytes);
    out += ',';
    append_u64(out, "usable_ram_bytes", t.usable_ram_bytes);
    out += ',';
    append_num(out, "vram_used_mb", t.vram_used_mb, 1);
    out += ',';
    append_num(out, "vram_budget_mb", t.vram_budget_mb, 1);
    out += ',';
    append_num(out, "active_step_mb", t.active_step_mb, 1);
    out += '}';

    out += ",\"context\":{";
    append_u64(out, "max_seq_len", t.max_seq_len);
    out += ',';
    append_u64(out, "model_max_context", t.model_max_context);
    out += ',';
    append_bool(out, "kv_tiered", t.kv_tiering_active);
    out += ',';
    append_u64(out, "kv_tier0_blocks", t.kv_tier0_blocks);
    out += ',';
    append_bool(out, "radix_enabled", t.radix_enabled);
    out += '}';

    out += ",\"kv\":{";
    append_u64(out, "blocks_free", t.kv_blocks_free);
    out += ',';
    append_u64(out, "blocks_total", t.kv_blocks_total);
    out += ',';
    append_bool(out, "tiering", t.kv_tiering_active);
    out += ',';
    append_bool(out, "sparse", t.kv_sparse_active);
    out += ',';
    append_u64(out, "disk_read_bytes", t.kv_disk_read_bytes);
    out += ',';
    append_u64(out, "swaps_out", t.kv_swaps_out);
    out += ',';
    append_u64(out, "swaps_in", t.kv_swaps_in);
    out += '}';

    out += ",\"radix\":{";
    append_u64(out, "cached_blocks", t.radix_cached_blocks);
    out += ',';
    append_u64(out, "prefix_hits", t.radix_prefix_hits);
    out += ',';
    append_u64(out, "tokens_reused", t.radix_tokens_reused);
    out += ',';
    append_u64(out, "evictions", t.radix_evictions);
    out += '}';

    out += ",\"scheduler\":{";
    append_u64(out, "steps", t.scheduler_steps);
    out += ',';
    append_u64(out, "decode_steps", t.decode_steps);
    out += ',';
    append_num(out, "spec_mean_accepted", t.spec_mean_accepted, 3);
    out += ',';
    append_num(out, "spec_acceptance", t.spec_acceptance, 4);
    out += '}';

    out += ",\"perf\":{";
    append_num(out, "ttft_ms", t.last_ttft_ms, 2);
    out += ',';
    append_num(out, "tok_s", t.last_tok_s, 2);
    out += ',';
    append_num(out, "achieved_bw_gbps", t.last_achieved_bw_gbps, 2);
    out += ',';
    append_num(out, "eta_bw", t.last_eta_bw, 4);
    out += ',';
    append_num(out, "live_tok_s", t.live_tok_s, 2);
    out += '}';

    out += ",\"perf_history\":[";
    for (std::size_t i = 0; i < t.perf_history.size(); ++i) {
        if (i != 0U) out += ',';
        out += '{';
        append_num(out, "at_ms", t.perf_history[i].ts_ms, 0);
        out += ',';
        append_num(out, "ttft_ms", t.perf_history[i].ttft_ms, 2);
        out += ',';
        append_num(out, "tok_s", t.perf_history[i].tok_s, 2);
        out += '}';
    }
    out += ']';

    out += '}';
    return out;
}

const char* ui_index_html() {
    // Joined once: the generator emits parts because a single literal above 64 KiB is
    // not portable (MSVC/Clang warn, some compilers reject).
    static const std::string page = [] {
        std::string out;
        out.reserve(ui::kIndexHtmlSize);
        for (std::size_t i = 0; i < ui::kIndexHtmlPartCount; ++i) out += ui::kIndexHtmlParts[i];
        return out;
    }();
    return page.c_str();
}
std::size_t ui_index_html_size() { return ui::kIndexHtmlSize; }

bool ui_html_looks_valid(std::string* why) {
    auto fail = [&](const char* message) {
        if (why) *why = message;
        return false;
    };
    const std::string html(ui_index_html(), ui_index_html_size());
    if (html.size() < 4096U) return fail("dashboard is unexpectedly small");
    if (html.find("<!doctype html>") == std::string::npos) return fail("missing doctype");
    if (html.find("tab-chat") == std::string::npos) return fail("missing chat tab");
    if (html.find("tab-sys") == std::string::npos) return fail("missing system tab");
    if (html.find("/v1/chat/completions") == std::string::npos) {
        return fail("chat tab does not call /v1/chat/completions");
    }
    if (html.find("/v1/system/telemetry") == std::string::npos) {
        return fail("telemetry panel does not poll /v1/system/telemetry");
    }
    if (html.find("/v1/system/recommend") == std::string::npos) {
        return fail("advisor tab does not call /v1/system/recommend");
    }
    // The bundle legitimately contains XML namespace strings and license comments, so the
    // check looks for real external *references*, not for the substring "http".
    if (html.find("<script src") != std::string::npos ||
        html.find("<script type=\"module\" src") != std::string::npos) {
        return fail("dashboard loads an external script");
    }
    if (html.find("<link") != std::string::npos && html.find("rel=\"stylesheet\"") != std::string::npos &&
        html.find("<style") == std::string::npos) {
        return fail("dashboard uses an external stylesheet");
    }
    if (html.find("@import url(http") != std::string::npos ||
        html.find("<img src=\"http") != std::string::npos ||
        html.find("fetch(\"http") != std::string::npos ||
        html.find("fetch('http") != std::string::npos) {
        return fail("dashboard references an external URL (must work offline)");
    }
    if (why) why->clear();
    return true;
}

}  // namespace weft
