#include "bench/bench_suites.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>

#include "serve/json_util.hpp"
#include "udf/core/cluster_protocol.hpp"

namespace weft {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::string fmt_num(double v, int prec = 2) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return buf;
}

std::uint32_t splitmix32(std::uint32_t& state) noexcept {
    state += 0x9e3779b9U;
    std::uint32_t z = state;
    z = (z ^ (z >> 16U)) * 0x85ebca6bU;
    z = (z ^ (z >> 13U)) * 0xc2b2ae35U;
    return z ^ (z >> 16U);
}

// Extracts a string field value inside a JSON object substring (best-effort scanner).
bool find_json_string_field(std::string_view j, std::string_view key, std::string& out) {
    const std::string pat = "\"" + std::string(key) + "\"";
    std::size_t pos = 0;
    while ((pos = j.find(pat, pos)) != std::string_view::npos) {
        std::size_t p = skip_ws(j, pos + pat.size());
        if (p < j.size() && j[p] == ':') {
            p = skip_ws(j, p + 1);
            if (p < j.size() && j[p] == '"') {
                return parse_json_string(j, p, out);
            }
        }
        pos += pat.size();
    }
    return false;
}

bool find_json_number_field(std::string_view j, std::string_view key, double& out) {
    const std::string pat = "\"" + std::string(key) + "\"";
    std::size_t pos = 0;
    while ((pos = j.find(pat, pos)) != std::string_view::npos) {
        std::size_t p = skip_ws(j, pos + pat.size());
        if (p < j.size() && j[p] == ':') {
            p = skip_ws(j, p + 1);
            if (p < j.size() && (std::isdigit(static_cast<unsigned char>(j[p])) || j[p] == '-')) {
                std::string num;
                while (p < j.size() && (std::isdigit(static_cast<unsigned char>(j[p])) ||
                                        j[p] == '-' || j[p] == '+' || j[p] == '.' ||
                                        j[p] == 'e' || j[p] == 'E')) {
                    num.push_back(j[p++]);
                }
                char* end = nullptr;
                const double v = std::strtod(num.c_str(), &end);
                if (end != num.c_str()) {
                    out = v;
                    return true;
                }
            }
        }
        pos += pat.size();
    }
    return false;
}

bool find_json_array_slice(std::string_view j, std::string_view key, std::string_view& out) {
    const std::string pat = "\"" + std::string(key) + "\"";
    const auto pos = j.find(pat);
    if (pos == std::string_view::npos) return false;
    std::size_t p = skip_ws(j, pos + pat.size());
    if (p >= j.size() || j[p] != ':') return false;
    p = skip_ws(j, p + 1);
    if (p >= j.size() || j[p] != '[') return false;
    const std::size_t end = skip_json_value(j, p);
    if (end <= p) return false;
    out = j.substr(p, end - p);
    return true;
}

bool find_json_object_slice(std::string_view j, std::string_view key, std::string_view& out) {
    const std::string pat = "\"" + std::string(key) + "\"";
    const auto pos = j.find(pat);
    if (pos == std::string_view::npos) return false;
    std::size_t p = skip_ws(j, pos + pat.size());
    if (p >= j.size() || j[p] != ':') return false;
    p = skip_ws(j, p + 1);
    if (p >= j.size() || j[p] != '{') return false;
    const std::size_t end = skip_json_value(j, p);
    if (end <= p) return false;
    out = j.substr(p, end - p);
    return true;
}

struct ChatMessage {
    std::string role;
    std::string content;
};

struct StreamCallStats {
    bool ok = false;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t completion_tokens = 0;
    std::uint32_t cached_tokens = 0;
    std::uint32_t delta_events = 0;
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    std::string output_text;
    std::string output_sha256;
    std::string error;
};

StreamCallStats run_chat_stream(const ParsedHttpUrl& base,
                                const std::string& model_id,
                                const std::string& api_key,
                                const std::vector<ChatMessage>& messages,
                                std::uint32_t max_tokens,
                                std::uint32_t approx_prompt_tokens) {
    std::ostringstream req;
    req << "{\"model\":\"" << json_escape(model_id) << "\","
        << "\"temperature\":0.0,"
        << "\"max_tokens\":" << max_tokens << ","
        << "\"stream\":true,"
        << "\"stream_options\":{\"include_usage\":true},"
        << "\"messages\":[";
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (i > 0) req << ",";
        req << "{\"role\":\"" << json_escape(messages[i].role)
            << "\",\"content\":\"" << json_escape(messages[i].content) << "\"}";
    }
    req << "]}";

    StreamCallStats st;
    bool got_first = false;
    const auto t_start = Clock::now();
    Clock::time_point t_first{};
    Clock::time_point t_last{};

    const auto http = bench_http_post_sse(
        base, "/v1/chat/completions", api_key, req.str(),
        [&](const std::string& payload) {
            std::string_view sv(payload);
            // Parse usage object if present.
            std::string_view usage_obj;
            if (find_json_object_slice(sv, "usage", usage_obj)) {
                double pt = 0, ct = 0, cached = 0;
                if (find_json_number_field(usage_obj, "prompt_tokens", pt) && pt > 0) {
                    st.prompt_tokens = static_cast<std::uint32_t>(pt);
                }
                if (find_json_number_field(usage_obj, "completion_tokens", ct) && ct > 0) {
                    st.completion_tokens = static_cast<std::uint32_t>(ct);
                }
                std::string_view details_obj;
                if (find_json_object_slice(usage_obj, "prompt_tokens_details", details_obj)) {
                    if (find_json_number_field(details_obj, "cached_tokens", cached) && cached >= 0) {
                        st.cached_tokens = static_cast<std::uint32_t>(cached);
                    }
                } else if (find_json_number_field(usage_obj, "cached_tokens", cached) && cached >= 0) {
                    st.cached_tokens = static_cast<std::uint32_t>(cached);
                }
            }

            std::string_view delta_obj;
            if (!find_json_object_slice(sv, "delta", delta_obj)) {
                return;
            }
            std::string content;
            std::string reasoning;
            const bool has_c = find_json_string_field(delta_obj, "content", content);
            const bool has_r = find_json_string_field(delta_obj, "reasoning_content", reasoning);
            if ((!has_c || content.empty()) && (!has_r || reasoning.empty())) {
                return;
            }
            const auto now = Clock::now();
            if (!got_first) {
                got_first = true;
                t_first = now;
            }
            t_last = now;
            ++st.delta_events;
            if (!reasoning.empty()) st.output_text.append(reasoning);
            if (!content.empty()) st.output_text.append(content);
        });

    const auto t_end = Clock::now();
    st.total_ms = ms_since(t_start, t_end);
    if (!http.error.empty()) {
        st.error = http.error;
        return st;
    }
    if (http.status_code < 200 || http.status_code >= 300) {
        st.error = "HTTP " + std::to_string(http.status_code) + ": " + http.body;
        return st;
    }
    if (st.prompt_tokens == 0U) {
        st.prompt_tokens = approx_prompt_tokens;
    }
    if (st.completion_tokens == 0U) {
        st.completion_tokens = st.delta_events;
    }
    if (got_first) {
        st.ttft_ms = ms_since(t_start, t_first);
        st.decode_ms = ms_since(t_first, t_last);
        if (st.completion_tokens > 1U && st.decode_ms < 0.05) {
            st.decode_ms = std::max(st.decode_ms, ms_since(t_first, t_end));
        }
        if (st.ttft_ms > 0.0) {
            st.prefill_tok_s = static_cast<double>(st.prompt_tokens) * 1000.0 / st.ttft_ms;
        }
        if (st.completion_tokens > 1U && st.decode_ms > 0.0) {
            st.decode_tok_s =
                static_cast<double>(st.completion_tokens - 1U) * 1000.0 / st.decode_ms;
        }
    }
    st.output_sha256 = bench_sha256_hex(st.output_text);
    st.ok = true;
    return st;
}

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = (p / 100.0) * static_cast<double>(vals.size() - 1U);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(vals.size() - 1U, lo + 1U);
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

} // namespace

std::string bench_sha256_hex(const std::string& s) {
    const auto d = udf::core::sha256(
        reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        out[i * 2] = kHex[(d[i] >> 4) & 0x0F];
        out[i * 2 + 1] = kHex[d[i] & 0x0F];
    }
    return out;
}

std::string make_deterministic_code_corpus(std::uint32_t approx_tokens, std::uint32_t seed) {
    // Code with identifiers, operators and literals tokenizes densely (~1.7–2 chars/tok).
    std::uint32_t st = seed ^ 0xA5A55A5AU;
    std::ostringstream oss;
    const std::size_t target_chars = static_cast<std::size_t>(approx_tokens) * 2U;
    std::uint32_t idx = 0;
    while (oss.str().size() < target_chars) {
        const std::uint32_t r = splitmix32(st);
        const std::uint32_t a = (r & 0xFFU) + 1U;
        const std::uint32_t b = ((r >> 8U) & 0xFFU) + 3U;
        oss << "int fn_" << seed << "_" << idx << "(int x) { "
            << "int y = x * " << a << " + " << b << "; "
            << "return (y ^ (y >> 3)) & 0x7fff; }\n";
        ++idx;
    }
    std::string text = oss.str();
    if (text.size() > target_chars) {
        text.resize(target_chars);
    }
    return text;
}

bool run_bench_suites(const ParsedHttpUrl& base,
                      const std::string& model_id,
                      const BenchOptions& opts,
                      BenchReport& report,
                      std::string& err) {
    report.model_id = model_id;
    report.gen_tokens = opts.gen_tokens;
    report.agent_prefix_tokens = opts.agent_prefix_tokens;
    report.agent_turns = opts.agent_turns;
    report.clients = opts.clients;
    report.warmup = opts.warmup;

    // Warmup requests (untimed).
    for (std::uint32_t w = 0; w < opts.warmup; ++w) {
        std::vector<ChatMessage> msgs = {
            {"user", "Warmup check: briefly summarize " + make_deterministic_code_corpus(64U, 900U + w)},
        };
        const auto st = run_chat_stream(base, model_id, opts.api_key, msgs, 8U, 70U);
        if (!st.ok) {
            err = "Warmup request failed: " + st.error;
            return false;
        }
    }

    if (opts.run_single) {
        report.has_single = true;
        report.single.clear();
        for (const std::uint32_t target_pt : opts.prompt_tokens) {
            const std::string corpus = make_deterministic_code_corpus(target_pt, 42U + target_pt);
            std::vector<ChatMessage> msgs = {
                {"system", "You are a concise C++ systems engineer."},
                {"user", "Analyze the following code and explain any optimization opportunities:\n\n" + corpus},
            };
            const auto st = run_chat_stream(base, model_id, opts.api_key, msgs, opts.gen_tokens, target_pt);
            BenchSingleResult r;
            r.target_prompt_tokens = target_pt;
            r.prompt_tokens = st.prompt_tokens;
            r.completion_tokens = st.completion_tokens;
            r.cached_tokens = st.cached_tokens;
            r.ttft_ms = st.ttft_ms;
            r.prefill_tok_s = st.prefill_tok_s;
            r.decode_tok_s = st.decode_tok_s;
            r.total_ms = st.total_ms;
            r.output_sha256 = st.output_sha256;
            r.error = st.error;
            if (!st.ok) {
                err = "Single suite failed at prompt_tokens=" + std::to_string(target_pt) + ": " + st.error;
                return false;
            }
            report.single.push_back(std::move(r));
        }
    }

    if (opts.run_agent) {
        report.has_agent = true;
        report.agent = BenchAgentResult{};
        report.agent.prefix_tokens = opts.agent_prefix_tokens;
        const std::string sys_prefix =
            "Repository context for multi-turn agent benchmark:\n\n" +
            make_deterministic_code_corpus(opts.agent_prefix_tokens, 777U);
        std::vector<ChatMessage> history;
        history.push_back({"system", sys_prefix});

        for (std::uint32_t t = 0; t < opts.agent_turns; ++t) {
            const std::string tool_obs =
                "Tool output [turn " + std::to_string(t + 1U) + "]:\n" +
                make_deterministic_code_corpus(256U, 1000U + t);
            history.push_back({"user", tool_obs + "\nSummarize the key change in 2 sentences."});
            const std::uint32_t approx_pt = opts.agent_prefix_tokens + (t + 1U) * 280U;
            const auto st = run_chat_stream(base, model_id, opts.api_key, history,
                                            std::min<std::uint32_t>(opts.gen_tokens, 64U), approx_pt);
            if (!st.ok) {
                err = "Agent suite failed at turn " + std::to_string(t + 1U) + ": " + st.error;
                return false;
            }
            BenchAgentTurnResult tr;
            tr.turn_idx = t + 1U;
            tr.prompt_tokens = st.prompt_tokens;
            tr.cached_tokens = st.cached_tokens;
            tr.completion_tokens = st.completion_tokens;
            tr.ttft_ms = st.ttft_ms;
            tr.decode_tok_s = st.decode_tok_s;
            tr.total_ms = st.total_ms;
            tr.output_sha256 = st.output_sha256;
            report.agent.turns.push_back(std::move(tr));
            history.push_back({"assistant", st.output_text.empty() ? "OK." : st.output_text});
        }
        if (report.agent.turns.size() >= 2U) {
            double warm_sum = 0.0;
            for (std::size_t i = 1; i < report.agent.turns.size(); ++i) {
                warm_sum += report.agent.turns[i].ttft_ms;
            }
            const double warm_avg = warm_sum / static_cast<double>(report.agent.turns.size() - 1U);
            if (warm_avg > 0.0) {
                report.agent.ttft_speedup = report.agent.turns[0].ttft_ms / warm_avg;
            }
        }
    }

    if (opts.run_concurrent) {
        report.has_concurrent = true;
        report.concurrent = BenchConcurrentResult{};
        report.concurrent.clients = opts.clients;

        const std::string shared_prefix =
            "Shared reference code:\n\n" +
            make_deterministic_code_corpus(std::min<std::uint32_t>(512U, opts.agent_prefix_tokens), 555U);

        std::mutex mu;
        std::vector<double> ttfts;
        std::vector<double> tpots;
        std::atomic<std::uint32_t> ok_count{0};
        std::atomic<std::uint32_t> err_count{0};
        std::atomic<std::uint64_t> total_comp{0};

        std::vector<std::thread> workers;
        workers.reserve(opts.clients);
        const auto wall_start = Clock::now();
        for (std::uint32_t c = 0; c < opts.clients; ++c) {
            workers.emplace_back([&, c]() {
                std::vector<ChatMessage> msgs = {
                    {"system", shared_prefix},
                    {"user", "Client task #" + std::to_string(c + 1U) + ": review function fn_555_" +
                             std::to_string(c) + " and suggest one improvement."},
                };
                const auto st = run_chat_stream(base, model_id, opts.api_key, msgs,
                                                opts.gen_tokens, 540U);
                if (!st.ok) {
                    err_count.fetch_add(1U, std::memory_order_relaxed);
                    return;
                }
                ok_count.fetch_add(1U, std::memory_order_relaxed);
                total_comp.fetch_add(st.completion_tokens, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(mu);
                ttfts.push_back(st.ttft_ms);
                if (st.completion_tokens > 1U && st.decode_ms > 0.0) {
                    tpots.push_back(st.decode_ms / static_cast<double>(st.completion_tokens - 1U));
                }
            });
        }
        for (auto& th : workers) {
            th.join();
        }
        const auto wall_end = Clock::now();
        report.concurrent.requests_ok = ok_count.load();
        report.concurrent.errors = err_count.load();
        report.concurrent.total_completion_tokens = total_comp.load();
        report.concurrent.wall_ms = ms_since(wall_start, wall_end);
        if (report.concurrent.wall_ms > 0.0) {
            report.concurrent.agg_decode_tok_s =
                static_cast<double>(report.concurrent.total_completion_tokens) * 1000.0 /
                report.concurrent.wall_ms;
        }
        report.concurrent.ttft_p50_ms = percentile(ttfts, 50.0);
        report.concurrent.ttft_p95_ms = percentile(ttfts, 95.0);
        report.concurrent.tpot_p50_ms = percentile(tpots, 50.0);
        report.concurrent.tpot_p95_ms = percentile(tpots, 95.0);
    }

    if (opts.run_agent_think_branch) {
        report.has_think_branch = true;
        report.think_branch = BenchThinkBranchResult{};
        report.think_branch.prefix_tokens = opts.agent_prefix_tokens;
        report.think_branch.clients = opts.clients;

        const std::string shared_prefix =
            "System codebase snapshot for concurrent thinking-agent analysis:\n\n" +
            make_deterministic_code_corpus(opts.agent_prefix_tokens, 777U);

        std::vector<std::vector<ChatMessage>> client_msgs(opts.clients);
        for (std::uint32_t c = 0; c < opts.clients; ++c) {
            client_msgs[c].push_back({"system", shared_prefix});
        }

        const std::uint32_t turns = std::max<std::uint32_t>(1U, opts.agent_turns);
        for (std::uint32_t t = 0; t < turns; ++t) {
            std::vector<std::string> texts(opts.clients);
            std::vector<std::uint32_t> prompt_toks(opts.clients, 0U);
            std::vector<std::uint32_t> cached_toks(opts.clients, 0U);
            std::vector<double> ttfts;
            std::atomic<std::uint32_t> ok_count{0};
            std::atomic<std::uint64_t> comp_sum{0};
            std::mutex mu;

            const auto wall_start = Clock::now();
            std::vector<std::thread> workers;
            workers.reserve(opts.clients);
            for (std::uint32_t c = 0; c < opts.clients; ++c) {
                client_msgs[c].push_back(
                    {"user", "Turn " + std::to_string(t + 1U) + " branch #" +
                             std::to_string(c + 1U) + ": inspect fn_777_" +
                             std::to_string(c + t) + " and output a concise summary."});
                workers.emplace_back([&, c]() {
                    const auto st = run_chat_stream(base, model_id, opts.api_key,
                                                    client_msgs[c], opts.gen_tokens, 700U + t);
                    if (!st.ok) return;
                    ok_count.fetch_add(1U, std::memory_order_relaxed);
                    comp_sum.fetch_add(st.completion_tokens, std::memory_order_relaxed);
                    texts[c] = st.output_text;
                    prompt_toks[c] = st.prompt_tokens;
                    cached_toks[c] = st.cached_tokens;
                    std::lock_guard<std::mutex> lk(mu);
                    ttfts.push_back(st.ttft_ms);
                });
            }
            for (auto& th : workers) th.join();
            const double wall_ms = ms_since(wall_start, Clock::now());

            // Strip any `<think>...</think>` blocks before appending visible answer for next turn.
            std::string combined;
            std::uint64_t pt_sum = 0, ct_sum = 0;
            for (std::uint32_t c = 0; c < opts.clients; ++c) {
                std::string vis = texts[c];
                while (true) {
                    const auto a = vis.find("<think>");
                    if (a == std::string::npos) break;
                    const auto b = vis.find("</think>", a);
                    if (b == std::string::npos) {
                        vis.erase(a);
                        break;
                    }
                    vis.erase(a, (b + 8U) - a);
                }
                client_msgs[c].push_back({"assistant", vis});
                combined += "[c" + std::to_string(c) + "]" + vis + "\n";
                pt_sum += prompt_toks[c];
                ct_sum += cached_toks[c];
            }

            BenchThinkBranchTurnResult tr;
            tr.turn_idx = t + 1U;
            tr.clients = opts.clients;
            tr.ok = ok_count.load();
            tr.avg_prompt_tokens = opts.clients ? static_cast<std::uint32_t>(pt_sum / opts.clients) : 0U;
            tr.avg_cached_tokens = opts.clients ? static_cast<std::uint32_t>(ct_sum / opts.clients) : 0U;
            tr.ttft_p50_ms = percentile(ttfts, 50.0);
            tr.ttft_p95_ms = percentile(ttfts, 95.0);
            tr.agg_decode_tok_s = wall_ms > 0.0 ? (static_cast<double>(comp_sum.load()) * 1000.0 / wall_ms) : 0.0;
            tr.combined_sha256 = bench_sha256_hex(combined);
            report.think_branch.turns.push_back(std::move(tr));
        }

        if (report.think_branch.turns.size() >= 2U) {
            double warm_sum = 0.0;
            for (std::size_t i = 1; i < report.think_branch.turns.size(); ++i) {
                warm_sum += report.think_branch.turns[i].ttft_p50_ms;
            }
            const double warm_avg = warm_sum / static_cast<double>(report.think_branch.turns.size() - 1U);
            if (warm_avg > 0.0) {
                report.think_branch.ttft_speedup = report.think_branch.turns[0].ttft_p50_ms / warm_avg;
            }
        }
    }

    return true;
}

std::string format_bench_markdown(const BenchReport& r) {
    std::ostringstream oss;
    oss << "\n### weft bench summary (v" << r.weft_version << ", mode=" << r.mode
        << ", model=" << r.model_id << ")\n";
    if (!r.kv_type.empty() || !r.gpus.empty()) {
        oss << "- backend=`" << r.hardware.backend << "` | gpus=`" << r.gpus
            << "` | kv=`" << r.kv_type << "` | tiered=`" << (r.kv_tiered ? "true" : "false")
            << "` | vram_budget=`" << (r.vram_budget.empty() ? "auto" : r.vram_budget) << "`\n";
    }
    if (r.has_single) {
        oss << "\n#### Single\n"
            << "| target_pt | prompt_tok | comp_tok | ttft_ms | prefill_tok/s | decode_tok/s | total_ms | sha256 |\n"
            << "|---:|---:|---:|---:|---:|---:|---:|:---|\n";
        for (const auto& s : r.single) {
            oss << "| " << s.target_prompt_tokens
                << " | " << s.prompt_tokens
                << " | " << s.completion_tokens
                << " | " << fmt_num(s.ttft_ms)
                << " | " << fmt_num(s.prefill_tok_s, 1)
                << " | " << fmt_num(s.decode_tok_s, 2)
                << " | " << fmt_num(s.total_ms, 1)
                << " | `" << s.output_sha256.substr(0, 12) << "` |\n";
        }
    }
    if (r.has_agent) {
        oss << "\n#### Agent (prefix=" << r.agent.prefix_tokens
            << ", ttft_speedup=" << fmt_num(r.agent.ttft_speedup, 2) << "x)\n"
            << "| turn | prompt_tok | cached_tok | comp_tok | ttft_ms | decode_tok/s | total_ms |\n"
            << "|---:|---:|---:|---:|---:|---:|---:|\n";
        for (const auto& t : r.agent.turns) {
            oss << "| " << t.turn_idx
                << " | " << t.prompt_tokens
                << " | " << t.cached_tokens
                << " | " << t.completion_tokens
                << " | " << fmt_num(t.ttft_ms)
                << " | " << fmt_num(t.decode_tok_s, 2)
                << " | " << fmt_num(t.total_ms, 1) << " |\n";
        }
    }
    if (r.has_concurrent) {
        const auto& c = r.concurrent;
        oss << "\n#### Concurrent\n"
            << "| clients | ok | errors | total_comp | wall_ms | agg_decode_tok/s | ttft_p50_ms | ttft_p95_ms | tpot_p50_ms | tpot_p95_ms |\n"
            << "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
            << "| " << c.clients
            << " | " << c.requests_ok
            << " | " << c.errors
            << " | " << c.total_completion_tokens
            << " | " << fmt_num(c.wall_ms, 1)
            << " | " << fmt_num(c.agg_decode_tok_s, 2)
            << " | " << fmt_num(c.ttft_p50_ms)
            << " | " << fmt_num(c.ttft_p95_ms)
            << " | " << fmt_num(c.tpot_p50_ms)
            << " | " << fmt_num(c.tpot_p95_ms) << " |\n";
    }
    if (r.has_think_branch) {
        const auto& tb = r.think_branch;
        oss << "\n#### Agent Think Branch (prefix=" << tb.prefix_tokens
            << ", clients=" << tb.clients
            << ", ttft_speedup=" << fmt_num(tb.ttft_speedup, 2) << "x)\n"
            << "| turn | ok | avg_prompt | avg_cached | ttft_p50_ms | ttft_p95_ms | agg_decode_tok/s | sha256 |\n"
            << "|---:|---:|---:|---:|---:|---:|---:|:---|\n";
        for (const auto& t : tb.turns) {
            oss << "| " << t.turn_idx
                << " | " << t.ok
                << " | " << t.avg_prompt_tokens
                << " | " << t.avg_cached_tokens
                << " | " << fmt_num(t.ttft_p50_ms)
                << " | " << fmt_num(t.ttft_p95_ms)
                << " | " << fmt_num(t.agg_decode_tok_s, 2)
                << " | `" << t.combined_sha256.substr(0, 12) << "` |\n";
        }
    }
    return oss.str();
}

std::string serialize_bench_json(const BenchReport& r) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{\n"
        << "  \"schema_version\": " << r.schema_version << ",\n"
        << "  \"weft_version\": \"" << json_escape(r.weft_version) << "\",\n"
        << "  \"mode\": \"" << json_escape(r.mode) << "\",\n"
        << "  \"model\": \"" << json_escape(r.model_id) << "\",\n"
        << "  \"url\": \"" << json_escape(r.target_url) << "\",\n"
        << "  \"hardware\": {\n"
        << "    \"backend\": \"" << json_escape(r.hardware.backend) << "\",\n"
        << "    \"host_stream_bw_gbps\": " << r.hardware.host_stream_bw_gbps << ",\n"
        << "    \"cpu_w4a8_bw_gbps\": " << r.hardware.cpu_w4a8_bw_gbps << ",\n"
        << "    \"gpu_vram_bw_gbps\": " << r.hardware.gpu_vram_bw_gbps << "\n"
        << "  },\n"
        << "  \"config\": {\n"
        << "    \"gpus\": \"" << json_escape(r.gpus) << "\",\n"
        << "    \"vram_budget\": \"" << json_escape(r.vram_budget) << "\",\n"
        << "    \"kv_type\": \"" << json_escape(r.kv_type) << "\",\n"
        << "    \"kv_tiered\": " << (r.kv_tiered ? "true" : "false") << ",\n"
        << "    \"gen_tokens\": " << r.gen_tokens << ",\n"
        << "    \"agent_prefix_tokens\": " << r.agent_prefix_tokens << ",\n"
        << "    \"agent_turns\": " << r.agent_turns << ",\n"
        << "    \"clients\": " << r.clients << ",\n"
        << "    \"warmup\": " << r.warmup << "\n"
        << "  },\n"
        << "  \"planner_summary\": \"" << json_escape(r.planner_summary) << "\",\n"
        << "  \"single\": [";
    for (std::size_t i = 0; i < r.single.size(); ++i) {
        const auto& s = r.single[i];
        if (i > 0) oss << ",";
        oss << "\n    {"
            << "\"target_prompt_tokens\": " << s.target_prompt_tokens << ", "
            << "\"prompt_tokens\": " << s.prompt_tokens << ", "
            << "\"completion_tokens\": " << s.completion_tokens << ", "
            << "\"cached_tokens\": " << s.cached_tokens << ", "
            << "\"ttft_ms\": " << s.ttft_ms << ", "
            << "\"prefill_tok_s\": " << s.prefill_tok_s << ", "
            << "\"decode_tok_s\": " << s.decode_tok_s << ", "
            << "\"total_ms\": " << s.total_ms << ", "
            << "\"output_sha256\": \"" << json_escape(s.output_sha256) << "\""
            << "}";
    }
    if (!r.single.empty()) oss << "\n  ";
    oss << "],\n";

    oss << "  \"agent\": {\n"
        << "    \"prefix_tokens\": " << r.agent.prefix_tokens << ",\n"
        << "    \"ttft_speedup\": " << r.agent.ttft_speedup << ",\n"
        << "    \"turns\": [";
    for (std::size_t i = 0; i < r.agent.turns.size(); ++i) {
        const auto& t = r.agent.turns[i];
        if (i > 0) oss << ",";
        oss << "\n      {"
            << "\"turn_idx\": " << t.turn_idx << ", "
            << "\"prompt_tokens\": " << t.prompt_tokens << ", "
            << "\"cached_tokens\": " << t.cached_tokens << ", "
            << "\"completion_tokens\": " << t.completion_tokens << ", "
            << "\"ttft_ms\": " << t.ttft_ms << ", "
            << "\"decode_tok_s\": " << t.decode_tok_s << ", "
            << "\"total_ms\": " << t.total_ms << ", "
            << "\"output_sha256\": \"" << json_escape(t.output_sha256) << "\""
            << "}";
    }
    if (!r.agent.turns.empty()) oss << "\n    ";
    oss << "]\n  },\n";

    const auto& c = r.concurrent;
    oss << "  \"concurrent\": {\n"
        << "    \"clients\": " << c.clients << ",\n"
        << "    \"requests_ok\": " << c.requests_ok << ",\n"
        << "    \"errors\": " << c.errors << ",\n"
        << "    \"total_completion_tokens\": " << c.total_completion_tokens << ",\n"
        << "    \"wall_ms\": " << c.wall_ms << ",\n"
        << "    \"agg_decode_tok_s\": " << c.agg_decode_tok_s << ",\n"
        << "    \"ttft_p50_ms\": " << c.ttft_p50_ms << ",\n"
        << "    \"ttft_p95_ms\": " << c.ttft_p95_ms << ",\n"
        << "    \"tpot_p50_ms\": " << c.tpot_p50_ms << ",\n"
        << "    \"tpot_p95_ms\": " << c.tpot_p95_ms << "\n"
        << "  },\n";

    const auto& tb = r.think_branch;
    oss << "  \"think_branch\": {\n"
        << "    \"prefix_tokens\": " << tb.prefix_tokens << ",\n"
        << "    \"clients\": " << tb.clients << ",\n"
        << "    \"ttft_speedup\": " << tb.ttft_speedup << ",\n"
        << "    \"turns\": [";
    for (std::size_t i = 0; i < tb.turns.size(); ++i) {
        const auto& t = tb.turns[i];
        if (i > 0) oss << ",";
        oss << "\n      {"
            << "\"turn_idx\": " << t.turn_idx << ", "
            << "\"clients\": " << t.clients << ", "
            << "\"ok\": " << t.ok << ", "
            << "\"avg_prompt_tokens\": " << t.avg_prompt_tokens << ", "
            << "\"avg_cached_tokens\": " << t.avg_cached_tokens << ", "
            << "\"ttft_p50_ms\": " << t.ttft_p50_ms << ", "
            << "\"ttft_p95_ms\": " << t.ttft_p95_ms << ", "
            << "\"agg_decode_tok_s\": " << t.agg_decode_tok_s << ", "
            << "\"combined_sha256\": \"" << json_escape(t.combined_sha256) << "\""
            << "}";
    }
    if (!tb.turns.empty()) oss << "\n    ";
    oss << "]\n  }\n}\n";
    return oss.str();
}

bool compare_bench_reports(const BenchReport& current,
                           const std::string& baseline_json,
                           double max_decode_drop_pct,
                           double max_ttft_regress_pct,
                           bool require_exact_hash,
                           std::string& out_table,
                           std::string& err) {
    if (!json_body_is_object(baseline_json)) {
        err = "Baseline JSON is not a valid object";
        return false;
    }

    std::ostringstream tbl;
    tbl << "\n### Regression Compare (max_decode_drop=" << fmt_num(max_decode_drop_pct, 1)
        << "%, max_ttft_regress=" << fmt_num(max_ttft_regress_pct, 1)
        << "%, exact_hash=" << (require_exact_hash ? "true" : "false") << ")\n"
        << "| check | baseline | current | delta | status |\n"
        << "|:---|---:|---:|---:|:---:|\n";

    bool all_pass = true;

    std::string_view base_single_arr;
    if (current.has_single && find_json_array_slice(baseline_json, "single", base_single_arr)) {
        // Walk objects in baseline.single array.
        std::size_t p = skip_ws(base_single_arr, 1);
        while (p < base_single_arr.size() && base_single_arr[p] == '{') {
            const std::size_t obj_end = skip_json_value(base_single_arr, p);
            const std::string_view obj = base_single_arr.substr(p, obj_end - p);
            double b_target = 0, b_dec = 0, b_ttft = 0;
            std::string b_hash;
            find_json_number_field(obj, "target_prompt_tokens", b_target);
            find_json_number_field(obj, "decode_tok_s", b_dec);
            find_json_number_field(obj, "ttft_ms", b_ttft);
            find_json_string_field(obj, "output_sha256", b_hash);

            for (const auto& cur : current.single) {
                if (cur.target_prompt_tokens != static_cast<std::uint32_t>(b_target)) continue;
                const std::string tag = "single@" + std::to_string(cur.target_prompt_tokens);
                if (b_dec > 0.0) {
                    const double drop_pct = (b_dec - cur.decode_tok_s) * 100.0 / b_dec;
                    const bool ok = (drop_pct <= max_decode_drop_pct);
                    if (!ok) all_pass = false;
                    tbl << "| " << tag << " decode_tok/s | " << fmt_num(b_dec)
                        << " | " << fmt_num(cur.decode_tok_s)
                        << " | " << fmt_num(-drop_pct, 2) << "% | "
                        << (ok ? "PASS" : "FAIL") << " |\n";
                }
                if (b_ttft > 0.0) {
                    const double inc_pct = (cur.ttft_ms - b_ttft) * 100.0 / b_ttft;
                    const bool ok = (inc_pct <= max_ttft_regress_pct);
                    if (!ok) all_pass = false;
                    tbl << "| " << tag << " ttft_ms | " << fmt_num(b_ttft)
                        << " | " << fmt_num(cur.ttft_ms)
                        << " | " << fmt_num(inc_pct, 2) << "% | "
                        << (ok ? "PASS" : "FAIL") << " |\n";
                }
                if (require_exact_hash && !b_hash.empty()) {
                    const bool ok = (cur.output_sha256 == b_hash);
                    if (!ok) all_pass = false;
                    tbl << "| " << tag << " sha256 | `" << b_hash.substr(0, 12)
                        << "` | `" << cur.output_sha256.substr(0, 12)
                        << "` | " << (ok ? "match" : "DIFF") << " | "
                        << (ok ? "PASS" : "FAIL") << " |\n";
                }
            }
            p = skip_ws(base_single_arr, obj_end);
            if (p < base_single_arr.size() && base_single_arr[p] == ',') {
                p = skip_ws(base_single_arr, p + 1);
            }
        }
    }

    std::string_view base_conc_obj;
    if (current.has_concurrent && find_json_object_slice(baseline_json, "concurrent", base_conc_obj)) {
        double b_agg = 0, b_p50 = 0;
        find_json_number_field(base_conc_obj, "agg_decode_tok_s", b_agg);
        find_json_number_field(base_conc_obj, "ttft_p50_ms", b_p50);
        if (b_agg > 0.0) {
            const double drop_pct = (b_agg - current.concurrent.agg_decode_tok_s) * 100.0 / b_agg;
            const bool ok = (drop_pct <= max_decode_drop_pct);
            if (!ok) all_pass = false;
            tbl << "| concurrent agg_decode_tok/s | " << fmt_num(b_agg)
                << " | " << fmt_num(current.concurrent.agg_decode_tok_s)
                << " | " << fmt_num(-drop_pct, 2) << "% | "
                << (ok ? "PASS" : "FAIL") << " |\n";
        }
        if (b_p50 > 0.0) {
            const double inc_pct = (current.concurrent.ttft_p50_ms - b_p50) * 100.0 / b_p50;
            const bool ok = (inc_pct <= max_ttft_regress_pct);
            if (!ok) all_pass = false;
            tbl << "| concurrent ttft_p50_ms | " << fmt_num(b_p50)
                << " | " << fmt_num(current.concurrent.ttft_p50_ms)
                << " | " << fmt_num(inc_pct, 2) << "% | "
                << (ok ? "PASS" : "FAIL") << " |\n";
        }
    }

    out_table = tbl.str();
    return all_pass;
}

} // namespace weft
