#include "serve/protocol_openai.hpp"

#include <cstdlib>
#include <sstream>
#include <utility>

#include "serve/json_util.hpp"
#include "serve/tool_choice.hpp"
#include "udf/core/json_canonical.hpp"

namespace weft {

namespace {

struct ContentPart {
    bool image = false;
    std::string value; // text or image URL
};

struct ChatMsgIn {
    std::string role;
    std::string content;
    std::vector<ContentPart> parts;
    std::vector<ParsedToolCall> tool_calls;
    std::string tool_call_id;
    std::string name;
};

/// Extracts an `image_url` value: either a bare string or {"url": "..."}.
void parse_image_url_value(std::string_view body, std::size_t& p, std::string& out) {
    if (p >= body.size()) return;
    if (body[p] == '"') {
        (void)parse_json_string(body, p, out);
        return;
    }
    if (body[p] != '{') {
        p = skip_json_value(body, p);
        return;
    }
    ++p;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] == '}') {
            if (p < body.size()) ++p;
            return;
        }
        if (body[p] == ',') {
            ++p;
            continue;
        }
        std::string key;
        if (!parse_json_string(body, p, key)) return;
        p = skip_ws(body, p);
        if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
        if (key == "url" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, out);
        } else {
            p = skip_json_value(body, p);
        }
    }
}

/// Reads `content`, which may be a string or an array of text/image blocks.
/// Image blocks (`image_url` / `input_image`) are preserved in order.
void parse_content(std::string_view body, std::size_t& p, std::string& out,
                   std::vector<ContentPart>& parts) {
    out.clear();
    parts.clear();
    if (p >= body.size()) return;
    if (body[p] == '"') {
        (void)parse_json_string(body, p, out);
        parts.push_back(ContentPart{false, out});
        return;
    }
    if (body[p] != '[') {
        p = skip_json_value(body, p);
        return;
    }
    ++p;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p >= body.size()) return;
        if (body[p] == ']') {
            ++p;
            return;
        }
        if (body[p] == ',') {
            ++p;
            continue;
        }
        if (body[p] != '{') {
            p = skip_json_value(body, p);
            continue;
        }
        ++p;
        std::string type;
        std::string text;
        std::string image_url;
        while (p < body.size()) {
            p = skip_ws(body, p);
            if (p >= body.size()) break;
            if (body[p] == '}') {
                ++p;
                break;
            }
            if (body[p] == ',') {
                ++p;
                continue;
            }
            std::string mk;
            if (!parse_json_string(body, p, mk)) return;
            p = skip_ws(body, p);
            if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
            if (mk == "type" && p < body.size() && body[p] == '"') {
                (void)parse_json_string(body, p, type);
            } else if (mk == "text" && p < body.size() && body[p] == '"') {
                (void)parse_json_string(body, p, text);
            } else if (mk == "image_url") {
                parse_image_url_value(body, p, image_url);
            } else {
                p = skip_json_value(body, p);
            }
        }
        if (type == "image_url" || type == "input_image" || type == "image") {
            if (!image_url.empty()) {
                parts.push_back(ContentPart{true, image_url});
            }
        } else if (type.empty() || type == "text") {
            out += text;
            parts.push_back(ContentPart{false, text});
        }
    }
}

/// One `{"id","type","function":{"name","arguments"}}` entry of an assistant turn.
void parse_one_tool_call(std::string_view body, std::size_t& p, ParsedToolCall& out) {
    if (p >= body.size() || body[p] != '{') {
        p = skip_json_value(body, p);
        return;
    }
    ++p;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (body[p] == '}') {
            ++p;
            return;
        }
        if (body[p] == ',') {
            ++p;
            continue;
        }
        std::string key;
        if (!parse_json_string(body, p, key)) return;
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') return;
        p = skip_ws(body, p + 1);
        if (key == "id" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, out.id);
        } else if (key == "function" && p < body.size() && body[p] == '{') {
            ++p;
            while (p < body.size()) {
                p = skip_ws(body, p);
                if (body[p] == '}') {
                    ++p;
                    break;
                }
                if (body[p] == ',') {
                    ++p;
                    continue;
                }
                std::string fk;
                if (!parse_json_string(body, p, fk)) return;
                p = skip_ws(body, p);
                if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
                if (fk == "name" && p < body.size() && body[p] == '"') {
                    (void)parse_json_string(body, p, out.name);
                } else if (fk == "arguments") {
                    const std::size_t end = skip_json_value(body, p);
                    if (p < body.size() && body[p] == '"') {
                        std::string unwrapped;
                        std::size_t q = p;
                        if (parse_json_string(body, q, unwrapped)) out.arguments = std::move(unwrapped);
                    } else {
                        out.arguments.assign(body.substr(p, end - p));
                    }
                    p = end;
                } else {
                    p = skip_json_value(body, p);
                }
            }
        } else {
            p = skip_json_value(body, p);
        }
    }
}

void parse_tool_def(std::string_view body, std::size_t& p, ParsedToolDef& out) {
    if (p >= body.size() || body[p] != '{') {
        p = skip_json_value(body, p);
        return;
    }
    ++p;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (body[p] == '}') {
            ++p;
            return;
        }
        if (body[p] == ',') {
            ++p;
            continue;
        }
        std::string key;
        if (!parse_json_string(body, p, key)) return;
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') return;
        p = skip_ws(body, p + 1);
        if (key == "function" && p < body.size() && body[p] == '{') {
            ++p;
            while (p < body.size()) {
                p = skip_ws(body, p);
                if (body[p] == '}') {
                    ++p;
                    break;
                }
                if (body[p] == ',') {
                    ++p;
                    continue;
                }
                std::string fk;
                if (!parse_json_string(body, p, fk)) return;
                p = skip_ws(body, p);
                if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
                const std::size_t end = skip_json_value(body, p);
                if (fk == "name" && p < body.size() && body[p] == '"') {
                    (void)parse_json_string(body, p, out.name);
                } else if (fk == "description" && p < body.size() && body[p] == '"') {
                    (void)parse_json_string(body, p, out.description);
                } else if (fk == "parameters") {
                    out.input_schema.assign(body.substr(p, end - p));
                }
                p = end;
            }
        } else {
            p = skip_json_value(body, p);
        }
    }
}

std::string tools_preamble(udf::core::ChatTemplateKind kind,
                           const std::vector<ParsedToolDef>& tools) {
    std::ostringstream oss;
    // These blocks are copied from each family's shipped chat template. A Qwen2.5
    // checkpoint is trained to answer only when the contract reads exactly like this:
    // the opening sentence, the <tools> block, then the call-shape instruction *after*
    // it. Earlier revisions put the shape first and dropped the trailing block, and a 7B
    // model answered in prose ("shall I proceed?") or in a fenced code block instead of
    // emitting <tool_call>.
    if (kind == udf::core::ChatTemplateKind::Mistral) {
        oss << "[AVAILABLE_TOOLS] [";
        for (std::size_t i = 0; i < tools.size(); ++i) {
            if (i != 0) oss << ", ";
            oss << "{\"type\": \"function\", \"function\": {\"name\": \"" << tools[i].name
                << "\", \"description\": \"" << tools[i].description << "\", \"parameters\": "
                << udf::core::canonicalize_tool_schema(tools[i].input_schema) << "}}";
        }
        oss << "] [/AVAILABLE_TOOLS][INST]";
        return oss.str();
    }
    if (kind == udf::core::ChatTemplateKind::Llama3) {
        oss << "Given the following functions, please respond with a JSON for a function call "
               "with its proper arguments that best answers the given prompt.\n\n"
               "Respond in the format {\"name\": function name, \"parameters\": dictionary of "
               "argument name and its value}. Do not use variables.\n\n<tools>\n";
        for (const auto& tool : tools) {
            oss << "{\"type\": \"function\", \"function\": {\"name\": \"" << tool.name
                << "\", \"description\": \"" << tool.description << "\", \"parameters\": "
                << udf::core::canonicalize_tool_schema(tool.input_schema) << "}}\n";
        }
        oss << "</tools>";
        return oss.str();
    }
    oss << "# Tools\n\n"
           "You may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n"
           "<tools>\n";
    for (const auto& tool : tools) {
        oss << "{\"type\": \"function\", \"function\": {\"name\": \"" << tool.name
            << "\", \"description\": \"" << tool.description << "\", \"parameters\": "
            << udf::core::canonicalize_tool_schema(tool.input_schema) << "}}\n";
    }
    oss << "</tools>\n\n"
           "For each function call, return a json object with function name and arguments "
           "within <tool_call></tool_call> XML tags:\n"
           "<tool_call>\n"
           "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
           "</tool_call>";
    return oss.str();
}

}  // namespace

std::string build_tools_preamble(udf::core::ChatTemplateKind chat_kind,
                                 const std::vector<ParsedToolDef>& tools) {
    return tools_preamble(chat_kind, tools);
}

bool parse_openai_request(std::string_view body, bool is_chat,
                          udf::core::ChatTemplateKind chat_kind, ParsedOpenAiRequest& out,
                          bool thinking_model) {
    out.is_chat = is_chat;
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') {
        out.error_msg = "Request body must be a JSON object";
        return false;
    }
    ++p;

    std::vector<ChatMsgIn> messages;
    std::string completion_prompt;
    std::optional<bool> template_thinking;

    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p < body.size() && body[p] == '}') break;
        if (p < body.size() && body[p] == ',') {
            ++p;
            continue;
        }

        std::string key;
        if (!parse_json_string(body, p, key)) {
            out.error_msg = "Malformed JSON key";
            return false;
        }
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') {
            out.error_msg = "Expected ':' after JSON key";
            return false;
        }
        p = skip_ws(body, p + 1);

        if (key == "prompt" && p < body.size() && body[p] == '"') {
            (void)parse_json_string(body, p, completion_prompt);
        } else if (key == "enable_thinking" && p < body.size()) {
            if (body.substr(p, 4) == "true") {
                out.enable_thinking = true;
                p += 4;
            } else if (body.substr(p, 5) == "false") {
                out.enable_thinking = false;
                p += 5;
            } else {
                p = skip_json_value(body, p);
            }
        } else if (key == "chat_template_kwargs" && p < body.size() && body[p] == '{') {
            ++p;
            while (p < body.size()) {
                p = skip_ws(body, p);
                if (p >= body.size()) break;
                if (body[p] == '}') {
                    ++p;
                    break;
                }
                if (body[p] == ',') {
                    ++p;
                    continue;
                }
                std::string mk;
                if (!parse_json_string(body, p, mk)) break;
                p = skip_ws(body, p);
                if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
                if (mk == "enable_thinking" && p < body.size()) {
                    if (body.substr(p, 4) == "true") {
                        template_thinking = true;
                        p += 4;
                    } else if (body.substr(p, 5) == "false") {
                        template_thinking = false;
                        p += 5;
                    } else {
                        p = skip_json_value(body, p);
                    }
                } else {
                    p = skip_json_value(body, p);
                }
            }
        } else if (key == "stream" && p < body.size()) {
            if (body.substr(p, 4) == "true") {
                out.stream = true;
                p += 4;
            } else if (body.substr(p, 5) == "false") {
                out.stream = false;
                p += 5;
            } else {
                p = skip_json_value(body, p);
            }
        } else if ((key == "max_tokens" || key == "max_completion_tokens") && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.max_tokens = static_cast<std::uint32_t>(
                std::strtoul(std::string(body.substr(p, end_v - p)).c_str(), nullptr, 10));
            p = end_v;
        } else if (key == "temperature" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.temperature = std::strtof(std::string(body.substr(p, end_v - p)).c_str(), nullptr);
            p = end_v;
        } else if (key == "top_p" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.top_p = std::strtof(std::string(body.substr(p, end_v - p)).c_str(), nullptr);
            p = end_v;
        } else if (key == "top_k" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.top_k = static_cast<std::uint32_t>(
                std::strtoul(std::string(body.substr(p, end_v - p)).c_str(), nullptr, 10));
            p = end_v;
        } else if ((key == "repetition_penalty" || key == "rep_penalty") && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.rep_penalty = std::strtof(std::string(body.substr(p, end_v - p)).c_str(), nullptr);
            p = end_v;
        } else if (key == "seed" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            out.seed = std::strtoull(std::string(body.substr(p, end_v - p)).c_str(), nullptr, 10);
            p = end_v;
        } else if ((key == "priority" || key == "service_tier") && p < body.size()) {
            std::string tier;
            if (body[p] == '"') {
                (void)parse_json_string(body, p, tier);
            } else {
                p = skip_json_value(body, p);
            }
            if (tier == "interactive" || tier == "default") {
                out.priority = udf::core::RequestPriority::Interactive;
            } else if (tier == "background" || tier == "batch") {
                out.priority = udf::core::RequestPriority::Background;
            } else {
                out.priority = udf::core::RequestPriority::Agent;
            }
        } else if (key == "stream_options" && p < body.size()) {
            const std::size_t end_v = skip_json_value(body, p);
            const std::string_view slice = body.substr(p, end_v - p);
            out.include_usage = slice.find("\"include_usage\"") != std::string_view::npos &&
                                slice.find("true") != std::string_view::npos;
            p = end_v;
        } else if (key == "tool_choice" && p < body.size()) {
            if (!parse_tool_choice(body, p, out)) return false;
        } else if (key == "tools" && p < body.size() && body[p] == '[') {
            ++p;
            while (p < body.size()) {
                p = skip_ws(body, p);
                if (body[p] == ']') {
                    ++p;
                    break;
                }
                if (body[p] == ',') {
                    ++p;
                    continue;
                }
                ParsedToolDef def;
                parse_tool_def(body, p, def);
                if (!def.name.empty()) out.tools.push_back(std::move(def));
            }
        } else if (key == "stop" && p < body.size()) {
            if (body[p] == '"') {
                std::string s;
                if (parse_json_string(body, p, s) && !s.empty()) {
                    out.stop_strings.push_back(std::move(s));
                }
            } else if (body[p] == '[') {
                ++p;
                while (p < body.size()) {
                    p = skip_ws(body, p);
                    if (p < body.size() && body[p] == ']') {
                        ++p;
                        break;
                    }
                    if (p < body.size() && body[p] == ',') {
                        ++p;
                        continue;
                    }
                    if (p < body.size() && body[p] == '"') {
                        std::string s;
                        if (parse_json_string(body, p, s) && !s.empty()) {
                            out.stop_strings.push_back(std::move(s));
                        }
                    } else {
                        p = skip_json_value(body, p);
                    }
                }
            } else {
                p = skip_json_value(body, p);
            }
        } else if (key == "messages" && p < body.size() && body[p] == '[') {
            ++p;
            while (p < body.size()) {
                p = skip_ws(body, p);
                if (body[p] == ']') {
                    ++p;
                    break;
                }
                if (body[p] == ',') {
                    ++p;
                    continue;
                }
                if (body[p] != '{') {
                    p = skip_json_value(body, p);
                    continue;
                }
                ++p;
                ChatMsgIn cm;
                while (p < body.size()) {
                    p = skip_ws(body, p);
                    if (body[p] == '}') {
                        ++p;
                        break;
                    }
                    if (body[p] == ',') {
                        ++p;
                        continue;
                    }
                    std::string mk;
                    if (!parse_json_string(body, p, mk)) break;
                    p = skip_ws(body, p);
                    if (p < body.size() && body[p] == ':') p = skip_ws(body, p + 1);
                    if (mk == "role" && p < body.size() && body[p] == '"') {
                        (void)parse_json_string(body, p, cm.role);
                    } else if (mk == "content") {
                        parse_content(body, p, cm.content, cm.parts);
                    } else if (mk == "tool_call_id" && p < body.size() && body[p] == '"') {
                        (void)parse_json_string(body, p, cm.tool_call_id);
                    } else if (mk == "name" && p < body.size() && body[p] == '"') {
                        (void)parse_json_string(body, p, cm.name);
                    } else if (mk == "tool_calls" && p < body.size() && body[p] == '[') {
                        ++p;
                        while (p < body.size()) {
                            p = skip_ws(body, p);
                            if (body[p] == ']') {
                                ++p;
                                break;
                            }
                            if (body[p] == ',') {
                                ++p;
                                continue;
                            }
                            ParsedToolCall call;
                            parse_one_tool_call(body, p, call);
                            if (!call.name.empty()) cm.tool_calls.push_back(std::move(call));
                        }
                    } else {
                        p = skip_json_value(body, p);
                    }
                }
                if (!cm.role.empty()) messages.push_back(std::move(cm));
            }
        } else {
            p = skip_json_value(body, p);
        }
    }

    if (std::string choice_err; !validate_tool_choice(out, choice_err)) {
        out.error_msg = std::move(choice_err);
        return false;
    }
    out.tools_requested = !out.tools.empty() && !out.tool_choice_none;
    for (auto& tool : out.tools) {
        tool.input_schema = udf::core::canonicalize_tool_schema(tool.input_schema);
    }

    if (!is_chat) {
        if (completion_prompt.empty()) {
            out.error_msg = "Missing or empty 'prompt'";
            return false;
        }
        out.prompt_text = std::move(completion_prompt);
        return true;
    }
    if (messages.empty()) {
        out.error_msg = "Missing or empty 'messages' array";
        return false;
    }

    for (const auto& m : messages) {
        for (const auto& part : m.parts) {
            if (part.image) out.image_urls.push_back(part.value);
        }
    }
    out.has_images = !out.image_urls.empty();

    std::vector<udf::core::ChatMessage> rendered;
    rendered.reserve(messages.size() + 1);
    bool have_system = !messages.empty() && messages.front().role == "system";
    std::string system_text;
    if (have_system) system_text = messages.front().content;
    if (out.tools_requested) {
        std::string preamble = build_tools_preamble(chat_kind, out.tools);
        if (out.tool_choice == ParsedOpenAiRequest::ToolChoice::Required) {
            preamble += "\nYou must call at least one of the tools above in this turn.\n";
        } else if (out.tool_choice == ParsedOpenAiRequest::ToolChoice::Named) {
            preamble += "\nCall the function \"" + out.tool_choice_name +
                        "\" in this turn, with its arguments only.\n";
        }
        system_text = system_text.empty() ? preamble : system_text + "\n\n" + preamble;
        have_system = true;
    }
    if (have_system) {
        rendered.push_back(udf::core::ChatMessage{"system", system_text, {}, {}});
    }
    for (std::size_t i = have_system ? 1U : 0U; i < messages.size(); ++i) {
        const auto& m = messages[i];
        udf::core::ChatMessage converted;
        converted.role = m.role;
        if (!m.parts.empty()) {
            bool has_img = false;
            for (const auto& part : m.parts) {
                if (part.image) has_img = true;
            }
            if (has_img) {
                std::string rebuilt;
                for (const auto& part : m.parts) {
                    if (part.image) {
                        rebuilt += "<|vision_start|><|image_pad|><|vision_end|>";
                    } else {
                        rebuilt += part.value;
                    }
                }
                converted.content = std::move(rebuilt);
            } else {
                converted.content = m.content;
            }
        } else {
            converted.content = m.content;
        }
        converted.tool_call_id = m.tool_call_id;
        for (const auto& call : m.tool_calls) {
            converted.tool_calls.push_back(udf::core::ChatToolCall{call.id, call.name, call.arguments});
        }
        rendered.push_back(std::move(converted));
    }
    if (!out.enable_thinking.has_value() && template_thinking.has_value()) {
        out.enable_thinking = template_thinking;
    }
    out.prompt_text = udf::core::render_chat_prompt_thinking(
        chat_kind, rendered,
        have_system ? std::string_view{} : std::string_view("You are a helpful assistant."),
        thinking_model, out.enable_thinking);
    return true;
}

}  // namespace weft
