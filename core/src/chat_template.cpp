#include "udf/core/chat_template.hpp"

namespace udf::core {

namespace {

bool contains(std::string_view haystack, std::string_view needle) {
    return haystack.find(needle) != std::string_view::npos;
}

std::string lower_ascii(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c);
    }
    return out;
}

std::string_view trim_role(std::string_view role) {
    if (role == "system" || role == "user" || role == "assistant") return role;
    return "user";
}

}  // namespace

const char* chat_template_name(ChatTemplateKind kind) noexcept {
    switch (kind) {
        case ChatTemplateKind::ChatML: return "chatml";
        case ChatTemplateKind::Llama3: return "llama3";
        case ChatTemplateKind::Mistral: return "mistral";
        case ChatTemplateKind::Raw: return "raw";
    }
    return "raw";
}

ChatTemplateKind detect_chat_template(std::string_view model_type,
                                      std::string_view tokenizer_config_json) {
    if (model_type == "llama") {
        // Llama 3 vs Llama 2 is only visible in the tokenizer's added tokens.
        if (contains(tokenizer_config_json, "<|eot_id|>") ||
            contains(tokenizer_config_json, "<|start_header_id|>")) {
            return ChatTemplateKind::Llama3;
        }
        return ChatTemplateKind::Raw;
    }
    if (model_type == "mistral" || model_type == "mixtral") {
        return ChatTemplateKind::Mistral;
    }
    if (model_type == "qwen2" || model_type == "qwen3" || model_type == "qwen2_moe" ||
        model_type == "qwen3_moe" || model_type == "qwen2moe" || model_type == "qwen3moe" ||
        model_type == "qwen2.5") {
        return ChatTemplateKind::ChatML;
    }
    if (contains(tokenizer_config_json, "<|im_start|>")) return ChatTemplateKind::ChatML;
    if (contains(tokenizer_config_json, "<|eot_id|>")) return ChatTemplateKind::Llama3;
    return ChatTemplateKind::Raw;
}

bool detect_thinking_model(std::string_view model_type, std::string_view model_name,
                           std::string_view tokenizer_config_json,
                           bool has_think_token) noexcept {
    if (has_think_token) return true;
    if (contains(tokenizer_config_json, "<think>")) return true;
    const std::string haystack = lower_ascii(model_type) + " " + lower_ascii(model_name);
    if (contains(haystack, "qwen3") || contains(haystack, "qwq")) return true;
    if (contains(haystack, "deepseek-r1") || contains(haystack, "deepseek_r1") ||
        contains(haystack, "deepseek-reasoner") || contains(haystack, "deepseek_reasoner") ||
        contains(haystack, "reasoning")) {
        return true;
    }
    return false;
}

std::string render_chat_prompt(ChatTemplateKind kind,
                               const std::vector<ChatMessage>& messages,
                               std::string_view default_system) {
    std::string out;
    switch (kind) {
        case ChatTemplateKind::ChatML: {
            bool have_system = !messages.empty() && messages.front().role == "system";
            if (!have_system && !default_system.empty()) {
                out += "<|im_start|>system\n";
                out += default_system;
                out += "<|im_end|>\n";
            }
            for (const auto& m : messages) {
                if (m.role == "tool") {
                    // Qwen2.5 tool result turn.
                    out += "<|im_start|>tool\n<tool_response>\n";
                    out += m.content;
                    out += "\n</tool_response><|im_end|>\n";
                    continue;
                }
                out += "<|im_start|>";
                out += std::string(trim_role(m.role));
                out += "\n";
                out += m.content;
                for (const auto& call : m.tool_calls) {
                    out += "<tool_call>\n{\"name\":\"";
                    out += call.name;
                    out += "\",\"arguments\":";
                    out += call.arguments.empty() ? "{}" : call.arguments;
                    out += "}\n</tool_call>";
                }
                out += "<|im_end|>\n";
            }
            out += "<|im_start|>assistant\n";
            break;
        }
        case ChatTemplateKind::Llama3: {
            out += "<|begin_of_text|>";
            bool have_system = !messages.empty() && messages.front().role == "system";
            if (!have_system && !default_system.empty()) {
                out += "<|start_header_id|>system<|end_header_id|>\n\n";
                out += default_system;
                out += "<|eot_id|>";
            }
            for (const auto& m : messages) {
                if (m.role == "tool") {
                    // Llama 3.1 uses the ipython role for tool observations.
                    out += "<|start_header_id|>ipython<|end_header_id|>\n\n";
                    out += m.content;
                    out += "<|eot_id|>";
                    continue;
                }
                out += "<|start_header_id|>";
                out += std::string(trim_role(m.role));
                out += "<|end_header_id|>\n\n";
                out += m.content;
                for (const auto& call : m.tool_calls) {
                    out += "<|python_tag|>{\"name\":\"";
                    out += call.name;
                    out += "\",\"parameters\":";
                    out += call.arguments.empty() ? "{}" : call.arguments;
                    out += "}";
                }
                out += "<|eot_id|>";
            }
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            break;
        }
        case ChatTemplateKind::Mistral: {
            out += "<s>";
            bool first = true;
            std::string pending_system(default_system);
            for (const auto& m : messages) {
                if (m.role == "system") {
                    pending_system = m.content;
                    continue;
                }
                if (m.role == "assistant") {
                    out += m.content;
                    if (!m.tool_calls.empty()) {
                        out += "[TOOL_CALLS] [";
                        for (std::size_t i = 0; i < m.tool_calls.size(); ++i) {
                            if (i) out += ",";
                            out += "{\"name\":\"" + m.tool_calls[i].name + "\",\"arguments\":";
                            out += m.tool_calls[i].arguments.empty() ? "{}" : m.tool_calls[i].arguments;
                            out += "}";
                        }
                        out += "]";
                    }
                    out += "</s>";
                    first = false;
                    continue;
                }
                if (!first) out += "<s>";
                out += "[INST] ";
                if (!pending_system.empty()) {
                    out += pending_system;
                    out += "\n\n";
                    pending_system.clear();
                }
                if (m.role == "tool") {
                    out += "[TOOL_RESULTS] {\"call_id\":\"";
                    out += m.tool_call_id;
                    out += "\",\"content\":\"";
                    out += m.content;
                    out += "\"} [/TOOL_RESULTS]";
                } else {
                    out += m.content;
                }
                out += " [/INST]";
                first = false;
            }
            break;
        }
        case ChatTemplateKind::Raw: {
            for (const auto& m : messages) {
                out += m.content;
                out += "\n";
            }
            break;
        }
    }
    return out;
}

std::string render_chat_prompt(ChatTemplateKind kind, std::string_view user_prompt,
                               std::string_view system_prompt) {
    std::vector<ChatMessage> messages;
    messages.push_back(ChatMessage{"user", std::string(user_prompt)});
    return render_chat_prompt(kind, messages, system_prompt);
}

std::string render_chat_prompt_thinking(ChatTemplateKind kind,
                                        const std::vector<ChatMessage>& messages,
                                        std::string_view default_system, bool thinking_model,
                                        std::optional<bool> enable_thinking) {
    std::string out = render_chat_prompt(kind, messages, default_system);
    if (thinking_model && enable_thinking.has_value() && !enable_thinking.value()) {
        out += "<think>\n</think>\n";
    }
    return out;
}

std::string render_chat_system_prefix(ChatTemplateKind kind, std::string_view system_prompt) {
    std::string out;
    if (system_prompt.empty()) return out;
    switch (kind) {
        case ChatTemplateKind::ChatML:
            out = "<|im_start|>system\n";
            out += system_prompt;
            out += "<|im_end|>\n";
            break;
        case ChatTemplateKind::Llama3:
            out = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n";
            out += system_prompt;
            out += "<|eot_id|>";
            break;
        case ChatTemplateKind::Mistral:
            // Mistral folds the system prompt into the opening [INST] block.
            out = "<s>[INST] ";
            out += system_prompt;
            out += "\n\n";
            break;
        case ChatTemplateKind::Raw:
            out.assign(system_prompt);
            out += "\n";
            break;
    }
    return out;
}

std::string render_chat_turn_suffix(ChatTemplateKind kind, std::string_view role,
                                    std::string_view content, bool first_turn) {
    std::string out;
    switch (kind) {
        case ChatTemplateKind::ChatML:
            out = "<|im_start|>";
            out += std::string(trim_role(role));
            out += "\n";
            out += content;
            out += "<|im_end|>\n";
            break;
        case ChatTemplateKind::Llama3:
            if (first_turn && role == "user") out += "<|begin_of_text|>";
            out += "<|start_header_id|>";
            out += std::string(trim_role(role));
            out += "<|end_header_id|>\n\n";
            out += content;
            out += "<|eot_id|>";
            break;
        case ChatTemplateKind::Mistral:
            if (role == "assistant") {
                out.assign(content);
                out += "</s>";
            } else {
                out = "<s>[INST] ";
                out += content;
                out += " [/INST]";
            }
            break;
        case ChatTemplateKind::Raw:
            out.assign(content);
            out += "\n";
            break;
    }
    return out;
}

std::string render_chat_assistant_prefix(ChatTemplateKind kind) {
    switch (kind) {
        case ChatTemplateKind::ChatML: return "<|im_start|>assistant\n";
        case ChatTemplateKind::Llama3: return "<|start_header_id|>assistant<|end_header_id|>\n\n";
        case ChatTemplateKind::Mistral:
        case ChatTemplateKind::Raw: return {};
    }
    return {};
}

const char* chat_turn_end_marker(ChatTemplateKind kind) noexcept {
    switch (kind) {
        case ChatTemplateKind::ChatML: return "<|im_end|>";
        case ChatTemplateKind::Llama3: return "<|eot_id|>";
        case ChatTemplateKind::Mistral: return "</s>";
        case ChatTemplateKind::Raw: return "";
    }
    return "";
}

}  // namespace udf::core
