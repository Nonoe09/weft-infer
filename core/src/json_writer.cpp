#include "udf/core/json_writer.hpp"

#include <cmath>
#include <cstdio>
#include <iomanip>

namespace udf::core {

JsonWriter::JsonWriter(bool pretty, int indent_width)
    : pretty_(pretty), indent_width_(indent_width) {}

void JsonWriter::write_indent(std::size_t level) {
    if (!pretty_) {
        return;
    }
    out_ << '\n';
    for (std::size_t i = 0; i < level * static_cast<std::size_t>(indent_width_); ++i) {
        out_ << ' ';
    }
}

void JsonWriter::prepare_value_slot() {
    if (stack_.empty()) {
        return;
    }
    auto& top = stack_.back();
    if (top.is_object) {
        pending_key_ = false;
        return;
    }
    if (top.has_elements) {
        out_ << ',';
    }
    top.has_elements = true;
    write_indent(stack_.size());
}

void JsonWriter::begin_object() {
    prepare_value_slot();
    out_ << '{';
    stack_.push_back(ContainerState{true, false});
}

void JsonWriter::end_object() {
    const bool had_elements = !stack_.empty() && stack_.back().has_elements;
    if (!stack_.empty()) {
        stack_.pop_back();
    }
    if (had_elements) {
        write_indent(stack_.size());
    }
    out_ << '}';
}

void JsonWriter::begin_array() {
    prepare_value_slot();
    out_ << '[';
    stack_.push_back(ContainerState{false, false});
}

void JsonWriter::end_array() {
    const bool had_elements = !stack_.empty() && stack_.back().has_elements;
    if (!stack_.empty()) {
        stack_.pop_back();
    }
    if (had_elements) {
        write_indent(stack_.size());
    }
    out_ << ']';
}

void JsonWriter::key(std::string_view name) {
    if (stack_.empty() || !stack_.back().is_object) {
        return;
    }
    auto& top = stack_.back();
    if (top.has_elements) {
        out_ << ',';
    }
    top.has_elements = true;
    write_indent(stack_.size());
    write_escaped_string(name);
    out_ << (pretty_ ? ": " : ":");
    pending_key_ = true;
}

void JsonWriter::write_escaped_string(std::string_view s) {
    out_ << '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out_ << "\\\""; break;
            case '\\': out_ << "\\\\"; break;
            case '\b': out_ << "\\b"; break;
            case '\f': out_ << "\\f"; break;
            case '\n': out_ << "\\n"; break;
            case '\r': out_ << "\\r"; break;
            case '\t': out_ << "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out_ << buf;
                } else {
                    out_ << static_cast<char>(c);
                }
                break;
        }
    }
    out_ << '"';
}

void JsonWriter::value_null() {
    prepare_value_slot();
    out_ << "null";
}

void JsonWriter::value_bool(bool v) {
    prepare_value_slot();
    out_ << (v ? "true" : "false");
}

void JsonWriter::value_int(std::int64_t v) {
    prepare_value_slot();
    out_ << v;
}

void JsonWriter::value_uint(std::uint64_t v) {
    prepare_value_slot();
    out_ << v;
}

void JsonWriter::value_double(double v, int precision) {
    prepare_value_slot();
    if (!std::isfinite(v)) {
        out_ << "null";
        return;
    }
    std::ostringstream fmt;
    fmt << std::fixed << std::setprecision(precision) << v;
    out_ << fmt.str();
}

void JsonWriter::value_string(std::string_view v) {
    prepare_value_slot();
    write_escaped_string(v);
}

void JsonWriter::field(std::string_view name, bool v) {
    key(name);
    value_bool(v);
}

void JsonWriter::field(std::string_view name, std::int64_t v) {
    key(name);
    value_int(v);
}

void JsonWriter::field(std::string_view name, std::uint64_t v) {
    key(name);
    value_uint(v);
}

void JsonWriter::field(std::string_view name, std::uint32_t v) {
    key(name);
    value_uint(static_cast<std::uint64_t>(v));
}

void JsonWriter::field(std::string_view name, double v, int precision) {
    key(name);
    value_double(v, precision);
}

void JsonWriter::field(std::string_view name, std::string_view v) {
    key(name);
    value_string(v);
}

void JsonWriter::field_null(std::string_view name) {
    key(name);
    value_null();
}

std::string JsonWriter::str() const {
    return out_.str();
}

} // namespace udf::core
