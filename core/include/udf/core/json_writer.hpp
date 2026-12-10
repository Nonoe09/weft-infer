#pragma once

#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace udf::core {

/// Zero-dependency deterministic JSON serializer with finite-float safety and proper escaping.
class JsonWriter {
public:
    explicit JsonWriter(bool pretty = true, int indent_width = 2);

    void begin_object();
    void end_object();
    void begin_array();
    void end_array();

    void key(std::string_view name);

    void value_null();
    void value_bool(bool v);
    void value_int(std::int64_t v);
    void value_uint(std::uint64_t v);
    void value_double(double v, int precision = 3);
    void value_string(std::string_view v);

    void field(std::string_view name, bool v);
    void field(std::string_view name, std::int64_t v);
    void field(std::string_view name, std::uint64_t v);
    void field(std::string_view name, std::uint32_t v);
    void field(std::string_view name, double v, int precision = 3);
    void field(std::string_view name, std::string_view v);
    void field_null(std::string_view name);

    [[nodiscard]] std::string str() const;

private:
    struct ContainerState {
        bool is_object = false;
        bool has_elements = false;
    };

    void prepare_value_slot();
    void write_indent(std::size_t level);
    void write_escaped_string(std::string_view s);

    bool pretty_;
    int indent_width_;
    bool pending_key_ = false;
    std::vector<ContainerState> stack_;
    std::ostringstream out_;
};

} // namespace udf::core
