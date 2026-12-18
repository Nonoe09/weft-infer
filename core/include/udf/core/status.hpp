#pragma once

#include <optional>
#include <string>
#include <utility>

namespace udf::core {

/// Standardized error codes across core, pal, and backends without exceptions.
enum class StatusCode {
    Ok = 0,
    InvalidArgument,
    NotFound,
    NotSupported,
    ResourceExhausted,
    IoError,
    Timeout,
    InternalError,
};

/// Lightweight value-type status object carrying an error code and diagnostic message.
class Status {
public:
    Status() = default;
    Status(StatusCode code, std::string message)
        : code_(code), message_(std::move(message)) {}

    [[nodiscard]] static Status Ok() { return {}; }
    [[nodiscard]] static Status InvalidArgument(std::string msg) {
        return {StatusCode::InvalidArgument, std::move(msg)};
    }
    [[nodiscard]] static Status NotFound(std::string msg) {
        return {StatusCode::NotFound, std::move(msg)};
    }
    [[nodiscard]] static Status NotSupported(std::string msg) {
        return {StatusCode::NotSupported, std::move(msg)};
    }
    [[nodiscard]] static Status ResourceExhausted(std::string msg) {
        return {StatusCode::ResourceExhausted, std::move(msg)};
    }
    [[nodiscard]] static Status IoError(std::string msg) {
        return {StatusCode::IoError, std::move(msg)};
    }
    [[nodiscard]] static Status Timeout(std::string msg) {
        return {StatusCode::Timeout, std::move(msg)};
    }
    [[nodiscard]] static Status InternalError(std::string msg) {
        return {StatusCode::InternalError, std::move(msg)};
    }

    [[nodiscard]] bool ok() const noexcept { return code_ == StatusCode::Ok; }
    [[nodiscard]] StatusCode code() const noexcept { return code_; }
    [[nodiscard]] const std::string& message() const noexcept { return message_; }

private:
    StatusCode code_ = StatusCode::Ok;
    std::string message_;
};

/// Result<T> pairs a value of type T with a Status without relying on C++ exceptions.
template <typename T>
class Result {
public:
    Result(T value) : value_(std::move(value)), status_(Status::Ok()) {}
    Result(Status status) : value_(std::nullopt), status_(std::move(status)) {}

    [[nodiscard]] bool ok() const noexcept {
        return status_.ok() && value_.has_value();
    }
    [[nodiscard]] const Status& status() const noexcept { return status_; }

    [[nodiscard]] const T& value() const& { return *value_; }
    [[nodiscard]] T& value() & { return *value_; }
    [[nodiscard]] T&& value() && { return std::move(*value_); }

private:
    std::optional<T> value_;
    Status status_;
};

} // namespace udf::core
