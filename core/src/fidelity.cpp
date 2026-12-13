#include "udf/core/fidelity.hpp"

#include <cstring>

namespace udf::core {

namespace {

struct ReasonName {
    std::uint32_t bit;
    const char* name;
};

constexpr ReasonName kReasonNames[] = {
    {kFidelityColdKvInt8, "cold_kv_int8"},
    {kFidelitySparseAttention, "sparse_attention"},
    {kFidelityColdExpert, "cold_expert"},
};

}  // namespace

const char* fidelity_mode_name(FidelityMode mode) noexcept {
    return mode == FidelityMode::Approx ? "approx" : "exact";
}

std::string fidelity_reason_names(std::uint32_t reasons) {
    std::string out;
    for (const auto& r : kReasonNames) {
        if ((reasons & r.bit) == 0U) continue;
        if (!out.empty()) out += ',';
        out += r.name;
    }
    return out;
}

FidelityState fidelity_from_names(std::string_view mode, std::string_view reasons_csv) {
    FidelityState state;
    std::size_t pos = 0;
    while (pos <= reasons_csv.size() && !reasons_csv.empty()) {
        const std::size_t comma = reasons_csv.find(',', pos);
        const std::string_view token =
            reasons_csv.substr(pos, comma == std::string_view::npos ? std::string_view::npos
                                                                   : comma - pos);
        for (const auto& r : kReasonNames) {
            if (token == r.name) state.set_reason(r.bit);
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    if (mode != "approx") {
        // An "exact" claim with reasons attached is a contradiction; the header wins.
        state.mode = state.reasons == kFidelityNone ? FidelityMode::Exact : FidelityMode::Approx;
    }
    return state;
}

}  // namespace udf::core
