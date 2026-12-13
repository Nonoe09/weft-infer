#pragma once

// Control-plane endpoints: model discovery, load/unload and cluster shape.
//
// These stay free of socket code: each returns a small result the handler frames and
// sends, which keeps the routing table in one place and the policy testable.

#include <string>
#include <string_view>

#include "udf/pal/http_server.hpp"

namespace weft {

class ModelSupervisor;

struct ControlResult {
    bool handled = false;
    int code = 200;
    std::string status_text = "OK";
    std::string body;
};

/// Handles `/v1/models/local`, `/v1/models/load`, `/v1/models/unload` and
/// `/v1/system/cluster`. Returns `handled == false` for any other path.
[[nodiscard]] ControlResult handle_control_request(const udf::pal::HttpRequest& req,
                                                   ModelSupervisor& supervisor);

}  // namespace weft
