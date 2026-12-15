#pragma once

// Remote model download endpoints for `weft serve`:
//   POST   /v1/models/download
//   GET    /v1/models/downloads
//   DELETE /v1/models/downloads/{id}
//   POST   /v1/models/downloads/{id}/cancel

#include <string>

#include "serve/api_control.hpp"
#include "serve/model_downloader.hpp"
#include "udf/pal/http_server.hpp"

namespace weft {

[[nodiscard]] ControlResult handle_download_request(const udf::pal::HttpRequest& req,
                                                    ModelDownloader& downloader);

}  // namespace weft
