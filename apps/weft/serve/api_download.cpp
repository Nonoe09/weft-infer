#include "serve/api_download.hpp"

#include <algorithm>
#include <initializer_list>
#include <string_view>

#include "serve/json_util.hpp"
#include "serve/sse_codec.hpp"

namespace weft {

namespace {

std::string extract_string(std::string_view body, std::initializer_list<const char*> keys) {
    std::size_t p = skip_ws(body, 0);
    if (p >= body.size() || body[p] != '{') return {};
    ++p;
    while (p < body.size()) {
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] == '}') break;
        if (body[p] == ',') {
            ++p;
            continue;
        }
        std::string key;
        if (!parse_json_string(body, p, key)) break;
        p = skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') break;
        p = skip_ws(body, p + 1);
        const bool wanted = std::any_of(keys.begin(), keys.end(),
                                        [&](const char* k) { return key == k; });
        if (wanted && p < body.size() && body[p] == '"') {
            std::string out;
            if (parse_json_string(body, p, out)) return out;
            return {};
        }
        p = skip_json_value(body, p);
    }
    return {};
}

ControlResult fail(int code, std::string_view status_text, std::string message,
                   const char* type) {
    ControlResult r;
    r.handled = true;
    r.code = code;
    r.status_text = std::string(status_text);
    r.body = error_json(message, type);
    return r;
}

ControlResult download_result(const DownloadStartResult& start) {
    ControlResult r;
    r.handled = true;
    r.code = start.code;
    if (start.ok) {
        r.status_text = "Accepted";
        r.body = ModelDownloader::task_json(start.task);
        return r;
    }
    if (start.code == 409) {
        r.status_text = "Conflict";
        r.body = error_json(start.error, "conflict_error");
    } else if (start.code == 507) {
        r.status_text = "Insufficient Storage";
        r.body = error_json(start.error, "insufficient_storage");
    } else if (start.code >= 500) {
        r.status_text = "Internal Server Error";
        r.body = error_json(start.error, "server_error");
    } else {
        r.status_text = "Bad Request";
        r.body = error_json(start.error, "invalid_request_error");
    }
    return r;
}

}  // namespace

ControlResult handle_download_request(const udf::pal::HttpRequest& req,
                                      ModelDownloader& downloader) {
    const std::string_view path =
        std::string_view(req.target).substr(0, req.target.find('?'));

    if (path == "/v1/models/download") {
        if (req.method != "POST") {
            return fail(405, "Method Not Allowed", "method not allowed", "invalid_request_error");
        }
        if (!json_body_is_object(req.body)) {
            return fail(400, "Bad Request", "request body must be a JSON object",
                        "invalid_request_error");
        }
        DownloadStartRequest start;
        start.repo_id = extract_string(req.body, {"repo_id", "repo"});
        start.filename = extract_string(req.body, {"filename", "file"});
        start.mmproj_filename = extract_string(req.body, {"mmproj_filename", "mmproj"});
        start.mirror = extract_string(req.body, {"mirror"});
        start.model_id = extract_string(req.body, {"model_id", "id"});
        if (start.repo_id.empty()) {
            return fail(400, "Bad Request", "missing repo_id", "invalid_request_error");
        }
        if (start.filename.empty()) {
            return fail(400, "Bad Request", "missing filename", "invalid_request_error");
        }
        return download_result(downloader.start(start));
    }

    if (path == "/v1/models/downloads") {
        if (req.method != "GET") {
            return fail(405, "Method Not Allowed", "method not allowed", "invalid_request_error");
        }
        ControlResult r;
        r.handled = true;
        r.body = ModelDownloader::list_json(downloader.list(), downloader.models_dir(),
                                            downloader.disk_free_bytes());
        return r;
    }

    constexpr std::string_view kPrefix = "/v1/models/downloads/";
    if (path.rfind(kPrefix, 0) == 0 && path.size() > kPrefix.size()) {
        std::string_view rest = path.substr(kPrefix.size());
        bool cancel_verb = false;
        constexpr std::string_view kCancelSuffix = "/cancel";
        if (rest.size() > kCancelSuffix.size() &&
            rest.substr(rest.size() - kCancelSuffix.size()) == kCancelSuffix) {
            rest.remove_suffix(kCancelSuffix.size());
            cancel_verb = true;
        }
        if (rest.empty()) {
            return fail(400, "Bad Request", "missing download task id", "invalid_request_error");
        }
        const bool method_ok = cancel_verb ? (req.method == "POST")
                                           : (req.method == "DELETE" || req.method == "POST");
        if (!method_ok) {
            return fail(405, "Method Not Allowed", "method not allowed", "invalid_request_error");
        }
        if (cancel_verb && req.method != "POST") {
            return fail(405, "Method Not Allowed", "method not allowed", "invalid_request_error");
        }
        DownloadTaskSnapshot snap;
        const std::string id(rest);
        if (!downloader.cancel(id, &snap)) {
            return fail(404, "Not Found", "download task not found", "not_found");
        }
        ControlResult r;
        r.handled = true;
        r.code = 200;
        r.status_text = "OK";
        r.body = ModelDownloader::task_json(snap);
        return r;
    }

    return {};
}

}  // namespace weft
