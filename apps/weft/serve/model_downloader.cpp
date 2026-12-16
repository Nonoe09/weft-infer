#include "serve/model_downloader.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <system_error>
#include <unordered_set>
#include <utility>

#include "serve/json_util.hpp"

#if !defined(_WIN32)
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace weft {

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kMinFreeReserve = 16ULL * kMiB;

std::int64_t monotonic_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

std::string lower_copy(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim_ws(std::string s) {
    std::size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a])) != 0) ++a;
    std::size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])) != 0) --b;
    return s.substr(a, b - a);
}

std::uint64_t parse_u64(std::string_view text) {
    std::string t;
    t.reserve(text.size());
    bool started = false;
    for (const char c : text) {
        if (std::isdigit(static_cast<unsigned char>(c)) != 0) {
            started = true;
            t.push_back(c);
        } else if (started) {
            break;
        }
    }
    if (t.empty()) return 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(t.c_str(), &end, 10);
    return end == t.c_str() ? 0 : static_cast<std::uint64_t>(v);
}

/// Extracts the total size from curl's `--dump-header` file (last redirect wins).
std::uint64_t parse_header_total(const std::filesystem::path& headers_path) {
    std::ifstream in(headers_path, std::ios::binary);
    if (!in) return 0;
    std::string line;
    std::uint64_t content_length = 0;
    std::uint64_t range_total = 0;
    while (std::getline(in, line)) {
        const std::string low = lower_copy(line);
        if (low.rfind("content-range:", 0) == 0) {
            const auto slash = line.rfind('/');
            if (slash != std::string::npos) {
                const std::uint64_t total = parse_u64(line.substr(slash + 1));
                if (total > 0) range_total = total;
            }
        } else if (low.rfind("content-length:", 0) == 0) {
            const std::uint64_t len = parse_u64(line.substr(15));
            if (len > 0) content_length = len;
        }
    }
    return range_total > 0 ? range_total : content_length;
}

struct TransferFailure {
    std::string code;
    std::string message;
    bool retryable = false;
};

bool is_retryable_transfer_exit(std::int64_t exit_code) {
    // Curl: 6/7 resolve/connect, 18 partial transfer, 28 timeout, 35 TLS connect,
    // 52 empty reply, 56 recv failure, 92 HTTP/2 stream error.
    return exit_code == 6 || exit_code == 7 || exit_code == 18 || exit_code == 28 ||
           exit_code == 35 || exit_code == 52 || exit_code == 56 || exit_code == 92;
}

TransferFailure sanitized_failure(std::int64_t exit_code, const std::filesystem::path& log_path,
                                  const std::string& mirror, bool transferred_bytes) {
    std::string log;
    if (std::ifstream in(log_path, std::ios::binary); in) {
        char buf[4096];
        in.read(buf, sizeof(buf));
        log.assign(buf, static_cast<std::size_t>(in.gcount()));
    }
    const std::string low = lower_copy(log);
    const std::string source = mirror.empty() ? std::string() : " (source: " + mirror + ")";
    auto fail = [&source](std::string code, std::string base, bool retryable = false) {
        return TransferFailure{std::move(code), std::move(base) + source, retryable};
    };
    if (low.find("404") != std::string::npos || low.find("not found") != std::string::npos) {
        return fail("mirror_not_found", "Mirror does not host this file");
    }
    if (low.find("403") != std::string::npos || low.find("forbidden") != std::string::npos) {
        return fail("mirror_forbidden", "Mirror denied access to this file");
    }
    if (low.find("401") != std::string::npos || low.find("unauthorized") != std::string::npos) {
        return fail("mirror_auth", "Mirror authentication failed");
    }
    if (exit_code == 28) {
        const bool connect_phase =
            low.find("failed to connect") != std::string::npos ||
            low.find("couldn't connect") != std::string::npos ||
            low.find("connection timed out") != std::string::npos ||
            low.find("resolving timed out") != std::string::npos ||
            low.find("connect timeout") != std::string::npos;
        const bool transfer_phase =
            low.find("operation too slow") != std::string::npos ||
            low.find("bytes received") != std::string::npos ||
            low.find("timed out after") != std::string::npos;
        if (transfer_phase || (!connect_phase && transferred_bytes)) {
            return fail("transfer_timeout", "Transfer interrupted", true);
        }
        return fail("mirror_connect_timeout", "Mirror connection timed out", true);
    }
    if (low.find("could not resolve") != std::string::npos ||
        low.find("failed to connect") != std::string::npos ||
        low.find("network is unreachable") != std::string::npos) {
        return fail("mirror_unreachable", "Cannot reach mirror", true);
    }
    if (low.find("timed out") != std::string::npos ||
        low.find("operation too slow") != std::string::npos) {
        return fail("transfer_timeout", "Transfer interrupted", true);
    }
    if (exit_code == 18 || exit_code == 52 || exit_code == 56 || exit_code == 92 ||
        low.find("transfer closed") != std::string::npos ||
        low.find("recv failure") != std::string::npos ||
        low.find("connection reset") != std::string::npos) {
        return fail("transfer_interrupted", "Transfer interrupted", true);
    }
    if (exit_code >= 128) {
        // External signal (e.g. the child was killed); keep the cached bytes for resume
        // and report a transfer interruption rather than a generic failure.
        return fail("transfer_interrupted", "Transfer interrupted", false);
    }
    if (exit_code == 22) {
        if (low.find("502") != std::string::npos || low.find("503") != std::string::npos ||
            low.find("504") != std::string::npos || low.find("500") != std::string::npos ||
            low.find("429") != std::string::npos || low.find("408") != std::string::npos) {
            return fail("mirror_unavailable", "Mirror is temporarily unavailable", true);
        }
        return fail("download_rejected", "Mirror rejected the download request");
    }
    if (exit_code == 33) return fail("range_not_supported", "Mirror does not support resume");
    if (exit_code == 47) return fail("redirect_error", "Too many mirror redirects");
    return fail("download_failed", "Download failed");
}

bool is_unrecoverable_error(const std::string& code) {
    return code == "mirror_not_found" || code == "mirror_forbidden" ||
           code == "mirror_auth" || code == "download_rejected" || code == "invalid_url";
}

std::uint64_t regular_file_size(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec)
               ? static_cast<std::uint64_t>(std::filesystem::file_size(path, ec))
               : 0;
}

struct PartMeta {
    std::string filename;
    std::string repo_id;
    std::string model_id;
    std::string mirror;
    std::uint64_t total_bytes = 0;
};

std::string meta_str_field(std::string_view body, const char* key) {
    const std::string needle = std::string("\"") + key + "\"";
    std::size_t p = body.find(needle);
    if (p == std::string_view::npos) return {};
    p = skip_ws(body, p + needle.size());
    if (p >= body.size() || body[p] != ':') return {};
    p = skip_ws(body, p + 1);
    if (p >= body.size() || body[p] != '"') return {};
    std::string out;
    (void)parse_json_string(body, p, out);
    return out;
}

std::uint64_t meta_u64_field(std::string_view body, const char* key) {
    const std::string needle = std::string("\"") + key + "\"";
    std::size_t p = body.find(needle);
    if (p == std::string_view::npos) return 0;
    p = skip_ws(body, p + needle.size());
    if (p >= body.size() || body[p] != ':') return 0;
    p = skip_ws(body, p + 1);
    std::size_t end = p;
    while (end < body.size() && std::isdigit(static_cast<unsigned char>(body[end])) != 0) ++end;
    return end > p ? parse_u64(body.substr(p, end - p)) : 0;
}

PartMeta read_part_meta(const std::filesystem::path& meta_path) {
    PartMeta out;
    std::ifstream in(meta_path, std::ios::binary);
    if (!in) return out;
    const std::string body((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    out.filename = meta_str_field(body, "filename");
    out.repo_id = meta_str_field(body, "repo_id");
    out.model_id = meta_str_field(body, "model_id");
    out.mirror = meta_str_field(body, "mirror");
    out.total_bytes = meta_u64_field(body, "total_bytes");
    return out;
}

void write_part_meta(const std::filesystem::path& meta_path, const std::string& filename,
                     const std::string& repo_id, const std::string& model_id,
                     const std::string& mirror, std::uint64_t total_bytes) {
    std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
    if (!out) return;
    out << "{\"filename\":\"" << json_escape(filename) << "\",\"repo_id\":\""
        << json_escape(repo_id) << "\",\"model_id\":\"" << json_escape(model_id)
        << "\",\"mirror\":\"" << json_escape(mirror) << "\",\"total_bytes\":"
        << total_bytes << "}\n";
}

void remove_file_quiet(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

void remove_part_and_meta(const std::filesystem::path& final_path) {
    const std::string name = final_path.filename().string();
    remove_file_quiet(final_path.parent_path() / (name + ".part"));
    remove_file_quiet(final_path.parent_path() / (name + ".part.meta"));
}

void remove_hdr_and_log(const std::filesystem::path& final_path) {
    const std::string name = final_path.filename().string();
    remove_file_quiet(final_path.parent_path() / (name + ".hdr"));
    remove_file_quiet(final_path.parent_path() / (name + ".log"));
}

void append_json_string(std::string& out, const char* key, const std::string& value) {
    out += '"';
    out += key;
    out += "\":\"";
    out += json_escape(value);
    out += '"';
}

void append_json_u64(std::string& out, const char* key, std::uint64_t value) {
    out += '"';
    out += key;
    out += "\":";
    out += std::to_string(value);
}

void append_json_i64(std::string& out, const char* key, std::int64_t value) {
    out += '"';
    out += key;
    out += "\":";
    out += std::to_string(value);
}

void append_json_double(std::string& out, const char* key, double value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f", value);
    out += '"';
    out += key;
    out += "\":";
    out += buf;
}

}  // namespace

ModelDownloader::ModelDownloader(std::string models_dir, DownloaderTestOptions test)
    : models_dir_(std::move(models_dir)),
      test_base_url_(std::move(test.base_url)),
      allow_http_(!test_base_url_.empty()) {
    connect_timeout_sec_ = test.connect_timeout_sec > 0 ? test.connect_timeout_sec : 20;
    speed_time_sec_ = test.speed_time_sec > 0 ? test.speed_time_sec : 90;
    max_attempts_ = test.max_attempts > 0 ? test.max_attempts : 8;
    backoff_ms_ = test.backoff_ms.empty()
                      ? std::vector<int>{2000, 4000, 8000, 15000, 30000, 30000, 30000}
                      : std::move(test.backoff_ms);
    if (!models_dir_.empty()) {
        std::error_code ec;
        const auto canon = std::filesystem::weakly_canonical(models_dir_, ec);
        if (!ec) models_dir_ = canon.string();
    }
    worker_ = std::thread([this]() { worker_loop(); });
}

ModelDownloader::~ModelDownloader() { shutdown(); }

void ModelDownloader::shutdown() { shutdown_impl(); }

void ModelDownloader::shutdown_impl() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stopping_ = true;
        for (auto& [id, task] : tasks_) {
            if (task->snap.status == "queued") {
                task->snap.status = "cancelled";
                task->snap.speed_bps = 0.0;
                task->snap.updated_ms = monotonic_ms();
            }
        }
        queue_.clear();
        if (active_pid_ > 0) kill_child(active_pid_);
        cv_.notify_all();
    }
    if (worker_.joinable()) worker_.join();
    std::lock_guard<std::mutex> lk(mu_);
    joined_ = true;
    active_pid_ = 0;
}

std::uint64_t ModelDownloader::disk_free_for(const std::string& dir) const {
    if (dir.empty()) return 0;
    std::error_code ec;
    const auto info = std::filesystem::space(dir, ec);
    if (ec) return 0;
    return static_cast<std::uint64_t>(info.available);
}

std::uint64_t ModelDownloader::disk_free_bytes() const { return disk_free_for(models_dir_); }

bool ModelDownloader::disk_space_sufficient(std::uint64_t free_bytes,
                                            std::uint64_t required_bytes) {
    const std::uint64_t margin = std::max<std::uint64_t>(256ULL * kMiB, required_bytes / 10ULL);
    if (required_bytes > UINT64_MAX - margin) return false;
    return free_bytes >= required_bytes + margin;
}

bool ModelDownloader::valid_mirror(const std::string& mirror) {
    return mirror == "hf" || mirror == "hf-mirror" || mirror == "modelscope";
}

bool ModelDownloader::valid_model_id(const std::string& model_id) {
    if (model_id.empty()) return true;
    if (model_id.size() > 128) return false;
    for (const char c : model_id) {
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '.' ||
                        c == '_' || c == '-' || c == ':' || c == '/';
        if (!ok) return false;
    }
    return model_id.find("..") == std::string::npos && model_id.front() != '/' &&
           model_id.back() != '/';
}

bool ModelDownloader::valid_repo_id(const std::string& repo) {
    if (repo.empty() || repo.size() > 200) return false;
    if (repo.front() == '/' || repo.back() == '/') return false;
    const auto slash = repo.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 >= repo.size()) return false;
    if (repo.find('/', slash + 1) != std::string::npos) return false;
    for (std::size_t i = 0; i < repo.size(); ++i) {
        if (i == slash) continue;
        const char c = repo[i];
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '.' ||
                        c == '_' || c == '-';
        if (!ok) return false;
    }
    const std::string owner = repo.substr(0, slash);
    const std::string name = repo.substr(slash + 1);
    if (owner == "." || owner == ".." || name == "." || name == "..") return false;
    const std::string owner_low = lower_copy(owner);
    if (owner_low == "localhost") return false;
    // Reject literal IPv4 owners (e.g. 127.0.0.1/model) as a defensive SSRF guard even
    // though the request host itself is pinned to the mirror whitelist.
    {
        int parts = 0;
        std::size_t start = 0;
        bool ipv4 = true;
        while (start <= owner.size()) {
            const std::size_t dot = owner.find('.', start);
            const std::string_view piece =
                std::string_view(owner).substr(start, dot == std::string::npos ? std::string::npos
                                                                             : dot - start);
            if (piece.empty() || piece.size() > 3U) {
                ipv4 = false;
                break;
            }
            unsigned value = 0;
            for (const char c : piece) {
                if (c < '0' || c > '9') {
                    ipv4 = false;
                    break;
                }
                value = value * 10U + static_cast<unsigned>(c - '0');
            }
            if (!ipv4 || value > 255U) {
                ipv4 = false;
                break;
            }
            ++parts;
            if (dot == std::string::npos) break;
            start = dot + 1;
        }
        if (ipv4 && parts == 4) return false;
    }
    return true;
}

bool ModelDownloader::valid_filename(const std::string& filename) {
    if (filename.empty() || filename.size() > 200) return false;
    if (filename != trim_ws(filename)) return false;
    if (filename.find("..") != std::string::npos || filename.find('/') != std::string::npos ||
        filename.find('\\') != std::string::npos || filename.find(':') != std::string::npos) {
        return false;
    }
    if (filename.front() == '.') return false;
    for (const char c : filename) {
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '.' ||
                        c == '_' || c == '-' || c == '+';
        if (!ok) return false;
    }
    const std::string low = lower_copy(filename);
    auto ends_with = [&low](const char* suffix) {
        const auto n = std::strlen(suffix);
        return low.size() > n && low.compare(low.size() - n, n, suffix) == 0;
    };
    return ends_with(".gguf") || ends_with(".safetensors") || ends_with(".json");
}

std::string ModelDownloader::build_url(const std::string& repo_id, const std::string& filename,
                                       const std::string& mirror,
                                       const std::string& test_base_url) {
    if (!valid_repo_id(repo_id) || !valid_filename(filename) || !valid_mirror(mirror)) return {};
    if (!test_base_url.empty()) {
        std::string base = test_base_url;
        while (!base.empty() && base.back() == '/') base.pop_back();
        return base + "/" + repo_id + "/" + filename;
    }
    if (mirror == "hf") {
        return "https://huggingface.co/" + repo_id + "/resolve/main/" + filename;
    }
    if (mirror == "hf-mirror") {
        return "https://hf-mirror.com/" + repo_id + "/resolve/main/" + filename;
    }
    return "https://modelscope.cn/api/v1/models/" + repo_id +
           "/repo?Revision=master&FilePath=" + filename;
}

std::string ModelDownloader::task_json(const DownloadTaskSnapshot& task) {
    std::string out = "{";
    append_json_string(out, "id", task.id);
    out += ',';
    append_json_string(out, "task_id", task.id);
    out += ',';
    append_json_string(out, "model_id", task.model_id);
    out += ',';
    append_json_string(out, "repo_id", task.repo_id);
    out += ',';
    append_json_string(out, "filename", task.filename);
    out += ',';
    append_json_string(out, "mmproj_filename", task.mmproj_filename);
    out += ',';
    append_json_string(out, "mirror", task.mirror);
    out += ',';
    append_json_string(out, "status", task.status);
    out += ',';
    append_json_u64(out, "downloaded_bytes", task.downloaded_bytes);
    out += ',';
    append_json_u64(out, "done_bytes", task.downloaded_bytes);
    out += ',';
    append_json_u64(out, "total_bytes", task.total_bytes);
    out += ',';
    append_json_double(out, "speed_bps", task.speed_bps);
    out += ',';
    append_json_string(out, "error", task.error);
    out += ',';
    append_json_string(out, "error_code", task.error_code);
    out += ',';
    append_json_string(out, "models_dir", task.models_dir);
    out += ',';
    append_json_string(out, "path", task.path);
    out += ',';
    append_json_i64(out, "created_ms", task.created_ms);
    out += ',';
    append_json_i64(out, "updated_ms", task.updated_ms);
    out += '}';
    return out;
}

std::string ModelDownloader::list_json(const std::vector<DownloadTaskSnapshot>& tasks,
                                       const std::string& models_dir,
                                       std::uint64_t disk_free_bytes) {
    std::string out = "{\"object\":\"list\",";
    append_json_string(out, "models_dir", models_dir);
    out += ',';
    append_json_u64(out, "disk_free_bytes", disk_free_bytes);
    out += ",\"data\":[";
    for (std::size_t i = 0; i < tasks.size(); ++i) {
        if (i != 0U) out += ',';
        out += task_json(tasks[i]);
    }
    out += "]}";
    return out;
}

DownloadStartResult ModelDownloader::start(const DownloadStartRequest& raw_req) {
    DownloadStartResult res;
    DownloadStartRequest req = raw_req;
    if (req.mirror.empty()) req.mirror = "hf-mirror";
    if (!valid_repo_id(req.repo_id)) {
        res.code = 400;
        res.error = "invalid repo_id";
        return res;
    }
    if (!valid_filename(req.filename)) {
        res.code = 400;
        res.error = "invalid filename";
        return res;
    }
    if (!req.mmproj_filename.empty()) {
        if (!valid_filename(req.mmproj_filename) || req.mmproj_filename == req.filename) {
            res.code = 400;
            res.error = "invalid mmproj_filename";
            return res;
        }
    }
    if (!valid_mirror(req.mirror)) {
        res.code = 400;
        res.error = "invalid mirror (expected hf, hf-mirror or modelscope)";
        return res;
    }
    if (!valid_model_id(req.model_id)) {
        res.code = 400;
        res.error = "invalid model_id";
        return res;
    }
    if (models_dir_.empty()) {
        res.code = 500;
        res.error = "models directory is not configured";
        return res;
    }
    std::error_code ec;
    std::filesystem::create_directories(models_dir_, ec);
    if (ec) {
        res.code = 500;
        res.error = "cannot create models directory";
        return res;
    }
    const auto canon_root = std::filesystem::weakly_canonical(models_dir_, ec);
    if (!ec) models_dir_ = canon_root.string();
    const std::uint64_t free_bytes = disk_free_for(models_dir_);
    if (free_bytes > 0 && free_bytes < kMinFreeReserve) {
        res.code = 507;
        res.error = "insufficient disk space";
        return res;
    }

    const std::filesystem::path final_path =
        std::filesystem::path(models_dir_) / std::filesystem::path(req.filename);
    const auto final_canon = std::filesystem::weakly_canonical(final_path, ec);
    const std::string root_prefix = models_dir_.back() == '/' ? models_dir_ : models_dir_ + "/";
    if (ec || final_canon.string().rfind(root_prefix, 0) != 0 ||
        final_canon.parent_path() != std::filesystem::path(models_dir_)) {
        res.code = 400;
        res.error = "filename escapes models directory";
        return res;
    }

    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& [id, task] : tasks_) {
        if (task->snap.filename == req.filename &&
            task->snap.mmproj_filename == req.mmproj_filename) {
            if (task->snap.status == "queued" || task->snap.status == "downloading") {
                res.ok = true;
                res.code = 202;
                res.task = task->snap;
                res.task.deduplicated = true;
                return res;
            }
        }
    }
    const bool main_exists = std::filesystem::is_regular_file(final_path, ec);
    bool mmproj_exists = true;
    std::filesystem::path mmproj_path;
    if (!req.mmproj_filename.empty()) {
        mmproj_path = std::filesystem::path(models_dir_) / req.mmproj_filename;
        mmproj_exists = std::filesystem::is_regular_file(mmproj_path, ec);
    }
    if (main_exists && (req.mmproj_filename.empty() || mmproj_exists)) {
        res.code = 409;
        res.error = "file already exists";
        return res;
    }
    if (std::filesystem::exists(final_path, ec) &&
        !std::filesystem::is_regular_file(final_path, ec)) {
        res.code = 409;
        res.error = "target path exists and is not a file";
        return res;
    }

    // A retained `.part` from an earlier failed/cancelled attempt is immediately visible
    // as progress in the new task before the worker even contacts the mirror.
    const std::filesystem::path part_path =
        std::filesystem::path(models_dir_) / (req.filename + ".part");
    const std::filesystem::path meta_path =
        std::filesystem::path(models_dir_) / (req.filename + ".part.meta");
    const PartMeta prior_meta = read_part_meta(meta_path);
    std::uint64_t initial_done = regular_file_size(part_path);
    if (!req.mmproj_filename.empty()) {
        const std::filesystem::path mm_final =
            std::filesystem::path(models_dir_) / req.mmproj_filename;
        const std::filesystem::path mm_part =
            std::filesystem::path(models_dir_) / (req.mmproj_filename + ".part");
        std::error_code mm_ec;
        if (std::filesystem::is_regular_file(mm_final, mm_ec)) {
            initial_done += static_cast<std::uint64_t>(std::filesystem::file_size(mm_final, mm_ec));
        } else {
            initial_done += regular_file_size(mm_part);
        }
    }

    const std::int64_t now = monotonic_ms();
    auto task = std::make_shared<Task>();
    task->snap.id = "dl_" + std::to_string(++seq_);
    task->snap.model_id = req.model_id.empty() ? req.filename : req.model_id;
    task->snap.repo_id = req.repo_id;
    task->snap.filename = req.filename;
    task->snap.mmproj_filename = req.mmproj_filename;
    task->snap.mirror = req.mirror;
    task->snap.status = "queued";
    task->snap.downloaded_bytes = initial_done;
    task->snap.total_bytes = prior_meta.total_bytes;
    task->snap.models_dir = models_dir_;
    task->snap.path = final_path.string();
    task->snap.created_ms = now;
    task->snap.updated_ms = now;
    const std::string id = task->snap.id;
    tasks_[id] = task;
    order_.push_back(id);
    // Keep the task table bounded: drop the oldest terminal records first.
    if (order_.size() > 64) {
        for (auto it = order_.begin(); it != order_.end() && order_.size() > 48;) {
            const auto found = tasks_.find(*it);
            if (found != tasks_.end()) {
                const std::string st = found->second->snap.status;
                if (st == "completed" || st == "failed" || st == "cancelled") {
                    tasks_.erase(found);
                    it = order_.erase(it);
                    continue;
                }
            }
            ++it;
        }
    }
    queue_.push_back(id);
    res.ok = true;
    res.code = 202;
    res.task = task->snap;
    cv_.notify_all();
    return res;
}

std::vector<DownloadTaskSnapshot> ModelDownloader::list() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<DownloadTaskSnapshot> out;
    out.reserve(order_.size());
    std::unordered_set<std::string> covered;
    for (const auto& id : order_) {
        const auto it = tasks_.find(id);
        if (it != tasks_.end()) {
            out.push_back(it->second->snap);
            covered.insert(it->second->snap.filename);
        }
    }
    if (models_dir_.empty()) return out;
    std::error_code ec;
    const std::filesystem::path root(models_dir_);
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) break;
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec)) continue;
        const std::string name = entry.path().filename().string();
        const std::string suffix = ".part";
        if (name.size() <= suffix.size() ||
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        const std::string filename = name.substr(0, name.size() - suffix.size());
        if (!valid_filename(filename) || covered.count(filename) != 0) continue;
        const PartMeta meta = read_part_meta(root / (filename + ".part.meta"));
        DownloadTaskSnapshot snap;
        snap.id = "partial_" + filename;
        snap.model_id = meta.model_id.empty() ? filename : meta.model_id;
        snap.repo_id = meta.repo_id;
        snap.filename = filename;
        snap.mirror = meta.mirror.empty() ? "hf-mirror" : meta.mirror;
        snap.status = "partial";
        snap.downloaded_bytes = regular_file_size(entry.path());
        snap.total_bytes = meta.total_bytes;
        snap.models_dir = models_dir_;
        snap.path = (root / filename).string();
        snap.created_ms = monotonic_ms();
        snap.updated_ms = snap.created_ms;
        out.push_back(std::move(snap));
    }
    return out;
}

bool ModelDownloader::find(const std::string& id, DownloadTaskSnapshot* out) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = tasks_.find(id);
    if (it == tasks_.end()) return false;
    if (out) *out = it->second->snap;
    return true;
}

bool ModelDownloader::cancel(const std::string& id, DownloadTaskSnapshot* out) {
    // Synthetic `partial_*` entries represent orphan `.part` caches discovered by list().
    if (id.rfind("partial_", 0) == 0 && id.size() > 8) {
        const std::string filename = id.substr(8);
        if (models_dir_.empty() || !valid_filename(filename)) return false;
        const std::filesystem::path root(models_dir_);
        const std::filesystem::path part_path = root / (filename + ".part");
        std::error_code ec;
        if (!std::filesystem::is_regular_file(part_path, ec)) return false;
        const PartMeta meta = read_part_meta(root / (filename + ".part.meta"));
        remove_part_and_meta(root / filename);
        remove_hdr_and_log(root / filename);
        if (out) {
            DownloadTaskSnapshot snap;
            snap.id = id;
            snap.model_id = meta.model_id.empty() ? filename : meta.model_id;
            snap.repo_id = meta.repo_id;
            snap.filename = filename;
            snap.mirror = meta.mirror.empty() ? "hf-mirror" : meta.mirror;
            snap.status = "cancelled";
            snap.total_bytes = meta.total_bytes;
            snap.models_dir = models_dir_;
            snap.path = (root / filename).string();
            snap.created_ms = monotonic_ms();
            snap.updated_ms = snap.created_ms;
            *out = std::move(snap);
        }
        return true;
    }

    std::int64_t pid = 0;
    auto clear_task_files = [](const std::string& dir, const DownloadTaskSnapshot& snap) {
        const std::filesystem::path root(dir);
        if (!snap.filename.empty()) {
            const std::filesystem::path final_path = root / snap.filename;
            remove_part_and_meta(final_path);
            remove_hdr_and_log(final_path);
        }
        if (!snap.mmproj_filename.empty()) {
            const std::filesystem::path mm_path = root / snap.mmproj_filename;
            remove_part_and_meta(mm_path);
            remove_hdr_and_log(mm_path);
        }
    };
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = tasks_.find(id);
        if (it == tasks_.end()) return false;
        auto& task = *it->second;
        if (out) *out = task.snap;
        if (task.snap.status == "completed") return true;
        if (task.snap.status == "failed" || task.snap.status == "cancelled") {
            // Explicit DELETE cleans any retained `.part`/`.part.meta` so the UI can
            // drop the breakpoint cache and restart cleanly from zero.
            clear_task_files(models_dir_, task.snap);
            task.snap.status = "cancelled";
            task.snap.error.clear();
            task.snap.error_code.clear();
            task.snap.speed_bps = 0.0;
            task.snap.downloaded_bytes = 0;
            task.snap.updated_ms = monotonic_ms();
            if (out) *out = task.snap;
            cv_.notify_all();
            return true;
        }
        task.cancel_requested.store(true);
        if (task.snap.status == "queued") {
            clear_task_files(models_dir_, task.snap);
            task.snap.status = "cancelled";
            task.snap.error.clear();
            task.snap.error_code.clear();
            task.snap.speed_bps = 0.0;
            task.snap.downloaded_bytes = 0;
            task.snap.updated_ms = monotonic_ms();
            queue_.erase(std::remove(queue_.begin(), queue_.end(), id), queue_.end());
            cv_.notify_all();
            if (out) *out = task.snap;
            return true;
        }
        if (active_task_id_ == id && active_pid_ > 0) pid = active_pid_;
        cv_.notify_all();
    }
    if (pid > 0) kill_child(pid);
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(lk, std::chrono::seconds(5), [&]() {
        const auto it = tasks_.find(id);
        if (it == tasks_.end()) return true;
        const auto& st = it->second->snap.status;
        return st == "completed" || st == "failed" || st == "cancelled";
    });
    const auto it = tasks_.find(id);
    if (it != tasks_.end() && out) *out = it->second->snap;
    return true;
}

void ModelDownloader::update_progress(const std::shared_ptr<Task>& task,
                                      std::uint64_t downloaded, std::uint64_t total,
                                      double speed) {
    std::lock_guard<std::mutex> lk(mu_);
    task->snap.downloaded_bytes = downloaded;
    if (total > 0) task->snap.total_bytes = std::max(task->snap.total_bytes, total);
    task->snap.speed_bps = speed;
    task->snap.updated_ms = monotonic_ms();
}

void ModelDownloader::kill_child(std::int64_t pid) {
#if !defined(_WIN32)
    if (pid <= 0) return;
    ::kill(-static_cast<pid_t>(pid), SIGTERM);
    ::kill(static_cast<pid_t>(pid), SIGTERM);
#else
    (void)pid;
#endif
}

bool ModelDownloader::spawn_curl(std::vector<std::string> args, const std::string& log_path,
                                 std::int64_t* pid_out, const std::shared_ptr<Task>& task) {
#if !defined(_WIN32)
    std::string curl = "/usr/bin/curl";
    if (::access(curl.c_str(), X_OK) != 0) curl = "curl";
    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char*>(curl.c_str()));
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) return false;
    const int open_rc = posix_spawn_file_actions_addopen(
        &actions, STDOUT_FILENO, log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (open_rc != 0) {
        posix_spawn_file_actions_destroy(&actions);
        return false;
    }
    (void)posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);

    posix_spawnattr_t attr;
    if (posix_spawnattr_init(&attr) != 0) {
        posix_spawn_file_actions_destroy(&actions);
        return false;
    }
    short flags = POSIX_SPAWN_SETPGROUP;
    (void)posix_spawnattr_setflags(&attr, flags);
    (void)posix_spawnattr_setpgroup(&attr, 0);

    const bool have_slash = curl.find('/') != std::string::npos;
    pid_t pid = 0;
    const int rc = have_slash
                       ? ::posix_spawn(&pid, curl.c_str(), &actions, &attr, argv.data(), environ)
                       : ::posix_spawnp(&pid, curl.c_str(), &actions, &attr, argv.data(), environ);
    posix_spawnattr_destroy(&attr);
    posix_spawn_file_actions_destroy(&actions);
    if (rc != 0) return false;
    *pid_out = static_cast<std::int64_t>(pid);
    {
        std::lock_guard<std::mutex> lk(mu_);
        active_pid_ = *pid_out;
    }
    if (task->cancel_requested.load()) kill_child(*pid_out);
    return true;
#else
    (void)args;
    (void)log_path;
    (void)pid_out;
    (void)task;
    return false;
#endif
}

bool ModelDownloader::wait_child(std::int64_t pid, int* exit_code, bool* cancelled,
                                 const std::shared_ptr<Task>& task) {
    *cancelled = false;
    *exit_code = -1;
#if !defined(_WIN32)
    for (;;) {
        bool want_cancel = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            want_cancel = stopping_ || task->cancel_requested.load();
        }
        if (want_cancel) {
            *cancelled = true;
            ::kill(-static_cast<pid_t>(pid), SIGTERM);
            ::kill(static_cast<pid_t>(pid), SIGTERM);
        }
        int status = 0;
        const pid_t rc = ::waitpid(static_cast<pid_t>(pid), &status, WNOHANG);
        if (rc == static_cast<pid_t>(pid)) {
            *exit_code = WIFEXITED(status) ? WEXITSTATUS(status)
                                           : (128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0));
            return true;
        }
        if (rc < 0 && errno != EINTR) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
#else
    (void)pid;
    (void)task;
    return false;
#endif
}

void ModelDownloader::run_task(const std::shared_ptr<Task>& task) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        active_task_id_ = task->snap.id;
        active_pid_ = 0;
        task->snap.status = "downloading";
        task->snap.error.clear();
        task->snap.error_code.clear();
        task->snap.updated_ms = monotonic_ms();
    }
    const std::filesystem::path root(task->snap.models_dir);
    std::vector<std::pair<std::string, std::string>> files;
    files.push_back({task->snap.filename,
                     build_url(task->snap.repo_id, task->snap.filename, task->snap.mirror,
                               test_base_url_)});
    if (!task->snap.mmproj_filename.empty()) {
        files.push_back({task->snap.mmproj_filename,
                         build_url(task->snap.repo_id, task->snap.mmproj_filename,
                                   task->snap.mirror, test_base_url_)});
    }
    std::vector<std::filesystem::path> finalized;
    std::uint64_t base_done = 0;
    std::uint64_t base_total = task->snap.total_bytes;
    bool failed = false;
    bool cancelled = false;
    std::string error;
    std::string error_code;

    auto is_cancelled = [&]() {
        std::lock_guard<std::mutex> lk(mu_);
        return stopping_ || task->cancel_requested.load();
    };
    auto cleanup_all_files = [&]() {
        for (const auto& final_path : finalized) remove_file_quiet(final_path);
        for (const auto& [name, url] : files) {
            (void)url;
            const std::filesystem::path final_path = root / name;
            remove_part_and_meta(final_path);
            remove_hdr_and_log(final_path);
        }
    };
    auto progress_on_disk = [&]() {
        std::uint64_t total = 0;
        for (const auto& [name, url] : files) {
            (void)url;
            const std::filesystem::path final_path = root / name;
            std::error_code ec;
            if (std::filesystem::is_regular_file(final_path, ec)) {
                total += static_cast<std::uint64_t>(std::filesystem::file_size(final_path, ec));
            } else {
                total += regular_file_size(root / (name + ".part"));
            }
        }
        return total;
    };
    auto commit_final_file = [](const std::filesystem::path& final_path,
                                const std::filesystem::path& part_path,
                                const std::filesystem::path& meta_path) {
        std::error_code rename_ec;
        std::filesystem::rename(part_path, final_path, rename_ec);
        if (rename_ec) return rename_ec;
        // Rename + sidecar cleanup happen synchronously before any terminal status.
        remove_file_quiet(meta_path);
        remove_hdr_and_log(final_path);
        return rename_ec;
    };

    for (const auto& [name, url] : files) {
        if (is_cancelled()) {
            cancelled = true;
            break;
        }
        if (url.empty()) {
            error = "Invalid download URL";
            error_code = "invalid_url";
            failed = true;
            break;
        }
        const std::filesystem::path final_path = root / name;
        const std::filesystem::path part_path = root / (name + ".part");
        const std::filesystem::path meta_path = root / (name + ".part.meta");
        const std::filesystem::path hdr_path = root / (name + ".hdr");
        const std::filesystem::path log_path = root / (name + ".log");
        std::error_code ec;
        if (std::filesystem::is_regular_file(final_path, ec)) {
            const auto size = static_cast<std::uint64_t>(std::filesystem::file_size(final_path, ec));
            remove_part_and_meta(final_path);
            remove_hdr_and_log(final_path);
            finalized.push_back(final_path);
            base_done += size;
            base_total = std::max(base_total, base_done);
            update_progress(task, base_done, base_total, 0.0);
            continue;
        }
        remove_file_quiet(hdr_path);
        remove_file_quiet(log_path);
        PartMeta existing_meta = read_part_meta(meta_path);
        std::uint64_t meta_total = existing_meta.total_bytes;
        // Keep the sidecar current so a retained `.part` survives a server restart and
        // still reports total_bytes/mirror for resume.
        write_part_meta(meta_path, name, task->snap.repo_id, task->snap.model_id,
                        task->snap.mirror, meta_total);

        std::vector<std::string> proto_args;
        if (allow_http_) {
            proto_args = {"--proto", "=http,https", "--proto-redir", "=http,https"};
        } else {
            proto_args = {"--proto", "=https", "--proto-redir", "=https"};
        }
        const std::string connect_timeout = std::to_string(connect_timeout_sec_);
        const std::string speed_time = std::to_string(speed_time_sec_);

        // HEAD preflight: learns total size for the disk-space gate without writing data.
        // Deliberately no fixed total-duration cap: large files only need connect and
        // low-speed guards; servers that reject HEAD fail this probe and GET handles errors.
        {
            std::vector<std::string> args = {"--head", "--silent", "--show-error", "--location",
                                             "--max-redirs", "5", "--connect-timeout",
                                             connect_timeout, "--speed-limit", "1024",
                                             "--speed-time", speed_time};
            args.insert(args.end(), proto_args.begin(), proto_args.end());
            args.insert(args.end(), {"--dump-header", hdr_path.string(), "--output", "/dev/null",
                                     url});
            std::int64_t pid = 0;
            if (spawn_curl(std::move(args), log_path.string(), &pid, task)) {
                int exit_code = -1;
                bool head_cancelled = false;
                (void)wait_child(pid, &exit_code, &head_cancelled, task);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    active_pid_ = 0;
                }
                if (head_cancelled) {
                    cancelled = true;
                    break;
                }
                if (exit_code == 0) {
                    const std::uint64_t total = parse_header_total(hdr_path);
                    if (total > 0) {
                        meta_total = total;
                        write_part_meta(meta_path, name, task->snap.repo_id, task->snap.model_id,
                                        task->snap.mirror, total);
                        const std::uint64_t part_existing = regular_file_size(part_path);
                        const std::uint64_t remaining =
                            total > part_existing ? total - part_existing : 0;
                        if (!disk_space_sufficient(disk_free_for(task->snap.models_dir),
                                                   remaining)) {
                            error = "Insufficient disk space";
                            error_code = "insufficient_disk";
                            failed = true;
                            break;
                        }
                        base_total = std::max(base_total, base_done + total);
                        update_progress(task, base_done + part_existing, base_total, 0.0);
                    }
                }
            }
            remove_file_quiet(hdr_path);
            remove_file_quiet(log_path);
        }
        if (failed) break;
        if (is_cancelled()) {
            cancelled = true;
            break;
        }

        std::uint64_t file_total = meta_total;
        if (file_total > 0) {
            base_total = std::max(base_total, base_done + file_total);
            update_progress(task, base_done + regular_file_size(part_path), base_total, 0.0);
        }

        bool completed_file = false;
        bool range_restarted = false;
        bool ignore_part = false;
        for (int attempt = 0; !completed_file && attempt < max_attempts_; ++attempt) {
            if (is_cancelled()) {
                cancelled = true;
                break;
            }
            const std::uint64_t part_existing_now = regular_file_size(part_path);
            if (!ignore_part && file_total > 0 && part_existing_now == file_total) {
                const std::error_code rename_ec =
                    commit_final_file(final_path, part_path, meta_path);
                if (!rename_ec) {
                    finalized.push_back(final_path);
                    base_done += regular_file_size(final_path);
                    base_total = std::max(base_total, base_done);
                    update_progress(task, base_done, base_total, 0.0);
                    completed_file = true;
                    break;
                }
            }
            const bool use_resume = part_existing_now > 0 && !ignore_part;
            remove_file_quiet(hdr_path);
            // No fixed total-duration limit: only connect timeout plus a wide low-speed
            // guard. Resume with -C - and back off/retry on broken or slow transfers.
            std::vector<std::string> args = {"--silent", "--show-error", "--location", "--fail",
                                             "--connect-timeout", connect_timeout,
                                             "--speed-limit", "1024", "--speed-time", speed_time};
            args.insert(args.end(), proto_args.begin(), proto_args.end());
            if (use_resume) {
                args.push_back("-C");
                args.push_back("-");
            }
            args.insert(args.end(), {"--dump-header", hdr_path.string(), "--output",
                                     part_path.string(), url});
            std::int64_t pid = 0;
            if (!spawn_curl(std::move(args), log_path.string(), &pid, task)) {
                error = "Failed to start download process";
                error_code = "spawn_failed";
                failed = true;
                break;
            }
            const auto started = std::chrono::steady_clock::now();
            std::uint64_t last_bytes = use_resume ? part_existing_now : 0;
            double last_speed_ms = 0.0;
            double current_speed = 0.0;
            bool disk_ok = true;
            bool cancel_seen = false;
            int exit_code = -1;
            for (;;) {
                bool want_cancel = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    want_cancel = stopping_ || task->cancel_requested.load();
                }
                if (want_cancel) {
                    cancel_seen = true;
                    kill_child(pid);
                }
                int status = 0;
                const pid_t rc =
#if !defined(_WIN32)
                    ::waitpid(static_cast<pid_t>(pid), &status, WNOHANG);
#else
                    0;
#endif
                if (rc == static_cast<pid_t>(pid)) {
                    exit_code =
#if !defined(_WIN32)
                        WIFEXITED(status)
                            ? WEXITSTATUS(status)
                            : (128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0));
#else
                        -1;
#endif
                    break;
                }
                const std::uint64_t psize = regular_file_size(part_path);
                const std::uint64_t got_total = parse_header_total(hdr_path);
                if (got_total > 0 && got_total != meta_total) {
                    meta_total = got_total;
                    file_total = got_total;
                    base_total = std::max(base_total, base_done + got_total);
                    write_part_meta(meta_path, name, task->snap.repo_id, task->snap.model_id,
                                    task->snap.mirror, got_total);
                }
                const std::uint64_t agg_total = base_total > 0 ? base_total : file_total;
                if (got_total > 0 &&
                    !disk_space_sufficient(disk_free_for(task->snap.models_dir),
                                           got_total > psize ? got_total - psize : 0)) {
                    disk_ok = false;
                    kill_child(pid);
                }
                const double now_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                              started)
                        .count();
                if (now_ms - last_speed_ms >= 400.0) {
                    const double seconds = (now_ms - last_speed_ms) / 1000.0;
                    if (seconds > 0.0 && psize >= last_bytes) {
                        current_speed = static_cast<double>(psize - last_bytes) / seconds;
                    }
                    last_bytes = psize;
                    last_speed_ms = now_ms;
                }
                update_progress(task, base_done + psize, agg_total, current_speed);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                active_pid_ = 0;
            }
            if (cancel_seen) {
                cancelled = true;
                break;
            }
            if (!disk_ok) {
                error = "Insufficient disk space";
                error_code = "insufficient_disk";
                failed = true;
                break;
            }
            const std::uint64_t part_after = regular_file_size(part_path);
            const std::uint64_t attempt_base = use_resume ? part_existing_now : 0;
            const bool grew = part_after > attempt_base;
            if (exit_code == 0) {
                const std::uint64_t final_size = part_after;
                const std::error_code rename_ec =
                    commit_final_file(final_path, part_path, meta_path);
                if (rename_ec) {
                    error = "Failed to finalize download";
                    error_code = "finalize_failed";
                    failed = true;
                    break;
                }
                finalized.push_back(final_path);
                base_done += final_size;
                base_total = std::max(base_total, base_done);
                update_progress(task, base_done, base_total, 0.0);
                completed_file = true;
                break;
            }
            if (exit_code == 33 && part_existing_now > 0 && !range_restarted) {
                // The server ignored Range; restart from zero once without deleting the cache.
                range_restarted = true;
                ignore_part = true;
                continue;
            }
            const TransferFailure failure =
                sanitized_failure(exit_code, log_path, task->snap.mirror, grew);
            if ((is_retryable_transfer_exit(exit_code) || failure.retryable) &&
                attempt + 1 < max_attempts_) {
                // Keep the .part file intact and resume from its current length after backoff.
                update_progress(task, base_done + part_after, base_total > 0 ? base_total : file_total,
                                0.0);
                const std::size_t backoff_index =
                    std::min<std::size_t>(static_cast<std::size_t>(attempt),
                                          backoff_ms_.empty() ? 0 : backoff_ms_.size() - 1);
                const int wait_ms = backoff_ms_.empty() ? 2000 : backoff_ms_[backoff_index];
                bool cancelled_during_wait = false;
                const auto wake =
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
                while (std::chrono::steady_clock::now() < wake) {
                    if (is_cancelled()) {
                        cancelled_during_wait = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                if (cancelled_during_wait) {
                    cancelled = true;
                    break;
                }
                ignore_part = false;
                continue;
            }
            error = failure.message;
            error_code = failure.code;
            failed = true;
            break;
        }
        remove_file_quiet(hdr_path);
        remove_file_quiet(log_path);
        if (failed || cancelled) break;
        if (!completed_file) {
            error = "Download failed";
            error_code = "download_failed";
            failed = true;
            break;
        }
    }

    const bool explicit_cancel = task->cancel_requested.load() && !stopping_;
    if (cancelled) {
        if (explicit_cancel || !stopping_) {
            cleanup_all_files();
        } else {
            for (const auto& [name, url] : files) {
                (void)url;
                remove_hdr_and_log(root / name);
            }
        }
    } else if (failed) {
        if (is_unrecoverable_error(error_code)) {
            cleanup_all_files();
        } else {
            for (const auto& [name, url] : files) {
                (void)url;
                const std::filesystem::path final_path = root / name;
                remove_hdr_and_log(final_path);
                std::error_code part_ec;
                if (!std::filesystem::is_regular_file(root / (name + ".part"), part_ec)) {
                    remove_file_quiet(root / (name + ".part.meta"));
                }
            }
        }
    } else {
        for (const auto& [name, url] : files) {
            (void)url;
            const std::filesystem::path final_path = root / name;
            remove_file_quiet(root / (name + ".part.meta"));
            remove_hdr_and_log(final_path);
        }
    }
    // All file-system commits and temp-file cleanup are synchronous and complete before the
    // terminal snapshot below becomes visible through find()/list().
    const std::uint64_t final_progress = progress_on_disk();
    {
        std::lock_guard<std::mutex> lk(mu_);
        active_task_id_.clear();
        active_pid_ = 0;
        if (cancelled) {
            task->snap.status = "cancelled";
            task->snap.error.clear();
            task->snap.error_code.clear();
            task->snap.speed_bps = 0.0;
            task->snap.downloaded_bytes =
                (stopping_ && !explicit_cancel) ? final_progress : 0;
        } else if (failed) {
            task->snap.status = "failed";
            task->snap.error = error.empty() ? "Download failed" : error;
            task->snap.error_code = error_code.empty() ? "download_failed" : error_code;
            task->snap.speed_bps = 0.0;
            if (is_unrecoverable_error(task->snap.error_code)) {
                task->snap.downloaded_bytes = 0;
            } else {
                task->snap.downloaded_bytes = final_progress;
                if (task->snap.total_bytes < base_total) task->snap.total_bytes = base_total;
            }
        } else {
            task->snap.status = "completed";
            task->snap.error.clear();
            task->snap.error_code.clear();
            task->snap.speed_bps = 0.0;
            task->snap.downloaded_bytes = final_progress;
            if (task->snap.total_bytes < task->snap.downloaded_bytes) {
                task->snap.total_bytes = task->snap.downloaded_bytes;
            }
        }
        task->snap.updated_ms = monotonic_ms();
        cv_.notify_all();
    }
}

void ModelDownloader::worker_loop() {
    for (;;) {
        std::shared_ptr<Task> task;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return stopping_ || !queue_.empty(); });
            if (stopping_ && queue_.empty()) break;
            if (queue_.empty()) continue;
            const std::string id = queue_.front();
            queue_.pop_front();
            const auto it = tasks_.find(id);
            if (it == tasks_.end()) continue;
            task = it->second;
            if (task->cancel_requested.load()) {
                task->snap.status = "cancelled";
                task->snap.speed_bps = 0.0;
                task->snap.updated_ms = monotonic_ms();
                cv_.notify_all();
                continue;
            }
        }
        run_task(task);
    }
}

}  // namespace weft
