#include "serve/calibration.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace weft {

namespace {

std::string lower_ascii(std::string_view text) {
    std::string out(text);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string default_path() {
    if (const char* env = std::getenv("WEFT_CALIBRATION_FILE"); env && *env) {
        return env;
    }
    std::filesystem::path base;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        base = xdg;
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        base = std::filesystem::path(home) / ".cache";
    } else {
        base = std::filesystem::path("/tmp");
    }
    return (base / "weft" / "advisor_calibration.txt").string();
}

}  // namespace

std::string quant_family_from_model_name(std::string_view name) {
    const std::string low = lower_ascii(name);
    if (low.find("q4_k") != std::string::npos || low.find("q4k") != std::string::npos) {
        return "q4_k";
    }
    if (low.find("q6_k") != std::string::npos || low.find("q6k") != std::string::npos) {
        return "q6_k";
    }
    if (low.find("q5_k") != std::string::npos || low.find("q5k") != std::string::npos) {
        return "q5_k";
    }
    if (low.find("q8_0") != std::string::npos || low.find("q80") != std::string::npos) {
        return "q8_0";
    }
    if (low.find("q4_0") != std::string::npos || low.find("q40") != std::string::npos) {
        return "q4_0";
    }
    return "other";
}

HardwareCalibration& HardwareCalibration::instance() {
    static HardwareCalibration calibration;
    return calibration;
}

HardwareCalibration::HardwareCalibration() : path_(default_path()) { load_locked(); }

std::string HardwareCalibration::file_path() const {
    std::lock_guard<std::mutex> lk(mu_);
    return path_;
}

std::string HardwareCalibration::make_key(const std::string& backend,
                                          const std::string& quant_family) {
    return lower_ascii(backend) + "|" + lower_ascii(quant_family);
}

void HardwareCalibration::load_locked() {
    buckets_.clear();
    std::ifstream in(path_);
    if (!in) return;
    std::string line;
    while (std::getline(in, line)) {
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = line.substr(0, eq);
        const std::string value = line.substr(eq + 1);
        char* end = nullptr;
        const double eff = std::strtod(value.c_str(), &end);
        if (!key.empty() && end != value.c_str() && std::isfinite(eff) && eff > 0.0) {
            Bucket bucket;
            bucket.samples[0] = std::clamp(eff, 0.05, 1.25);
            bucket.count = 1;
            buckets_.emplace_back(key, bucket);
        }
    }
}

void HardwareCalibration::save_locked() const {
    std::error_code ec;
    const std::filesystem::path path(path_);
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path_, std::ios::trunc);
    if (!out) return;
    for (const auto& entry : buckets_) {
        out << entry.first << '=' << average(entry.second) << '\n';
    }
}

double HardwareCalibration::average(const Bucket& bucket) {
    if (bucket.count <= 0) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < bucket.count; ++i) sum += bucket.samples[i];
    return sum / static_cast<double>(bucket.count);
}

void HardwareCalibration::record(const std::string& backend, const std::string& quant_family,
                                 double efficiency) {
    if (!std::isfinite(efficiency) || efficiency <= 0.0) return;
    const double clamped = std::clamp(efficiency, 0.05, 1.25);
    const std::string key = make_key(backend, quant_family);
    std::lock_guard<std::mutex> lk(mu_);
    Bucket* target = nullptr;
    for (auto& entry : buckets_) {
        if (entry.first == key) {
            target = &entry.second;
            break;
        }
    }
    if (!target) {
        buckets_.emplace_back(key, Bucket{});
        target = &buckets_.back().second;
    }
    if (target->count >= kWindow) {
        for (int i = 1; i < kWindow; ++i) target->samples[i - 1] = target->samples[i];
        target->samples[kWindow - 1] = clamped;
    } else {
        target->samples[target->count++] = clamped;
    }
    save_locked();
}

CalibrationResult HardwareCalibration::lookup(const std::string& backend,
                                              const std::string& quant_family) const {
    const std::string key = make_key(backend, quant_family);
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& entry : buckets_) {
        if (entry.first == key) {
            CalibrationResult result;
            result.calibrated = entry.second.count > 0;
            result.efficiency = average(entry.second);
            return result;
        }
    }
    return {};
}

void HardwareCalibration::reset_for_tests(const std::string& path) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!path.empty()) path_ = path;
    buckets_.clear();
    load_locked();
}

}  // namespace weft
