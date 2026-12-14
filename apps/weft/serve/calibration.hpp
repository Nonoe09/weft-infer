#pragma once

// Empirical bandwidth-efficiency calibration for hardware predictions.
//
// Every completed generation with at least 16 decoded tokens contributes one sample:
//   efficiency = measured_tok_s / theoretical_roofline_tok_s
// where theoretical_roofline_tok_s = device_bw_gbps / active_decode_weight_gb.
// Samples are averaged over a small sliding window per (backend, quant_family) and
// persisted to a tiny local file so predictions survive restarts.

#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace weft {

struct CalibrationResult {
    bool calibrated = false;
    double efficiency = 0.0;
};

/// Extracts a coarse quantisation family from a model file or id name:
/// q4_k, q4_0, q5_k, q6_k, q8_0 or other.
[[nodiscard]] std::string quant_family_from_model_name(std::string_view name);

class HardwareCalibration {
public:
    static HardwareCalibration& instance();

    /// Records a measured efficiency sample; clamps absurd samples and persists the file.
    void record(const std::string& backend, const std::string& quant_family, double efficiency);

    /// Returns the sliding-window average when samples exist for this key.
    [[nodiscard]] CalibrationResult lookup(const std::string& backend,
                                           const std::string& quant_family) const;

    /// Test/diagnostic helper: forget all in-memory state and reload from disk.
    void reset_for_tests(const std::string& path = {});

    [[nodiscard]] std::string file_path() const;

private:
    struct Bucket {
        double samples[8]{};
        int count = 0;
    };
    static constexpr int kWindow = 8;

    HardwareCalibration();
    void load_locked();
    void save_locked() const;
    static std::string make_key(const std::string& backend, const std::string& quant_family);
    static double average(const Bucket& bucket);

    mutable std::mutex mu_;
    std::string path_;
    std::vector<std::pair<std::string, Bucket>> buckets_;
};

}  // namespace weft
