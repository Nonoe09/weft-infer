#pragma once

#include <filesystem>
#include <string>
#include <string_view>

#include "udf/core/profile_schema.hpp"

namespace weft {

bool read_text_file(const std::filesystem::path& path, std::string& out);
double extract_json_number_field(std::string_view json, std::string_view key);
double extract_gpu_vram_bw_for_backend(std::string_view json, std::string_view backend_name);

/// Returns `~/.cache/weft/profile.json` (or `%LOCALAPPDATA%\weft\profile.json` on Windows).
std::string default_cache_profile_path();

/// Fast (< 1 ms) local hardware fingerprint probe without running heavy microbenchmarks.
std::string compute_current_hardware_fingerprint();

/// Runs hardware microbenchmarks cleanly and populates HardwareProfile (with hardware_fingerprint).
udf::core::HardwareProfile collect_hardware_profile(const std::string& probe_dir,
                                                    std::uint64_t storage_mb,
                                                    bool quick,
                                                    const std::string& net_peer);

/// Resolves `--profile`, `WEFT_PROFILE_PATH` / `UDF_PROFILE_PATH`, or cached
/// `~/.cache/weft/profile.json` if its `hardware_fingerprint` matches; otherwise auto-runs a
/// `< 2s` quick probe and caches it.
std::string resolve_or_auto_profile(const std::string& explicit_path, bool verbose = true);

double resolve_baseline_bw_gbps(const std::string& profile_path, std::string_view active_backend);

int cmd_profile(int argc, char** argv, bool default_stdout_for_legacy = false);
/// True when argv asks for an authenticated link calibration instead of profiling.
bool is_net_probe_invocation(int argc, char** argv);
int cmd_net_probe(int argc, char** argv);
int cmd_run(int argc, char** argv, const char* prog_label = "weft");
int cmd_serve(int argc, char** argv);
int cmd_bench(int argc, char** argv);

/// Heterogeneous pipeline parallelism: `weft pp --role head|tail ...`.
int cmd_pp(int argc, char** argv);

/// Hardware-aware model shortlist: `weft recommend [--json] [--profile <json>]`.
int cmd_recommend(int argc, char** argv);

} // namespace weft
