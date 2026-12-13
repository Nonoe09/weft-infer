// `weft recommend`: turn a measured hardware profile into a concrete model shortlist.
//
// Prints a table of every catalogued 4-bit checkpoint with its deployment tier,
// safe context and estimated decode rate, then three headline picks whose launch
// flags can be copied straight into `weft run` / `weft serve`. `--json` emits the
// same data for the Web UI.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "udf/core/model_advisor.hpp"
#include "udf/core/profile_schema.hpp"
#include "weft_commands.hpp"

namespace weft {
namespace {

struct RecommendCli {
    std::string profile_path;
    bool json = false;
    bool show_help = false;
};

void print_recommend_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " recommend [options]\n\n"
              << "  --profile <json>   Use this profile.json instead of the cached probe\n"
              << "  --json             Machine-readable output (also served by /v1/system/recommend)\n"
              << "  --help             Show this message\n";
}

bool parse_recommend_cli(int argc, char** argv, RecommendCli& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            o.show_help = true;
            return true;
        }
        if (a == "--json") {
            o.json = true;
            continue;
        }
        if (a == "--profile" && i + 1 < argc) {
            o.profile_path = argv[++i];
            continue;
        }
        std::cerr << "Unknown option '" << a << "'\n";
        return false;
    }
    return true;
}

void print_table(const udf::core::AdvisorReport& report) {
    const auto& hw = report.hardware;
    std::printf("[recommend] backend=%s device=%s budget=%.1fGiB bw=%.1fGB/s ram=%.1fGiB "
                "pcie=%.1fGB/s nvme_kv=%s\n",
                hw.backend.c_str(), hw.device_name.c_str(),
                static_cast<double>(hw.device_budget_bytes) / (1024.0 * 1024.0 * 1024.0),
                hw.device_bw_gbps,
                static_cast<double>(hw.ram_bytes) / (1024.0 * 1024.0 * 1024.0), hw.pcie_gbps,
                hw.nvme_hot_kv ? "yes" : "no");
    std::printf("%-20s %-18s %10s %12s %12s %16s\n", "model", "tier", "ctx", "resident",
                "offloaded", "decode tok/s");
    for (const auto& c : report.all) {
        std::printf("%-20s %-18s %10u %10.2fGiB %10.2fGiB %16.2f\n", c.model_id.c_str(),
                    udf::core::advisor_mode_name(c.mode), c.safe_context,
                    static_cast<double>(c.resident_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(c.offloaded_bytes) / (1024.0 * 1024.0 * 1024.0),
                    c.decode_tok_s);
    }
    if (!report.has_recommendation) {
        std::printf("[recommend] nothing fits this machine; a pipeline cluster is required\n");
        return;
    }
    auto print_pick = [&](const char* label, std::size_t idx) {
        const auto& c = report.all[idx];
        std::printf("\n[%s] %s (%s) ctx=%u decode=%.2f tok/s\n  ", label, c.model_id.c_str(),
                    udf::core::advisor_mode_name(c.mode), c.safe_context, c.decode_tok_s);
        for (std::size_t i = 0; i < c.launch_args.size(); ++i) {
            if (i) std::printf(" ");
            std::printf("%s", c.launch_args[i].c_str());
        }
        std::printf("\n");
    };
    print_pick("fastest", report.fastest);
    print_pick("most-capable", report.most_capable);
    print_pick("longest-context", report.longest_context);
}

}  // namespace

int cmd_recommend(int argc, char** argv) {
    RecommendCli opts;
    if (!parse_recommend_cli(argc, argv, opts)) {
        print_recommend_usage(argv[0]);
        return 1;
    }
    if (opts.show_help) {
        print_recommend_usage(argv[0]);
        return 0;
    }

    udf::core::AdvisorHardware hw;
    if (!opts.profile_path.empty()) {
        std::string text;
        if (!read_text_file(opts.profile_path, text)) {
            std::cerr << "Failed to read --profile " << opts.profile_path << "\n";
            return 1;
        }
        hw = udf::core::advisor_hardware_from_profile_json(text);
    } else {
        const std::string path = resolve_or_auto_profile({}, true);
        std::string text;
        if (read_text_file(path, text)) {
            hw = udf::core::advisor_hardware_from_profile_json(text);
        }
        if (hw.device_budget_bytes == 0) {
            std::cerr << "No usable profile found; run `weft profile` first\n";
            return 1;
        }
    }

    const auto report = udf::core::advise(hw);
    if (opts.json) {
        std::printf("%s\n", udf::core::advisor_report_to_json(report, false).c_str());
    } else {
        print_table(report);
    }
    return 0;
}

}  // namespace weft
