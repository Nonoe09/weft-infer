#include "weft_commands.hpp"
#include "weft_version.hpp"

#include <iostream>
#include <string>

namespace {

void print_root_usage() {
    std::cout << "weft - hardware-aware tiered heterogeneous LLM inference engine\n\n"
              << "Usage: weft <command> [options]\n\n"
              << "Commands:\n"
              << "  profile   Run Auto-Profiler hardware probes and update ~/.cache/weft/profile.json\n"
              << "  run       Run interactive / single-shot local inference\n"
              << "  serve     Start OpenAI-compatible HTTP/SSE server with continuous batching & Radix cache\n"
              << "  bench     Run standardized hardware & model bandwidth checkup\n\n"
              << "  recommend What runs well on THIS machine, with copy-paste launch flags\n"
              << "  pp        Split a model across two nodes (head: embed+layers, tail: layers+lm_head)\n\n"
              << "  --version Show the weft version\n\n"
              << "Run 'weft <command> --help' for command-specific options.\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_root_usage();
        return 1;
    }
    const std::string sub = argv[1];
    if (sub == "--version" || sub == "-V" || sub == "version") {
        std::cout << "weft " << weft::kWefVersion << "\n";
        return 0;
    }
    if (sub == "--help" || sub == "-h" || sub == "help") {
        print_root_usage();
        return 0;
    }
    // Subcommand parsers receive argv+1 so argv[0] is the subcommand name.
    // `weft profile --net-listen/--net-peer/--net-selftest` is the authenticated
    // link calibration, not a hardware fingerprint run.
    if (sub == "profile" && weft::is_net_probe_invocation(argc - 1, argv + 1)) {
        return weft::cmd_net_probe(argc - 1, argv + 1);
    }
    if (sub == "profile") {
        return weft::cmd_profile(argc - 1, argv + 1, false);
    }
    if (sub == "run") {
        return weft::cmd_run(argc - 1, argv + 1, "weft");
    }
    if (sub == "serve") {
        return weft::cmd_serve(argc - 1, argv + 1);
    }
    if (sub == "bench") {
        return weft::cmd_bench(argc - 1, argv + 1);
    }
    if (sub == "pp") {
        return weft::cmd_pp(argc - 1, argv + 1);
    }
    if (sub == "recommend") {
        return weft::cmd_recommend(argc - 1, argv + 1);
    }
    std::cerr << "Unknown weft subcommand '" << sub << "'\n\n";
    print_root_usage();
    return 1;
}
