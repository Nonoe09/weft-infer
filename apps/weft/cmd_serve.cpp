// `weft serve` entry point: CLI parsing and forwarding only. The runtime lives in
// serve/server_app.cpp and the request handling in serve/http_handler.hpp.

#include "serve/server_app.hpp"
#include "serve/serve_options.hpp"

namespace weft {

int cmd_serve(int argc, char** argv) {
    ServeCliOptions opts;
    if (!parse_serve_cli(argc, argv, opts)) {
        print_serve_usage(argv[0]);
        return 1;
    }
    if (opts.show_help || opts.model_dir.empty()) {
        print_serve_usage(argv[0]);
        return opts.show_help ? 0 : 1;
    }
    return run_serve(opts);
}

}  // namespace weft
