// Serve lifecycle: HTTP listener, model supervisor and shutdown.
//
// Model construction and hot swap live in model_supervisor.cpp; request handling in
// http_handler.cpp. This file only wires them together and owns the signal path.

#include "serve/server_app.hpp"

#include <csignal>
#include <iostream>
#include <string>

#include "serve/http_handler.hpp"
#include "serve/model_supervisor.hpp"
#include "udf/pal/http_server.hpp"
#include "weft_commands.hpp"
#include "weft_version.hpp"

namespace weft {

namespace {

udf::pal::IHttpServer* g_active_http_server = nullptr;

extern "C" void weft_serve_sig_handler(int) {
    if (g_active_http_server) {
        g_active_http_server->stop();
    }
}

}  // namespace

int run_serve(const ServeCliOptions& opts_in) {
    ServeCliOptions opts = opts_in;
    opts.profile_path = resolve_or_auto_profile(opts.profile_path, true);

    auto http_server = udf::pal::create_http_server();
    if (!http_server) {
        std::cerr << "Failed to create HTTP server\n";
        return 1;
    }
    if (auto st = http_server->bind_and_listen(opts.host, opts.port); !st.ok()) {
        std::cerr << st.message() << "\n";
        return 1;
    }

    ModelSupervisor supervisor(opts, http_server.get());
    if (!opts.model_dir.empty()) {
        std::string err;
        if (!supervisor.load(opts.model_dir, err)) {
            std::cerr << "Model load failed: " << err << "\n";
            return 1;
        }
    } else {
        std::cerr << "[weft serve] starting empty; POST /v1/models/load to load a model\n";
    }

    std::cerr << "[weft serve] listening on http://" << opts.host << ":"
              << http_server->bound_port() << " backend=" << opts.backend
              << " version=" << kWefVersion
              << " model=" << supervisor.current_model_id()
              << " models_dir=" << supervisor.models_root()
              << " max_concurrency=" << opts.max_concurrency
              << " prefill_chunk=" << opts.prefill_chunk << "\n"
              << std::flush;

    if (opts.api_key.empty() && opts.host != "127.0.0.1" && opts.host != "localhost" &&
        opts.host != "::1") {
        std::cerr << "[weft serve] WARNING: no --api-key set while listening on " << opts.host
                  << "; every /v1/* endpoint is reachable by anyone who can reach this port\n";
    }

    g_active_http_server = http_server.get();
    std::signal(SIGINT, weft_serve_sig_handler);
    std::signal(SIGTERM, weft_serve_sig_handler);

    WeftServeHandler handler(supervisor, http_server.get(), opts.api_key);
    (void)http_server->run_loop(&handler);

    g_active_http_server = nullptr;
    handler.shutdown();
    supervisor.join_background();
    std::string err;
    (void)supervisor.unload(err);
    return 0;
}

}  // namespace weft
