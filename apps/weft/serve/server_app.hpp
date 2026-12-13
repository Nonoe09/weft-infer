#pragma once

// Entry point for `weft serve`: owns the HTTP listener, the model runtime (session,
// engine, scheduler) and the engine thread, and returns once the server shuts down.

#include "serve/serve_options.hpp"

namespace weft {

/// Runs the serve loop with `opts`; returns 0 on clean shutdown, non-zero on setup failure.
int run_serve(const ServeCliOptions& opts);

}  // namespace weft
