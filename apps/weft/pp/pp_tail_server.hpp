#pragma once

// Tail role of the two-node pipeline: listen, handshake, load layers [split, L) plus
// the final norm and lm_head, then run one tail step per activation frame until the
// head sends the end-of-stream control frame. `weft pp --role tail` is a thin wrapper
// so the exact code the console's pairing command launches is the same code the
// integration test exercises.

#include <string>

#include "pp/pp_options.hpp"
#include "udf/core/cluster_protocol.hpp"

namespace weft::pp {

/// Serves until FIN, transport fault or shutdown. Returns the process exit code.
int run_tail_server(const PpOptions& o, const udf::core::Psk& psk);

}  // namespace weft::pp
