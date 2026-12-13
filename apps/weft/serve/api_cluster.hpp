#pragma once

// ClusterHead control surface and the topology snapshot behind Cluster Mesh.
//
//   POST /v1/cluster/connect     {model_dir, peer_host, peer_port, psk, split, policy,
//                                 wire_codec, backend?, vram_budget_mib?, max_seq_len?,
//                                 max_batch_tokens?, max_tokens?, recv_timeout_ms?}
//   POST /v1/cluster/disconnect
//   GET  /v1/system/cluster
//
// Every field of the snapshot is measured: layer ranges come from the negotiated
// contract, link figures from the frames the head actually exchanged, and the
// recovery block from the RFC-005 state machine. Nothing is invented.

#include <string>

#include "serve/api_control.hpp"
#include "serve/model_supervisor.hpp"
#include "udf/pal/http_server.hpp"

namespace weft {

/// Real topology JSON for `GET /v1/system/cluster`.
[[nodiscard]] std::string build_cluster_json(const ModelSupervisor& supervisor);

/// Handles the two control routes; returns an empty result when the path is not ours.
[[nodiscard]] ControlResult handle_cluster_request(const udf::pal::HttpRequest& req,
                                                   ModelSupervisor& supervisor);

}  // namespace weft
