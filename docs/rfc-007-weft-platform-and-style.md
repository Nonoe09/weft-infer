# RFC-007 — Weft Platform: Positioning, Module Boundaries and Control-Plane Contract

- **Status**: accepted (governs the Phase A/B platform work)
- **Supersedes**: nothing; extends RFC-002/004/005/006
- **Normative**: the limits and state machines below are enforced by review and by
  `tests/test_platform_contract.cpp`. A change to a limit is a change to this RFC.

## 1. Positioning — four things a single-node offload engine cannot do

### 1.1 Elastic Mesh

A pipeline is a *set* of heterogeneous stages, not a fixed pair. Nodes register a
`PpNodeProfile`, the placement oracle re-runs on join/leave, and a failure raises
`session_epoch`, drops every stale frame and replays the committed transcript. The
guarantee is **zero lost or duplicated tokens**, at the cost of a bounded replay
(worst case `prompt + committed` rows), never a silent truncation.

### 1.2 Exact-by-Default

Every response carries an auditable fidelity verdict:

```http
X-Weft-Fidelity: exact | approx
```

`Exact` is the default and is only downgraded when the operator explicitly enabled a
lossy path (INT8 cold-KV spilling, sparse attention offload). The verdict is a value in
`core/`, not a string assembled in the HTTP layer, so it cannot drift from reality.

### 1.3 Decoupled surfaces

```
C++20 single binary (engine)  ──HTTP/SSE──▶  web/ console (this repo)  ──▶  Tauri v2 shell (later)
```

The engine has no embedded UI logic beyond serving one static document; the console has
no engine logic beyond typed HTTP. Either side can be replaced without touching the
other. Tauri v2 hosts the same `web/dist` bundle against the same endpoints.

### 1.4 Priority-aware multi-agent scheduling

Interactive chat, an agent loop and a background batch job hit the same scheduler.
`X-Weft-Priority` selects a class; admission prefers `Interactive > Agent > Background`,
with ageing so a background request cannot be starved.

## 2. Module boundaries (enforced)

### 2.1 Backend

| Rule | Limit |
|---|---|
| any file under `apps/weft/serve/` | **≤ 500 lines** |
| `apps/weft/cmd_serve.cpp` | CLI parsing + wiring only, no routing, no protocol |
| `core/` includes | no `<sys/*>`, `<netinet/*>`, `<unistd.h>`, `<thread>`, `<filesystem>`, `<cuda_runtime*>`, `<Metal/*>`, no sockets, no HTTP |
| `core/` hot path (`MvpEngine::step`, `ContinuousScheduler::step_once`, both stream parsers after `reset()`) | **0 heap allocations** |

Ownership of concerns:

| Module | Owns | Must not |
|---|---|---|
| `server_app` | HTTP lifecycle, signals, route table, response headers (`X-Weft-Fidelity`, `X-Weft-Priority`) | know about tokenizers or engines |
| `model_supervisor` | the one `LoadedModelRuntime`, thread-safe load/unload/drain | parse HTTP |
| `api_openai` / `api_anthropic` / `api_responses` | request parse → `InferenceRequest`; event → protocol frames | own the scheduler |
| `api_control` | `/v1/models/*`, `/v1/system/*` | run inference |
| `sse_codec` | JSON escaping, SSE framing, chunked encoding | format protocol payloads |

### 2.2 Frontend

| Rule | Limit |
|---|---|
| any `.tsx` under `web/src/` | **≤ 250 lines** |
| `fetch` / `EventSource` calls | only in `web/src/api/**` |
| `any` in `strict` TypeScript | forbidden (`unknown` + narrowing instead) |
| external runtime resources (CDN font/script/img) | forbidden |
| built single file `web/dist/index.html` | **≤ 500 KB** uncompressed |
| telemetry polling | exactly one timer for the whole app |

## 3. Control-plane state machine (hot swap)

```
                 load(model)                 drain complete
   Empty ──────────────────────▶ Loading ──────────────────▶ Ready
     ▲                              │  fail                   │
     │                              ▼                         │ unload()
     └────────────────────────── Failed                      │
     ◀────────────────────────────────────────────────────────┘
```

Rules:

1. **Single writer.** `load` and `unload` take the supervisor's exclusive lock; the
   control API serialises them, so two concurrent loads become `409 Conflict` rather
   than a race.
2. **Drain before destroy.** A swap first rejects new admission (`503` with
   `{"error":{"code":"model_switching"}}`), then cancels in-flight requests, then waits
   until the engine thread reports zero active sequences, and only then destroys the
   runtime. No `cudaFree` may run while a kernel still reads the arena.
3. **Failure is clean.** A failed load (bad path, OOM, unsupported quantisation) leaves
   `Empty` with a structured error; it never leaves a half-constructed runtime.
4. **No inference without a model.** Every `/v1/*` completion endpoint returns
   `503 {"error":{"code":"no_model"}}` in `Empty`, while `/v1/system/*` and `/` keep
   working.
5. **Path containment.** A `model` value resolving outside `--models-dir` after
   canonicalisation is `400 {"error":{"code":"path_outside_models_dir"}}`.

## 4. Priority contract

| Header | Values | Default |
|---|---|---|
| `X-Weft-Priority` | `interactive`, `agent`, `background` | `/v1/chat/completions` → `interactive`; `/v1/messages`, `/v1/responses` → `agent` |

- Admission order: `Interactive` first, then `Agent`, then `Background`.
- Ageing: a request waiting longer than `kAgeingTicks` (64 scheduler ticks) is promoted
  one class so `Background` cannot starve.
- Echoed back on the response as `X-Weft-Priority: <class>` so a client can audit what
  the server actually honoured.

## 5. Fidelity contract

```cpp
enum class FidelityMode : std::uint8_t { Exact = 0, Approx = 1 };
enum FidelityReason : std::uint32_t {  // bitmask
    kApproxNone            = 0,
    kApproxColdKvInt8      = 1u << 0,  // tier-2 KV compressed
    kApproxSparseAttention = 1u << 1,  // top-K page selection
    kApproxColdExpert      = 1u << 2,  // experts streamed from host
};
```

- `Exact` ⇒ `reasons == 0`. `Approx` ⇒ at least one reason bit; the response carries
  `X-Weft-Fidelity: approx` and telemetry lists the bits by name.
- Only the supervisor may set it, from the runtime's actual configuration. A test
  asserts the flag is `approx` exactly when a lossy option is on.

## 6. Telemetry contract

`GET /v1/system/telemetry` must contain, always:

```
loaded, model, backend, template,
device{name,kind,bw_gbps}, memory{...}, kv{...}, radix{...},
fidelity{mode, reasons[]}, priority_queue{interactive,agent,background},
perf{ttft_ms,tok_s,achieved_bw_gbps,eta_bw},
perf_history[{t_ms,ttft_ms,tok_s,eta_bw}]   // ≤ 60 real samples, ring
```

`perf_history` is a fixed-size ring owned by the server; entries are appended only when
a real request completes. No synthetic points are ever inserted.

`GET /v1/system/cluster` is `single_node` until a real peer is attached:

```json
{"mode":"single_node","epoch":0,
 "local_node":{"node_id":"...","backend":"...","usable_memory_bytes":0,"layer_ms":0},
 "peers":[]}
```

Field names track `PpNodeProfile` / `PpLinkProfile` so the console renders one shape
for both single-node and mesh states.

## 7. Consequences

- `cmd_serve.cpp` may not exceed ~150 lines: argument parsing, supervisor construction,
  `server_app::run()`.
- Any new endpoint is a new function in the owning module, registered in one table.
- The console never infers state; absent data renders an explicit empty state.

## 8. Field report — Checkpoint 2B (M3 head ↔ RTX 3090 tail)

Measured on 2026-12-13. Head: Apple M3, `weft serve --models-dir models` started empty on
port 8090 (Metal, `backend=auto`). Tail: a remote RTX 3090 workstation (`<SERVER_IP>`),
`weft pp --role tail --model models/Qwen2.5-0.5B-Instruct-AWQ --split auto --backend cuda
--port 47830 --pp-allow-reconnect`. Both nodes ran the same checkpoint bytes (Qwen2.5
0.5B AWQ, 24 layers).

`POST /v1/cluster/connect` (`split=auto`, `policy=balanced`, `wire_codec=auto`,
`backend=metal`) returned `202` and reached `hetero_pp_active` within one poll interval.
The 5B-1 oracle cut after layer 0: the head keeps `embed + [0,1)`, the tail runs
`[1,24) + lm_head`. Live `GET /v1/system/cluster`:

```json
{
  "mode": "hetero_pp_active",
  "state": "ready",
  "loading_stage": "ready",
  "model": "Qwen2.5-0.5B-Instruct-AWQ",
  "session_epoch": 1,
  "split": 1,
  "policy": "balanced",
  "wire_codec": "fp16",
  "local_node": {
    "device": "metal", "backend": "metal",
    "layer_begin": 0, "layer_end": 1, "total_layers": 24,
    "has_embed": true, "has_lm_head": false,
    "vram_used_mb": 0.0, "step_ms": 13.715
  },
  "peer_node": {
    "host": "<SERVER_IP>", "port": 47830,
    "device": "cuda", "backend": "cuda",
    "layer_begin": 1, "layer_end": 24,
    "has_embed": false, "has_lm_head": true,
    "tail_step_ms": 13.715, "alive": true
  },
  "link": {
    "bandwidth_mbps": 5.594,
    "rtt_p50_ms": 4.45, "rtt_p95_ms": 6.371,
    "active_codec": "fp16", "last_payload_bytes": 118272,
    "int8_saved_ratio": 0.0, "hmac_ms": 0.0167
  },
  "recovery": { "last_fault": "none", "recovery_ms": 0.0, "replayed_tokens": 0, "degraded": false }
}
```

### 8.1 Baseline (no fault)

One SSE request to `/v1/chat/completions` with `temperature: 0`, a fixed prompt and
`max_tokens: 64`: **38 chunks, 58 bytes, `data: [DONE]` present**, final text
`The first 8 prime numbers are: 2, 3, 5, 7, 11, 13, 17, 19.`

### 8.2 `kill -9` of the tail after 7 data frames

The same request was issued again and the tail was killed with `SIGKILL` once 7 SSE data
frames had arrived. Result:

- the HTTP stream was **not** broken: still 38 chunks, 58 bytes, `[DONE]`, `curl` exit 0;
- the concatenated text is **byte-identical** to the baseline (0 duplicated, 0 skipped
  tokens), verified with `cmp`;
- the head bumped the epoch and switched to its local path:

```json
{
  "mode": "degraded_local",
  "session_epoch": 2,
  "peer_node": { "host": "<SERVER_IP>", "port": 47830, "alive": false },
  "link": { "bandwidth_mbps": 7.62, "rtt_p95_ms": 4.115, "active_codec": "fp16" },
  "recovery": {
    "last_fault": "closed",
    "recovery_ms": 1213.763,
    "replayed_tokens": 31,
    "degraded": true
  }
}
```

Interpretation: `last_fault=closed` is the peer socket closing; `recovery_ms` is the gap
from fault detection to the first token produced on the surviving stage;
`replayed_tokens` is the committed prefix re-seeded into the local KV. The epoch bump
(`1 → 2`) invalidates every stale frame, which is what keeps the replay exact.
