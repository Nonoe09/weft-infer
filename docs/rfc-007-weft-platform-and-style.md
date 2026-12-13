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
