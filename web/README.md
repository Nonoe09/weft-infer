# weft console

The single-file web console that `weft serve` embeds in the binary.

```bash
npm install
npm run build          # tsc --noEmit && vite build -> dist/index.html (single file)
python3 ../scripts/embed_web_ui.py   # inline it into apps/weft/ui/weft_ui_embedded.hpp
```

`dist/` and `node_modules/` are ignored: the generated C++ header is the committed
artifact, so a Linux build host needs no Node.js.

## Layout

| path | role |
|---|---|
| `src/api/hostBridge.ts` | one place that decides the backend origin (browser origin, or a Tauri sidecar override) |
| `src/api/types.ts` | the wire contract, field-for-field with `apps/weft/serve/*.cpp` |
| `src/api/client.ts` | JSON calls; malformed payloads are errors, never data |
| `src/api/sse.ts` | SSE reader bound to an `AbortController`, with protocol sentinels |
| `src/stores/` | the only poller (telemetry, 1 s, paused when hidden), chat sessions, catalogue |
| `src/components/` | primitives, charts, markdown, modal, error boundary |
| `src/features/` | workspace / models / cluster / connect / monitor |

Rules enforced by `tsc --noEmit` and `npm run build`: `strict`, `noUnusedLocals`, no
`any`, no bare `fetch` outside `api/`, one polling timer, and every `.tsx` under 250
lines.
