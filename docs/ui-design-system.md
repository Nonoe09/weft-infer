# Weft UI Design System

Single source of visual truth for `web/`. The console is an **instrument panel**, not a
landing page: Linear / Vercel Geist industrial minimalism, dense but calm, everything
aligned to an 8 px grid, numbers always monospaced.

## 1. Tokens (`web/src/styles/tokens.css`)

```css
:root {
  /* surfaces */
  --bg-canvas: #09090B;
  --bg-surface: #111113;
  --bg-elevated: #18181B;
  --bg-hover: #1F1F23;
  --border-subtle: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.14);

  /* text */
  --text-primary: #F4F4F5;
  --text-secondary: #A1A1AA;
  --text-tertiary: #71717A;
  --text-inverse: #09090B;

  /* semantic */
  --accent: #FAFAFA;            /* primary action is monochrome, not blue */
  --exact: #10B981;
  --approx: #F59E0B;
  --error: #EF4444;
  --chart-1: #3B82F6;
  --chart-2: #06B6D4;

  /* geometry */
  --radius-sm: 6px;
  --radius-md: 10px;
  --radius-lg: 14px;
  --rail-w: 216px;
  --rail-w-collapsed: 56px;
  --topbar-h: 44px;
  --space-1: 4px; --space-2: 8px; --space-3: 12px;
  --space-4: 16px; --space-5: 24px; --space-6: 32px;

  /* type */
  --font-sans: ui-sans-serif, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --fs-xs: 11px; --fs-sm: 12px; --fs-md: 13px; --fs-lg: 15px; --fs-xl: 20px;
  --lh-tight: 1.25; --lh-normal: 1.5;

  /* motion */
  --ease: cubic-bezier(0.2, 0, 0, 1);
  --dur-fast: 120ms; --dur: 180ms;
}

[data-theme="light"] {
  --bg-canvas: #FAFAFA;
  --bg-surface: #FFFFFF;
  --bg-elevated: #F4F4F5;
  --bg-hover: #EDEDEF;
  --border-subtle: rgba(9, 9, 11, 0.08);
  --border-strong: rgba(9, 9, 11, 0.16);
  --text-primary: #18181B;
  --text-secondary: #52525B;
  --text-tertiary: #7C7C86;
  --text-inverse: #FAFAFA;
  --accent: #18181B;
  --exact: #059669;
  --approx: #B45309;
  --error: #DC2626;
  --chart-1: #2563EB;
  --chart-2: #0891B2;
}
```

Rules:

- **Numbers**: `.tnum { font-variant-numeric: tabular-nums; font-family: var(--font-mono); }`
  on every physical value (`tok/s`, TTFT, VRAM, η, RTT, ctx). No width jitter.
- **Forbidden**: neon glow, purple/blue gradient washes, drop shadows > 1 px, animated
  gradients, rounded-pill spam, emoji as icons (use `lucide-react`, 16 px, 1.5 stroke).
- Focus ring: `outline: 2px solid var(--chart-1); outline-offset: 2px` on `:focus-visible`.

## 2. App Shell

```
┌──────────┬────────────────────────────────────────────────────────────┐
│ rail     │ topbar 44px: [model pill ⌘K] ........ [VRAM][Exact][pulse][⏻]│
│ 216/56   ├────────────────────────────────────────────────────────────┤
│ nav      │ view (only this region scrolls)                             │
│ ...      │                                                             │
│ endpoint │                                                             │
│ theme    │                                                             │
└──────────┴────────────────────────────────────────────────────────────┘
```

- Shell is `h-screen overflow-hidden`; each view owns its own scroll container.
- Rail items: icon + label, 32 px rows, active = `--bg-elevated` + 2 px left bar in
  `--text-primary`. Collapsed shows icons with tooltips.
- Model pill: truncated model name, dot = state (`exact` green, `approx` amber, none =
  hollow). Click / `Cmd·Ctrl+K` opens the local-model quick switcher (same data as
  Models view, real `/v1/models/local`).
- Fidelity badge: `Exact` green outlined, `Approx` amber with the reason in the tooltip.
- Speed pulse: last `tok_s` + 32-sample sparkline from `perf_history`.
- ⏻ triggers `POST /v1/models/unload` behind a confirm.

## 3. Views

### 3.1 Workspace

- Left `240px`: session list (localStorage), search, rename/delete; collapsible
  parameters (`temperature`, `top_p`, `max_tokens`, `system`, `X-Weft-Priority`).
- Center: chat column max `760px`, centered. Markdown via `marked` + DOMPurify.
  Code blocks get a header (language + copy). `reasoning_content` renders as a
  collapsible card that is open while streaming and auto-collapses when content starts.
  `tool_calls` render as monospace cards (`name` · pretty-printed arguments).
- Reply footer: `TTFT 71.5 ms · 141 tok/s · Radix 224 · exact` + regenerate.
- Streaming: send button becomes red **Stop** (aborts the SSE controller).
- Empty model ⇒ inline load card (top 3 local models, one click).
- Live Preview drawer (right, collapsible): for `html`/`svg` blocks a `Preview` action
  renders into `<iframe sandbox="allow-scripts" srcdoc=…>` — **`allow-same-origin` is
  forbidden**; toggle `Rendered / Source`.

### 3.2 Models

- 4 hardware cards (`device`, `memory budget`, `device BW`, `CPU W4A8 BW`) + `Refresh`.
- Local table from `/v1/models/local`: name, `model_type`, template, quant, size on
  disk, loaded badge, `Load` (popover: budget / concurrency / sparse KV) and `Unload`.
  Busy rows show a spinner; failures raise a toast with the server's message.
- Three advisor cards (`Fastest` / `Strongest` / `Longest context`): `Load Now` when the
  model is present locally, otherwise copy-CLI.
- Compatibility matrix (14 rows) with a family filter and tier badges.

### 3.3 Cluster

- `/v1/system/cluster` only. `single_node` ⇒ empty state with the two-step recipe
  (tail command, head command) generated from the real origin.
- Mesh ⇒ Stage 0 box → link bridge (bytes/s, RTT, `FP16`/`INT8` chip) → Stage 1 box;
  footer shows `session_epoch` and per-stage layer ranges.

### 3.4 Connect

- Tool list: `Claude Code` → `/v1/messages`, `Codex CLI` → `/v1/responses`,
  `Cursor / Cline` → `/v1/chat/completions`, `cURL`.
- Right pane pre-fills the real origin + loaded model, lets the user pick the default
  priority, and offers **Test connection**, which issues a real minimal request and
  reports status, `X-Weft-Fidelity` and elapsed ms. Never a simulated result.

### 3.5 Monitor

- Four KPI cards: `Decode tok/s`, `TTFT`, `η_bw`, `Fidelity · queue depths`.
- Hand-rolled SVG line chart over `perf_history` (no chart library), plus the VRAM
  arena as a segmented bar (weights / KV / hot experts / free).
- Bottom strip: Radix hits & reused tokens, cold-expert swaps, SSD read bytes.

## 4. States

| State | Presentation |
|---|---|
| loading | skeleton blocks (no spinners in the first paint) |
| empty | one sentence + the primary action |
| error | inline banner with the server message + retry |
| disconnected | topbar turns `--error`, polling backs off to 5 s, banner offers retry |
| unloaded | inference panes show the load card; control panes stay live |

## 5. Conventions

- One telemetry timer in `stores/telemetry.ts` (1 s, paused on `document.hidden`).
- Every SSE request gets an `AbortController`; unmount aborts.
- No component exceeds 250 lines; shared primitives live in `components/`
  (`Button`, `Card`, `Badge`, `Field`, `Sparkline`, `EmptyState`, `Toast`).
- All network types in `api/types.ts`; no inline object literals crossing the boundary.
