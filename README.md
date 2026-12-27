# weft-infer

[English](README.md) | [简体中文](README_ZH.md)

**A lightweight C++20 inference engine and desktop workbench for local and remote LLM workstations.**
`weft-infer` turns consumer hardware — a 24 GB discrete GPU, Apple Silicon unified memory, host RAM and an NVMe SSD — into a practical serving stack for coding agents and OpenAI-compatible clients. It ships as a single `weft` binary with a native three-protocol HTTP/SSE server, an embedded single-file Web UI, and **Weft Studio**, a Tauri v2 desktop shell for profiles, workspaces and an audited coding agent.

Licensed under [Apache-2.0](LICENSE). Version `0.3.0`.

---

## Architecture overview

```text
+-----------------------------------------------------------------------------------+
|  Agents & OpenAI-compatible clients                                               |
|  Claude Code /v1/messages    Codex CLI /v1/responses    Cursor/Cline/WorkBuddy   |
|                                                          /v1/chat/completions     |
+----------------------------------------+------------------------------------------+
                                         | HTTP / SSE, API key auth
+----------------------------------------v------------------------------------------+
|  weft serve (single C++20 binary)                                                 |
|                                                                                   |
|  1. Protocol adapters: OpenAI Chat/Completions, Anthropic Messages, Responses     |
|     streaming SSE, tool calls, thinking controls, usage + fidelity receipts       |
|                                                                                   |
|  2. Concurrency & prefix layer: Continuous Batching, Chunked Prefill,             |
|     Thinking-Aware KV, Delay Hit, HiRadix prefix cache, optional n-gram draft     |
|                                                                                   |
|  3. Tiered heterogeneous KV: [VRAM Q8_0 block=16] <-> [Host RAM] <-> [NVMe SSD]   |
|                                                                                   |
|  4. Context-First joint planner: VRAM+RAM+NVMe budget, Dense layered offload,     |
|     GGUF MoE dynamic hot experts, optional YaRN, transparent adjustments receipt  |
+----------------------------------------+------------------------------------------+
                                         | CUDA / Metal / CPU execution sessions
+----------------------------------------v------------------------------------------+
|  Backends: CUDA (sm 75/80/86/89)  |  Apple Metal  |  CPU (NEON/AVX2/AVX-512)      |
|  Weft Studio (Tauri v2 + React)   |  Embedded single-file Web UI (gzip <= 280 KiB) |
+-----------------------------------------------------------------------------------+
```

The `core/` library is pure C++20 with no platform or GPU headers; `pal/` isolates OS services; `backends/` provides CPU, Metal and CUDA execution sessions. There is no Python, PyTorch or ONNX runtime requirement.

---

## Core capabilities

### Tiered heterogeneous KV stack (`Q8_0 + Tiered + HiRadix`)

- **Block=16 KV pages** with native `Q8_0` KV cache (`--kv-type q8_0`) that halves KV memory versus FP16.
- **Three-tier lossless paging** (`--kv-tiered`): hot KV blocks stay in VRAM, cold blocks page to host RAM and then to NVMe (`--kv-cache-dir`, `--ram-kv-budget`, `--kv-tier0-blocks`) without recomputing the prompt.
- **HiRadix prefix cache on CUDA**: full blocks are promoted into a radix tree with global block identifiers and can be restored across sessions and tiers, so shared system prompts and repository context survive agent turns and tool waits.
- Independent tests verify that greedy (`temperature=0`) output through the tiered path is byte-identical to the full-VRAM baseline.

### Multi-agent concurrency and thinking optimization

- **Continuous batching + Chunked Prefill** (`--max-concurrency`, `--prefill-chunk`) keeps 4–16 concurrent requests moving without long prompt prefill freezing active streams; interactive / agent / background priority classes are exposed through `X-Weft-Priority`.
- **In-flight prefix deduplication (`Delay Hit`)** lets a request wait briefly for an already-running matching prefill instead of recomputing it.
- **Thinking-Aware KV and Shadow Prefill** optimize models that emit long `<think>` traces: reasoning-only blocks are not pinned in the radix cache, while post-thinking visible history is prefilled for the next turn.
- **Optional lossless n-gram self-speculation** (`--speculative ngram`) accelerates repetitive code and structured edits; every request reports a fidelity receipt (`exact` / speculative details).
- **Unified thinking controls** across OpenAI Chat, Anthropic Messages and Responses: `enable_thinking`, `thinking`, `reasoning_effort` and `chat_template_kwargs` at request time, plus load-time `--thinking auto|on|off` (also exposed through `/v1/models/load` and the Weft Studio load panel). Responses default to 4096 output tokens when `max_tokens` is omitted, and a visible fallback prevents blank replies if a small explicit cap ends inside `<think>`.

### Context-First joint planner

- One planner budgets **VRAM + host RAM + NVMe** together before deciding how much context, how many GPU layers and how many expert slots a model receives.
- For Dense models: automatic GGUF layer offload; for sparse MoE GGUF models: attention layers stay resident and a configurable set of **dynamic hot experts** is placed on the GPU while cold experts stream from host memory.
- The planner reserves an active-context floor first (for example, 16K Q8_0 context for a 30B-A3B MoE under a 12 GB budget) instead of filling VRAM with weights and leaving only a tiny window.
- Optional standard **YaRN** extended context (`--allow-extended-context --rope-scaling yarn`) with clear clamping when the model's native RoPE ceiling is reached.
- Every load decision returns a transparent receipt with the effective values and `adjustments` (`field`, `requested`, `effective`, `reason_code`, `detail`); `/health` and `/v1/system/telemetry` expose the same state.

### Native three protocols and remote-workstation loop

- One server exposes `/v1/chat/completions`, `/v1/messages` and `/v1/responses` (plus `/v1/completions`, `/v1/models`, `/v1/tokenize`, `/v1/models/local`, `/v1/models/load`, `/v1/models/unload`, `/v1/system/telemetry`, `/v1/system/recommend` and download/cluster APIs).
- API key authentication (`--api-key`, `--api-key-file` or `WEFT_API_KEY`) protects `/v1/*` with constant-time comparison (`Authorization: Bearer` and `x-api-key`).
- **Safe remote model library**: `/v1/models/download` accepts a mirror whitelist (`hf`, `hf-mirror`, `modelscope`), validates repo/file paths, supports persistent `.part` resume across failures and server restarts, and surfaces localized mirror/transfer error categories in the UI.
- `weft serve` embeds the single-file dashboard in the binary (no Node.js or CDN needed at runtime) and exposes model loading, telemetry, cluster topology, download and advisor views.

---

## RTX 3090 (24 GB) benchmark results

All figures below are measured results from this repository's build on an **NVIDIA GeForce RTX 3090 (24 GB)**. No synthetic or interpolated values are included; configurations are stated per row.

| Model / workload | Configuration | Measured result |
|---|---|---|
| `Qwen3-8B-Q4_K_M` | Full GPU, `Q8_0` KV, 32K–40K context | Single-stream decode **103.5–107 tok/s**; code-refactor workloads with high repetition reach **~196 tok/s** with `--speculative ngram`; 64K YaRN extension passes an **41,618-token** needle-in-a-haystack test with an exact hit |
| `Qwen3-8B-Q4_K_M` with `Q8_0 + Tiered + HiRadix` | 8 GB VRAM budget, 6 sessions × 4.1K context | Tier-0 prefix hit **0.06 s**; RAM refill **0.62 s** vs **5.77 s** cold recompute (**9.3×** faster); NVMe refill **1.29 s** (**4.5×** faster); `temperature=0` output byte-identical to the full-VRAM run |
| `Qwen3-30B-A3B-Q4_K_M` two-round agent conversation | 24 GB GPU, 40K context, ~33K-token system prompt + tool definitions | Round 1 cold prefill TTFT **117.97 s**; round 2 hit **32,944 tokens** in HiRadix and TTFT dropped to **1.65 s** (**71.7×** TTFT speedup) |
| `Qwen3-30B-A3B-Q4_K_M` Context-First hybrid | 12 GB VRAM budget | Planner allocated **16K** active Q8_0 context and **2,304 / 6,144** hot experts, streaming remaining experts from host memory |

> Notes: measurements used the repository's Qwen3-8B and Qwen3-30B-A3B GGUF files with `--kv-type q8_0` where stated. The tiered-KV comparison uses the same greedy prompt across full-VRAM, VRAM/RAM and VRAM/NVMe paths.

### Dual RTX 4090 (24 GB × 2) multi-GPU & `v0.3.0` results

Measured on **NVIDIA GeForce RTX 4090 (24 GB)** cards bridged across NUMA nodes over PCIe **`PinnedStaging`** fallback (verified with `CrossDeviceLink` 4 KB P2P canary):

| Model / workload | Configuration | Measured result |
|---|---|---|
| `Qwen3.5-4B-Q4_K_M` (3:1 hybrid, 39K) | `--gpus 0 --kv-type q8_0 --suite single` (`head_dim=256` Split-K + GDN) | **`178.8`** @ 632 / **`167.6`** @ 4.9K / **`135.9`** @ 19.6K / **`109.5 tok/s`** @ 39.2K (**3.70×** vs `29.6`) |
| `Qwen3.5-4B-Q4_K_M` (`agent-think-branch`) | `--clients 4 --agent-prefix-tokens 16384 --agent-turns 3 --kv-type q8_0` | Turn 2/3 **`99.1%–99.2%`** cached (`19,264–19,424` tok), **26.6×–27.1×** TTFT speedup (`2.5 s` vs `67.5 s`), **`95.4 agg tok/s`** (**20.6×**), **12/12 exact `sha256` match** |
| `Qwen3-30B-A3B-Q4_K_M` (4K single) | `--gpus 0` full-VRAM (`q8_0`, 5-kernel Fused MoE + CUDA Graph + `float4` router) | **`212.6–218.9 tok/s`** @ 618 tok / **`190.3–195.6 tok/s`** @ 2,392 tok (**3.9×** vs `v0.2.0` `55.8 tok/s`) |
| `Qwen3-30B-A3B-Q4_K_M` (32K single 24G) | `--gpus 0 --kv-type q4_0 --max-seq-len 32768` (full-VRAM, `cold_experts=0`) | **`207.1 tok/s`** @ 618 / **`94.7 tok/s`** @ 19K / **`69.6 tok/s`** @ 31.7K |
| `Qwen3-30B-A3B-Q4_K_M` (32K dual-GPU) | `--gpus 0,1 --kv-type k8v4 --max-seq-len 32768` (Split-K + GQA Prefill) | **`197.9`** @ 618 / **`89.6`** @ 19K (**10.4×**) / **`65.4 tok/s`** @ 31.7K (**12.2×**, TTFT **4.4×** faster) |
| `Qwen3-30B-A3B-Q4_K_M` (4-client) | `--suite concurrent --clients 4` (`q8_0` dual-GPU / `q4_0` single 24G) | **`207.9 agg tok/s`** (**2.28×** vs `91.1`, `tpot_p95=12.6 ms`) / **`205.2 agg tok/s`** (`tpot_p95=13.0 ms`) |
| `Qwen3-30B-A3B-Q4_K_M` (14G hybrid) | `--gpus 0,1 --tensor-split 10,12 --vram-budget 14G --kv-type k8v4` | **`33.0–40.3 tok/s`**, 5-turn Agent **`3.5×–12.5×`** TTFT speedup via HiRadix |
| `Qwen3-8B-Q4_K_M` (4K / 32K) | `--gpus 0` / `--gpus 0,1` (`q8_0` / `k8v4` / `q4_0`) | Single **`131.0 tok/s`** / Dual **`125.9 tok/s`**; 32K `121.2` / `114.2` / `109.2 tok/s` |

---

## Quick start

### Prerequisites

- CMake **3.22+** (or `python3 scripts/build_m4b.py` on macOS without CMake), a C++20 compiler (Clang 15+ or GCC 11+), and zlib development headers.
- Optional: **CUDA 11.8+** for NVIDIA GPUs, **Apple Metal** on macOS.
- Optional: **Node.js 22+** to rebuild the Web UI or Weft Studio; **Rust 1.77+** with Tauri v2 tooling for Weft Studio.
- `curl` on the server host if you use server-side model downloads.

### Build from source

**macOS (Apple Silicon / Metal):**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DUDF_ENABLE_METAL=ON -DUDF_ENABLE_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/weft --version          # weft 0.3.0
```

Without CMake on a macOS host, the source-only build script mirrors the same flags:

```bash
python3 scripts/build_m4b.py -j 8
```

**Linux (NVIDIA CUDA):**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DUDF_ENABLE_CUDA=ON -DUDF_ENABLE_METAL=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/weft --version
```

Set `-DCMAKE_CUDA_ARCHITECTURES=86` (or your GPU's SM) to shorten compile time; the default target list is `75;80;86;89`. CUDA 11.8 with GCC 11 is the validated toolchain.

**Linux (CPU only):**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DUDF_ENABLE_CUDA=OFF -DUDF_ENABLE_METAL=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Start `weft serve`

```bash
printf '%s\n' '<YOUR_API_KEY>' > ./weft.key
chmod 600 ./weft.key

./build/weft serve \
  --model /path/to/models/Qwen3-8B-Q4_K_M.gguf \
  --models-dir /path/to/models \
  --host 0.0.0.0 --port 8080 \
  --api-key-file ./weft.key \
  --kv-type q8_0 \
  --thinking auto \
  --speculative off
```

Open `http://localhost:8080/` for the built-in dashboard, or verify the server:

```bash
curl -s http://localhost:8080/health | jq '{status, version, model, max_seq_len, kv_quant}'
# {"status":"ok","version":"0.3.0", ...}
```

Common options:

| Option | Meaning |
|---|---|
| `--api-key-file <path>` | Read the API key from the first non-empty line of a file. Also `--api-key <key>` or environment `WEFT_API_KEY`; `/v1/*` requires Bearer or `x-api-key`. |
| `--models-dir <dir>` | Root directory allowed for model discovery and `/v1/models/load`. |
| `--kv-type auto\|fp16\|q8_0\|k8v4\|q4_0` | KV cache precision: `q8_0` (-50% vs FP16), asymmetric `k8v4` (-22.5% vs `q8_0`), Hadamard-rotated `q4_0` (-45% vs `q8_0`). |
| `--thinking auto\|on\|off` | Default thinking mode for reasoning models; request-level overrides always win. |
| `--max-thinking-tokens <n>` | Optional thinking token budget before auto-closing `</think>` (`0` = unlimited); overridable per request across all three protocols. |
| `--speculative off\|auto\|ngram` | Optional self-speculation; `ngram` is a lossless draft mode for repetitive text/code. |
| `--kv-tiered` | Enable the three-tier KV store (VRAM + host RAM + NVMe) and HiRadix on CUDA. |
| `--ram-kv-budget <size>` | Host RAM KV budget for tiered mode (for example `8G`). |
| `--kv-cache-dir <path>` | NVMe/SSD directory for Tier-2 cold KV blocks. |
| `--kv-tier0-blocks <n>` | Cap on pinned Tier-0 VRAM KV blocks. |
| `--max-concurrency <n>` | Concurrent sequence slots, 1–16. |
| `--max-seq-len <n>` | Requested context window; omitted means plan from available memory. |
| `--allow-extended-context --rope-scaling yarn` | Enable YaRN context extension beyond the model's native RoPE limit. |
| `--vram-budget <size>` | Hard GPU/unified-memory ceiling (aggregate across selected GPUs on multi-GPU, e.g. `14G` or `8192MiB`). |
| `--gpus <auto\|0,1\|0>` | Select CUDA GPUs (`auto` excludes `< sm_75` or `< 2 GiB` free VRAM; comma list overrides explicitly). |
| `--tensor-split <w...>` | Positive per-GPU split weights matching `--gpus` (e.g. `10,12`). |
| `--disable-p2p` | Force `PinnedStaging` host-bounce activation links instead of direct CUDA P2P (equivalent to `WEFT_DISABLE_P2P=1`). |
| `--backend auto\|cpu\|metal\|cuda` | Force or select an execution backend. |

If `--host` is bound to a non-loopback address and no API key is configured, `weft serve` prints a warning and every `/v1/*` endpoint is reachable by anyone who can reach the port — always set `--api-key-file` (or `WEFT_API_KEY`) on shared networks.

---

## Connect external agents

All three protocol entry points share the same loaded model, scheduler, KV tiers and API key validation. Use `GET /v1/models` to discover the served model id (for GGUF it defaults to the file name unless `--served-model-name` is set).

### Claude Code (`/v1/messages`)

```bash
export ANTHROPIC_BASE_URL=http://localhost:8080
export ANTHROPIC_AUTH_TOKEN=<YOUR_API_KEY>
claude --model Qwen3-8B-Q4_K_M.gguf
```

For a remote workstation, use `ANTHROPIC_BASE_URL=http://<SERVER_IP>:8080`.

### Codex CLI (`/v1/responses`)

```toml
# ~/.codex/config.toml
model = "Qwen3-8B-Q4_K_M.gguf"
model_provider = "weft"

[model_providers.weft]
name = "Weft"
base_url = "http://localhost:8080/v1"
env_key = "WEFT_API_KEY"
wire_api = "responses"
```

```bash
export WEFT_API_KEY=<YOUR_API_KEY>
codex
```

### Cursor / Cline / WorkBuddy (`/v1/chat/completions`)

Choose the OpenAI-compatible provider in the client and configure:

```text
Base URL:  http://localhost:8080/v1     (remote: http://<SERVER_IP>:8080/v1)
API Key:   <YOUR_API_KEY>
Model:     the id returned by GET /v1/models (for example Qwen3-8B-Q4_K_M.gguf)
```

Tool schemas are canonicalized identically across OpenAI, Anthropic and Responses, and streaming responses include `reasoning_content`, `content`, `tool_calls` and usage fields where the protocol defines them. For reasoning models, clients can send `enable_thinking: false`, `thinking: {"type":"disabled"}`, or `reasoning_effort: "none"` to disable a thinking trace per request.

---

### Docker (Linux CUDA) & `weft bench`

```bash
# Run official multi-stage CUDA image (sm_75;80;86;89;90)
docker run --gpus all -p 8080:8080 \
  -v /path/to/models:/models -v /path/to/cache:/cache \
  ghcr.io/nonoe09/weft:cuda

# Standardized benchmark suite (single / agent / concurrent) with regression gate
./build/weft bench --model /path/to/models/Qwen3-30B-A3B-Q4_K_M.gguf \
  --gpus 0 --kv-type q8_0 --max-seq-len 4096 \
  --suite all --output baseline.json
./build/weft bench --model /path/to/models/Qwen3-30B-A3B-Q4_K_M.gguf \
  --gpus 0 --kv-type q8_0 --max-seq-len 4096 \
  --suite all --compare baseline.json --require-exact-hash
```

---

## Weft Studio desktop app

**Weft Studio** wraps the same `web/dist/index.html` console in a Tauri v2 + Rust desktop shell and adds native capabilities: service profiles stored in a local SQLite database, workspace binding, attachment handling, an audited coding agent with snapshot/revert, permission modes and MCP/media integrations.

**Weft Studio on macOS and Linux ships with the `weft` engine bundled as a built-in sidecar and works out of the box.** Switching to **Local weft** starts the loopback engine (`127.0.0.1`) automatically or with one click, reuses an already-running external `weft serve` on that port, serves the same default models directory used by the **This machine** download page, and shuts the managed child down when the app exits. Local API keys are stored in SQLite and attached by the Rust proxy, so no manual key entry is needed.

**The Windows build of Weft Studio has no bundled Linux/CUDA engine.** Connect it to a remote Linux/CUDA host running `weft serve`, or to a local **WSL2** instance of `weft serve`; the Models page shows a shortcut to connection profiles when the active service is offline.

Install a release build:

- **macOS (Apple Silicon):** open `Weft-Studio_0.3.0_aarch64.dmg`, copy **Weft Studio.app** into `/Applications`, then clear Gatekeeper's quarantine attribute if macOS blocks the first launch:

```bash
xattr -cr "/Applications/Weft Studio.app"
```

- **Linux x86_64:** install `Weft-Studio_0.3.0_amd64.deb` or run `Weft-Studio_0.3.0_amd64.AppImage`.
- **Windows x86_64:** install `Weft-Studio_0.3.0_x64.msi` or `Weft-Studio_0.3.0_x64-setup.exe`, then connect to a remote Linux/CUDA host or local WSL2.

Security defaults:

- The database directory is created with `0700` permissions and the DB/WAL/SHM files with `0600`; API keys are stored locally and never serialized back to the webview (only `has_key` booleans cross IPC).
- File and shell tools run through sandboxed Rust commands confined to the bound workspace; symlink escapes and path traversal are refused, and shell processes run with timeouts and process-tree cleanup.
- The `qa-harness` Cargo feature is **off by default** and disabled in release builds.
- The embedded Web UI is gzip-compressed to `<= 280 KiB` and guarded by `scripts/embed_web_ui.py --check` in CI.

Build the console and desktop bundle:

```bash
cd web
npm ci
npm run build
cd ..
python3 scripts/embed_web_ui.py
python3 scripts/embed_web_ui.py --check

# macOS / Linux: stage the built engine into studio/src-tauri/binaries/weft-<triple>
python3 scripts/stage_sidecar.py

cd studio/src-tauri
cargo test
cargo tauri build --bundles app        # macOS .app; on Linux use --bundles appimage,deb
```

---

## Repository layout

```text
core/           C++20 core: scheduler, KV allocator/tiering, radix, samplers, tokenizer, planner, protocols
pal/            OS abstraction: HTTP server, sockets, mapped files, async block stores, system probes
backends/       CPU, Apple Metal, CUDA execution sessions and kernels
apps/weft/      `weft` CLI, serve runtime, protocol adapters, embedded UI header
web/            Single-file React/TypeScript console (built into the engine binary)
studio/         Weft Studio Tauri v2 + Rust desktop shell
tests/          C++ unit/integration suite (22 tests on macOS, 25 on Linux CUDA)
scripts/        Build, UI embedding and verification helpers
docs/           Architecture RFCs, design notes and release notes
```

---

## Roadmap

- **v0.1.1** — built-in macOS/Linux engine sidecar, unified offline model-library UX, Windows Weft Studio packaging, and cross-platform CI.
- **v0.2.0** — single-process heterogeneous multi-GPU memory pool (`--gpus`, `--tensor-split`, `CrossDeviceLink` P2P/PinnedStaging with 4 KB canary), balanced MoE Hybrid + `--kv-tiered`, and multi-GPU Advisor/Studio integration.
- **v0.2.1** — Split-GGUF sharded loading & `v.*` auxiliary skip, `--kv-type k8v4` / Hadamard `q4_0` KV, `Q2_K`/`Q3_K`/`IQ4_XS` sub-4-bit kernels, `--max-thinking-tokens` auto-close, and **211.9 tok/s** CUDA MoE on RTX 4090.
- **v0.3.0** — State-Aware HiRadix & `<think>` branch rollback (99%+ reuse, **21.9×–26.5×** TTFT speedup, exact `sha256` parity), native three-backend Gated DeltaNet (`LinearRecurrent`) on CUDA/Metal/CPU, `head_dim=256` Split-K (**3.65×** @ 39K), and `weft bench --suite agent-think-branch`.
- **v0.2.2** — Split-K/GQA Prefill for `k8v4`/`q4_0` (**10.4×–12.2×** long-context Decode, single 24G 32K `69.6 tok/s`), `batch=1..8` Fused MoE + CUDA Graph (**207.9 agg tok/s**), `weft bench`, CUDA Docker/GHCR, `docs/ARCHITECTURE.md` & `ModelExecutionSpec`.
- **Next** — next-generation hybrid linear attention support.

---

## License

[Apache License 2.0](LICENSE). See [CHANGELOG.md](CHANGELOG.md) for release history (`v0.3.0` and earlier) and [docs/RELEASE_NOTES_v0.1.1.md](docs/RELEASE_NOTES_v0.1.1.md) / [docs/RELEASE_NOTES_v0.1.0.md](docs/RELEASE_NOTES_v0.1.0.md) for prior release notes.
