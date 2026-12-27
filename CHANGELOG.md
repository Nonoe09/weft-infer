# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-26

State-Aware HiRadix with `<think>` rollback, native three-backend Gated DeltaNet (`LinearRecurrent`) hybrid architecture support, full `head_dim=256` long-context acceleration (3.65× @ 39K), and the `agent-think-branch` benchmark suite.

### Added

- **State-Aware HiRadix & `<think>` branch rollback (model-agnostic core)** — introduced `RecurrentStateLayout`, `RecurrentStateSlotPool`, `StateSnapshotStore` (Tier-1 RAM LRU with atomic `pin` protection), dual-track `match_prefix_hybrid()` enforcing Invariant 1 ($L_{\text{reuse}} = \min(L_{\text{kv}}, P_{\text{state}})$), **Prefill Tail Split (`floor(L/16)*16`)** for irreversible recurrent state checkpoints, and the `<think>` pollution lock. Multi-agent concurrent `<think>`-stripping achieves **99%+ long-prefix reuse, 20×–30× TTFT speedup, and 100% token-exact `sha256` parity**.
- **Native three-backend Gated DeltaNet (`LinearRecurrent`)** — driven purely by `ModelExecutionSpec` / `LayerSpec` with zero model-name branching (validated on `Qwen3.5-4B-Q4_K_M` 3:1 hybrid architecture): **CUDA** (`V_TILE=32` shared-memory resident kernel, 0 spills, Per-Stage CUDA Graph), **Apple Silicon Metal** (`MTLResourceStorageModeShared` zero-copy `RecurrentStatePool`), and **CPU** golden reference aligned token-for-token with `llama.cpp`.
- **Full `head_dim=256` long-context pipeline** — added split-half Partial IMROPE, interleaved `[Q | gate]` output gating, and `head_dim=256` Split-K Decode across `fp16` / `q8_0` / `k8v4` / `q4_0` (**3.70×** faster 39K decode: `29.60 -> 109.54 tok/s` on exclusive RTX 4090).
- **`weft bench --suite agent-think-branch`** — standardized multi-client coding-agent benchmark measuring shared long-prefix reuse with `<think>...</think>` stripping across turns, per-turn TTFT (`p50`/`p95`), aggregate decode throughput, and deterministic `combined_sha256` parity.

### Fixed

- **CUDA `HeadDim=256` Split-K cross-half reduction bug** — guarded all 5 `merge_sub(16)` calls in `paged_attention_*` kernels with `if constexpr (ThreadsPerTok <= 16U)`, eliminating cross-chunk divergence (`max_abs_diff`: `2.1147 -> 0.0637`, `corr`: `0.9845 -> 0.999980`) and restoring 100% exact `sha256` match across all 3 turns × 4 clients.
- **Shadow prefill Invariant 1 enforcement** — updated `ContinuousScheduler::try_start_shadow_slot()` to use `match_prefix_hybrid()` + `import_recurrent_state()` on hybrid models instead of legacy KV-only `match_prefix()`.
- Version bumped to `0.3.0` across CMake, C++ (`weft --version`, `/health`, `/v1/system/telemetry`), Web console (`weft-console`), and Weft Studio (`tauri.conf.json`, `Cargo.toml`, `Cargo.lock`).

## [0.2.2] - 2026-12-25

Long-context low-bit KV acceleration, batched multi-client CUDA MoE with CUDA Graph, standardized `weft bench` regression gating, official CUDA Docker publishing, and architectural stabilization.

### Performance

- **Long-context low-bit KV acceleration (`k8v4` / `q4_0`)** — added Split-K Decode, GQA Prefill tiling, and `--kv-tiered` Mode A Split-K support for asymmetric `--kv-type k8v4` and Hadamard-rotated `--kv-type q4_0`, delivering **10.4×–12.2×** faster 19K–31K Decode and **3.6×–4.6×** lower TTFT on RTX 4090. A single 24 GB RTX 4090 now runs `Qwen3-30B-A3B-Q4_K_M` at full-VRAM **32K context** with zero cold experts at **`69.6 tok/s`**.
- **Multi-client MoE device-side batching (`batch=1..8`)** — generalized the 5-kernel deterministic Fused Grouped MoE path and Per-Stage CUDA Graph replay from `batch=1` to `batch=1..8` (fixed pre-allocated scratch buffers, zero D2H routing sync, no `atomicAdd`). 4-client concurrent throughput improved **2.28×** (`91.1 -> 207.9 agg tok/s` dual-GPU `q8_0`, `205.2 agg tok/s` single-GPU 24G `q4_0`), cutting `tpot_p95` from `36.8 ms` to `12.6 ms`.

### Added

- **Standardized `weft bench` subcommand** — pure C++20 benchmarking suite (`single` / `agent` / `concurrent`) supporting self-hosted loopback `weft serve` and external OpenAI-compatible endpoints, structured JSON reports, deterministic `output_sha256` fingerprinting, and automated `--compare` regression gates. Defaults `max_concurrency` to `1` for `single` and `agent` suites.
- **Official Linux CUDA Docker & GHCR pipeline** — multi-stage `docker/Dockerfile.cuda` targeting `sm_75;80;86;89;90` with a minimal runtime image (non-root `weft` user, `/models` and `/cache` volumes) and `.github/workflows/docker-cuda.yml` for PR build checks and tag-driven GHCR publishing.

### Changed

- **Engine architecture stabilization** — published `docs/ARCHITECTURE.md` defining the four-layer unidirectional dependency boundary and five system invariants; introduced static `ModelExecutionSpec` contract and upgraded `MultiGpuContextPlanner` with native accounting for `LinearRecurrent` state slots, `HostLookupSpec` resident/NVMe tiers, and cross-layer KV sharing guards; completed a zero-behavior-change 5-module split of `cuda_execution_session.cpp` (`cuda_session_state.hpp`, `cuda_weight_loader.cpp`, `cuda_attn_executor.cpp`, `cuda_ffn_executor.cpp`, `cuda_execution_session.cpp`).
- Version bumped to `0.2.2` across CMake, C++ (`weft --version`, `/health`, `/v1/system/telemetry`), Web console (`weft-console`), and Weft Studio (`tauri.conf.json`, `Cargo.toml`, `Cargo.lock`).
- Updated `README.md` and `README_ZH.md` with `weft bench`, Docker quickstart commands, and latest RTX 4090 long-context and concurrency benchmarks.

## [0.2.1] - 2026-12-24

Scale, context compression, sub-4-bit GGUF quantization, thinking budget control, and a 3.8× CUDA MoE throughput breakthrough on consumer workstations.

### Added

- **Split-GGUF native sharded loading & directory aggregation** — automatically detects standard `*-00001-of-0000N.gguf` shards (resolving non-first shard paths back to shard 1), validates `split.no`, `split.count`, and `split.tensors.count` across multiple `mmap` handles (`std::vector<MappedShard>`), and aggregates multi-shard models into a single logical entry with summed size across `--models-dir`, `/v1/models`, and Model Library.
- **Safe non-LM auxiliary tensor skipping** — pure-text GGUF loading skips known multimodal/vision projection prefixes (`v.*`, `mm.*`, `vision.*`) with a summary log instead of failing, enabling direct text-only loading of Ollama single-file VL GGUF blobs while keeping strict validation on LM core tensors.
- **Asymmetric `K8V4` and Hadamard-rotated `Q4_0` KV compression** — `--kv-type k8v4` (`K=Q8_0, V=Block-32 Q4_0`, **-22.5% KV** vs `q8_0`) and `--kv-type q4_0` (orthogonal Walsh-Hadamard rotation `R = H D` with zero inner-loop inverse transform, **-45% KV** vs `q8_0`, **-72%** vs `fp16`), fully wired through `PagedKvLayout`, `MultiGpuContextPlanner`, three-tier HiRadix (`VRAM <-> RAM <-> NVMe`), CPU, Apple Metal, and NVIDIA CUDA.
- **Sub-4-bit GGUF weight kernels (`Q2_K`, `Q3_K`, `IQ4_XS`)** — exact ggml block layouts (`84 B`, `110 B`, `136 B` per 256 elements including standard `kvalues_iq4nl` table) with bit-exact dequantization (`dequant_max_err = 0`) and GEMV/GEMM/Embed/`lm_head` support across CPU, Apple Metal, and NVIDIA CUDA.
- **Universal thinking budget & auto-close `</think>`** — new `--max-thinking-tokens <N>` CLI flag and per-request overrides (`max_thinking_tokens`, `thinking_budget`, Anthropic `thinking.budget_tokens`) across OpenAI Chat, Anthropic Messages, and OpenAI Responses; deterministically injects the model's closing tag sequence and transitions SSE streaming from `reasoning_content`/`thinking` to `content`/`text`.
- **Lightweight MoE profiling switch** — optional `WEFT_PROFILE_MOE=1` breakdown (zero overhead when disabled) for tracking `Router+Sync`, `GPU_Hot`, `CPU_Cold`, `Migration_H2D`, and kernel counts.

### Performance

- **CUDA MoE full-VRAM throughput: `55.8 -> 211.9 tok/s` (3.8×) on RTX 4090** — replaced per-layer D2H `top_k` synchronization and 64 serial micro-kernels with a device-side pointer table, 5-kernel deterministic Fused Grouped MoE Decode (no `atomicAdd`), Per-Stage CUDA Graph replay, and a 2-kernel full-SM coalesced `float4` router GEMV + parallel warp softmax top-k (eliminating the `5.39 ms/tok` single-block router bottleneck).
- **CUDA MoE 14G dual-GPU hybrid: `TTFT 6.18s -> 1.41s`, `Decode 12.8 -> 34.0 tok/s`** — load-time hot-slot warmup (eliminating cold Prefill `hot=0`), 2-barrier flattened CPU cold-expert pool (NUMA-aware default cap of 16 threads on EPYC 7B13), Prefill migration freeze, global per-step migration throttling (`<= 4/step`), and hysteresis (`heat >= 3.0`).

### Changed

- Version bumped to `0.2.1` across CMake, C++ (`weft --version`, `/health`, `/v1/system/telemetry`), Web console (`weft-console`), and Weft Studio (`tauri.conf.json`, `Cargo.toml`, `Cargo.lock`).
- Updated `README.md` and `README_ZH.md` with `--kv-type k8v4|q4_0`, `--max-thinking-tokens`, and latest dual RTX 4090 benchmarks.

## [0.2.0] - 2026-12-18

Single-process heterogeneous multi-GPU memory pooling, cross-device pipelined execution, MoE tiered-KV enablement, and multi-GPU telemetry across CLI, server, and Weft Studio.

### Added

- **Single-process heterogeneous multi-GPU pool** — unified CLI flags (`--gpus <auto|0,1|0>`, `--tensor-split <w...>`, `--disable-p2p` / `WEFT_DISABLE_P2P=1`) across `weft serve` and `weft run` (Safetensors and GGUF). Automatic device selection filters out unsupported display/legacy adapters (`sm < 75` or `< 2 GiB` free VRAM) with human-readable `exclude_reason` diagnostics.
- **Per-device isolation & zero-blocking `CrossDeviceLink`** — per-GPU capability tables (SM version, native BF16/DP4A flags, estimated bandwidth, dedicated compute/DMA streams, dedicated `cublasHandle_t`, and `OwnedDeviceBuffer` / `ScopedCudaDevice` RAII cleanup) eliminate shared global CUDA device assumptions; `CrossDeviceLink` drives stream-to-stream handoffs via CUDA events (`P2P` via `cudaMemcpyPeerAsync` with a boot-time **4 KB P2P canary self-test** that verifies byte-exact integrity and auto-falls back to pre-allocated `PinnedStaging` on failure, rejecting unsafe cross-GPU `BF16` transfers).
- **Heterogeneous multi-GPU execution & planner** — balanced MoE Hybrid hot-expert residency (`MultiGpuContextPlanner` avoiding GPU-0 starvation by weighting hot-expert headroom across cards), compact last-row activation return for Tied Embeddings (`lm_head_returns_to_stage0`), globally aligned Logical Block IDs preserving Continuous Batching and Radix prefix sharing across stages, and per-stage CUDA Graph decode subgraphs on pure-GPU dense stages.
- **MoE `--kv-tiered` enablement & multi-GPU DMA** — lifted the MoE hybrid restriction on `--kv-tiered` (`HiRadix` VRAM ↔ host RAM ↔ NVMe); Tier-1 host RAM KV budget is derived from an 85% host memory safety watermark after reserving cold-expert footprints, with `ScopedCudaDevice`-guarded per-stage DMA transfers in `KvTierManager`.
- **Multi-GPU Hardware Probe, Advisor & Weft Studio integration** — `/v1/system/hardware` and `/v1/advisor` expose backward-compatible aggregate GPU budgets alongside `gpu_count` and per-GPU `gpus[]` descriptors (`sm`, VRAM, bandwidth, P2P peers, eligibility); `model_advisor` evaluates Dense and sparse MoE models over combined GPU VRAM + host RAM; Weft Studio renders multi-GPU aggregate summaries and per-card badges.

### Changed

- Version bumped to `0.2.0` across CMake, C++ (`weft --version`, `/health`, `/v1/system/telemetry`), Web console (`weft-console`), and Weft Studio (`tauri.conf.json`, `Cargo.toml`, `Cargo.lock`).
- Updated `README.md` and `README_ZH.md` with multi-GPU CLI options and dual RTX 4090 measured throughput/hit-rate benchmarks.

### Fixed

- Live `cudaMemGetInfo` and hardware probing now serve as the single source of truth for free VRAM; stale `profile.json` entries no longer clamp idle GPUs downward, and `MultiGpuContextPlanner` shares the exact stage budget ceiling with `CudaExecutionSession`.
- `--vram-budget` now consistently denotes aggregate multi-GPU VRAM budget across both `load_plan.cpp` and `CudaExecutionSession`; tight MoE configurations that cannot fit attention skeletons and KV return `StatusCode::ResourceExhausted` cleanly instead of misrouting `cold_expert_bytes > 0` into the Dense `CudaGgufHybridWorker` path.
- `weft run` GGUF execution forwards `--gpus`, `--tensor-split`, `--disable-p2p`, and `--vram-budget` consistently with Safetensors; `/v1/system/telemetry` refreshes `multi_gpu.stages[*]` expert hit, cold eval, and migration counters live on every inference step.

## [0.1.1] - 2026-12-16

Out-of-the-box desktop polish and Windows packaging; core inference operators are unchanged.

### Added

- **Built-in local engine on macOS/Linux** — Weft Studio bundles the compiled `weft` executable as a Tauri `externalBin` sidecar (platform configs only on macOS/Linux). The local engine manager probes `127.0.0.1:<port>/health` before starting, adopts an already-running external `weft serve` without owning or killing it, binds loopback only, shares the default models directory with the "This machine" download page, stores the generated loopback key in SQLite for the Rust proxy, and gracefully terminates managed children on exit.
- **Local engine commands and lifecycle UX** — `local_engine_status`, `start_local_engine` and `stop_local_engine` expose managed/external/starting state and logs; switching to an offline **Local weft** profile auto-attempts startup and offers one-click start, with live startup logs and error feedback.
- **Unified offline model-library card** — the Models page replaces repeated raw `advisor unavailable` / `cannot list local models` banners with one friendly card: macOS/Linux local-engine start plus profile switching, or offline retry plus a Windows remote-Linux/WSL2 hint.
- **Windows Weft Studio packaging** — `windows-x86_64` release jobs build `.msi` and NSIS `.exe` installers (without a sidecar), check the release binary for zero QA-harness strings, and add Windows to the Rust CI matrix.
- **Sidecar staging helpers** — `scripts/stage_sidecar.py` copies a built engine to `studio/src-tauri/binaries/weft-<target-triple>` for local/release builds; `scripts/check_release_binary.py` provides a cross-platform QA-string gate.

### Changed

- Windows Weft Studio has no bundled engine and guides users to a remote Linux/CUDA server or local WSL2; Rust path/permission/process handling and tests are platform-gated for MSVC.
- Empty-state and model-table copy now explains both `.gguf` files and HuggingFace model directories (`config.json` + weights) in English and Chinese.
- Release workflow depends the macOS/Linux Studio builds on the engine archive and verifies the bundled engine inside the `.app` and `.deb`; version bumped to `0.1.1` across CMake, C++, Studio and Web.
- README and README_ZH document the macOS `xattr -cr "/Applications/Weft Studio.app"` quarantine step, built-in macOS/Linux engine, and Windows remote-Linux/WSL2 workflow.

### Fixed

- Windows path comparisons now consistently strip `\\?\` verbatim prefixes and normalize separators/case (`normalize_path_for_display`, `path_text_eq`) across workspace summaries, revert checks, skills, media serving, QA reads and tests; fixes the Windows `project_context_reports_stack_and_docs` assertion.
- Remote downloader finalization now commits the `.part` rename and removes `.part.meta` synchronously before publishing `completed`; the serve control test uses bounded condition polling and a deterministic multi-connection stall fixture instead of fixed sleeps.
- Windows Rust builds compile warning-free under `RUSTFLAGS="-D warnings"`; the Unix-only `std::fs` import in attachment path helpers is now platform-gated.
- Changing the local models directory from the desktop Models page now saves the path, restarts a Studio-managed sidecar with the new `--models-dir`, and refreshes the local model list; managed local connections no longer show the redundant server/local scope tabs.
- Desktop startup now probes and launches the bundled local engine at App initialization for the local profile, and suppresses the misleading `FirstRunCard` whenever a bundled sidecar is available (remote/Windows offline guidance remains).
- Offline cold starts no longer repeat transport fallbacks across hardware, local-model and advisor panels.
- Local engine defaults to the same models directory as the desktop downloader, so models downloaded on the "This machine" page are discovered immediately by the bundled engine.

## [0.1.0] - 2026-12-16

First public release of `weft-infer` and **Weft Studio**, licensed under Apache-2.0.

### Added

- **Engine & kernels** — pure C++20 core with CPU (NEON / AVX2 / AVX-512), Apple Metal and CUDA (SM 75/80/86/89) execution sessions; GGUF (`Q4_0`, `Q4_K`, `Q5_0`, `Q6_K`, `Q8_0`) and HuggingFace Safetensors (AWQ / GPTQ 4-bit grouped) loaders; BPE tokenizer, streaming sampler, zero-allocation hot path, fidelity receipts and structured priority scheduling.
- **Tiered heterogeneous KV & HiRadix** — block=16 KV pages with native `Q8_0` quantized KV, lossless VRAM ↔ host RAM ↔ NVMe paging (`--kv-tiered`, `--ram-kv-budget`, `--kv-cache-dir`, `--kv-tier0-blocks`), and HiRadix prefix reuse across tiers and sessions on CUDA.
- **Multi-agent concurrency & protocol compatibility** — continuous batching, Chunked Prefill, Thinking-Aware KV, Shadow Prefill, Delay Hit in-flight prefix deduplication, optional lossless n-gram self-speculation; native streaming endpoints for OpenAI Chat/Completions (`/v1/chat/completions`), Anthropic Messages (`/v1/messages`) and OpenAI Responses (`/v1/responses`); canonicalized tool schemas; unified request and load-time thinking controls (`enable_thinking`, `thinking`, `reasoning_effort`, `chat_template_kwargs`, `--thinking auto|on|off`).
- **Context-First joint planner** — unified VRAM + host RAM + NVMe budgeting, Dense GGUF layer offload, sparse MoE GGUF dynamic hot-expert residency, GGUF hybrid offload, optional standard YaRN extended context, and transparent load receipts with `adjustments` (`field`, `requested`, `effective`, `reason_code`, `detail`).
- **Remote workbench & model library** — single-binary server with embedded single-file Web UI (gzipped `<= 280 KiB`), API key authentication (`--api-key`, `--api-key-file`, `WEFT_API_KEY`), mirror-whitelisted remote model downloads (`hf`, `hf-mirror`, `modelscope`) with `.part` persistence, automatic resume across failures and restarts, and localized error categories.
- **Weft Studio desktop app** — Tauri v2 + Rust shell around the same Web console: local SQLite service profiles, workspace binding, audited coding agent with snapshots and per-turn revert, permission modes, attachment/document support, MCP and media integration.
- **Security & governance** — SQLite database directory mode `0700` and DB/WAL/SHM mode `0600`; API keys never returned to the WebView; sandboxed file/shell tools with path-containment and symlink-escape refusal; `qa-harness` Cargo feature disabled by default; warning when binding a non-loopback address without an API key.
- **Documentation & CI** — bilingual README (`README.md` / `README_ZH.md`), Keep a Changelog history, bilingual release notes, Apache-2.0 license text, and GitHub Actions workflows for multi-platform CI and tag-driven release packaging.

### Fixed

- Unified default output limit (`4096` tokens) when `max_tokens` / `max_output_tokens` is omitted across OpenAI, Anthropic and Responses, preventing truncation inside `<think>` from producing blank replies.
- Streaming reasoning/content tail flushing and visible-content fallback when an explicit small output cap ends inside `<think>`.
- Per-request structured serving logs with prompt/cached/completion tokens, finish reason, TTFT, decode speed and fallback flags.
- Persistent resumable server model downloads across timeouts, interrupted transfers and restarts.

### Security

- Constant-time API key comparison on `/v1/*` (`Authorization: Bearer` and `x-api-key`), path traversal and SSRF guards for model loading and downloads, and strict workspace confinement for desktop tools.

[0.1.0]: https://github.com/Nonoe09/weft-infer/releases/tag/v0.1.0
[0.1.1]: https://github.com/Nonoe09/weft-infer/releases/tag/v0.1.1
[0.2.0]: https://github.com/Nonoe09/weft-infer/releases/tag/v0.2.0
[0.2.1]: https://github.com/Nonoe09/weft-infer/releases/tag/v0.2.1
[0.2.2]: https://github.com/Nonoe09/weft-infer/releases/tag/v0.2.2
