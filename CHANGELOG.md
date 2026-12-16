# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
