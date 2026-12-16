# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
