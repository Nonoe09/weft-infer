# weft

**Local LLM inference that treats your machine as a topology, not a GPU.**

weft is a C++20 inference engine for the hardware people actually own: a discrete
24 GB GPU behind a PCIe Gen3 slot, an Apple Silicon laptop with unified memory, a
SATA SSD, 32 GB of RAM. Instead of assuming HBM + NVLink, it measures the L0–L4
latency/bandwidth ladder, plans around it, and keeps the fast path allocation free.

```bash
weft profile          # measure this machine (~2 s)
weft recommend        # what runs well here, with copy-paste launch flags
weft run -i           # multi-turn chat in the terminal
weft serve            # OpenAI-compatible API + built-in dashboard at http://127.0.0.1:8080/
```

---

## Why it is different

| | |
|---|---|
| **`core/` is pure C++20** | No `<cuda_runtime.h>`, no `<Metal/Metal.h>`, no sockets, no threads, no `<filesystem>`. The engine (planner, sampler, KV allocator, framing, recovery) compiles and is tested with zero platform headers; a runtime audit in CTest fails the build if one leaks in. |
| **Roofline hardware profile** | Decisions come from measured numbers: W4A8 GEMV bandwidth, STREAM, VRAM bandwidth, PCIe pinned H2D/D2H, NVMe random-read curves, `crossover_batch_size`. No hard-coded device table. |
| **Unified VRAM arena** | One budget, one allocator, watermark guard. Weights, KV slabs and hot experts share the arena, so `--vram-budget` is actually enforced. |
| **Dual-track cold experts** | For sparse MoE, hot experts stay resident and cold experts stream from host RAM (unified) or over PCIe (discrete), with the crossover measured rather than assumed. |
| **Tiered KV with 64 KiB discipline** | Block=16 KV pages sit exactly in the 16–64 KiB range where consumer NVMe hits peak IOPS, so lossless tiering needs no compromise. |
| **Heterogeneous PP across vendors** | A Metal head and a CUDA tail form one pipeline over authenticated frames (HMAC-SHA256), with `--split auto` placement, credit-bounded microbatch pipelining, INT8 large-frame compression, and committed-transcript recovery. |
| **Failure is a first-class state** | `kill -9` the remote stage: the head bumps the epoch, drops every stale frame, returns all credits, and either rebuilds the KV locally or refuses with a structured error. Never hangs, never silently reuses unverified KV. |

---

## Benchmarks — measured on the two machines in this repo

> Every row is reproduced from `docs/rfc-00*.md` or from a run recorded here.
> Hardware: **RTX 3090 (24 GB, PCIe Gen3 x16) + Xeon E5-2680 v4**,
> **Apple M3 (24 GB unified, 17.76 GiB wired limit)**.

### Dense decode

| Model | Machine | Throughput | Detail |
|---|---|---|---|
| Qwen2.5-7B-AWQ (28L) | RTX 3090 | **164.83 tok/s** | 6.067 ms/token, 743.63 GB/s, **η<sub>bw</sub> = 88.51 %** of the measured 840 GB/s |
| Qwen2.5-0.5B-AWQ | RTX 3090 | **768.74 – 824.69 tok/s** | CUDA Graphs, bucketed |
| Qwen2.5-0.5B-AWQ | Apple M3 (Metal) | **116.28 – 118.82 tok/s** | unified memory, zero-copy session |

### Radix prefix reuse

Same 224-token prompt sent twice to `weft serve` on the M3, non-streaming, greedy:

| | TTFT | tok/s | tokens reused |
|---|---|---|---|
| cold | 546.21 ms | 92.25 | 0 |
| warm (Radix hit) | **15.90 ms** | 95.19 | **224** |

**34.4× TTFT reduction** on the second identical prefix.

### Expert offload crossover (discrete GPU)

| Batch | CPU in-place W4A8 | PCIe H2D + GPU | Winner |
|---|---|---|---|
| B=1 | **0.3783 ms** | 1.1377 ms | CPU, 3.0× |
| B=4 | 1.5238 ms | **1.2820 ms** | GPU — measured `crossover_batch_size = 4` |

weft routes per batch size on this measurement instead of always choosing the GPU.

### Storage tier

| Block size (QD32) | Apple M3 NVMe |
|---|---|
| 4 KiB | 108.31 MB/s |
| 16 KiB | 1,091.54 MB/s (10×, 66,622 IOPS) |
| 64 KiB | **2,228.99 MB/s (20.6×)** |

Block=16 KV pages land in the 16–64 KiB sweet spot by construction.

### Heterogeneous pipeline (M3 Metal head ↔ 3090 CUDA tail, 7B, split=13)

| Concurrency | TTFT mean | TPOT p50 | Aggregate tok/s |
|---|---|---|---|
| 1 | 488 ms | 36.7 ms | 10.75 |
| 4 | 1605 ms | 112.7 ms | 13.56 |
| 8 | 3064 ms | 227.8 ms | 13.96 |

Planner predicted 40.0 ms/token vs 36.6 measured — **+9.4 % deviation**. Network RTT
is fully hidden behind other requests' compute (12.64 → 0.18 ms/step).

### INT8 large-frame compression (same 7B pipeline)

| Prompt | Codec | Wire bytes | seal | codec+wire path | TTFT |
|---|---|---|---|---|---|
| 1044 tok | FP16 | 7,483,392 | 23.01 ms | 626.9 ms | 13813.8 ms |
| 1044 tok | INT8 | 3,743,784 | 11.23 ms | **447.2 ms (−27 %)** | 13544.5 ms |

Logits cosine FP16 vs INT8: **0.998526 / 0.998342** (gate ≥ 0.995).

### Fault recovery (`kill -9` on the CUDA tail, 61 tokens committed)

| | |
|---|---|
| Replay rows | 72 (prompt 11 + committed 61) |
| Output | **byte-identical** to the no-fault run |
| Detection → first recovered token | **618.0 ms** |
| Capacity refusal (7B under `--vram-budget 3000MiB`) | structured `insufficient_capacity`, exit 3, no hang |

> **Not published yet:** end-to-end sparse-MoE throughput on real Mixtral weights and
> 64K–128K long-context end-to-end numbers. The designs and the primitive
> measurements are in `docs/rfc-003`; we only publish figures we can re-run.

---

## Install

Requirements: CMake ≥ 3.24, a C++20 compiler, and optionally CUDA 11.8+ or macOS
with Metal. No Python, no PyTorch, no ONNX at runtime.

### macOS (Apple Silicon, Metal)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(sysctl -n hw.ncpu)
ctest --test-dir build --output-on-failure
```

### Linux (CUDA)

```bash
SM_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DUDF_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${SM_CAP}
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

---

## Quickstart

```bash
# 1. Learn this machine (writes ~/.cache/weft/profile.json)
./build/apps/weft/weft profile

# 2. Ask what to run here — tiers, context, decode estimate, launch flags
./build/apps/weft/weft recommend
./build/apps/weft/weft recommend --json | jq .

# 3. Chat in the terminal, KV cache kept across turns
./build/apps/weft/weft run --model Qwen/Qwen2.5-0.5B-Instruct-AWQ --backend metal --chat -i

# 4. Serve the OpenAI API + the built-in dashboard
./build/apps/weft/weft serve --model Qwen/Qwen2.5-0.5B-Instruct-AWQ --port 8080
open http://127.0.0.1:8080/
```

### Cross-machine pipeline

```bash
# on the CUDA box (tail: layers [split, L) + lm_head)
./weft pp --role tail --model Qwen/Qwen2.5-7B-Instruct-AWQ --split auto \
          --policy capacity --port 47820 --psk-file ./psk

# on the Mac (head: embed + layers [0, split))
./weft pp --role head --model Qwen/Qwen2.5-7B-Instruct-AWQ --split auto \
          --policy capacity --peer 192.168.1.102:47820 --psk-file ./psk \
          --concurrency 4 --chat --prompt "Explain RoPE in one paragraph"
```

`--split auto` runs the same exhaustive oracle on both sides over exchanged device
profiles; `--vram-budget` is enforced at load, and a dead peer triggers the recovery
state machine described above.

---

## Models

| Family | `model_type` | Notes |
|---|---|---|
| Qwen2.5 / Qwen3 | `qwen2`, `qwen3` | ChatML, QKV bias for Qwen2, QK-norm for Qwen3 |
| Qwen MoE | `qwen2_moe`, `qwen3_moe` | sparse experts + optional shared expert |
| Llama 3 / 3.1 / 3.3 | `llama` | `rope_scaling.rope_type = "llama3"` piecewise scaling, no QKV bias |
| Mistral | `mistral` | dense GQA, `[INST]` template |
| Mixtral | `mixtral` | `block_sparse_moe` / `experts.<i>.w1,w2,w3` mapped onto the internal MoE tables |

Weights: HuggingFace `safetensors`, AWQ or GPTQ 4-bit group-128. Tokenizer:
`tokenizer.json` BPE with a regex-free UTF-8 pre-tokenizer.

## Bundled advisor

`weft recommend` scores 14 mainstream 4-bit checkpoints (Qwen2.5 0.5B–72B, Qwen3 8B /
30B-A3B, Llama 3.1 8B / 3.3 70B, Mistral 7B, Mixtral 8x7B / 8x22B) against this
machine and assigns one of:

- `FullResident` — weights + KV fit the device budget
- `HeteroMoE` — only the active experts fit; the rest streams (RFC-003 two-track model)
- `TieredLongContext` — KV or weights spill to host RAM / NVMe
- `NeedsCluster` — nothing local can hold it

Rules enforced by tests, not just documented: nothing above **80 % of physical RAM**
is ever called local, sparse MoE is costed on **active** parameters, and the "most
capable" pick must reach **≥ 5 tok/s** or the whole table is too slow.

## Built-in dashboard

`weft serve` serves a single-file dashboard from the binary (`GET /`), no build step
and no CDN — it works on a headless box:

- **Chat · Telemetry** — SSE chat with temperature/top-p/max-tokens, plus live
  tok/s, TTFT, η<sub>bw</sub>, VRAM arena level, Radix reuse and KV tiering.
- **Hardware · Advisor** — the machine's Roofline profile, the three recommendations
  with copy-ready commands, and the full model compatibility table
  (`GET /v1/system/recommend`).

## Repository layout

```
core/      pure C++20: planner, engine, KV allocator, sampler, framing, recovery, advisor
pal/       std::thread + POSIX/Win32 only: sockets, files, io, sys probe, http server
backends/  CPU (NEON SDOT / AVX2 / AVX-512), Metal, CUDA, Vulkan stub
apps/weft/ CLI (`run`, `serve`, `pp`, `profile`, `recommend`, `bench`) + embedded UI
tests/     17 CTest binaries, incl. core isolation and 0-allocation hot-path audits
docs/      rfc-001 … rfc-005, each with the measurements that drove it
```

## Engineering discipline

- `-Wall -Wextra -Wpedantic -Werror` on both platforms, **0 warnings**.
- Tests build with `-UNDEBUG`; zero heap allocation is asserted inside
  `MvpEngine::step`, the scheduler loop, the framing hot path and the recovery replay.
- The `core/` purity audit runs as part of `ctest` on every commit.

## Roadmap (v0.2)

- **GGUF loader** — llama.cpp-compatible quantized files, so existing model dirs work
- **DeepSeek MLA** — multi-head latent attention with compressed KV
- **Marlin tiled kernels** — higher-throughput 4-bit GEMM on Ampere/Ada
- **OS mDNS** — zero-config `weft pp` peer discovery on the LAN

## License

See `LICENSE`. Specifications live in [`docs/`](docs/); start with
[`docs/rfc-005-heterogeneous-pp-cluster.md`](docs/rfc-005-heterogeneous-pp-cluster.md)
for the distributed story and
[`docs/v0.1-phase-a.md`](docs/v0.1-phase-a.md) for the model/advisor surface.
