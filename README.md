# Weft (`weft-infer`)

Hardware-aware tiered heterogeneous & distributed LLM inference engine built around an **L0–L4 latency and bandwidth topology** rather than datacenter HBM + NVLink assumptions.

*(Workspace targets currently retain `udf-*` binary names during Milestone 2 validation prior to the CLI rename to `weft-*`.)*

## Architecture Isolation

- `core/`: **100% pure C++20**. Zero OS-specific or GPU-vendor headers (`<cuda_runtime.h>`, `<linux/io_uring.h>`, `<windows.h>`, `<Metal/Metal.h>` are forbidden).
- `pal/`: Platform Abstraction Layer (`ISysProbe`, `IAsyncBlockStore`, `ITransport`) isolating Linux (`io_uring` + `O_DIRECT` + `sysfs`), macOS (`F_NOCACHE` + `IOKit`/`sysctl`), and Windows (`IOCP` + `FILE_FLAG_NO_BUFFERING` + `IOCTL`).
- `backends/`: `IExecutionSession` & `IComputeBackend` implementations:
  - **CPU**: ARM64 NEON `SDOT` W4A8 + x86 AVX2/AVX-512 GEMV & native FP16 `lm_head` (`PersistentTeam` hybrid spin-wait).
  - **Apple Metal**: Unified memory zero-copy session, concurrent command encoder + hazard tracker, 16-lane `half4` W4A16 & Split-KV FlashDecoding.
  - **NVIDIA CUDA**: 64 MiB pinned staging ring, WDDM/VRAM watermark guard, optional Q/K/V & Gate/Up row fusion, Tensor Core WMMA prefill, Split-KV FlashDecoding, GPU-indirect MoE, and bucketed CUDA Graphs ($B \in \{1, 2, 4, 8\}$).
  - **Vulkan**: Probe stub.
- `apps/profiler/`: Stage 1 Auto-Profiler CLI (`udf-profiler`) emitting `schema_version 1.0.0` hardware JSON profiles.
- `apps/run/`: Stage 2 MVP inference & telemetry CLI (`udf-run`) supporting HuggingFace `config.json`, `tokenizer.json` (zero-`std::regex` UTF-8 BPE), and `safetensors` (`--backend auto|cpu|metal|cuda`).

See [docs/rfc-001-auto-profiler.md](docs/rfc-001-auto-profiler.md) and [docs/rfc-002-mvp-engine.md](docs/rfc-002-mvp-engine.md) for architecture specifications.

## Build (CMake)

```bash
cmake --preset macos-metal-release   # or linux-release / linux-cuda-release / windows-msvc-release
cmake --build --preset macos-metal-release
ctest --test-dir build/macos-metal-release --output-on-failure
```

### Linux CUDA Quick Build

```bash
SM_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUDF_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${SM_CAP}
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

## Quick Run

```bash
./build/udf-profiler --output build/profile.json
./build/udf-run --model models/Qwen2.5-0.5B-Instruct-AWQ --profile build/profile.json --backend auto --chat --prompt "Hello"
```
