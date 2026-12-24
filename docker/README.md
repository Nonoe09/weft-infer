# Docker (Linux CUDA)

The official multi-stage CUDA image compiles a single stripped `weft` binary against CUDA 12.4 (`sm_75`/`80`/`86`/`89`/`90`) and ships on `nvidia/cuda:12.4.1-runtime-ubuntu22.04` as a non-root `weft` user with zero Python or compiler toolchain at runtime.

## Build locally

```bash
docker build -f docker/Dockerfile.cuda -t weft:cuda .
```

To narrow GPU architectures for faster local builds:

```bash
docker build -f docker/Dockerfile.cuda --build-arg CUDA_ARCHITECTURES="89" -t weft:cuda .
```

## Run

```bash
docker run --rm --gpus all \
  -p 8080:8080 \
  -v /path/to/models:/models \
  -v /path/to/cache:/cache \
  ghcr.io/<owner>/weft:cuda
```

Override arguments directly after the image name, e.g.:

```bash
docker run --rm --gpus all \
  -p 8080:8080 \
  -v /path/to/models:/models \
  -v /path/to/cache:/cache \
  ghcr.io/<owner>/weft:cuda \
  serve --host 0.0.0.0 --port 8080 --model /models/Qwen3-30B-A3B-Q4_K_M.gguf --kv-type k8v4 --kv-tiered
```
