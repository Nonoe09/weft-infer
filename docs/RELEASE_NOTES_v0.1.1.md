# Weft v0.1.1 Release Notes

## Highlights

- **Out-of-the-box Weft Studio on macOS and Linux** — the compiled `weft` engine is bundled as a built-in sidecar inside the `.app`, `.deb` and `.AppImage`. Switching to **Local weft** starts a loopback-only (`127.0.0.1`) engine automatically or with one click, reuses an existing external `weft serve` on that port, shares the default models directory with the "This machine" download page, and shuts down gracefully on app exit. The generated local key is stored in SQLite and attached by the Rust proxy, so no manual key entry is required. Choosing a local models directory from the Models page restarts a managed sidecar with the new `--models-dir` and refreshes the discovered models immediately; startup probes and launches the local engine before any Models-page visit, without a misleading first-run profile card.
- **Windows Weft Studio packages** — Windows x64 builds ship as `.msi` and NSIS `.exe` installers. Windows has no bundled engine; Weft Studio guides users to connect a remote Linux/CUDA host or a local WSL2 `weft serve` instance.
- **Cleaner offline model library** — a single friendly status card replaces repeated raw `advisor unavailable` / `cannot list local models` errors, with local start/reuse controls on macOS/Linux, retry + profile switching for remote hosts, and a WSL2 hint on Windows. Empty states now document both `.gguf` files and HuggingFace model folders (`config.json` + weights).
- **Cross-platform desktop CI and security gates** — Rust tests run on `ubuntu-22.04`, `macos-15` and `windows-latest` with warnings denied; release builds verify zero QA-harness strings and confirm the bundled engine is present in macOS/Linux installers. The embedded Web UI remains gzip-compressed to `<= 280 KiB`.
- **Core inference operators are unchanged** in this release.

## Install & verification

Download the assets for your platform from the release page:

- `weft-v0.1.1-macos-arm64.tar.gz` — standalone engine for Apple Silicon (Metal)
- `weft-v0.1.1-linux-x86_64.tar.gz` — standalone engine for Linux x86_64 (CPU)
- `Weft-Studio_0.1.1_aarch64.dmg` / `Weft-Studio_0.1.1_aarch64.app.zip` — macOS Apple Silicon desktop app with bundled engine
- `Weft-Studio_0.1.1_amd64.AppImage` / `Weft-Studio_0.1.1_amd64.deb` — Linux desktop packages with bundled engine
- `Weft-Studio_0.1.1_x64.msi` / `Weft-Studio_0.1.1_x64-setup.exe` — Windows x64 desktop installers (connect to remote Linux/CUDA or WSL2)
- `SHA256SUMS.txt` — checksums for every release asset

macOS: open the `.dmg`, copy **Weft Studio.app** to `/Applications`, and clear Gatekeeper's quarantine attribute if needed:

```bash
xattr -cr "/Applications/Weft Studio.app"
```

Verify an engine archive or a release binary:

```bash
sha256sum -c SHA256SUMS.txt
tar -xzf weft-v0.1.1-linux-x86_64.tar.gz
./weft --version          # weft 0.1.1
curl -s http://localhost:8080/health | jq .version   # "0.1.1"
```

For source builds, stage the engine before packaging Studio on macOS/Linux:

```bash
python3 scripts/embed_web_ui.py --check
python3 scripts/stage_sidecar.py
cd studio/src-tauri && cargo test
cargo tauri build --bundles app       # macOS; Linux: --bundles appimage,deb
```

## Known boundaries & roadmap

- **Platforms:** macOS Apple Silicon (Metal) and Linux x86_64 ship with the bundled local engine; Windows x64 ships installers that connect to a remote Linux/CUDA server or local WSL2.
- **Model coverage:** GGUF and HuggingFace AWQ/GPTQ checkpoints for Qwen2.5/Qwen3, Llama 3, Mistral and Mixtral; DeepSeek MLA and next-generation hybrid linear attention models remain future work.
- **Roadmap:** `v0.2.0` targets next-generation hybrid linear attention and Split-GGUF architecture support.
- **License:** Apache-2.0.

---

# Weft v0.1.1 发行说明（中文）

## 亮点

- **macOS / Linux 版 Weft Studio 开箱即用**：编译好的 `weft` 引擎作为内置 Sidecar 打入 `.app`、`.deb` 与 `.AppImage`。切换到「本机 Weft」会自动或一键启动仅绑定 `127.0.0.1` 的回环引擎，若该端口已有外部 `weft serve` 则直接复用，使用与「本机」模型下载页一致的默认模型目录，并在应用退出时优雅终止托管子进程。自动生成的本地 Key 保存在 SQLite 中由 Rust 代理附带，无需手工填 Key。在模型库选择本地模型目录后，托管的 Sidecar 会以新的 `--models-dir` 自动重启并刷新模型列表；应用启动即自动探测并拉起本机引擎，不再显示误导性的首次运行配置卡片。
- **Windows 版 Weft Studio 安装包**：Windows x64 提供 `.msi` 与 NSIS `.exe` 安装包。Windows 不内置引擎，界面会引导连接远程 Linux/CUDA 主机或本机 WSL2 中的 `weft serve`。
- **更干净的离线模型库体验**：模型库顶部以统一友好状态卡片替代重复的原始英文 `advisor unavailable` / `cannot list local models` 报错；macOS/Linux 提供启动/复用本机引擎与切换配置，远程离线提供重试与切换连接配置，Windows 额外给出远程 Linux 或 WSL2 提示。空态文案同步说明 `.gguf` 文件与 HuggingFace 模型目录（`config.json` 与权重）。
- **跨平台桌面 CI 与安全门禁**：Rust 测试覆盖 `ubuntu-22.04`、`macos-15` 与 `windows-latest`（警告即错误）；发布流水线校验 QA 字符串为 0，并确认 macOS/Linux 安装包内真实包含 `weft` 引擎。嵌入式 Web UI 继续满足 gzip `<= 280 KiB`。
- **本轮不改动核心推理算子。**

## 安装与校验

从发行页面下载对应平台附件：

- `weft-v0.1.1-macos-arm64.tar.gz` — Apple Silicon 独立引擎（Metal）
- `weft-v0.1.1-linux-x86_64.tar.gz` — Linux x86_64 独立引擎（CPU）
- `Weft-Studio_0.1.1_aarch64.dmg` / `Weft-Studio_0.1.1_aarch64.app.zip` — 内置引擎的 macOS Apple Silicon 桌面端
- `Weft-Studio_0.1.1_amd64.AppImage` / `Weft-Studio_0.1.1_amd64.deb` — 内置引擎的 Linux 桌面安装包
- `Weft-Studio_0.1.1_x64.msi` / `Weft-Studio_0.1.1_x64-setup.exe` — Windows x64 桌面安装包（连接远程 Linux/CUDA 或 WSL2）
- `SHA256SUMS.txt` — 所有发行附件的 SHA-256 校验和

macOS：打开 `.dmg` 并将 **Weft Studio.app** 拖入 `/Applications`；若首次启动被 Gatekeeper 拦截，执行：

```bash
xattr -cr "/Applications/Weft Studio.app"
```

校验引擎压缩包与版本：

```bash
sha256sum -c SHA256SUMS.txt
tar -xzf weft-v0.1.1-linux-x86_64.tar.gz
./weft --version          # weft 0.1.1
curl -s http://localhost:8080/health | jq .version   # "0.1.1"
```

从源码打包 macOS/Linux 桌面前先接入引擎 Sidecar：

```bash
python3 scripts/embed_web_ui.py --check
python3 scripts/stage_sidecar.py
cd studio/src-tauri && cargo test
cargo tauri build --bundles app       # macOS；Linux 使用 --bundles appimage,deb
```

## 已知边界与 Roadmap

- **平台：** macOS Apple Silicon（Metal）与 Linux x86_64 内置本机引擎；Windows x64 安装包通过连接远程 Linux/CUDA 服务器或本机 WSL2 使用。
- **模型覆盖：** 支持 Qwen2.5/Qwen3、Llama 3、Mistral、Mixtral 的 GGUF 与 HuggingFace AWQ/GPTQ 权重；DeepSeek MLA 与新一代混合线性注意力模型属于后续工作。
- **Roadmap：** `v0.2.0` 支持新一代混合线性注意力与 Split-GGUF 架构。
- **开源协议：** Apache-2.0。
