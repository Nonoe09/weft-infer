# Weft Studio

Cross-platform desktop shell for the Weft engine: Tauri v2 + Rust around the existing
`web/` console. The webview is the **same** `web/dist/index.html` the engine embeds, so
there is one UI to maintain; the desktop build adds capabilities the browser cannot have.

## What is native

| Capability | Browser (`weft serve`) | Weft Studio |
| --- | --- | --- |
| Chat against `/v1/chat/completions` | yes | yes |
| Service profiles (SQLite) | no | yes |
| Workspace binding + folder picker | no | yes |
| Autonomous agent (7 tools + `todo_write`) | no | yes |
| Snapshot / per-turn revert | no | yes |
| Permission modes (plan / ask / auto-edit) | no | yes |
| Audited shell execution | no | yes |
| External MCP clients | no | checkpoint 4B |

`web/src/api/hostBridge.ts` exposes the capability bits. In a browser (including mobile)
every desktop-only surface evaluates `false` and renders nothing.

## Layout

```
studio/src-tauri/
  src/
    lib.rs            Tauri builder, state, command registry
    commands.rs       the IPC surface (profiles, sessions, workspace, agent)
    db/               SQLite (WAL): profiles, sessions, messages, snapshots, audit
    sandbox.rs        path containment, symlink escape refusal, shell + timeout + kill tree
    tools/            project_context, list_dir, read_file, search_files, edit_file,
                      write_file, run_shell, todo_write
    context.rs        token estimate, 75% compaction trigger, deterministic summariser
    agent.rs          ReAct loop, permission gates, snapshot + audit wiring
    approval.rs       oneshot approvals from the webview
    runtime.rs        abort flags, command trust list, todo board, context cache
    llm.rs            OpenAI-compatible streaming client + /v1/models probe
```
Every `.rs` file stays under 400 lines.

## Data and privacy

* Database: `<app data dir>/weft-studio.db` (macOS:
  `~/Library/Application Support/dev.weft.studio/weft-studio.db`).
* API keys live only in that database and are **never** serialised to the webview
  (`ProfileView.has_key` is a boolean).
* The webview gets no `fs` or `shell` plugin permission. Capabilities are limited to
  `core:default` and the native open dialog; file and process work happens in audited
  Rust commands, always inside the bound workspace.
* Writes are snapshotted before touching disk, so `agent_revert_turn` is exact.

## Develop

```bash
cd web && npm run build          # produce web/dist (embedded single file)
cd ../studio/src-tauri
cargo tauri dev                  # window loads ../../web/dist
```

## Build

```bash
cd studio/src-tauri
cargo tauri build --bundles app
open "target/release/bundle/macos/Weft Studio.app"
```

The engine itself is untouched: `core/`, `backends/` and the CMake build do not know
this directory exists.

## Test

```bash
cd studio/src-tauri
cargo test            # unit + ReAct end-to-end against a local mock SSE engine
```
