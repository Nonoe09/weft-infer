// Env-gated diagnostics for the real-webview end-to-end run.
//
// Inert unless `WEFT_QA_SCRIPT` and `WEFT_QA_REPORT` are set when the app starts, so a
// normal launch behaves exactly like a shipping build. The profile key is seeded here in
// Rust: the script never sees it, which is the same guarantee the product makes to users.

use std::path::PathBuf;
use std::time::Duration;

use tauri::{AppHandle, Manager};

use crate::commands::AppState;
use crate::db::profiles;
use crate::models::ProfileInput;
use crate::util::new_id;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.trim().is_empty())
}

/// Seeds the target profile (key stays in Rust), then injects the QA script into the live
/// webview after it has booted. The script drives the real UI and the real IPC bridge.
pub fn maybe_start(app: AppHandle) {
    let (Some(script_path), Some(_report)) = (env("WEFT_QA_SCRIPT"), env("WEFT_QA_REPORT")) else {
        return;
    };
    if let (Some(base), Some(key)) = (env("WEFT_QA_BASE"), env("WEFT_QA_KEY")) {
        let state = app.state::<AppState>();
        let input = ProfileInput {
            id: None,
            name: format!("QA {}", new_id("target")),
            base_url: base,
            api_key: Some(key),
            kind: None,
            default_model: None,
        };
        match profiles::upsert(&state.db, &input) {
            Ok(profile) => {
                if let Err(e) = profiles::activate(&state.db, &profile.id) {
                    eprintln!("[qa] profile activation failed: {e}");
                }
            }
            Err(e) => eprintln!("[qa] profile seed failed: {e}"),
        }
    }
    let workspace = env("WEFT_QA_WORKSPACE").unwrap_or_default();
    let mcp_script = env("WEFT_QA_MCP").unwrap_or_default();
    let delay = env("WEFT_QA_DELAY_MS")
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(3_000);
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_millis(delay)).await;
        // An explicit file wins (handy when iterating on the harness); otherwise the
        // embedded scenario runs.
        let script = std::fs::read_to_string(&script_path)
            .unwrap_or_else(|_| include_str!("qa_script.js").to_string());
        // Only the workspace path is substituted; it is JSON-quoted so a path with quotes
        // or backslashes cannot break out of the string literal.
        let quoted = serde_json::to_string(&workspace).unwrap_or_else(|_| "\"\"".to_string());
        let mcp_quoted = serde_json::to_string(&mcp_script).unwrap_or_else(|_| "\"\"".to_string());
        let script = script
            .replace("__WORKSPACE__", &quoted)
            .replace("__MCP_SERVER__", &mcp_quoted);
        let Some(window) = app.get_webview_window("main") else {
            eprintln!("[qa] no main window");
            return;
        };
        if let Err(e) = window.eval(&script) {
            eprintln!("[qa] eval failed: {e}");
        }
    });
}

/// Writes the QA report. The destination comes from the process environment, never from
/// the webview, and the command is a no-op when QA mode is off.
#[tauri::command]
pub fn qa_log(payload: serde_json::Value) -> Result<(), String> {
    let path = env("WEFT_QA_REPORT").ok_or_else(|| "QA logging is disabled".to_string())?;
    let body = serde_json::to_vec_pretty(&payload).map_err(|e| e.to_string())?;
    std::fs::write(PathBuf::from(&path), body).map_err(|e| format!("{path}: {e}"))
}

/// Reads a file inside the QA workspace so the harness can assert on real disk state.
/// Disabled unless QA mode is on, and confined to `WEFT_QA_WORKSPACE`.
#[tauri::command]
pub fn qa_read_file(path: String) -> Result<String, String> {
    let root = env("WEFT_QA_WORKSPACE").ok_or_else(|| "QA file reads are disabled".to_string())?;
    let root = std::fs::canonicalize(&root).map_err(|e| format!("{root}: {e}"))?;
    let target = std::fs::canonicalize(root.join(&path)).map_err(|e| format!("{path}: {e}"))?;
    if !target.starts_with(&root) {
        return Err(format!("{path} escapes the QA workspace"));
    }
    std::fs::read_to_string(&target).map_err(|e| format!("{path}: {e}"))
}
