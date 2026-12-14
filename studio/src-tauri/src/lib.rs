// Weft Studio desktop shell. The webview is the same `web/dist` bundle the engine serves;
// everything privileged lives behind typed IPC commands.

pub mod agent;
pub mod agent_mcp;
pub mod agent_policy;
pub mod agent_tools;
pub mod approval;
pub mod commands;
pub mod commands_mcp;
pub mod context;
#[cfg(test)]
mod contract_tests;
pub mod db;
pub mod llm;
pub mod mcp;
pub mod models;
pub mod proxy;
// The injector only exists in a test build: a shipped binary must have no code path that
// evaluates a script into the webview.
#[cfg(feature = "qa-harness")]
pub mod qa;
pub mod runtime;
pub mod salvage;
pub mod sandbox;
pub mod tools;
pub mod util;

use std::sync::Arc;

use tauri::Manager;

use commands::AppState;

/// One builder, two command sets. The macro keeps the long list in a single place; the
/// QA commands are appended only when the `qa-harness` feature is on.
macro_rules! build_app {
    ($($extra:path),* $(,)?) => {
        tauri::Builder::default()
            .plugin(tauri_plugin_dialog::init())
            .setup(|app| {
                let dir = app.path().app_data_dir()?;
                std::fs::create_dir_all(&dir)?;
                // Tests point this at a scratch file so a QA run never touches the real store.
                let db_path = std::env::var_os("WEFT_STUDIO_DB")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| dir.join("weft-studio.db"));
                if let Some(parent) = db_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let db = db::Db::open(&db_path)?;
                db.seed_default_profile()?;
                let mcp = mcp::McpManager::new();
                app.manage(AppState {
                    db: Arc::new(db),
                    runtime: Arc::new(runtime::SessionRuntime::default()),
                    approvals: Arc::new(approval::Approvals::new()),
                    http: llm::http(),
                    mcp: Arc::new(mcp),
                });
                #[cfg(feature = "qa-harness")]
                qa::maybe_start(app.handle().clone());
                Ok(())
            })
            .invoke_handler(tauri::generate_handler![
                commands::host_info,
                commands_mcp::tool_catalog,
                commands::profile_http_request,
                commands::profile_list,
                commands::profile_save,
                commands::profile_delete,
                commands::profile_activate,
                commands::profile_probe,
                commands::session_list,
                commands::session_search,
                commands::session_create,
                commands::session_get,
                commands::session_update,
                commands::session_delete,
                commands::session_snapshots,
                commands::session_turn_states,
                commands::session_todos,
                commands::audit_list,
                commands::workspace_pick,
                commands::workspace_summary,
                commands::agent_send,
                commands::agent_abort,
                commands::agent_approve,
                commands::agent_todos,
                commands::agent_revert_turn,
                commands::agent_pending_approvals,
                commands::agent_regenerate,
                commands_mcp::mcp_list,
                commands_mcp::mcp_save,
                commands_mcp::mcp_delete,
                commands_mcp::mcp_test,
                $($extra),*
            ])
    };
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    #[cfg(feature = "qa-harness")]
    let app = build_app!(qa::qa_log, qa::qa_read_file);
    #[cfg(not(feature = "qa-harness"))]
    let app = build_app!();

    app.run(tauri::generate_context!())
        .expect("failed to start Weft Studio");
}
