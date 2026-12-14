// Weft Studio desktop shell. The webview is the same `web/dist` bundle the engine serves;
// everything privileged lives behind typed IPC commands.

pub mod agent;
pub mod agent_policy;
pub mod agent_tools;
pub mod approval;
pub mod commands;
pub mod context;
#[cfg(test)]
mod contract_tests;
pub mod db;
pub mod llm;
pub mod models;
pub mod proxy;
pub mod qa;
pub mod runtime;
pub mod salvage;
pub mod sandbox;
pub mod tools;
pub mod util;

use std::sync::Arc;

use tauri::Manager;

use commands::AppState;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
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
            app.manage(AppState {
                db: Arc::new(db),
                runtime: Arc::new(runtime::SessionRuntime::default()),
                approvals: Arc::new(approval::Approvals::new()),
                http: llm::http(),
            });
            qa::maybe_start(app.handle().clone());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::host_info,
            commands::tool_catalog,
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
            commands::audit_list,
            commands::workspace_pick,
            commands::workspace_summary,
            commands::agent_send,
            commands::agent_abort,
            commands::agent_approve,
            commands::agent_todos,
            commands::agent_revert_turn,
            commands::agent_pending_approvals,
            qa::qa_log,
            qa::qa_read_file,
        ])
        .run(tauri::generate_context!())
        .expect("failed to start Weft Studio");
}
