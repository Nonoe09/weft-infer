// Weft Studio desktop shell. The webview is the same `web/dist` bundle the engine serves;
// everything privileged lives behind typed IPC commands.

pub mod agent;
pub mod agent_breaker;
mod agent_loop;
pub mod agent_mcp;
pub mod agent_media;
pub mod agent_policy;
pub mod agent_skills;
pub mod agent_sink;
pub mod agent_tools;
mod agent_turn;
pub mod approval;
pub mod attachments;
pub mod cancel;
pub mod cancel_api;
pub mod catalog;
pub mod catalog_update;
pub mod commands;
pub mod commands_agent;
pub mod commands_export;
pub mod commands_mcp;
pub mod commands_host;
pub mod commands_media;
pub mod commands_models;
pub mod commands_session;
pub mod commands_sidecar;
pub mod commands_skills;
pub mod context;
pub mod context_docs;
mod context_fit;
pub mod context_inspect;
pub mod context_wire;
pub mod doc_budget;
#[cfg(test)]
mod contract_tests;
pub mod advisor;
pub mod advisor_hybrid;
pub mod advisor_scenes;
pub mod db;
pub mod downloader;
pub mod llm;
pub mod llm_stream;
pub mod llm_think;
pub mod llm_tokenize;
pub mod local_engine;
pub mod mcp;
pub mod media;
pub mod media_server;
#[cfg(test)]
mod media_server_tests;
pub mod models;
pub mod pdf;
pub mod proxy;
// The injector only exists in a test build: a shipped binary must have no code path that
// evaluates a script into the webview.
#[cfg(feature = "qa-harness")]
pub mod qa;
pub mod runtime;
pub mod salvage;
pub mod sandbox;
pub mod sidecar;
pub mod skills;
pub mod title;
pub mod token_cache;
pub mod tools;
pub mod tray;
pub mod turn_guard;
pub mod turn_prep;
pub mod util;
pub mod workspace_view;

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
                let db = Arc::new(db);
                let store = Arc::new(attachments::Store::new(&dir));
                // The job engine emits on the same event bridge as the agent, so the UI
                // needs no second listener topology.
                let jobs = Arc::new(media::jobs::MediaJobs::new(
                    db.clone(),
                    store.clone(),
                    Arc::new(agent::TauriSink(app.handle().clone())),
                ));
                // A generation cannot survive a restart: close those rows truthfully.
                jobs.recover();
                let media_server = crate::media_server::MediaServer::start(store.clone())
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
                app.manage(media_server);
                app.manage(AppState {
                    db,
                    runtime: Arc::new(runtime::SessionRuntime::default()),
                    approvals: Arc::new(approval::Approvals::new()),
                    http: llm::http(),
                    mcp: Arc::new(mcp),
                    sidecar: Arc::new(sidecar::Sidecar::new()),
                    downloads: Arc::new(downloader::Downloader::new()),
                    store,
                    jobs,
                });
                if let Err(error) = tray::install(app.handle()) {
                    eprintln!("[tray] install failed: {error}");
                }
                #[cfg(feature = "qa-harness")]
                qa::maybe_start(app.handle().clone());
                Ok(())
            })
            .invoke_handler(tauri::generate_handler![
                commands_host::host_info,
                commands_host::open_external_url,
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
                commands_session::session_truncate_from,
                commands_session::message_delete,
                commands_export::session_export_markdown,
                commands::audit_list,
                commands::workspace_pick,
                commands::workspace_summary,
                context_inspect::session_context_inspect,
                context_inspect::session_compact_now,
                workspace_view::session_workspace_details,
                commands_agent::agent_send,
                commands_agent::agent_cancel,
                commands_agent::agent_abort,
                commands_agent::agent_approve,
                commands_agent::agent_todos,
                commands_agent::session_todos,
                commands_agent::agent_revert_turn,
                commands_agent::agent_pending_approvals,
                commands_agent::agent_regenerate,
                commands_media::attachment_save_image,
                commands_media::attachment_save_file,
                commands_media::attachment_read_text,
                commands_media::attachment_read_data_url,
                commands_media::media_read_data_url,
                commands_media::media_stream_url,
                commands_media::media_provider_list,
                commands_media::media_provider_save,
                commands_media::media_provider_delete,
                commands_media::media_provider_test,
                commands_media::media_job_list,
                commands_media::media_job_cancel,
                commands_media::media_generate,
                commands_mcp::mcp_list,
                commands_mcp::mcp_save,
                commands_mcp::mcp_delete,
                commands_mcp::mcp_test,
                commands_skills::skill_list,
                commands_skills::skill_read,
                commands_skills::skill_save,
                commands_skills::skill_delete,
                commands_skills::skill_toggle,
                commands_models::catalog_recommend,
                commands_models::catalog_update,
                commands_models::downloads_list,
                commands_models::download_start,
                commands_models::download_pause,
                commands_models::download_cancel,
                commands_models::model_settings,
                commands_models::model_settings_set,
                commands_models::set_local_models_dir,
                commands_models::models_dir_pick,
                commands_sidecar::sidecar_status,
                commands_sidecar::sidecar_start,
                commands_sidecar::sidecar_stop,
                commands_sidecar::local_engine_status,
                commands_sidecar::start_local_engine,
                commands_sidecar::stop_local_engine,
                $($extra),*
            ])
    };
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    #[cfg(feature = "qa-harness")]
    let app = build_app!(
        qa::qa_log,
        qa::qa_read_file,
        qa::qa_seed_history,
        qa::qa_seed_snapshot,
        qa::qa_tokenize_probe
    );
    #[cfg(not(feature = "qa-harness"))]
    let app = build_app!();

    app.build(tauri::generate_context!())
        .expect("failed to start Weft Studio")
        .run(|app, event| {
            // Quitting must not leave an engine, a tool server or a download behind.
            if let tauri::RunEvent::Exit = event {
                let state = app.state::<AppState>();
                state.jobs.cancel_all();
                state.downloads.shutdown();
                commands_mcp::shutdown(&state);
                commands_sidecar::shutdown(&state);
            }
        });
}
