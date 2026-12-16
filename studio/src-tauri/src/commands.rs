// Tauri commands: the only surface the webview can call. Every path is validated here or
// in the tool layer; the webview never receives an API key or arbitrary fs access.

use std::collections::HashMap;
use std::sync::Arc;

use tauri::{AppHandle, State};
use tauri_plugin_dialog::DialogExt;

use crate::db::{audit, messages, profiles, sessions, snapshots, Db};
use crate::mcp::McpManager;
use crate::models::{
    ProfileInput, ProfileProbe, ProfileView,
    ProxyResponse, SearchHit, Session, SessionDetail, SessionSummary,
    TurnState, WorkspaceSummary,
};
use crate::runtime::SessionRuntime;
use crate::sandbox::Workspace;

pub struct AppState {
    pub db: Arc<Db>,
    pub runtime: Arc<SessionRuntime>,
    pub approvals: Arc<crate::approval::Approvals>,
    pub http: reqwest::Client,
    pub mcp: Arc<McpManager>,
    pub sidecar: Arc<crate::sidecar::Sidecar>,
    pub downloads: Arc<crate::downloader::Downloader>,
    /// Attachment store: uploaded images in, sandboxed data URLs out.
    pub store: Arc<crate::attachments::Store>,
    /// Media job engine shared by the agent tools and the Media dialog.
    pub jobs: Arc<crate::media::jobs::MediaJobs>,
}

pub(crate) fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

// ------------------------------------------------------------------ profiles

#[tauri::command]
pub fn profile_list(state: State<'_, AppState>) -> Result<Vec<ProfileView>, String> {
    let list = profiles::list(&state.db).map_err(err)?;
    Ok(list.into_iter().map(ProfileView::from).collect())
}

#[tauri::command]
pub fn profile_save(state: State<'_, AppState>, input: ProfileInput) -> Result<ProfileView, String> {
    if input.name.trim().is_empty() {
        return Err("profile name must not be empty".into());
    }
    let saved = profiles::upsert(&state.db, &input).map_err(err)?;
    Ok(saved.into())
}

#[tauri::command]
pub fn profile_delete(state: State<'_, AppState>, id: String) -> Result<(), String> {
    profiles::delete(&state.db, &id).map_err(err)
}

#[tauri::command]
pub fn profile_activate(state: State<'_, AppState>, id: String) -> Result<ProfileView, String> {
    let active = profiles::activate(&state.db, &id).map_err(err)?;
    Ok(active.into())
}

#[tauri::command]
pub async fn profile_probe(state: State<'_, AppState>, id: String) -> Result<ProfileProbe, String> {
    let profile = profiles::get(&state.db, &id)
        .map_err(err)?
        .ok_or_else(|| format!("profile {id} not found"))?;
    Ok(crate::llm::probe(&profile.base_url, &profile.api_key, profile.kind.has_console()).await)
}

// ------------------------------------------------------------------ sessions

#[tauri::command]
pub fn session_list(state: State<'_, AppState>, query: Option<String>) -> Result<Vec<SessionSummary>, String> {
    sessions::list(&state.db, query.as_deref()).map_err(err)
}

#[tauri::command]
pub fn session_search(state: State<'_, AppState>, query: String) -> Result<Vec<SearchHit>, String> {
    sessions::search(&state.db, &query).map_err(err)
}

#[tauri::command]
pub fn session_create(state: State<'_, AppState>) -> Result<Session, String> {
    let active = profiles::active(&state.db).map_err(err)?;
    let profile_id = active.map(|p| p.id).unwrap_or_default();
    let session = sessions::create(&state.db, &profile_id, "").map_err(err)?;
    Ok(session)
}

#[tauri::command]
pub fn session_get(state: State<'_, AppState>, id: String) -> Result<SessionDetail, String> {
    let session = sessions::get(&state.db, &id).map_err(err)?
        .ok_or_else(|| format!("session {id} not found"))?;
    let msgs = messages::list(&state.db, &id).map_err(err)?;
    Ok(SessionDetail {
        session,
        messages: msgs.into_iter().filter(|m| m.role != "summary").collect(),
    })
}

#[tauri::command]
pub fn session_update(
    state: State<'_, AppState>,
    id: String,
    patch: sessions::SessionPatch,
) -> Result<Session, String> {
    if let Some(mode) = patch.thinking_mode.as_deref() {
        if !sessions::valid_thinking_mode(mode) {
            return Err(format!("invalid thinking_mode `{mode}`: expected auto, on or off"));
        }
    }
    let before = sessions::get(&state.db, &id)
        .map_err(err)?
        .ok_or_else(|| format!("session {id} not found"))?;
    let updated = sessions::update(&state.db, &id, &patch)
        .map_err(err)?
        .ok_or_else(|| format!("session {id} not found"))?;
    if !crate::sandbox::path_text_eq(&updated.workspace_root, &before.workspace_root)
        || updated.profile_id != before.profile_id
    {
        // A turn bound to the old directory/profile must not keep writing.
        state.runtime.abort(&id);
        state.approvals.cancel_session(&id);
    }
    Ok(updated)
}

#[tauri::command]
pub fn session_delete(state: State<'_, AppState>, id: String) -> Result<(), String> {
    // Cancel the in-flight turn and release any approval parked on a oneshot first.
    state.runtime.abort(&id);
    state.approvals.cancel_session(&id);
    state.runtime.forget(&id);
    // A generation for this session can never be useful now; stop it and drop its files.
    for job in state.jobs.list(&id, 50) {
        if !job.status.terminal() {
            state.jobs.cancel(&job.id);
        }
    }
    state.store.clear_session(&id);
    sessions::delete(&state.db, &id).map_err(err)
}

#[tauri::command]
pub fn session_turn_states(
    state: State<'_, AppState>,
    session_id: String,
) -> Result<Vec<TurnState>, String> {
    snapshots::turn_states(&state.db, &session_id).map_err(err)
}

#[tauri::command]
pub fn audit_list(
    state: State<'_, AppState>,
    session_id: String,
    limit: Option<i64>,
) -> Result<Vec<audit::AuditEntry>, String> {
    audit::list(&state.db, &session_id, limit.unwrap_or(100).clamp(1, 500)).map_err(err)
}

// ------------------------------------------------------------------ workspace

#[tauri::command]
pub async fn workspace_pick(app: AppHandle) -> Result<Option<String>, String> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    app.dialog().file().pick_folder(move |picked| {
        let _ = tx.send(picked.and_then(|path| path.into_path().ok()));
    });
    let picked = rx.await.map_err(|e| e.to_string())?;
    Ok(picked.map(|path| path.to_string_lossy().to_string()))
}

#[tauri::command]
pub async fn workspace_summary(
    state: State<'_, AppState>,
    path: String,
) -> Result<WorkspaceSummary, String> {
    let workspace = Workspace::open(&path).map_err(err)?;
    let ctx = crate::tools::ToolCtx {
        workspace,
        mode: crate::models::PermissionMode::Plan,
        session_id: String::new(),
        turn_id: String::new(),
        todos: Arc::new(std::sync::Mutex::new(Vec::new())),
        db: state.db.clone(),
        abort: Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };
    Ok(crate::tools::project::workspace_summary(&ctx).await)
}

#[tauri::command]
pub fn session_snapshots(
    state: State<'_, AppState>,
    session_id: String,
    turn_id: String,
) -> Result<Vec<String>, String> {
    let rows = snapshots::for_turn(&state.db, &session_id, &turn_id).map_err(err)?;
    let mut paths: Vec<String> = Vec::new();
    for row in rows {
        if !paths.contains(&row.rel_path) {
            paths.push(row.rel_path);
        }
    }
    Ok(paths)
}


// ------------------------------------------------------------------ proxy

/// Proxied HTTP for console-only views (telemetry, cluster). The key is injected here and
/// never crosses into JavaScript.
#[tauri::command]
pub async fn profile_http_request(
    state: State<'_, AppState>,
    profile_id: Option<String>,
    method: String,
    path: String,
    headers: Option<HashMap<String, String>>,
    body: Option<serde_json::Value>,
) -> Result<ProxyResponse, String> {
    let profile = match profile_id {
        Some(id) => profiles::get(&state.db, &id)
            .map_err(err)?
            .ok_or_else(|| format!("profile {id} not found"))?,
        None => profiles::active(&state.db)
            .map_err(err)?
            .ok_or_else(|| "no active profile: add one in the profile manager".to_string())?,
    };
    let http = state.http.clone();
    crate::proxy::forward(&http, &profile, &method, &path, headers, body).await
}
