// Tauri commands: the only surface the webview can call. Every path is validated here or
// in the tool layer; the webview never receives an API key or arbitrary fs access.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::json;
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_dialog::DialogExt;

use crate::agent::Agent;
use crate::approval::Decision;
use crate::mcp::McpManager;
use crate::db::{audit, messages, profiles, sessions, snapshots, Db};
use crate::models::{
    ProfileInput, ProfileProbe, ProfileView,
    ProxyResponse, RevertReport, SearchHit, Session, SessionDetail, SessionSummary, TodoItem,
    TurnState, WorkspaceSummary,
};
use crate::runtime::SessionRuntime;
use crate::sandbox::Workspace;
use crate::util::new_id;

pub struct AppState {
    pub db: Arc<Db>,
    pub runtime: Arc<SessionRuntime>,
    pub approvals: Arc<crate::approval::Approvals>,
    pub http: reqwest::Client,
    pub mcp: Arc<McpManager>,
}

fn err(e: impl std::fmt::Display) -> String {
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
    let before = sessions::get(&state.db, &id)
        .map_err(err)?
        .ok_or_else(|| format!("session {id} not found"))?;
    let updated = sessions::update(&state.db, &id, &patch)
        .map_err(err)?
        .ok_or_else(|| format!("session {id} not found"))?;
    if updated.workspace_root != before.workspace_root || updated.profile_id != before.profile_id {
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

// ------------------------------------------------------------------ agent

#[tauri::command]
pub fn agent_send(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
    prompt: String,
) -> Result<String, String> {
    if prompt.trim().is_empty() {
        return Err("prompt is empty".into());
    }
    if state.runtime.is_running(&session_id) {
        return Err("a turn is already running for this session".into());
    }
    let turn_id = new_id("turn");
    let agent = Agent {
        db: state.db.clone(),
        runtime: state.runtime.clone(),
        approvals: state.approvals.clone(),
        sink: Arc::new(crate::agent::TauriSink(app.clone())),
        mcp: state.mcp.clone(),
    };
    let sid = session_id.clone();
    let tid = turn_id.clone();
    tauri::async_runtime::spawn(async move {
        agent.run(sid, prompt, tid).await;
    });
    Ok(turn_id)
}

#[tauri::command]
pub fn agent_abort(state: State<'_, AppState>, session_id: String) {
    // Stop must also release a parked approval: otherwise the loop keeps waiting on the
    // oneshot and the modal stays on screen while the turn is already cancelled.
    state.approvals.cancel_session(&session_id);
    state.runtime.abort(&session_id);
}

#[tauri::command]
pub fn agent_approve(
    state: State<'_, AppState>,
    approval_id: String,
    approved: bool,
    trust_prefix: Option<String>,
) -> bool {
    let decision = if approved {
        Decision::Approved { trust_prefix }
    } else {
        Decision::Rejected
    };
    state.approvals.resolve(&approval_id, decision)
}

#[tauri::command]
pub fn agent_todos(state: State<'_, AppState>, session_id: String) -> Vec<TodoItem> {
    // Live board first, then the persisted copy: a fresh app still shows the last plan.
    let live = state.runtime.todos(&session_id);
    if !live.is_empty() {
        return live;
    }
    crate::db::todos::get(&state.db, &session_id).unwrap_or_default()
}

#[tauri::command]
pub fn session_todos(state: State<'_, AppState>, session_id: String) -> Vec<TodoItem> {
    crate::db::todos::get(&state.db, &session_id).unwrap_or_default()
}

/// Regenerate the last answer: hide the final assistant turn, then re-run the same prompt.
#[tauri::command]
pub fn agent_regenerate(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
) -> Result<String, String> {
    if state.runtime.is_running(&session_id) {
        return Err("a turn is already running for this session".into());
    }
    let (prompt, _) = crate::db::messages::last_user_prompt(&state.db, &session_id)
        .map_err(err)?
        .ok_or_else(|| "this session has no prompt to regenerate".to_string())?;
    // Mark the previous tail as superseded so the transcript shows one answer, not two.
    crate::db::messages::mark_tail_superseded(&state.db, &session_id).map_err(err)?;
    let turn_id = new_id("turn");
    let agent = Agent {
        db: state.db.clone(),
        runtime: state.runtime.clone(),
        approvals: state.approvals.clone(),
        sink: Arc::new(crate::agent::TauriSink(app)),
        mcp: state.mcp.clone(),
    };
    let sid = session_id.clone();
    let tid = turn_id.clone();
    tauri::async_runtime::spawn(async move {
        agent.run(sid, prompt, tid).await;
    });
    Ok(turn_id)
}

#[tauri::command]
pub fn agent_revert_turn(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
    turn_id: String,
    force: Option<bool>,
) -> Result<RevertReport, String> {
    let session = sessions::get(&state.db, &session_id)
        .map_err(err)?
        .ok_or_else(|| format!("session {session_id} not found"))?;
    let workspace = Workspace::open(&session.workspace_root).map_err(err)?;
    let forced = force.unwrap_or(false);
    let report = crate::tools::revert::revert_turn(
        &state.db,
        &workspace,
        &session_id,
        &turn_id,
        forced,
    )?;
    let summary = format!(
        "restored {} · deleted {} · failed {} · conflicts {} · already_reverted {}",
        report.restored.len(),
        report.deleted.len(),
        report.failed.len(),
        report.conflicts.len(),
        report.already_reverted
    );
    let decision = if report.already_reverted {
        "already_reverted"
    } else if !report.failed.is_empty() {
        "partial"
    } else if forced && !report.conflicts.is_empty() {
        "forced"
    } else {
        "auto"
    };
    let _ = audit::record(
        &state.db,
        &session_id,
        &turn_id,
        "agent_revert_turn",
        &json!({ "turn_id": turn_id, "force": forced }).to_string(),
        decision,
        &summary,
        0,
    );
    let _ = app.emit(
        "agent:event",
        json!({
            "type": "reverted",
            "session_id": session_id,
            "turn_id": turn_id,
            "restored": report.restored,
            "deleted": report.deleted,
            "failed": report.failed,
            "conflicts": report.conflicts,
            "already_reverted": report.already_reverted,
        }),
    );
    Ok(report)
}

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

/// Kept for the UI: which approvals are currently waiting (diagnostics only).
#[tauri::command]
pub fn agent_pending_approvals(state: State<'_, AppState>) -> Vec<String> {
    state.approvals.pending_ids()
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

/// Small identity payload so the UI can show the app/db location in diagnostics.
#[tauri::command]
pub fn host_info(app: AppHandle) -> serde_json::Value {
    let version = app.package_info().version.to_string();
    let db_path = app
        .path()
        .app_data_dir()
        .map(|dir| dir.join("weft-studio.db").to_string_lossy().to_string())
        .unwrap_or_default();
    json!({
        "product": "Weft Studio",
        "version": version,
        "tauri": tauri::VERSION,
        "db": db_path,
    })
}
