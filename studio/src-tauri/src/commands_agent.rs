// Agent turn commands: start (with attachments), abort, approve, regenerate, revert.
// Separated from `commands.rs` so the turn surface stays readable on its own.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use futures_util::FutureExt;
use serde_json::json;
use tauri::{AppHandle, Emitter, State};

use crate::agent::Agent;
use crate::approval::Decision;
use crate::db::{audit, sessions};
use crate::models::{RevertReport, TodoItem};
use crate::util::new_id;

use super::commands::{err, AppState};

pub(crate) fn build_agent(app: &AppHandle, state: &AppState) -> Agent {
    Agent {
        db: state.db.clone(),
        runtime: state.runtime.clone(),
        approvals: state.approvals.clone(),
        sink: Arc::new(crate::agent::TauriSink(app.clone())),
        mcp: state.mcp.clone(),
        store: state.store.clone(),
        media: state.jobs.clone(),
    }
}

/// A turn can carry up to four images. Ids are resolved inside this session only, so a
/// forged id cannot reach another session's files or an arbitrary path.
fn resolve_attachments(
    state: &AppState,
    session_id: &str,
    ids: Option<Vec<String>>,
) -> Result<Vec<crate::attachments::Attachment>, String> {
    let mut out = Vec::new();
    for id in ids.unwrap_or_default().into_iter().take(6) {
        out.push(state.store.lookup(session_id, &id)?);
    }
    Ok(out)
}

#[tauri::command]
pub fn agent_send(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
    prompt: String,
    attachment_ids: Option<Vec<String>>,
    skill_names: Option<Vec<String>>,
) -> Result<String, String> {
    if prompt.trim().is_empty() {
        return Err("prompt is empty".into());
    }
    if state.runtime.is_running(&session_id) {
        return Err("a turn is already running for this session".into());
    }
    // Register the cancel channel before any DB/attachment lookup or future network I/O:
    // a Stop click that lands while the command is still resolving must never be lost.
    state.runtime.prepare_turn(&session_id);
    let attachments = match resolve_attachments(&state, &session_id, attachment_ids) {
        Ok(list) => list,
        Err(error) => {
            state.runtime.clear_prepared(&session_id);
            return Err(error);
        }
    };
    let skills: Vec<String> = skill_names
        .unwrap_or_default()
        .into_iter()
        .filter(|name| crate::skills::valid_slug(name))
        .take(8)
        .collect();
    let turn_id = new_id("turn");
    let agent = build_agent(&app, &state);
    let runtimes = (agent.runtime.clone(), agent.sink.clone());
    let sid = session_id.clone();
    let tid = turn_id.clone();
    let (sid_log, tid_log) = (sid.clone(), tid.clone());
    tauri::async_runtime::spawn(async move {
        let result = AssertUnwindSafe(agent.run_with_skills(sid, prompt, tid, attachments, skills))
            .catch_unwind()
            .await;
        if let Err(payload) = result {
            let detail = crate::turn_guard::peek_panic_detail()
                .unwrap_or_else(|| crate::turn_guard::panic_payload_text(payload.as_ref()));
            eprintln!("[weft] agent_send task panic session={sid_log} turn={tid_log}: {detail}");
            crate::turn_guard::emit_panic_fallback(
                &runtimes.1, &runtimes.0, &sid_log, &tid_log, &detail,
            );
        }
    });
    Ok(turn_id)
}

#[tauri::command]
pub fn agent_cancel(app: AppHandle, state: State<'_, AppState>, session_id: String) -> bool {
    let sink = crate::agent::TauriSink(app);
    crate::cancel_api::cancel_with_sink(
        &state.runtime,
        &state.approvals,
        Some(&state.jobs),
        &sink,
        &session_id,
    )
}

/// Backwards-compatible alias for older frontends and tests.
#[tauri::command]
pub fn agent_abort(app: AppHandle, state: State<'_, AppState>, session_id: String) -> bool {
    agent_cancel(app, state, session_id)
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
    state.runtime.prepare_turn(&session_id);
    let rows = match crate::db::messages::list(&state.db, &session_id) {
        Ok(rows) => rows,
        Err(error) => {
            state.runtime.clear_prepared(&session_id);
            return Err(error.to_string());
        }
    };
    if !rows.iter().rev().any(|m| m.role == "user") {
        state.runtime.clear_prepared(&session_id);
        return Err("this session has no prompt to regenerate".to_string());
    }
    // Delete old assistant/tool rows after the last user prompt; the persisted user row
    // stays and is reused verbatim, so retry/regenerate never stacks another user bubble.
    if let Err(error) = crate::db::messages::mark_tail_superseded(&state.db, &session_id) {
        state.runtime.clear_prepared(&session_id);
        return Err(err(error));
    }
    let turn_id = new_id("turn");
    let agent = build_agent(&app, &state);
    let runtimes = (agent.runtime.clone(), agent.sink.clone());
    let sid = session_id.clone();
    let tid = turn_id.clone();
    let (sid_log, tid_log) = (sid.clone(), tid.clone());
    tauri::async_runtime::spawn(async move {
        let result = AssertUnwindSafe(agent.run_reuse_last(sid, tid)).catch_unwind().await;
        if let Err(payload) = result {
            let detail = crate::turn_guard::peek_panic_detail()
                .unwrap_or_else(|| crate::turn_guard::panic_payload_text(payload.as_ref()));
            eprintln!("[weft] agent_regenerate task panic session={sid_log} turn={tid_log}: {detail}");
            crate::turn_guard::emit_panic_fallback(
                &runtimes.1, &runtimes.0, &sid_log, &tid_log, &detail,
            );
        }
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
    let workspace = crate::sandbox::Workspace::open(&session.workspace_root).map_err(err)?;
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

/// Kept for the UI: which approvals are currently waiting (diagnostics only).
#[tauri::command]
pub fn agent_pending_approvals(state: State<'_, AppState>) -> Vec<String> {
    state.approvals.pending_ids()
}
