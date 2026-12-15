// History editing commands: truncate from a message (edit and resend) and delete one
// message. Both refuse to run while a turn is active for the session.

use tauri::State;

use super::commands::AppState;

fn assert_idle(state: &AppState, session_id: &str) -> Result<(), String> {
    if state.runtime.is_running(session_id) {
        return Err("a turn is currently running; stop it before editing history".into());
    }
    if crate::db::sessions::get(&state.db, session_id)
        .map_err(|e| e.to_string())?
        .is_none()
    {
        return Err(format!("session {session_id} not found"));
    }
    Ok(())
}

#[tauri::command]
pub fn session_truncate_from(
    state: State<'_, AppState>,
    session_id: String,
    message_id: String,
) -> Result<usize, String> {
    assert_idle(&state, &session_id)?;
    let removed = crate::db::messages::truncate_from(&state.db, &session_id, &message_id)
        .map_err(|e| e.to_string())?;
    if removed == 0 {
        return Err(format!("message {message_id} not found in session {session_id}"));
    }
    Ok(removed)
}

#[tauri::command]
pub fn message_delete(
    state: State<'_, AppState>,
    session_id: String,
    message_id: String,
) -> Result<(), String> {
    assert_idle(&state, &session_id)?;
    let removed = crate::db::messages::delete_one(&state.db, &session_id, &message_id)
        .map_err(|e| e.to_string())?;
    if removed == 0 {
        return Err(format!("message {message_id} not found in session {session_id}"));
    }
    Ok(())
}
