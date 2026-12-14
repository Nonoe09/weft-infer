// Tauri commands for the skills manager. Paths are validated in the skills module; the
// webview only ever names a slug, a scope and the content it is editing.

use tauri::State;

use crate::skills::{self, SkillDetail, SkillView};
use super::commands::{err, AppState};

#[tauri::command]
pub fn skill_list(
    state: State<'_, AppState>,
    workspace_root: Option<String>,
) -> Result<Vec<SkillView>, String> {
    Ok(skills::list(
        &state.db,
        state.store.app_data(),
        workspace_root.as_deref().unwrap_or(""),
    ))
}

#[tauri::command]
pub fn skill_read(
    state: State<'_, AppState>,
    workspace_root: Option<String>,
    name: String,
) -> Result<SkillDetail, String> {
    skills::read(
        &state.db,
        state.store.app_data(),
        workspace_root.as_deref().unwrap_or(""),
        &name,
    )
}

#[tauri::command]
pub fn skill_save(
    state: State<'_, AppState>,
    workspace_root: Option<String>,
    scope: String,
    name: String,
    description: String,
    body: String,
    enabled: Option<bool>,
) -> Result<SkillView, String> {
    skills::save(
        &state.db,
        state.store.app_data(),
        workspace_root.as_deref().unwrap_or(""),
        &scope,
        &name,
        &description,
        &body,
        enabled,
    )
}

#[tauri::command]
pub fn skill_delete(
    state: State<'_, AppState>,
    workspace_root: Option<String>,
    scope: String,
    name: String,
) -> Result<(), String> {
    skills::delete(
        &state.db,
        state.store.app_data(),
        workspace_root.as_deref().unwrap_or(""),
        &scope,
        &name,
    )
}

#[tauri::command]
pub fn skill_toggle(
    state: State<'_, AppState>,
    workspace_root: Option<String>,
    name: String,
    enabled: bool,
) -> Result<(), String> {
    skills::toggle(
        &state.db,
        state.store.app_data(),
        workspace_root.as_deref().unwrap_or(""),
        &name,
        enabled,
    )
    .map_err(err)
}
