// Workspace inspection popover backend: real top-level entries, loaded conventions and
// workspace skills, plus the latest snapshotted modification per file for one-click revert.

use std::fs;

use serde::Serialize;
use tauri::State;

use crate::commands::AppState;
use crate::db::{sessions, snapshots};
use crate::sandbox::Workspace;
use crate::skills;
use crate::tools::fs_tools::is_noise;

#[derive(Clone, Debug, Serialize)]
pub struct WorkspaceEntry {
    pub name: String,
    pub is_dir: bool,
    pub size: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct WorkspaceSkillView {
    pub name: String,
    pub description: String,
    pub enabled: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModifiedFileView {
    pub path: String,
    pub turn_id: String,
    pub reverted: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct WorkspaceDetails {
    pub root: String,
    pub entries: Vec<WorkspaceEntry>,
    pub total_entries: usize,
    pub conventions: String,
    pub workspace_skills: Vec<WorkspaceSkillView>,
    pub modified: Vec<ModifiedFileView>,
}

#[tauri::command]
pub fn session_workspace_details(
    state: State<'_, AppState>,
    session_id: String,
) -> Result<WorkspaceDetails, String> {
    let session = sessions::get(&state.db, &session_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("session {session_id} not found"))?;
    let root_text = session.workspace_root.trim().to_string();
    if root_text.is_empty() {
        return Err("no workspace is bound to this session".into());
    }
    let workspace = Workspace::open(&root_text).map_err(|e| format!("workspace: {e}"))?;
    let root = workspace.root().to_path_buf();
    let (mut entries, total_entries) = list_top_level(&root);
    entries.truncate(60);
    let conventions = if root.join("WEFT.md").is_file() {
        "WEFT.md".to_string()
    } else if root.join("AGENTS.md").is_file() {
        "AGENTS.md".to_string()
    } else {
        String::new()
    };
    let mut workspace_skills: Vec<WorkspaceSkillView> =
        skills::list(&state.db, state.store.app_data(), &root_text)
            .into_iter()
            .filter(|s| s.scope == "workspace")
            .map(|s| WorkspaceSkillView {
                name: s.name,
                description: s.description,
                enabled: s.enabled,
            })
            .collect();
    workspace_skills.sort_by(|a, b| a.name.cmp(&b.name));
    let canonical = crate::sandbox::normalize_path_for_display(&root);
    let rows = snapshots::for_session(&state.db, &session_id).map_err(|e| e.to_string())?;
    let mut modified: Vec<ModifiedFileView> = Vec::new();
    for row in rows {
        if !same_root(&row.workspace_root, &canonical) {
            continue;
        }
        if modified.iter().any(|item| item.path == row.rel_path) {
            continue;
        }
        modified.push(ModifiedFileView {
            path: row.rel_path,
            turn_id: row.turn_id,
            reverted: row.reverted_at.is_some(),
        });
    }
    Ok(WorkspaceDetails {
        root: canonical,
        entries,
        total_entries,
        conventions,
        workspace_skills,
        modified,
    })
}

fn same_root(recorded: &str, canonical: &str) -> bool {
    if crate::sandbox::path_text_eq(recorded, canonical) {
        return true;
    }
    fs::canonicalize(recorded)
        .map(|p| {
            let real = crate::sandbox::normalize_path_for_display(&p);
            crate::sandbox::path_text_eq(&real, canonical)
        })
        .unwrap_or(false)
}

fn list_top_level(root: &std::path::Path) -> (Vec<WorkspaceEntry>, usize) {
    let Ok(read) = fs::read_dir(root) else {
        return (Vec::new(), 0);
    };
    let mut entries: Vec<WorkspaceEntry> = Vec::new();
    for entry in read.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if is_noise(&name) {
            continue;
        }
        let meta = entry.metadata().ok();
        let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        entries.push(WorkspaceEntry { name, is_dir, size });
    }
    entries.sort_by(|a, b| {
        b.is_dir
            .cmp(&a.is_dir)
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
            .then_with(|| a.name.cmp(&b.name))
    });
    let total = entries.len();
    (entries, total)
}
