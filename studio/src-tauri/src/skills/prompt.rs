// Prompt-side skill helpers: minimal system index, workspace conventions and explicit
// active-skill bodies for the current turn.

use std::fs;
use std::path::Path;

use crate::db::Db;
use crate::util::truncate_middle;

use super::scan::SkillEntry;
use super::{valid_slug, workspace_base, scan_all, load_enabled};

pub const MAX_INDEX: usize = 24;
pub const MAX_PROJECT_BYTES: usize = 8 * 1024;

pub(crate) fn enabled_names(db: &Db, app_data: &Path, workspace_root: &str) -> Vec<String> {
    scan_all(db, app_data, workspace_root)
        .into_iter()
        .filter(|entry| entry.view.enabled)
        .map(|entry| entry.view.name)
        .collect()
}

/// Workspace root conventions: WEFT.md takes priority over AGENTS.md, capped at 8 KB.
pub fn workspace_conventions(workspace_root: &str) -> Option<String> {
    let base = workspace_base(workspace_root)?;
    let real_base = fs::canonicalize(&base).ok()?;
    let real_base = crate::sandbox::strip_verbatim(&real_base);
    for file_name in ["WEFT.md", "AGENTS.md"] {
        let candidate = base.join(file_name);
        let Ok(real) = fs::canonicalize(&candidate) else { continue };
        let real = crate::sandbox::strip_verbatim(&real);
        if !real.starts_with(&real_base) || !real.is_file() {
            continue;
        }
        let Ok(text) = fs::read_to_string(&real) else { continue };
        let (shown, cut) = truncate_middle(&text, MAX_PROJECT_BYTES);
        let note = if cut {
            "\n[workspace conventions truncated to 8 KB]"
        } else {
            ""
        };
        return Some(format!(
            "\n\n--- workspace conventions ({file_name}) ---\n{}{}",
            shown.trim_end(),
            note
        ));
    }
    None
}

/// Build the system-prompt additions: minimal enabled index (max 24, no bodies) and
/// workspace conventions (WEFT.md preferred over AGENTS.md, cap 8 KB).
pub fn prompt_sections(db: &Db, app_data: &Path, workspace_root: &str) -> String {
    let mut entries = scan_all(db, app_data, workspace_root);
    entries.sort_by(|a, b| a.view.name.cmp(&b.view.name));
    let enabled: Vec<&SkillEntry> = entries.iter().filter(|e| e.view.enabled).collect();
    let mut out = String::new();
    if !enabled.is_empty() {
        out.push_str(
            "\n\nAvailable skills (minimal index; the read-only load_skill(name) tool is available in every mode, including pure chat; call it for full instructions):\n",
        );
        for entry in enabled.iter().take(MAX_INDEX) {
            out.push_str(&format!(
                "- {}: {}\n",
                entry.view.name, entry.view.description
            ));
        }
        if enabled.len() > MAX_INDEX {
            out.push_str(&format!(
                "- ... {} more enabled skills not shown\n",
                enabled.len() - MAX_INDEX
            ));
        }
    }
    if let Some(conventions) = workspace_conventions(workspace_root) {
        out.push_str(&conventions);
    }
    out
}

/// Full bodies for explicitly requested `/slug` or `agent_send.skill_names`, injected into
/// the current turn's user wire message (never the system prompt) while the transcript
/// keeps only the clean task text.
pub fn explicit_skill_text(
    db: &Db,
    app_data: &Path,
    workspace_root: &str,
    slash: Option<&str>,
    skill_names: &[String],
) -> String {
    let mut out = String::new();
    let mut requested: Vec<String> = Vec::new();
    if let Some(name) = slash {
        if valid_slug(name) {
            requested.push(name.to_string());
        }
    }
    for name in skill_names {
        if valid_slug(name) && !requested.iter().any(|item| item == name) {
            requested.push(name.clone());
        }
    }
    requested.sort();
    requested.dedup();
    for name in requested {
        match load_enabled(db, app_data, workspace_root, &name) {
            Ok(detail) => {
                if !out.is_empty() {
                    out.push_str("\n\n");
                }
                out.push_str(&format!(
                    "[Active skill: {} ({}) — follow these instructions for this turn]\n{}",
                    detail.skill.name,
                    detail.skill.scope,
                    detail.body.trim_end()
                ));
            }
            Err(_) => {
                let available = enabled_names(db, app_data, workspace_root);
                if !out.is_empty() {
                    out.push_str("\n\n");
                }
                out.push_str(&format!(
                    "[requested skill `{name}` was not found or is disabled; available: {}]",
                    if available.is_empty() {
                        "none".to_string()
                    } else {
                        available.join(", ")
                    }
                ));
            }
        }
    }
    out
}
