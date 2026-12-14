// Progressive skills: two-level discovery (global + workspace), settings-backed
// enable/disable, minimal system index, workspace conventions and the read-only
// `load_skill` tool. Bodies stay out of the prompt unless explicitly loaded.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::db::{settings, Db};
use crate::util::truncate_middle;

pub mod frontmatter;
pub mod scan;

pub use frontmatter::{slugify, valid_slug, MAX_SKILL_BYTES};
pub use scan::{SkillDetail, SkillEntry, SkillView};

pub mod prompt;
pub use prompt::{explicit_skill_text, prompt_sections};
use prompt::enabled_names;
pub const MAX_TOOL_BODY_BYTES: usize = 32 * 1024;

pub fn global_root(app_data: &Path) -> PathBuf {
    app_data.join("skills")
}

pub fn workspace_skill_root(workspace_root: &str) -> Option<PathBuf> {
    let trimmed = workspace_root.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(Path::new(trimmed).join(".weft").join("skills"))
    }
}

pub(crate) fn workspace_base(workspace_root: &str) -> Option<PathBuf> {
    let trimmed = workspace_root.trim();
    if trimmed.is_empty() {
        return None;
    }
    let root = Path::new(trimmed);
    if root.is_dir() {
        Some(root.to_path_buf())
    } else {
        None
    }
}

pub fn disabled_names(db: &Db) -> Vec<String> {
    let raw = settings::get(db, settings::DISABLED_SKILLS);
    if raw.trim().is_empty() {
        return Vec::new();
    }
    let mut list: Vec<String> = serde_json::from_str(&raw).unwrap_or_default();
    list.retain(|name| valid_slug(name));
    list.sort();
    list.dedup();
    list
}

pub fn set_disabled_names(db: &Db, names: &[String]) -> Result<(), String> {
    let mut clean: Vec<String> = names
        .iter()
        .filter(|name| valid_slug(name))
        .cloned()
        .collect();
    clean.sort();
    clean.dedup();
    let raw = serde_json::to_string(&clean).map_err(|e| e.to_string())?;
    settings::set(db, settings::DISABLED_SKILLS, &raw).map_err(|e| e.to_string())
}

pub fn scan_all(db: &Db, app_data: &Path, workspace_root: &str) -> Vec<SkillEntry> {
    let disabled = disabled_names(db);
    let global = scan::scan_dir(&global_root(app_data), "global", &disabled);
    let workspace = workspace_skill_root(workspace_root)
        .map(|root| scan::scan_dir(&root, "workspace", &disabled))
        .unwrap_or_default();
    scan::merge(global, workspace)
}

pub fn list(db: &Db, app_data: &Path, workspace_root: &str) -> Vec<SkillView> {
    scan_all(db, app_data, workspace_root)
        .into_iter()
        .map(|entry| entry.view)
        .collect()
}

pub fn read(
    db: &Db,
    app_data: &Path,
    workspace_root: &str,
    name: &str,
) -> Result<SkillDetail, String> {
    if !valid_slug(name) {
        return Err(format!("invalid skill name `{name}`"));
    }
    scan_all(db, app_data, workspace_root)
        .into_iter()
        .find(|entry| entry.view.name == name)
        .map(|entry| SkillDetail {
            skill: entry.view,
            body: entry.body,
        })
        .ok_or_else(|| format!("skill `{name}` not found"))
}

fn pick_root(
    scope: &str,
    app_data: &Path,
    workspace_root: &str,
) -> Result<PathBuf, String> {
    match scope {
        "global" => Ok(global_root(app_data)),
        "workspace" => match workspace_base(workspace_root) {
            Some(root) => Ok(root.join(".weft").join("skills")),
            None => Err("bind a workspace folder before saving a workspace skill".into()),
        },
        other => Err(format!("unknown skill scope `{other}`: expected global or workspace")),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn save(
    db: &Db,
    app_data: &Path,
    workspace_root: &str,
    scope: &str,
    name: &str,
    description: &str,
    body: &str,
    enabled: Option<bool>,
) -> Result<SkillView, String> {
    if !valid_slug(name) {
        return Err(format!(
            "skill name must match [a-zA-Z0-9_-]{{1,64}}; got `{name}`"
        ));
    }
    let root = pick_root(scope, app_data, workspace_root)?;
    let enabled = enabled.unwrap_or(true);
    let rendered = frontmatter::render(name, description, enabled, body);
    if rendered.len() > MAX_SKILL_BYTES {
        return Err(format!(
            "SKILL.md would be {} KB; the limit is {} KB",
            rendered.len() / 1024,
            MAX_SKILL_BYTES / 1024
        ));
    }
    let (_, file) = scan::write_target(&root, name)?;
    crate::util::atomic_write(&file, rendered.as_bytes()).map_err(|e| e.to_string())?;
    crate::attachments::harden_path(&file, 0o600);
    let mut disabled = disabled_names(db);
    if enabled {
        disabled.retain(|item| item != name);
    } else if !disabled.iter().any(|item| item == name) {
        disabled.push(name.to_string());
    }
    set_disabled_names(db, &disabled)?;
    let desc = if description.trim().is_empty() {
        frontmatter::parse(&rendered, name)
            .ok()
            .and_then(|p| p.description)
            .unwrap_or_default()
    } else {
        description.trim().to_string()
    };
    Ok(SkillView {
        name: name.to_string(),
        description: desc,
        scope: scope.to_string(),
        path: format!("{name}/SKILL.md"),
        enabled,
    })
}

pub fn delete(
    db: &Db,
    app_data: &Path,
    workspace_root: &str,
    scope: &str,
    name: &str,
) -> Result<(), String> {
    let root = pick_root(scope, app_data, workspace_root)?;
    let (file, dir) = scan::delete_target(&root, name)?;
    fs::remove_file(&file).map_err(|e| format!("delete skill: {e}"))?;
    if dir != file && dir.is_dir() {
        let empty = fs::read_dir(&dir).map(|mut rd| rd.next().is_none()).unwrap_or(false);
        if empty {
            let _ = fs::remove_dir(&dir);
        }
    }
    let mut disabled = disabled_names(db);
    let before = disabled.len();
    disabled.retain(|item| item != name);
    if disabled.len() != before {
        set_disabled_names(db, &disabled)?;
    }
    Ok(())
}

pub fn toggle(
    db: &Db,
    app_data: &Path,
    workspace_root: &str,
    name: &str,
    enabled: bool,
) -> Result<(), String> {
    if !valid_slug(name) {
        return Err(format!("invalid skill name `{name}`"));
    }
    let entry = scan_all(db, app_data, workspace_root)
        .into_iter()
        .find(|entry| entry.view.name == name)
        .ok_or_else(|| format!("skill `{name}` not found"))?;
    let mut disabled = disabled_names(db);
    if enabled {
        disabled.retain(|item| item != name);
        if !entry.front_enabled {
            // Honour a manual `enabled: false` in frontmatter by updating it on enable.
            let rendered = frontmatter::render(
                name,
                &entry.view.description,
                true,
                &entry.body,
            );
            crate::util::atomic_write(&entry.target, rendered.as_bytes())
                .map_err(|e| format!("update skill: {e}"))?;
            crate::attachments::harden_path(&entry.target, 0o600);
        }
    } else if !disabled.iter().any(|item| item == name) {
        disabled.push(name.to_string());
    }
    set_disabled_names(db, &disabled)
}

pub fn load_enabled(
    db: &Db,
    app_data: &Path,
    workspace_root: &str,
    name: &str,
) -> Result<SkillDetail, String> {
    let detail = read(db, app_data, workspace_root, name)?;
    if !detail.skill.enabled {
        return Err(format!("skill `{name}` is disabled"));
    }
    Ok(detail)
}

/// Read-only tool output: source + body capped at 32 KB, or the available skill list.
pub fn load_skill_output(
    db: &Db,
    app_data: &Path,
    workspace_root: &str,
    name: &str,
) -> String {
    match load_enabled(db, app_data, workspace_root, name) {
        Ok(detail) => {
            let (body, cut) = truncate_middle(&detail.body, MAX_TOOL_BODY_BYTES);
            let note = if cut {
                "\n[skill body truncated to 32 KB]"
            } else {
                ""
            };
            format!(
                "[skill: {}]\n[source: {}]\n[path: {}]\n\n{}{}",
                detail.skill.name,
                detail.skill.scope,
                detail.skill.path,
                body.trim_end(),
                note
            )
        }
        Err(reason) => {
            let available = enabled_names(db, app_data, workspace_root);
            let list = if available.is_empty() {
                "none".to_string()
            } else {
                available.join(", ")
            };
            format!(
                "[skill error] {reason}. Available skills: {list}. Call load_skill(name) with one of these names."
            )
        }
    }
}

pub fn tool_spec() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": crate::tools::LOAD_SKILL,
            "description": "Load the full instructions of a named SKILL.md skill on demand. Read-only and available in every mode, including pure chat. Returns the body (max 32 KB) and its source; a missing skill returns the available skill list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Skill slug from the Available skills index" }
                },
                "required": ["name"]
            }
        }
    })
}

/// Parse a line-start `/skill-name <task>` prefix. Returns the skill and the clean task.
pub fn parse_slash(prompt: &str) -> (Option<String>, String) {
    let trimmed = prompt.trim_start();
    let Some(rest) = trimmed.strip_prefix('/') else {
        return (None, prompt.to_string());
    };
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
        .unwrap_or(rest.len());
    let name = &rest[..end];
    if name.is_empty() || !valid_slug(name) {
        return (None, prompt.to_string());
    }
    let after = &rest[end..];
    if !after.is_empty() && !after.starts_with(char::is_whitespace) {
        return (None, prompt.to_string());
    }
    let task = after.trim();
    if task.is_empty() {
        (Some(name.to_string()), prompt.to_string())
    } else {
        (Some(name.to_string()), task.to_string())
    }
}

