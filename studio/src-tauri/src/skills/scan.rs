// Discovery and safe file access for global and workspace skills.
//
// Both roots accept `<slug>/SKILL.md` and single `<slug>.md` files. Workspace entries
// shadow global entries with the same slug. Every read/write canonicalises the target
// and refuses any path or symlink that leaves its skill root.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::frontmatter::{self, MAX_SKILL_BYTES};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SkillView {
    pub name: String,
    pub description: String,
    /// `global` or `workspace`.
    pub scope: String,
    pub path: String,
    pub enabled: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkillDetail {
    #[serde(flatten)]
    pub skill: SkillView,
    pub body: String,
}

#[derive(Clone, Debug)]
pub struct SkillEntry {
    pub view: SkillView,
    pub body: String,
    pub front_enabled: bool,
    pub target: PathBuf,
    pub dir_target: Option<PathBuf>,
}

fn inside(path: &Path, root: &Path) -> bool {
    let path = crate::sandbox::strip_verbatim(path);
    let root = crate::sandbox::strip_verbatim(root);
    path == root || path.starts_with(&root)
}

fn root_canonical(root: &Path) -> Option<PathBuf> {
    if !root.exists() {
        return None;
    }
    let real = fs::canonicalize(root).ok()?;
    if real.is_dir() {
        Some(crate::sandbox::strip_verbatim(&real))
    } else {
        None
    }
}

fn read_candidate(
    root: &Path,
    real_root: &Path,
    candidate: &Path,
    fallback: &str,
    scope: &str,
    disabled: &[String],
) -> Option<SkillEntry> {
    let meta = fs::metadata(candidate).ok()?;
    if !meta.is_file() || meta.len() as usize > MAX_SKILL_BYTES {
        return None;
    }
    let real = fs::canonicalize(candidate).ok()?;
    let real = crate::sandbox::strip_verbatim(&real);
    if !inside(&real, real_root) {
        return None;
    }
    let raw = fs::read_to_string(&real).ok()?;
    let parsed = frontmatter::parse(&raw, fallback).ok()?;
    let name = parsed.name?;
    let rel = candidate
        .strip_prefix(root)
        .ok()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|| candidate.file_name().unwrap_or_default().to_string_lossy().to_string());
    let front_enabled = parsed.enabled.unwrap_or(true);
    let enabled = front_enabled && !disabled.iter().any(|d| d == &name);
    let dir_target = if candidate.file_name().and_then(|n| n.to_str()) == Some("SKILL.md") {
        candidate.parent().map(Path::to_path_buf)
    } else {
        None
    };
    Some(SkillEntry {
        view: SkillView {
            name,
            description: parsed.description.unwrap_or_default(),
            scope: scope.to_string(),
            path: rel,
            enabled,
        },
        body: parsed.body,
        front_enabled,
        target: real,
        dir_target,
    })
}

/// Scan one skill root. Invalid, oversized or escaping entries are ignored rather than
/// allowed to poison the list.
pub fn scan_dir(
    root: &Path,
    scope: &str,
    disabled: &[String],
) -> Vec<SkillEntry> {
    let Some(real_root) = root_canonical(root) else {
        return Vec::new();
    };
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut out: Vec<SkillEntry> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let file_name = entry.file_name().to_string_lossy().to_string();
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(_) => continue,
        };
        if meta.file_type().is_symlink() {
            // A symlinked skill directory/file is allowed only when it resolves inside root.
            let Ok(real) = fs::canonicalize(&path) else { continue };
            if !inside(&real, &real_root) {
                continue;
            }
        }
        let candidate = if meta.is_dir() || path.is_dir() {
            let nested = path.join("SKILL.md");
            if !nested.is_file() {
                continue;
            }
            (nested, file_name)
        } else if file_name.to_ascii_lowercase().ends_with(".md") {
            let stem = file_name
                .strip_suffix(".md")
                .or_else(|| file_name.strip_suffix(".MD"))
                .unwrap_or(&file_name)
                .to_string();
            (path, stem)
        } else {
            continue;
        };
        if let Some(found) = read_candidate(
            root,
            &real_root,
            &candidate.0,
            &candidate.1,
            scope,
            disabled,
        ) {
            out.push(found);
        }
    }
    out.sort_by(|a, b| a.view.name.cmp(&b.view.name));
    out
}

/// Effective list: workspace overrides global by slug.
pub fn merge(global: Vec<SkillEntry>, workspace: Vec<SkillEntry>) -> Vec<SkillEntry> {
    let mut map: std::collections::BTreeMap<String, SkillEntry> = std::collections::BTreeMap::new();
    for entry in global {
        map.insert(entry.view.name.clone(), entry);
    }
    for entry in workspace {
        map.insert(entry.view.name.clone(), entry);
    }
    map.into_values().collect()
}

/// Resolve a write target under `root`, rejecting traversal and escaping symlinks.
pub fn write_target(root: &Path, slug: &str) -> Result<(PathBuf, PathBuf), String> {
    if !frontmatter::valid_slug(slug) {
        return Err(format!("invalid skill name `{slug}`"));
    }
    if !root.exists() {
        fs::create_dir_all(root).map_err(|e| format!("skills dir: {e}"))?;
    }
    let link = fs::symlink_metadata(root);
    if let Ok(meta) = link {
        if meta.file_type().is_symlink() {
            return Err("skill root must not be a symlink".into());
        }
    }
    let real_root = fs::canonicalize(root).map_err(|e| format!("skills dir: {e}"))?;
    let real_root = crate::sandbox::strip_verbatim(&real_root);
    let dir = real_root.join(slug);
    if let Ok(meta) = fs::symlink_metadata(&dir) {
        if meta.file_type().is_symlink() {
            return Err("skill path must not be a symlink".into());
        }
        if !meta.is_dir() {
            return Err(format!("skill path `{slug}` is not a directory"));
        }
    } else {
        fs::create_dir_all(&dir).map_err(|e| format!("skill dir: {e}"))?;
        crate::attachments::harden_path(&dir, 0o700);
    }
    let real_dir = fs::canonicalize(&dir).map_err(|e| format!("skill dir: {e}"))?;
    let real_dir = crate::sandbox::strip_verbatim(&real_dir);
    if !inside(&real_dir, &real_root) {
        return Err("skill path escapes its root".into());
    }
    let file = real_dir.join("SKILL.md");
    if let Ok(meta) = fs::symlink_metadata(&file) {
        if meta.file_type().is_symlink() {
            return Err("SKILL.md must not be a symlink".into());
        }
    }
    Ok((real_dir, file))
}

/// Resolve a delete target and return whether a sibling dir should also be removed.
pub fn delete_target(root: &Path, slug: &str) -> Result<(PathBuf, PathBuf), String> {
    if !frontmatter::valid_slug(slug) {
        return Err(format!("invalid skill name `{slug}`"));
    }
    let real_root = root_canonical(root).ok_or_else(|| "skills directory does not exist".to_string())?;
    let dir = real_root.join(slug);
    let nested = dir.join("SKILL.md");
    if fs::symlink_metadata(&nested).map(|m| m.file_type().is_symlink()).unwrap_or(false) {
        return Err("SKILL.md must not be a symlink".into());
    }
    if nested.is_file() {
        let real = crate::sandbox::strip_verbatim(
            &fs::canonicalize(&nested).map_err(|e| e.to_string())?,
        );
        if !inside(&real, &real_root) {
            return Err("skill path escapes its root".into());
        }
        return Ok((real, dir));
    }
    let single = real_root.join(format!("{slug}.md"));
    if single.is_file() {
        let real = crate::sandbox::strip_verbatim(
            &fs::canonicalize(&single).map_err(|e| e.to_string())?,
        );
        if !inside(&real, &real_root) {
            return Err("skill path escapes its root".into());
        }
        return Ok((real, single));
    }
    Err(format!("skill `{slug}` not found"))
}
