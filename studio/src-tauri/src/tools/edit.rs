// Surgical writes. Every mutation is snapshotted first (so a turn can be reverted) and
// rendered as a unified diff (so the user sees exactly what changed).

use std::fs;

use serde_json::Value;
use similar::TextDiff;

use super::{ToolCtx, ToolOutcome, ToolResult};
use crate::models::DiffPayload;
use crate::util::{atomic_write, truncate_middle};

const MAX_FILE_BYTES: usize = 2 * 1024 * 1024;

/// Unified diff with file headers and three lines of context, ready for the UI.
pub fn unified_diff(rel: &str, before: &str, after: &str) -> (String, usize, usize) {
    let diff = TextDiff::from_lines(before, after);
    let mut text = diff
        .unified_diff()
        .context_radius(3)
        .header(&format!("a/{rel}"), &format!("b/{rel}"))
        .to_string();
    if !text.ends_with('\n') {
        text.push('\n');
    }
    let added = diff
        .iter_all_changes()
        .filter(|c| c.tag() == similar::ChangeTag::Insert)
        .count();
    let removed = diff
        .iter_all_changes()
        .filter(|c| c.tag() == similar::ChangeTag::Delete)
        .count();
    (text, added, removed)
}

fn snapshot(
    ctx: &ToolCtx,
    rel: &str,
    existed: bool,
    previous: Option<&str>,
) -> Result<(), String> {
    crate::db::snapshots::record(&ctx.db, &ctx.session_id, &ctx.turn_id, rel, existed, previous)
        .map_err(|e| format!("snapshot failed: {e}"))
}

fn string_arg<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string argument `{key}`"))
}

/// Requested string must occur exactly once, unless `replace_all` is set.
fn unique_range(haystack: &str, needle: &str, replace_all: bool) -> Result<Vec<usize>, String> {
    if needle.is_empty() {
        return Err("old_string must not be empty; use write_file to create or replace a file".into());
    }
    let mut hits = Vec::new();
    let mut from = 0;
    while let Some(pos) = haystack[from..].find(needle) {
        hits.push(from + pos);
        from += pos + needle.len();
        if hits.len() > 64 {
            break;
        }
    }
    if hits.is_empty() {
        return Err(no_match_hint(haystack, needle));
    }
    if hits.len() > 1 && !replace_all {
        let lines: Vec<usize> = hits
            .iter()
            .map(|pos| haystack[..*pos].matches('\n').count() + 1)
            .collect();
        return Err(format!(
            "old_string matches {} times (lines {}); include more surrounding context to make it unique, or pass replace_all: true",
            hits.len(),
            lines.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", ")
        ));
    }
    Ok(hits)
}

/// A miss is usually whitespace drift or a stale file; point at the closest line instead
/// of dumping the whole file back into the model's context.
fn no_match_hint(haystack: &str, needle: &str) -> String {
    let wanted = needle.lines().next().unwrap_or("").trim();
    let mut best: Option<(usize, usize)> = None;
    for (idx, line) in haystack.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let score = common_prefix(trimmed, wanted);
        if best.map(|(_, s)| score > s).unwrap_or(true) {
            best = Some((idx + 1, score));
        }
    }
    match best {
        Some((line, score)) if score >= 8 => format!(
            "old_string not found. The closest text is at line {line}: `{}` — copy the exact indentation from the current content below.\n\n{}",
            haystack.lines().nth(line - 1).unwrap_or("").trim(),
            current_content(haystack)
        ),
        _ => format!(
            "old_string not found. Copy the exact text, including indentation, from the current content below.\n\n{}",
            current_content(haystack)
        ),
    }
}

/// A short, live view of the file so a model that guessed does not have to burn a step
/// re-reading it. Capped so a huge file cannot flood the context.
fn current_content(haystack: &str) -> String {
    let mut out = String::from("--- current content (first 60 lines) ---\n");
    for line in haystack.lines().take(60) {
        out.push_str(line);
        out.push('\n');
    }
    let (out, _) = truncate_middle(&out, 4 * 1024);
    out
}

fn common_prefix(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

pub fn edit_file(ctx: &ToolCtx, args: &Value) -> ToolResult {
    let rel = string_arg(args, "path")?;
    let old = string_arg(args, "old_string")?.to_string();
    let new = string_arg(args, "new_string")?.to_string();
    let replace_all = args.get("replace_all").and_then(Value::as_bool).unwrap_or(false);
    if old == new {
        return Err("old_string and new_string are identical; nothing to do".into());
    }
    let path = ctx.workspace.resolve(rel).map_err(|e| e.to_string())?;
    let before = fs::read_to_string(&path).map_err(|e| format!("{rel}: {e}"))?;
    if before.len() > MAX_FILE_BYTES {
        return Err(format!("{rel} is larger than 2 MB; refusing to rewrite it"));
    }
    let canonical_rel = ctx.workspace.rel(&path);
    let hits = unique_range(&before, &old, replace_all)?;
    let after = if replace_all {
        before.replace(&old, &new)
    } else {
        let pos = hits[0];
        let mut out = String::with_capacity(before.len() + new.len());
        out.push_str(&before[..pos]);
        out.push_str(&new);
        out.push_str(&before[pos + old.len()..]);
        out
    };
    if after == before {
        return Err("the replacement produced no change".into());
    }
    let (diff, added, removed) = unified_diff(&canonical_rel, &before, &after);
    snapshot(ctx, &canonical_rel, true, Some(&before))?;
    atomic_write(&path, after.as_bytes()).map_err(|e| format!("write failed: {e}"))?;
    let (shown, _) = truncate_middle(&diff, 24 * 1024);
    Ok(ToolOutcome {
        output: format!(
            "edited {canonical_rel} (+{added}/-{removed}, {} replacement{})\n{shown}",
            hits.len(),
            if hits.len() == 1 { "" } else { "s" }
        ),
        summary: if hits.len() > 1 {
            format!("edited {canonical_rel} ({} replacements, +{added}/-{removed})", hits.len())
        } else {
            format!("edited {canonical_rel} (+{added}/-{removed})")
        },
        diff: Some(DiffPayload { path: canonical_rel, diff, added, removed }),
    })
}

pub fn write_file(ctx: &ToolCtx, args: &Value) -> ToolResult {
    let rel = string_arg(args, "path")?;
    let content = string_arg(args, "content")?;
    let path = ctx.workspace.resolve(rel).map_err(|e| e.to_string())?;
    if path.is_dir() {
        return Err(format!("{rel} is a directory"));
    }
    let canonical_rel = ctx.workspace.rel(&path);
    let previous = if path.exists() {
        let before = fs::read_to_string(&path).map_err(|e| format!("{rel}: {e}"))?;
        if before.len() > MAX_FILE_BYTES {
            return Err(format!("{rel} is larger than 2 MB; refusing to overwrite it"));
        }
        Some(before)
    } else {
        None
    };
    if previous.as_deref() == Some(content) {
        return Err(format!("{rel} already has exactly that content"));
    }
    let before = previous.clone().unwrap_or_default();
    let (diff, added, removed) = unified_diff(&canonical_rel, &before, content);
    snapshot(ctx, &canonical_rel, previous.is_some(), previous.as_deref())?;
    atomic_write(&path, content.as_bytes()).map_err(|e| format!("write failed: {e}"))?;
    let verb = if previous.is_some() { "overwrote" } else { "created" };
    let (shown, _) = truncate_middle(&diff, 24 * 1024);
    Ok(ToolOutcome {
        output: format!("{verb} {canonical_rel} (+{added}/-{removed})\n{shown}"),
        summary: format!("{verb} {canonical_rel} (+{added}/-{removed})"),
        diff: Some(DiffPayload { path: canonical_rel, diff, added, removed }),
    })
}

/// Compute the diff a mutating call *would* produce, without touching disk. Used to show
/// the human a reviewable patch before approval.
pub fn preview(ctx: &ToolCtx, name: &str, args: &Value) -> Result<Option<DiffPayload>, String> {
    if name != crate::tools::WRITE_FILE && name != crate::tools::EDIT_FILE {
        return Ok(None);
    }
    let rel = args.get("path").and_then(Value::as_str).unwrap_or("");
    let path = ctx.workspace.resolve(rel).map_err(|e| e.to_string())?;
    let canonical_rel = ctx.workspace.rel(&path);
    let before = if path.exists() {
        fs::read_to_string(&path).map_err(|e| format!("{rel}: {e}"))?
    } else {
        String::new()
    };
    if name == crate::tools::WRITE_FILE {
        let content = args.get("content").and_then(Value::as_str).unwrap_or("");
        let (diff, added, removed) = unified_diff(&canonical_rel, &before, content);
        return Ok(Some(DiffPayload { path: canonical_rel, diff, added, removed }));
    }
    if name == crate::tools::EDIT_FILE {
        let old = string_arg(args, "old_string")?;
        let new = string_arg(args, "new_string")?;
        let replace_all = args.get("replace_all").and_then(Value::as_bool).unwrap_or(false);
        let after = if replace_all {
            before.replace(old, new)
        } else {
            let hits = unique_range(&before, old, false)?;
            let pos = hits[0];
            let mut out = String::with_capacity(before.len() + new.len());
            out.push_str(&before[..pos]);
            out.push_str(new);
            out.push_str(&before[pos + old.len()..]);
            out
        };
        let (diff, added, removed) = unified_diff(&canonical_rel, &before, &after);
        return Ok(Some(DiffPayload { path: canonical_rel, diff, added, removed }));
    }
    Ok(None)
}

/// Restore every file touched in a turn. Snapshots are replayed in reverse so repeated
/// edits of one file unwind to the original content.
pub fn revert_turn(
    db: &crate::db::Db,
    workspace: &crate::sandbox::Workspace,
    session_id: &str,
    turn_id: &str,
) -> Result<crate::models::RevertReport, String> {
    let snapshots = crate::db::snapshots::for_turn(db, session_id, turn_id)
        .map_err(|e| format!("snapshot lookup failed: {e}"))?;
    let mut report = crate::models::RevertReport { restored: Vec::new(), deleted: Vec::new(), failed: Vec::new() };
    for snap in snapshots.iter().rev() {
        let Ok(path) = workspace.resolve(&snap.rel_path) else {
            report.failed.push(format!("{} (outside workspace)", snap.rel_path));
            continue;
        };
        if snap.existed {
            let content = snap.prev_content.clone().unwrap_or_default();
            match atomic_write(&path, content.as_bytes()) {
                Ok(()) => report.restored.push(snap.rel_path.clone()),
                Err(e) => report.failed.push(format!("{}: {e}", snap.rel_path)),
            }
        } else if path.exists() {
            match fs::remove_file(&path) {
                Ok(()) => report.deleted.push(snap.rel_path.clone()),
                Err(e) => report.failed.push(format!("{}: {e}", snap.rel_path)),
            }
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Db;
    use crate::models::PermissionMode;
    use crate::sandbox::Workspace;
    use std::path::Path;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    fn ctx(root: &Path) -> ToolCtx {
        ToolCtx {
            workspace: Workspace::open(root).unwrap(),
            mode: PermissionMode::AutoEdit,
            session_id: "s".into(),
            turn_id: "t".into(),
            todos: Arc::new(Mutex::new(Vec::new())),
            db: Arc::new(Db::memory().unwrap()),
            abort: Arc::new(AtomicBool::new(false)),
        }
    }

    fn setup(tag: &str, body: &str) -> (std::path::PathBuf, ToolCtx) {
        let dir = std::env::temp_dir().join(format!("weft-edit-{tag}-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("code.txt"), body).unwrap();
        let mut c = ctx(&dir);
        // A real session row keeps the snapshot foreign key satisfied.
        c.session_id = crate::db::sessions::create(&c.db, "", "").unwrap().id;
        (dir, c)
    }

    #[test]
    fn diff_is_unified_and_counts_lines() {
        let (diff, added, removed) = unified_diff("a.txt", "one\ntwo\n", "one\nTWO\nthree\n");
        assert!(diff.contains("--- a/a.txt"));
        assert!(diff.contains("+++ b/a.txt"));
        assert!(diff.contains("+TWO"));
        assert!(diff.contains("-two"));
        assert_eq!((added, removed), (2, 1));
    }

    #[test]
    fn ambiguous_match_is_refused_with_line_numbers() {
        let (dir, c) = setup("ambiguous", "x = 1\nx = 1\n");
        let err = edit_file(
            &c,
            &serde_json::json!({"path": "code.txt", "old_string": "x = 1", "new_string": "x = 2"}),
        )
        .unwrap_err();
        assert!(err.contains("matches 2 times"));
        assert!(err.contains("lines 1, 2"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn edit_is_snapshotted_and_revert_restores_the_original() {
        let (dir, c) = setup("revert", "alpha\nbeta\n");

        let out = edit_file(
            &c,
            &serde_json::json!({"path": "code.txt", "old_string": "beta", "new_string": "gamma"}),
        )
        .unwrap();
        assert!(out.diff.as_ref().unwrap().diff.contains("+gamma"));
        assert_eq!(fs::read_to_string(dir.join("code.txt")).unwrap(), "alpha\ngamma\n");

        let report = revert_turn(&c.db, &c.workspace, &c.session_id, "t").unwrap();
        assert_eq!(report.restored, vec!["code.txt"]);
        assert_eq!(fs::read_to_string(dir.join("code.txt")).unwrap(), "alpha\nbeta\n");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn revert_deletes_files_created_during_the_turn() {
        let (dir, c) = setup("create", "base\n");
        write_file(&c, &serde_json::json!({"path": "new.txt", "content": "fresh\n"})).unwrap();
        assert!(dir.join("new.txt").exists());
        let report = revert_turn(&c.db, &c.workspace, &c.session_id, "t").unwrap();
        assert_eq!(report.deleted, vec!["new.txt"]);
        assert!(!dir.join("new.txt").exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn replace_all_rewrites_every_occurrence() {
        let (dir, c) = setup("replace-all", "aa\naa\n");
        let out = edit_file(
            &c,
            &serde_json::json!({"path": "code.txt", "old_string": "aa", "new_string": "bb", "replace_all": true}),
        )
        .unwrap();
        assert!(out.summary.contains("2 replacements"));
        assert_eq!(fs::read_to_string(dir.join("code.txt")).unwrap(), "bb\nbb\n");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn traversal_is_blocked_before_touching_disk() {
        let (dir, c) = setup("traversal", "x\n");
        let err = edit_file(
            &c,
            &serde_json::json!({"path": "../escape.txt", "old_string": "x", "new_string": "y"}),
        )
        .unwrap_err();
        assert!(err.contains("escapes the workspace"));
        fs::remove_dir_all(&dir).ok();
    }
}
