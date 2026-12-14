// Read-only workspace tools: directory listing, file reads and the todo board.

use std::fs;
use std::path::Path;

use serde_json::Value;

use super::{ToolCtx, ToolOutcome, ToolResult};
use crate::util::truncate_middle;

pub const NOISE: &[&str] = &[
    ".git", "node_modules", "target", "build", "dist", ".venv", "__pycache__", ".next", ".cache",
    "vendor", ".idea", ".vscode", "out", ".mypy_cache", ".pytest_cache", ".DS_Store",
];

pub fn is_noise(name: &str) -> bool {
    NOISE.contains(&name) || name.starts_with("cmake-build-") || name.starts_with(".weft-tmp")
}

fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

fn walk(dir: &Path, depth: usize, max_depth: usize, root: &Path, lines: &mut Vec<String>, limit: usize) {
    if depth > max_depth || lines.len() >= limit {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut items: Vec<_> = entries.flatten().collect();
    items.sort_by_key(|e| e.file_name());
    for entry in items {
        if lines.len() >= limit {
            return;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if is_noise(&name) {
            continue;
        }
        let path = entry.path();
        let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
        let meta = entry.metadata().ok();
        let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        if is_dir {
            lines.push(format!("{rel}/"));
            walk(&path, depth + 1, max_depth, root, lines, limit);
        } else {
            lines.push(format!("{rel}  {}", human_size(size)));
        }
    }
}

/// A live top-level listing injected into the system prompt on every turn. It costs one
/// `read_dir` (single-digit milliseconds for a normal folder) and makes a file the user just
/// dropped in visible without a tool call — the model then never has to ask "what path?".
pub fn snapshot(root: &Path, limit: usize) -> String {
    let Ok(entries) = fs::read_dir(root) else {
        return String::new();
    };
    let mut items: Vec<(String, u64, bool)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if is_noise(&name) {
            continue;
        }
        let meta = entry.metadata().ok();
        let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        items.push((name, size, is_dir));
    }
    if items.is_empty() {
        return "--- live workspace listing ---\n(empty folder)\n".to_string();
    }
    // Sort before truncating: read_dir order is filesystem-dependent and must never leak
    // into the prompt prefix or decide which first 40 entries are shown.
    items.sort_by(|a, b| {
        a.0.to_lowercase()
            .cmp(&b.0.to_lowercase())
            .then_with(|| a.0.cmp(&b.0))
    });
    items.truncate(limit);
    let mut out = format!(
        "--- live workspace listing (top level, {} entries, refreshed every turn) ---\n",
        items.len()
    );
    for (name, size, is_dir) in &items {
        if *is_dir {
            out.push_str(&format!("{name}/\n"));
        } else {
            out.push_str(&format!("{name}  {}\n", human_size(*size)));
        }
    }
    out.push_str(
        "--- end listing (use list_dir for deeper folders and read_file to open a file; \
         .pdf is read natively by page) ---\n",
    );
    out
}

pub fn list_dir(ctx: &ToolCtx, args: &Value) -> ToolResult {
    let rel = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let depth = args
        .get("depth")
        .and_then(Value::as_u64)
        .unwrap_or(2)
        .clamp(1, 3) as usize;
    let dir = ctx.workspace.resolve(rel).map_err(|e| e.to_string())?;
    if !dir.is_dir() {
        return Err(format!("not a directory: {rel}"));
    }
    let shown = ctx.workspace.rel(&dir);
    let shown = if shown.is_empty() { ".".to_string() } else { shown };
    let mut lines = vec![format!("{shown}/ (depth {depth})")];
    walk(&dir, 1, depth, ctx.workspace.root(), &mut lines, 500);
    if lines.len() >= 500 {
        lines.push("… listing truncated at 500 entries".to_string());
    }
    Ok(ToolOutcome::text(lines.join("\n")))
}

pub fn read_file(ctx: &ToolCtx, args: &Value) -> ToolResult {
    let rel = args.get("path").and_then(Value::as_str).unwrap_or("");
    let path = ctx.workspace.resolve(rel).map_err(|e| e.to_string())?;
    let meta = fs::metadata(&path).map_err(|e| format!("{rel}: {e}"))?;
    if meta.is_dir() {
        return Err(format!("{rel} is a directory; use list_dir"));
    }
    // A PDF carries a text layer we can read natively; pages, not lines, are the unit.
    if rel.to_ascii_lowercase().ends_with(".pdf") {
        let bytes = fs::read(&path).map_err(|e| format!("{rel}: {e}"))?;
        let text = crate::pdf::read(&path, rel, &bytes, args)?;
        return Ok(ToolOutcome::text(text));
    }
    if meta.len() > 8 * 1024 * 1024 {
        return Err(format!("{rel} is {}; refusing to read above 8 MB", human_size(meta.len())));
    }
    let bytes = fs::read(&path).map_err(|e| format!("{rel}: {e}"))?;
    let text = String::from_utf8(bytes).map_err(|_| format!("{rel} is not valid UTF-8 text"))?;
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let start = args
        .get("start_line")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;
    let end = args
        .get("end_line")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(total)
        .min(total);
    if total == 0 {
        return Ok(ToolOutcome::text(format!("{rel} (empty file)")));
    }
    if start > end || start > total {
        return Err(format!("invalid range {start}-{end} for {rel} ({total} lines)"));
    }
    let mut out = format!("{rel} (lines {start}-{end} of {total})\n");
    for (idx, line) in lines[start - 1..end].iter().enumerate() {
        out.push_str(&format!("{:>5} | {}\n", start + idx, line));
    }
    let (out, _) = truncate_middle(&out, 48 * 1024);
    Ok(ToolOutcome::text(out))
}

pub fn todo_write(ctx: &ToolCtx, args: &Value) -> ToolResult {
    let mut items = Vec::new();
    if let Some(list) = args.get("todos").and_then(Value::as_array) {
        for entry in list.iter().take(32) {
            let content = entry.get("content").and_then(Value::as_str).unwrap_or("").trim();
            if content.is_empty() {
                continue;
            }
            let status = entry.get("status").and_then(Value::as_str).unwrap_or("pending");
            let status = match status {
                "in_progress" | "completed" => status,
                _ => "pending",
            };
            items.push(crate::models::TodoItem {
                content: content.to_string(),
                status: status.to_string(),
            });
        }
    }
    let done = items.iter().filter(|t| t.status == "completed").count();
    let current = items
        .iter()
        .find(|t| t.status == "in_progress")
        .or_else(|| items.iter().find(|t| t.status == "pending"))
        .map(|t| t.content.clone())
        .unwrap_or_else(|| "all steps complete".to_string());
    if let Ok(mut guard) = ctx.todos.lock() {
        *guard = items.clone();
    }
    Ok(ToolOutcome {
        output: format!("todo board updated: {done}/{} complete, current: {current}", items.len()),
        diff: None,
        media: None,
        summary: format!("{done}/{} todos complete", items.len()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Db;
    use crate::models::PermissionMode;
    use crate::sandbox::Workspace;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    fn ctx(root: &Path) -> ToolCtx {
        ToolCtx {
            workspace: Workspace::open(root).unwrap(),
            mode: PermissionMode::Ask,
            session_id: "s".into(),
            turn_id: "t".into(),
            todos: Arc::new(Mutex::new(Vec::new())),
            db: Arc::new(Db::memory().unwrap()),
            abort: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn list_dir_hides_noise_and_read_file_numbers_lines() {
        let dir = std::env::temp_dir().join(format!("weft-fs-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(dir.join("node_modules")).unwrap();
        fs::write(dir.join("src/main.rs"), "fn main() {}\n").unwrap();
        fs::write(dir.join("README.md"), "hello\nworld\n").unwrap();
        let c = ctx(&dir);

        let listing = list_dir(&c, &serde_json::json!({})).unwrap();
        assert!(listing.output.contains("src/main.rs"));
        assert!(!listing.output.contains("node_modules"));

        let read = read_file(&c, &serde_json::json!({"path": "README.md"})).unwrap();
        assert!(read.output.contains("1 | hello"));
        assert!(read.output.contains("2 | world"));

        let ranged = read_file(&c, &serde_json::json!({"path": "README.md", "start_line": 2})).unwrap();
        assert!(ranged.output.contains("2 | world"));
        assert!(!ranged.output.contains("1 | hello"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn snapshot_sorts_before_truncating_deterministically() {
        let dir = std::env::temp_dir().join(format!("weft-snap-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&dir).unwrap();
        for name in ["zeta.txt", "Beta.txt", "alpha.txt", "middle.txt", "gamma.txt"] {
            fs::write(dir.join(name), "x").unwrap();
        }
        let first = snapshot(&dir, 3);
        let second = snapshot(&dir, 3);
        assert_eq!(first, second);
        let a = first.find("alpha.txt").unwrap();
        let b = first.find("Beta.txt").unwrap();
        let g = first.find("gamma.txt").unwrap();
        assert!(a < b && b < g, "{first}");
        assert!(!first.contains("middle.txt") && !first.contains("zeta.txt"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn todo_write_updates_shared_state() {
        let dir = std::env::temp_dir().join(format!("weft-todo-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&dir).unwrap();
        let c = ctx(&dir);
        let out = todo_write(
            &c,
            &serde_json::json!({"todos": [
                {"content": "read code", "status": "completed"},
                {"content": "patch bug", "status": "in_progress"}
            ]}),
        )
        .unwrap();
        assert!(out.output.contains("1/2"));
        assert_eq!(c.todos.lock().unwrap().len(), 2);
        fs::remove_dir_all(&dir).ok();
    }
}
