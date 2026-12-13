// Workspace text search: literal or regex, per-file glob filter, hard hit cap.

use std::fs;
use std::path::Path;

use serde_json::Value;

use super::fs_tools::is_noise;
use super::{ToolCtx, ToolOutcome, ToolResult};
use crate::util::{one_line, truncate_middle};

fn glob_match(pattern: &str, text: &str) -> bool {
    fn inner(p: &[u8], t: &[u8]) -> bool {
        match p.first() {
            None => t.is_empty(),
            Some(b'*') => inner(&p[1..], t) || (!t.is_empty() && inner(p, &t[1..])),
            Some(b'?') => !t.is_empty() && inner(&p[1..], &t[1..]),
            Some(c) => !t.is_empty() && *c == t[0] && inner(&p[1..], &t[1..]),
        }
    }
    inner(pattern.as_bytes(), text.as_bytes())
}

fn collect_files(dir: &Path, out: &mut Vec<std::path::PathBuf>, cap: usize) {
    if out.len() >= cap {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        if out.len() >= cap {
            return;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if is_noise(&name) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() {
            collect_files(&path, out, cap);
        } else if meta.len() <= 2 * 1024 * 1024 {
            out.push(path);
        }
    }
}

pub fn search_files(ctx: &ToolCtx, args: &Value) -> ToolResult {
    let query = args.get("query").and_then(Value::as_str).unwrap_or("").trim();
    if query.is_empty() {
        return Err("query must not be empty".into());
    }
    let as_regex = args.get("regex").and_then(Value::as_bool).unwrap_or(false);
    let pattern = if as_regex { query.to_string() } else { regex::escape(query) };
    let re = regex::RegexBuilder::new(&pattern)
        .size_limit(4 * 1024 * 1024)
        .build()
        .map_err(|e| format!("invalid regex: {e}"))?;
    let glob = args.get("glob").and_then(Value::as_str).unwrap_or("");
    let max = args
        .get("max_results")
        .and_then(Value::as_u64)
        .unwrap_or(120)
        .clamp(1, 400) as usize;

    let mut files = Vec::new();
    collect_files(ctx.workspace.root(), &mut files, 4000);
    let mut hits: Vec<String> = Vec::new();
    let mut scanned = 0usize;
    for path in files {
        if hits.len() >= max {
            break;
        }
        let rel = ctx.workspace.rel(&path);
        if !glob.is_empty() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !glob_match(glob, &rel) && !glob_match(glob, name) {
                continue;
            }
        }
        let Ok(bytes) = fs::read(&path) else { continue };
        if bytes.iter().take(8192).any(|b| *b == 0) {
            continue;
        }
        let Ok(text) = String::from_utf8(bytes) else { continue };
        scanned += 1;
        for (idx, line) in text.lines().enumerate() {
            if re.is_match(line) {
                hits.push(format!("{rel}:{}: {}", idx + 1, one_line(line, 240)));
                if hits.len() >= max {
                    break;
                }
            }
        }
    }
    if hits.is_empty() {
        return Ok(ToolOutcome::text(format!("no matches for `{query}` in {scanned} text files")));
    }
    let out = format!("{} matches in {scanned} files\n{}", hits.len(), hits.join("\n"));
    let (out, _) = truncate_middle(&out, 40 * 1024);
    Ok(ToolOutcome::text(out))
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
    fn glob_matching_handles_wildcards() {
        assert!(glob_match("*.rs", "main.rs"));
        assert!(glob_match("src/*", "src/lib.rs"));
        assert!(!glob_match("*.rs", "main.ts"));
        assert!(glob_match("a?c", "abc"));
    }

    #[test]
    fn search_reports_paths_and_lines() {
        let dir = std::env::temp_dir().join(format!("weft-search-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(dir.join("a")).unwrap();
        fs::write(dir.join("a/one.txt"), "alpha\nneedle here\n").unwrap();
        fs::write(dir.join("a/two.txt"), "nothing\n").unwrap();
        let c = ctx(&dir);
        let hit = search_files(&c, &serde_json::json!({"query": "needle"})).unwrap();
        assert!(hit.output.contains("a/one.txt:2"));
        let none = search_files(&c, &serde_json::json!({"query": "absent"})).unwrap();
        assert!(none.output.contains("no matches"));
        fs::remove_dir_all(&dir).ok();
    }
}
