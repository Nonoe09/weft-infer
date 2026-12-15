// Markdown export for a session: clean headings, verbatim Markdown bodies (code blocks,
// LaTeX math and tables stay untouched) and a filename sanitised from the session title.

use std::path::PathBuf;

use tauri::{AppHandle, Manager, State};

use super::commands::AppState;

fn sanitize_filename(title: &str) -> String {
    let mut out = String::new();
    for ch in title.trim().chars() {
        if ch.is_alphanumeric() || matches!(ch, '-' | '_') || !ch.is_ascii() {
            out.push(ch);
        } else if ch.is_whitespace() {
            out.push('-');
        } else {
            out.push('_');
        }
    }
    let cleaned: String = out
        .trim_matches(|ch| ch == '-' || ch == '_' || ch == '.')
        .chars()
        .take(64)
        .collect();
    let cleaned = cleaned.trim().trim_matches(|ch| ch == '-' || ch == '_').to_string();
    if cleaned.is_empty() {
        "weft-session".to_string()
    } else {
        cleaned
    }
}

fn render_markdown(title: &str, rows: &[crate::models::Message]) -> String {
    let shown = if crate::title::is_default_title(title) {
        "Weft Loom session"
    } else {
        title.trim()
    };
    let mut out = format!("# {shown}\n");
    for row in rows {
        let content = row.content.trim();
        if content.is_empty() {
            continue;
        }
        match row.role.as_str() {
            "user" => {
                out.push_str("\n---\n\n## User\n\n");
                out.push_str(content);
                out.push('\n');
                if !row.attachments.is_empty() {
                    out.push_str("\nAttachments:\n");
                    for item in &row.attachments {
                        out.push_str(&format!("- {}\n", item.name));
                    }
                }
            }
            "assistant" => {
                out.push_str("\n## Assistant\n\n");
                out.push_str(content);
                out.push('\n');
            }
            _ => {}
        }
    }
    out
}

/// Export the active transcript. Without `path` it writes to the OS Downloads directory
/// using the sanitised session title; QA can pass an explicit scratch path.
#[tauri::command]
pub fn session_export_markdown(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
    path: Option<String>,
) -> Result<String, String> {
    let session = crate::db::sessions::get(&state.db, &session_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("session {session_id} not found"))?;
    let rows = crate::db::messages::list(&state.db, &session_id).map_err(|e| e.to_string())?;
    let body = render_markdown(&session.title, &rows);
    let target: PathBuf = match path.filter(|value| !value.trim().is_empty()) {
        Some(value) => PathBuf::from(value),
        None => {
            let dir = app
                .path()
                .download_dir()
                .unwrap_or_else(|_| std::env::temp_dir());
            dir.join(format!("{}.md", sanitize_filename(&session.title)))
        }
    };
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(&target, body).map_err(|e| format!("{}: {e}", target.display()))?;
    Ok(target.to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filename_is_sanitized_against_traversal() {
        assert_eq!(sanitize_filename("../a/b: c*d?"), "a_b_-c_d");
        assert_eq!(sanitize_filename("  "), "weft-session");
        assert!(!sanitize_filename("../../etc/passwd").contains('/'));
    }

    #[test]
    fn render_keeps_markdown_blocks_verbatim() {
        let rows = vec![
            crate::models::Message {
                id: "m1".into(), session_id: "s".into(), turn_id: "t".into(), seq: 1,
                role: "user".into(), content: "show a table and formula".into(),
                reasoning_content: String::new(), tool_calls: Vec::new(), tool_call_id: String::new(),
                stats_json: "{}".into(), attachments: Vec::new(), created_at: 0,
            },
            crate::models::Message {
                id: "m2".into(), session_id: "s".into(), turn_id: "t".into(), seq: 2,
                role: "assistant".into(),
                content: "| a | b |\n|---|---|\n| 1 | 2 |\n\n```rust\nfn main() {}\n```\n\n$$x^2$$".into(),
                reasoning_content: String::new(), tool_calls: Vec::new(), tool_call_id: String::new(),
                stats_json: "{}".into(), attachments: Vec::new(), created_at: 0,
            },
        ];
        let md = render_markdown("Title", &rows);
        assert!(md.starts_with("# Title"));
        assert!(md.contains("| a | b |"));
        assert!(md.contains("```rust"));
        assert!(md.contains("$$x^2$$"));
    }
}
