// The engineering toolbelt offered to the model. Read-only tools are always visible;
// mutating tools are listed for `ask` and `auto_edit`, and are absent in `plan` mode so
// the model is never even tempted to write.

use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use crate::db::Db;
use crate::models::{DiffPayload, PermissionMode, TodoItem};
use crate::sandbox::Workspace;

pub mod edit;
pub mod fs_tools;
pub mod project;
pub mod revert;
pub mod search;
pub mod shell;

pub const PROJECT_CONTEXT: &str = "project_context";
pub const LIST_DIR: &str = "list_dir";
pub const READ_FILE: &str = "read_file";
pub const SEARCH_FILES: &str = "search_files";
pub const EDIT_FILE: &str = "edit_file";
pub const WRITE_FILE: &str = "write_file";
pub const RUN_SHELL: &str = "run_shell";
pub const TODO_WRITE: &str = "todo_write";
pub const LOAD_SKILL: &str = "load_skill";

pub struct ToolCtx {
    pub workspace: Workspace,
    pub mode: PermissionMode,
    pub session_id: String,
    pub turn_id: String,
    pub todos: Arc<Mutex<Vec<TodoItem>>>,
    pub db: Arc<Db>,
    /// Set by agent_abort: long-running shell commands poll it and kill their tree.
    pub abort: Arc<std::sync::atomic::AtomicBool>,
}

#[derive(Default, Debug)]
pub struct ToolOutcome {
    pub output: String,
    pub diff: Option<DiffPayload>,
    /// Set only by the media tools: the artefact the chat renders natively.
    pub media: Option<serde_json::Value>,
    pub summary: String,
}

impl ToolOutcome {
    pub fn text(output: impl Into<String>) -> Self {
        let output = output.into();
        Self {
            summary: output.lines().next().unwrap_or_default().to_string(),
            output,
            diff: None,
            media: None,
        }
    }
}

pub type ToolResult = Result<ToolOutcome, String>;

pub fn is_mutating(name: &str) -> bool {
    matches!(name, EDIT_FILE | WRITE_FILE | RUN_SHELL)
}

pub fn is_known(name: &str) -> bool {
    matches!(
        name,
        PROJECT_CONTEXT | LIST_DIR | READ_FILE | SEARCH_FILES | EDIT_FILE | WRITE_FILE | RUN_SHELL
            | TODO_WRITE | LOAD_SKILL
    )
}

fn spec(name: &str, description: &str, parameters: Value) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters
        }
    })
}

/// Names of the tools `specs` would offer for this mode. The salvage stage promotes a
/// textual call only when its name appears here, so a stray JSON object in a code answer
/// can never become a tool call.
pub fn names(mode: PermissionMode) -> Vec<String> {
    specs(mode)
        .iter()
        .filter_map(|spec| spec.pointer("/function/name").and_then(Value::as_str))
        .map(str::to_string)
        .collect()
}

pub fn specs(mode: PermissionMode) -> Vec<Value> {
    let mut out = vec![
        spec(
            PROJECT_CONTEXT,
            "Read-only snapshot of the workspace: detected build system and languages, git branch and short status, and the head of AGENTS.md/CLAUDE.md/README.md. Call it when you need orientation.",
            json!({ "type": "object", "properties": {} }),
        ),
        spec(
            LIST_DIR,
            "List a directory tree with file sizes. Noise directories (.git, node_modules, target, build) are filtered.",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Directory relative to the workspace root. Default: ." },
                    "depth": { "type": "integer", "description": "Recursion depth, 1-3. Default: 2" }
                }
            }),
        ),
        spec(
            READ_FILE,
            "Read a text file with line numbers, or a PDF by page (native extraction, no external tools). Large files are truncated at 48 KB.",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "start_page": { "type": "integer", "description": "PDF only: 1-based first page" },
                    "end_page": { "type": "integer", "description": "PDF only: 1-based last page" },
                    "start_line": { "type": "integer", "description": "1-based inclusive" },
                    "end_line": { "type": "integer", "description": "1-based inclusive" }
                },
                "required": ["path"]
            }),
        ),
        spec(
            SEARCH_FILES,
            "Search text across the workspace and return path:line hits.",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "regex": { "type": "boolean", "description": "Treat query as a regular expression" },
                    "glob": { "type": "string", "description": "Optional path filter such as *.cpp or src/*" },
                    "max_results": { "type": "integer", "description": "Default 120, max 400" }
                },
                "required": ["query"]
            }),
        ),
        spec(
            TODO_WRITE,
            "Publish the current multi-step plan to the user's task board. Send the full list every time; status is pending, in_progress or completed.",
            json!({
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": { "type": "string" },
                                "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] }
                            },
                            "required": ["content", "status"]
                        }
                    }
                },
                "required": ["todos"]
            }),
        ),
        crate::skills::tool_spec(),
    ];

    if mode.allows_writes() {
        out.push(spec(
            EDIT_FILE,
            "Surgical text replacement. `old_string` must match exactly once (or set replace_all). A unified diff is shown to the user and a snapshot is kept for revert.",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "old_string": { "type": "string" },
                    "new_string": { "type": "string" },
                    "replace_all": { "type": "boolean" }
                },
                "required": ["path", "old_string", "new_string"]
            }),
        ));
        out.push(spec(
            WRITE_FILE,
            "Create a file, or overwrite it entirely. Prefer edit_file for existing files. A snapshot is kept for revert.",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                },
                "required": ["path", "content"]
            }),
        ));
    }
    if mode.allows_writes() {
        out.push(spec(
            RUN_SHELL,
            "Run a build, test or git command inside the workspace. Returns exit code plus stdout/stderr. Needs approval in ask and auto_edit modes.",
            json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "timeout_secs": { "type": "integer", "description": "Default 30, max 300" }
                },
                "required": ["command"]
            }),
        ));
    }
    out
}

pub async fn execute(ctx: &ToolCtx, name: &str, args: &Value) -> ToolResult {
    if !ctx.mode.allows_writes() && matches!(name, EDIT_FILE | WRITE_FILE | RUN_SHELL) {
        return Err(format!("{name} is disabled: this session is in plan (read-only) mode"));
    }
    match name {
        PROJECT_CONTEXT => project::project_context(ctx).await,
        LIST_DIR => fs_tools::list_dir(ctx, args),
        READ_FILE => fs_tools::read_file(ctx, args),
        SEARCH_FILES => search::search_files(ctx, args),
        TODO_WRITE => fs_tools::todo_write(ctx, args),
        LOAD_SKILL => Err("load_skill is resolved by the agent loop".into()),
        EDIT_FILE => edit::edit_file(ctx, args),
        WRITE_FILE => edit::write_file(ctx, args),
        RUN_SHELL => shell::run_shell(ctx, args).await,
        other => Err(format!("unknown tool: {other}")),
    }
}

pub fn args_summary(name: &str, args: &Value) -> String {
    let path = args.get("path").and_then(Value::as_str).unwrap_or("");
    match name {
        EDIT_FILE | WRITE_FILE => path.to_string(),
        RUN_SHELL => args.get("command").and_then(Value::as_str).unwrap_or("").to_string(),
        READ_FILE => {
            let start = args.get("start_line").and_then(Value::as_i64);
            let end = args.get("end_line").and_then(Value::as_i64);
            match (start, end) {
                (Some(s), Some(e)) => format!("{path}:{s}-{e}"),
                _ => path.to_string(),
            }
        }
        SEARCH_FILES => args.get("query").and_then(Value::as_str).unwrap_or("").to_string(),
        LOAD_SKILL => args.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
        LIST_DIR => {
            if path.is_empty() { ".".to_string() } else { path.to_string() }
        }
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_mode_hides_every_write_tool() {
        let names: Vec<String> = specs(PermissionMode::Plan)
            .iter()
            .filter_map(|s| s["function"]["name"].as_str().map(str::to_string))
            .collect();
        assert!(names.contains(&"read_file".to_string()));
        for hidden in ["edit_file", "write_file", "run_shell"] {
            assert!(!names.contains(&hidden.to_string()), "{hidden} must not be offered");
        }
    }

    #[test]
    fn ask_mode_offers_the_full_set() {
        let names: Vec<String> = specs(PermissionMode::Ask)
            .iter()
            .filter_map(|s| s["function"]["name"].as_str().map(str::to_string))
            .collect();
        assert_eq!(names.len(), 9);
    }
}
