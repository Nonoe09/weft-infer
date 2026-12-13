// Prompt construction and the small policy table that decides when a tool needs a human.
// Split from the loop so both can be read (and tested) without the async machinery.

use crate::models::{PermissionMode, Profile, Session, ToolCall};
use crate::tools;

pub const DEFAULT_MAX_STEPS: usize = 16;

/// Session-local inference tuning, persisted in `sessions.params_json`.
#[derive(Debug, Clone, Copy, Default, serde::Deserialize)]
pub struct Tuning {
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
    pub max_steps: Option<usize>,
}

pub fn tuning(params_json: &str) -> Tuning {
    serde_json::from_str(params_json).unwrap_or_default()
}

pub const DEFAULT_SYSTEM: &str = "You are Weft Agent, an autonomous software engineer working inside the user's project workspace.

Operating rules:
- Orient before acting: call project_context when you are new to a repository, then read the files you intend to change. Never guess file contents.
- Make surgical edits with edit_file. old_string must be copied exactly from a file you just read and must be unique; include surrounding lines when needed.
- Prefer the smallest change that fixes the problem. Do not reformat unrelated code.
- Verify: run the project's build or tests with run_shell and report the real exit status. Never claim a test passed unless you ran it.
- For multi-step work, publish the plan with todo_write and keep exactly one item in_progress.
- Invoke tools through the function-calling channel. Never write <tool_call> tags, tool output or exit codes into your reply; only real tool results are facts.
- Everything is confined to the workspace. Read-only tools are free; edits and shell commands may require approval.
- Answer in the user's language, terse and concrete. Cite paths and line numbers.";

pub const PURE_CHAT_SYSTEM: &str = "You are Weft Agent, a concise and helpful assistant in a pure chat session.

Operating rules:
- No workspace folder is bound, so you have no file, shell or project tools in this turn. Never claim to read, edit or run anything.
- Answer in the user's language, terse and concrete.
- If the request needs a repository, say exactly what you would need and ask the user to bind a folder in the workspace bar.";

/// `auto_edit` auto-applies file writes (snapshotted) but still asks for shell commands.
pub fn needs_approval(mode: PermissionMode, tool: &str) -> bool {
    match mode {
        PermissionMode::AutoEdit => tool == tools::RUN_SHELL,
        PermissionMode::Ask => true,
        PermissionMode::Plan => false,
    }
}

/// `params_json.max_steps`, clamped so a bad value cannot spin forever.
pub fn max_steps(params_json: &str) -> usize {
    tuning(params_json)
        .max_steps
        .unwrap_or(DEFAULT_MAX_STEPS)
        .clamp(1, 64)
}

pub fn build_system(session: &Session, profile: &Profile, context_len: usize) -> String {
    let pure_chat = session.workspace_root.trim().is_empty();
    let mut system = if !session.system_prompt.trim().is_empty() {
        session.system_prompt.clone()
    } else if pure_chat {
        PURE_CHAT_SYSTEM.to_string()
    } else {
        DEFAULT_SYSTEM.to_string()
    };
    let workspace = if pure_chat { "none (pure chat)" } else { session.workspace_root.as_str() };
    system.push_str(&format!(
        "\n\nRuntime facts:\n- workspace root: {workspace}\n- permission mode: {} (plan = read-only, ask = approve writes, auto_edit = writes auto-applied)\n- endpoint: {}\n- model: {}\n- context window: {context_len} tokens\n",
        session.permission_mode.as_str(),
        profile.base_url,
        session.model,
    ));
    if pure_chat {
        system.push_str(
            "- File, shell and project tools are disabled because no folder is bound. Answer without them.\n",
        );
        return system;
    }
    if session.permission_mode == PermissionMode::Plan {
        system.push_str(
            "- You cannot modify files or run shell commands in this turn. Investigate and propose a concrete patch.\n",
        );
    }
    system
}

/// Some chat templates (Qwen2.5 among them) occasionally emit the *textual* tool protocol
/// `<tool_call>{"name":…,"arguments":{…}}</tool_call>` inside `content` instead of a
/// structured `tool_calls` delta. Rather than lose the turn, recover those calls, strip
/// the tags from the visible answer, and let the normal permission gate run.
pub fn salvage_tool_calls(content: &str) -> (String, Vec<ToolCall>) {
    use std::sync::OnceLock;
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        regex::Regex::new(r"(?s)<tool_call>\s*(\{.*?\})\s*</tool_call>").expect("valid salvage regex")
    });
    let mut calls: Vec<ToolCall> = Vec::new();
    for (index, captures) in re.captures_iter(content).enumerate() {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&captures[1]) else { continue };
        let name = value
            .get("name")
            .or_else(|| value.pointer("/function/name"))
            .and_then(serde_json::Value::as_str);
        let Some(name) = name else { continue };
        let arguments = value
            .get("arguments")
            .or_else(|| value.pointer("/function/arguments"))
            .map(|args| match args {
                serde_json::Value::String(text) => text.clone(),
                other => other.to_string(),
            })
            .unwrap_or_else(|| "{}".to_string());
        calls.push(ToolCall {
            id: format!("call_txt_{}", index + 1),
            name: name.to_string(),
            arguments,
        });
    }
    if calls.is_empty() {
        return (content.to_string(), calls);
    }
    // Keep only the prose before the first tag: anything after it is usually a fabricated
    // tool result, and the real result arrives as a `tool` message next.
    let first = re.find(content).map(|m| m.start()).unwrap_or(0);
    (content[..first].trim().to_string(), calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approval_matrix_matches_the_three_modes() {
        assert!(!needs_approval(PermissionMode::Plan, tools::EDIT_FILE));
        assert!(needs_approval(PermissionMode::Ask, tools::EDIT_FILE));
        assert!(needs_approval(PermissionMode::Ask, tools::RUN_SHELL));
        assert!(!needs_approval(PermissionMode::AutoEdit, tools::EDIT_FILE));
        assert!(needs_approval(PermissionMode::AutoEdit, tools::RUN_SHELL));
    }

    #[test]
    fn max_steps_is_bounded() {
        assert_eq!(max_steps("{}"), DEFAULT_MAX_STEPS);
        assert_eq!(max_steps(r#"{"max_steps": 4}"#), 4);
        assert_eq!(max_steps(r#"{"max_steps": 999}"#), 64);
    }

    #[test]
    fn tuning_reads_session_params() {
        let parsed = tuning(r#"{"temperature":1.25,"max_tokens":768,"max_steps":3}"#);
        assert_eq!(parsed.temperature, Some(1.25));
        assert_eq!(parsed.max_tokens, Some(768));
        assert_eq!(tuning("not json").temperature, None);
    }

    #[test]
    fn textual_tool_calls_are_recovered_and_stripped() {
        let text = "I will read it.\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\",\"start_line\":2}}\n</tool_call>\nThen fix.";
        let (clean, calls) = salvage_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments, r#"{"path":"a.rs","start_line":2}"#);
        assert!(!clean.contains("<tool_call>"));
        assert!(clean.contains("I will read it."));
    }

    #[test]
    fn string_arguments_and_openai_shape_are_supported() {
        let text = r#"<tool_call>{"function":{"name":"run_shell","arguments":"{\"command\":\"cargo test\"}"}}</tool_call>"#;
        let (_, calls) = salvage_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "run_shell");
        assert_eq!(calls[0].arguments, r#"{"command":"cargo test"}"#);
    }

    #[test]
    fn plain_content_is_left_alone() {
        let (clean, calls) = salvage_tool_calls("no tools here");
        assert!(calls.is_empty());
        assert_eq!(clean, "no tools here");
    }
}
