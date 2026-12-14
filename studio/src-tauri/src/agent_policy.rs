// Prompt construction and the small policy table that decides when a tool needs a human.
// Split from the loop so both can be read (and tested) without the async machinery.

use crate::models::{PermissionMode, Profile, Session};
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

How you act:
- You act only by calling a tool in the function-calling channel. Deciding to edit, then describing the edit instead of calling the tool, is a failure.
- Never ask the user to confirm a tool call. The application owns confirmation: in ask mode it shows an approval dialog for you, and the call simply returns once the user answers. A question in prose cannot be answered by that dialog.
- Never print a call as text: no JSON object, no Markdown code block, no <tool_call> tag, no pseudo-code such as write_file(...) in your reply. If you catch yourself writing one, stop and emit the real call instead.
- Never claim a file was written, a command ran or a test passed unless a tool result in this conversation says so.

How you work:
- Orient before acting: call project_context when you are new to a repository, then read the files you intend to change. Never guess file contents.
- Make surgical edits with edit_file. old_string must be copied exactly from a file you just read and must be unique; include surrounding lines when needed. Use write_file to create a new file.
- Prefer the smallest change that fixes the problem. Do not reformat unrelated code.
- Verify: run the project's build or tests with run_shell and report the real exit status.
- For multi-step work, publish the plan with todo_write and keep exactly one item in_progress.
- Everything is confined to the workspace.
- Answer in the user's language, terse and concrete. Cite paths and line numbers.";

pub const PURE_CHAT_SYSTEM: &str = "You are Weft Agent, a concise and helpful assistant in a pure chat session.

Operating rules:
- No workspace folder is bound, so you have no file, shell or project tools in this turn. Never claim to read, edit or run anything.
- Answer in the user's language, terse and concrete.
- If the request needs a repository, say exactly what you would need and ask the user to bind a folder in the workspace bar.";

/// Media generation writes a file and may cost money, so `ask` confirms it. Plan mode has
/// no media tool at all; `auto_edit` runs it and the audit row records the call.
pub fn needs_approval_media(mode: PermissionMode) -> bool {
    matches!(mode, PermissionMode::Ask)
}

/// `auto_edit` auto-applies file writes (snapshotted) but still asks for shell commands.
pub fn needs_approval(mode: PermissionMode, tool: &str) -> bool {
    match mode {
        PermissionMode::AutoEdit => tool == tools::RUN_SHELL,
        PermissionMode::Ask => true,
        PermissionMode::Plan => false,
    }
}

/// MCP tools carry their own risk metadata: a server that explicitly marks a tool
/// `readOnlyHint` never needs a human, everything else follows the mode.
pub fn needs_approval_mcp(mode: PermissionMode, read_only: bool) -> bool {
    if read_only {
        return false;
    }
    !matches!(mode, PermissionMode::Plan)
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
    system.push_str(mode_directive(session.permission_mode));
    // A session can start as pure chat and gain a folder later. Earlier turns then say
    // "I cannot read files", and the model loves to keep honouring that stale claim.
    system.push_str(
        "- A workspace is bound right now and every tool listed above is available in this \
         turn. If an earlier assistant message said files or commands were unavailable, that \
         statement is outdated: ignore it and use the tools.\n",
    );
    // The rule that stops "which file do you mean?" for a folder with one obvious paper.
    system.push_str(
        "- When the user refers to a file without giving a path (\"this paper\", \"这篇论文\", \
         \"the config\"), NEVER ask for the path. The live listing for this turn names the top-level \
         files, and list_dir finds anything deeper: locate the file yourself, call read_file \
         on it (PDFs are read natively by page), and analyse it in the same turn.\n",
    );
    system
}

/// The rule that stops the "shall I proceed?" loop. `ask` is the subtle one: the approval
/// dialog is the confirmation, so asking in prose double-asks and stalls the turn.
pub fn mode_directive(mode: PermissionMode) -> &'static str {
    match mode {
        PermissionMode::AutoEdit => {
            "- Current mode: auto-edit. Write and edit files immediately by calling write_file / \
             edit_file in this turn; the change is snapshotted and the user can revert it. Do \
             not ask for permission and do not show the content first. run_shell still asks, \
             so call it and let the dialog handle consent.\n"
        }
        PermissionMode::Ask => {
            "- Current mode: ask. Call the tool immediately: the application shows the user an \
             approval dialog with the exact diff or command, and your call resumes with the \
             answer. Do not ask \"may I proceed\" in prose, and do not paste a preview as a \
             substitute for the call.\n"
        }
        PermissionMode::Plan => {
            "- Current mode: plan. You cannot modify files or run shell commands in this turn. \
             Investigate with read-only tools and propose a concrete patch.\n"
        }
    }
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
    fn media_asks_only_in_ask_mode() {
        assert!(!needs_approval_media(PermissionMode::Plan));
        assert!(needs_approval_media(PermissionMode::Ask));
        assert!(!needs_approval_media(PermissionMode::AutoEdit));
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
    fn each_mode_gets_its_own_rule() {
        // auto-edit must not ask; ask must not substitute prose for the dialog.
        let auto = mode_directive(PermissionMode::AutoEdit);
        assert!(auto.contains("auto-edit") && auto.contains("Do not ask for permission"));
        let ask = mode_directive(PermissionMode::Ask);
        assert!(ask.contains("approval dialog") && ask.contains("Do not ask"));
        let plan = mode_directive(PermissionMode::Plan);
        assert!(plan.contains("plan") && plan.contains("read-only"));
    }

    #[test]
    fn the_system_prompt_forbids_textual_calls_and_asking() {
        let session = Session {
            id: "s".into(),
            title: "t".into(),
            profile_id: "p".into(),
            model: "m".into(),
            system_prompt: String::new(),
            params_json: "{}".into(),
            workspace_root: "/tmp/ws".into(),
            permission_mode: PermissionMode::AutoEdit,
            thinking_mode: "auto".into(),
            created_at: 0,
            updated_at: 0,
        };
        let profile = Profile {
            id: "p".into(),
            name: "n".into(),
            base_url: "http://127.0.0.1:8080".into(),
            api_key: "k".into(),
            is_active: true,
            kind: crate::models::ProfileKind::Weft,
            default_model: String::new(),
            created_at: 0,
            updated_at: 0,
        };
        let system = build_system(&session, &profile, 32768);
        assert!(system.contains("Never ask the user to confirm a tool call"));
        assert!(system.contains("no Markdown code block"));
        assert!(system.contains("auto-edit"));
        assert!(system.contains("workspace root: /tmp/ws"));
    }
}
