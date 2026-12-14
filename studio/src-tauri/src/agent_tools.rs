// Tool execution inside a turn: permission gate, preview, snapshot-backed run, event and
// audit. Kept separate from the loop so the loop stays readable.
//
// MCP tools take a parallel path: they need no workspace (so pure chat can call them) and
// their risk comes from the server's `readOnlyHint`, not from a local tool name.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Value};

use crate::agent::Agent;
use crate::agent_policy::needs_approval;
use crate::approval::Decision;
use crate::context;
use crate::db::{audit, messages, sessions};
use crate::models::{ApprovalRequest, PermissionMode, ToolCall};
use crate::tools::{self, ToolCtx};
use crate::util::new_id;

/// Some chat templates send `arguments` as a bare string ("cargo test", "calc.py") or as a
/// JSON string. Normalise that into the object the tool schema expects, instead of failing
/// with a confusing "missing argument".
fn parse_args(name: &str, raw: &str) -> Value {
    let value = serde_json::from_str::<Value>(raw).unwrap_or(Value::Null);
    match value {
        Value::Object(_) => value,
        Value::String(text) => fallback_args(name, &text),
        _ => fallback_args(name, raw),
    }
}

fn fallback_args(name: &str, text: &str) -> Value {
    let text = text.trim();
    match name {
        tools::RUN_SHELL => json!({ "command": text }),
        tools::SEARCH_FILES => json!({ "query": text }),
        tools::EDIT_FILE | tools::WRITE_FILE | tools::READ_FILE | tools::LIST_DIR => {
            json!({ "path": text })
        }
        tools::LOAD_SKILL => json!({ "name": text }),
        _ => json!({}),
    }
}

impl Agent {
    pub(crate) async fn execute_call(
        &self,
        ctx: Option<&ToolCtx>,
        call: &ToolCall,
        mode: PermissionMode,
        session_id: &str,
        turn_id: &str,
        abort: &Arc<AtomicBool>,
    ) {
        let started = Instant::now();
        let args = parse_args(&call.name, &call.arguments);
        let summary = tools::args_summary(&call.name, &args);

        // A turn can outlive its session (the user deleted it). Never act on behalf of a
        // session row that no longer exists, for local or MCP tools alike.
        match sessions::get(&self.db, session_id) {
            Ok(Some(_)) => {}
            _ => {
                self.finish_call(
                    session_id,
                    turn_id,
                    call,
                    "error",
                    "refused",
                    "the session no longer exists; refusing to run the tool".to_string(),
                    None,
                    started,
                )
                .await;
                return;
            }
        }

        if call.name.starts_with("mcp__") {
            self.execute_mcp(call, &args, mode, session_id, turn_id, started, summary, abort)
                .await;
            return;
        }

        // Media tools are independent of the workspace: a pure-chat session can generate a
        // picture, and the job engine owns its own output sandbox.
        if crate::media::is_tool(&call.name) {
            self.execute_media(call, &args, mode, session_id, turn_id, started).await;
            return;
        }

        // Skills are read-only prompt material and work without a folder, in every mode.
        if call.name == tools::LOAD_SKILL {
            self.execute_load_skill(call, &args, session_id, turn_id, started).await;
            return;
        }

        // Pure chat has no workspace: refuse a model-emitted local call instead of
        // inventing one. MCP calls were handled above and do not need a folder.
        let Some(ctx) = ctx else {
            let message = format!(
                "no folder is bound, so `{}` cannot run. File and shell tools are disabled in this chat; answer without tools or bind a folder in the workspace bar.",
                call.name
            );
            self.finish_call(
                session_id,
                turn_id,
                call,
                "error",
                "no-workspace",
                message,
                None,
                started,
            )
            .await;
            return;
        };

        if !tools::is_known(&call.name) {
            self.finish_call(
                session_id,
                turn_id,
                call,
                "error",
                "refused",
                format!("unknown tool `{}`", call.name),
                None,
                started,
            )
            .await;
            return;
        }
        if mode == PermissionMode::Plan && tools::is_mutating(&call.name) {
            self.finish_call(
                session_id,
                turn_id,
                call,
                "rejected",
                "plan",
                format!("{} is not available in plan mode; propose the change instead", call.name),
                None,
                started,
            )
            .await;
            return;
        }

        let mut decision = "auto";
        if tools::is_mutating(&call.name) && needs_approval(mode, &call.name) {
            let command = args.get("command").and_then(Value::as_str).unwrap_or("").to_string();
            let trusted = call.name == tools::RUN_SHELL && self.runtime.is_trusted(session_id, &command);
            if trusted {
                decision = "trusted";
            } else {
                // Show the exact patch before asking; a broken anchor never reaches the dialog.
                let preview = tools::edit::preview(ctx, &call.name, &args);
                let diff = match preview {
                    Ok(diff) => diff,
                    Err(e) => {
                        self.finish_call(session_id, turn_id, call, "error", "refused", e, None, started)
                            .await;
                        return;
                    }
                };
                let request = ApprovalRequest {
                    id: new_id("appr"),
                    session_id: session_id.to_string(),
                    turn_id: turn_id.to_string(),
                    tool_name: call.name.clone(),
                    path: diff.as_ref().map(|d| d.path.clone()).unwrap_or_default(),
                    command: command.clone(),
                    args_summary: summary.clone(),
                    diff: diff.as_ref().map(|d| d.diff.clone()).unwrap_or_default(),
                    added: diff.as_ref().map(|d| d.added).unwrap_or(0),
                    removed: diff.as_ref().map(|d| d.removed).unwrap_or(0),
                    trustable: call.name == tools::RUN_SHELL
                        && crate::runtime::command_is_trustable(&command),
                };
                match self.approvals.ask(request, abort.clone(), |req| self.announce(req)).await {
                    Decision::Approved { trust_prefix } => {
                        if let Some(prefix) = trust_prefix {
                            self.runtime.trust_prefix(session_id, &prefix);
                        }
                        decision = "approved";
                    }
                    Decision::Rejected => {
                        self.finish_call(
                            session_id,
                            turn_id,
                            call,
                            "rejected",
                            "rejected",
                            "the user rejected this call; do not retry it unchanged".to_string(),
                            None,
                            started,
                        )
                        .await;
                        return;
                    }
                }
            }
        }

        let result = tools::execute(ctx, &call.name, &args).await;
        let duration = started.elapsed().as_millis() as u64;
        match result {
            Ok(outcome) => {
                let (capped, truncated) = context::cap_tool_output(&outcome.output);
                let text = if truncated {
                    format!("{capped}\n[output truncated to fit the context budget]")
                } else {
                    capped
                };
                let diff = outcome.diff.as_ref().map(|d| {
                    json!({ "path": d.path, "diff": d.diff, "added": d.added, "removed": d.removed })
                });
                self.record(
                    session_id,
                    turn_id,
                    call,
                    &args,
                    decision,
                    &outcome.summary,
                    duration,
                    &text,
                    diff,
                    outcome.media,
                    "ok",
                );
            }
            Err(e) => {
                self.record(
                    session_id,
                    turn_id,
                    call,
                    &args,
                    decision,
                    &e,
                    duration,
                    &format!("[tool error] {e}"),
                    None,
                    None,
                    "error",
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        session_id: &str,
        turn_id: &str,
        call: &ToolCall,
        args: &Value,
        decision: &str,
        summary: &str,
        duration: u64,
        output: &str,
        diff: Option<Value>,
        media: Option<Value>,
        status: &str,
    ) {
        let args_summary = tools::args_summary(&call.name, args);
        let stats = json!({
            "decision": decision,
            "duration_ms": duration,
            "name": call.name,
            "args_summary": args_summary,
            "status": status,
        });
        let inserted = messages::insert(
            &self.db,
            session_id,
            turn_id,
            "tool",
            output,
            "",
            &[],
            &call.id,
            &stats.to_string(),
        );
        let args_text = args.to_string();
        let mut cut = args_text.len().min(8_000);
        while cut > 0 && !args_text.is_char_boundary(cut) {
            cut -= 1;
        }
        let audited = audit::record(
            &self.db,
            session_id,
            turn_id,
            &call.name,
            &args_text[..cut],
            decision,
            summary,
            duration,
        );
        let mut final_status = status.to_string();
        let mut final_output = output.to_string();
        if inserted.is_err() || audited.is_err() {
            final_status = "error".to_string();
            final_output.push_str("\n[warning] this tool result could not be recorded (was the session deleted?)");
        }
        self.emit(json!({
            "type": "tool",
            "session_id": session_id,
            "turn_id": turn_id,
            "tool": {
                "id": call.id,
                "name": call.name,
                "args_summary": args_summary,
                "status": final_status,
                "decision": decision,
                "output": final_output,
                "diff": diff,
                "media": media,
                "duration_ms": duration,
            }
        }));
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn finish_call(
        &self,
        session_id: &str,
        turn_id: &str,
        call: &ToolCall,
        status: &str,
        decision: &str,
        message: String,
        diff: Option<Value>,
        started: Instant,
    ) {
        let duration = started.elapsed().as_millis() as u64;
        self.record(
            session_id,
            turn_id,
            call,
            &json!({}),
            decision,
            &message,
            duration,
            &message,
            diff,
            None,
            status,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_or_json_string_arguments_are_normalised() {
        assert_eq!(parse_args("run_shell", "cargo test"), json!({"command": "cargo test"}));
        assert_eq!(parse_args("run_shell", "\"cargo test\""), json!({"command": "cargo test"}));
        assert_eq!(parse_args("read_file", "src/a.rs"), json!({"path": "src/a.rs"}));
        let explicit = parse_args("edit_file", r#"{"path":"a","old_string":"x","new_string":"y"}"#);
        assert_eq!(explicit["path"], "a");
        assert_eq!(explicit["old_string"], "x");
    }

    #[test]
    fn unknown_bare_strings_do_not_panic() {
        assert_eq!(parse_args("todo_write", "nonsense"), json!({}));
    }
}
