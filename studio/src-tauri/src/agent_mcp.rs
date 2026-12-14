// The MCP branch of a turn: risk comes from the server's own `readOnlyHint`, not from the
// tool's name, and the approval card names the server so the user knows who acts.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;

use crate::agent::Agent;
use crate::agent_policy::needs_approval_mcp;
use crate::approval::Decision;
use crate::context;
use crate::models::{ApprovalRequest, PermissionMode, ToolCall};
use crate::util::new_id;

impl Agent {
    /// An MCP call: risk comes from the server's own `readOnlyHint`, and the approval card
    /// names the server so the user knows who is about to act.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn execute_mcp(
        &self,
        call: &ToolCall,
        args: &Value,
        mode: PermissionMode,
        session_id: &str,
        turn_id: &str,
        started: Instant,
        summary: String,
        abort: &Arc<AtomicBool>,
    ) {
        let Some(meta) = self.mcp.meta(&call.name) else {
            self.finish_call(
                session_id,
                turn_id,
                call,
                "error",
                "refused",
                format!("`{}` is not an available MCP tool", call.name),
                None,
                started,
            )
            .await;
            return;
        };
        if mode == PermissionMode::Plan && !meta.read_only {
            self.finish_call(
                session_id,
                turn_id,
                call,
                "rejected",
                "plan",
                format!("{} is not read-only; plan mode forbids it", call.name),
                None,
                started,
            )
            .await;
            return;
        }

        let mut decision = "auto";
        if needs_approval_mcp(mode, meta.read_only) {
            let pretty = serde_json::to_string_pretty(args).unwrap_or_else(|_| "{}".into());
            let request = ApprovalRequest {
                id: new_id("appr"),
                session_id: session_id.to_string(),
                turn_id: turn_id.to_string(),
                tool_name: format!("[MCP: {}] {}", meta.server_name, meta.tool),
                path: String::new(),
                command: String::new(),
                args_summary: pretty,
                diff: String::new(),
                added: 0,
                removed: 0,
                trustable: false,
            };
            match self.approvals.ask(request, abort.clone(), |req| self.announce(req)).await {
                Decision::Approved { .. } => decision = "approved",
                Decision::Rejected => {
                    self.finish_call(
                        session_id,
                        turn_id,
                        call,
                        "rejected",
                        "rejected",
                        format!(
                            "the user rejected this MCP call to '{}'; do not retry it unchanged",
                            meta.server_name
                        ),
                        None,
                        started,
                    )
                    .await;
                    return;
                }
            }
        }

        match self.mcp.call(&self.db, &call.name, args).await {
            Ok(text) => {
                let (capped, truncated) = context::cap_tool_output(&text);
                let body = if truncated {
                    format!("{capped}\n[output truncated to fit the context budget]")
                } else {
                    capped
                };
                self.record(
                    session_id,
                    turn_id,
                    call,
                    args,
                    decision,
                    &summary,
                    started.elapsed().as_millis() as u64,
                    &body,
                    None,
                    None,
                    "ok",
                );
            }
            Err(e) => {
                self.record(
                    session_id,
                    turn_id,
                    call,
                    args,
                    decision,
                    &e,
                    started.elapsed().as_millis() as u64,
                    &format!("[mcp error] {e}"),
                    None,
                    None,
                    "error",
                );
            }
        }
    }
}
