// Tool batch execution inside a turn: cancellation-aware execution plus the tool loop
// circuit breaker. Kept out of `agent.rs` so the main loop stays under the line budget.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::Value;

use crate::agent::Agent;
use crate::agent_breaker::{call_signature, ToolLoopBreaker, BREAKER_NOTICE};
use crate::agent_sink::TurnReport;
use crate::cancel::CancelSignal;
use crate::db::messages;
use crate::models::{PermissionMode, TodoItem, ToolCall};
use crate::tools::ToolCtx;

pub(crate) fn cancelled(steps: usize, compressed: bool) -> TurnReport {
    TurnReport { status: "cancelled", steps, compressed, error: String::new() }
}

fn tool_succeeded(agent: &Agent, session_id: &str, call_id: &str) -> bool {
    let rows = messages::list(&agent.db, session_id).unwrap_or_default();
    rows.iter()
        .rev()
        .find(|row| row.role == "tool" && row.tool_call_id == call_id)
        .and_then(|row| serde_json::from_str::<Value>(&row.stats_json).ok())
        .and_then(|value| value.get("status").and_then(Value::as_str).map(|s| s == "ok"))
        .unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_tools(
    agent: &Agent,
    ctx: Option<&ToolCtx>,
    calls: Vec<ToolCall>,
    mode: PermissionMode,
    session_id: &str,
    turn_id: &str,
    cancel: &CancelSignal,
    abort: &Arc<AtomicBool>,
    breaker: &mut ToolLoopBreaker,
    todos: &Arc<Mutex<Vec<TodoItem>>>,
    breaker_note: &mut String,
) -> bool {
    for call in calls {
        if cancel.is_cancelled() {
            return false;
        }
        if breaker.is_tripped() {
            agent
                .finish_call(
                    session_id,
                    turn_id,
                    &call,
                    "error",
                    "breaker",
                    format!("{BREAKER_NOTICE} This call was not executed."),
                    None,
                    Instant::now(),
                )
                .await;
            continue;
        }
        let signature = call_signature(&call);
        if breaker.on_call(&signature) {
            if breaker_note.is_empty() {
                *breaker_note = BREAKER_NOTICE.to_string();
            }
            agent
                .finish_call(
                    session_id,
                    turn_id,
                    &call,
                    "error",
                    "breaker",
                    format!("{BREAKER_NOTICE} This repeated call was not executed."),
                    None,
                    Instant::now(),
                )
                .await;
            continue;
        }
        let completed = tokio::select! {
            biased;
            _ = cancel.cancelled() => false,
            _ = agent.execute_call(ctx, &call, mode, session_id, turn_id, abort) => true,
        };
        if !completed {
            return false;
        }
        let ok = tool_succeeded(agent, session_id, &call.id);
        if breaker.on_result(ok) && breaker_note.is_empty() {
            *breaker_note = BREAKER_NOTICE.to_string();
        }
        agent.sync_todos(session_id, todos);
    }
    true
}
