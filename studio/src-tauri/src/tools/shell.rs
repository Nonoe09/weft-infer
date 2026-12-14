// run_shell tool: workspace-bound cwd, hard timeout, truncated output.

use std::time::Duration;

use serde_json::Value;

use super::{ToolCtx, ToolOutcome, ToolResult};
use crate::sandbox::run_shell as exec;

pub async fn run_shell(ctx: &ToolCtx, args: &Value) -> ToolResult {
    let command = args
        .get("command")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing string argument `command`".to_string())?;
    let timeout = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(30)
        .clamp(1, 300);
    let outcome = exec(
        &ctx.workspace,
        command,
        Duration::from_secs(timeout),
        ctx.abort.clone(),
    )
    .await
    .map_err(|e| e.to_string())?;

    let mut out = format!("$ {command}\n");
    if outcome.timed_out {
        out.push_str(&format!("[timed out after {timeout}s; process tree killed]\n"));
    }
    if outcome.aborted {
        out.push_str("[aborted by user; process tree killed]\n");
    }
    out.push_str(&format!(
        "exit {} · {} ms{}\n",
        outcome.exit_code,
        outcome.duration_ms,
        if outcome.truncated { " · output truncated" } else { "" }
    ));
    if !outcome.stdout.trim().is_empty() {
        out.push_str("--- stdout ---\n");
        out.push_str(&outcome.stdout);
        if !outcome.stdout.ends_with('\n') {
            out.push('\n');
        }
    }
    if !outcome.stderr.trim().is_empty() {
        out.push_str("--- stderr ---\n");
        out.push_str(&outcome.stderr);
        if !outcome.stderr.ends_with('\n') {
            out.push('\n');
        }
    }
    Ok(ToolOutcome {
        summary: format!("`{command}` exited {}", outcome.exit_code),
        output: out,
        diff: None,
        media: None,
    })
}
