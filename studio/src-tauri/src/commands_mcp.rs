// MCP server management plus the tool catalog: nothing here touches the workspace, so it
// lives outside the session commands.

use tauri::State;

use crate::commands::AppState;
use crate::mcp::McpManager;
use crate::models::{McpServerInput, McpServerView, McpTestReport};

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Exit hook: stop every MCP child process before the process disappears.
pub fn shutdown(state: &AppState) {
    let mcp = state.mcp.clone();
    let _ = tauri::async_runtime::block_on(async move { mcp.shutdown().await });
}

// ------------------------------------------------------------------ mcp

#[tauri::command]
pub fn mcp_list(state: State<'_, AppState>) -> Result<Vec<McpServerView>, String> {
    let servers = crate::db::mcp::list(&state.db).map_err(err)?;
    Ok(servers.into_iter().map(McpServerView::from).collect())
}

#[tauri::command]
pub async fn mcp_save(
    state: State<'_, AppState>,
    input: McpServerInput,
) -> Result<McpServerView, String> {
    if input.name.trim().is_empty() {
        return Err("an MCP server needs a name".into());
    }
    if input.transport != "stdio" && input.transport != "http" {
        return Err("transport must be 'stdio' or 'http'".into());
    }
    let saved = crate::db::mcp::upsert(&state.db, &input).map_err(err)?;
    // A changed config must not keep the old process or session alive.
    state.mcp.invalidate(Some(&saved.id)).await;
    Ok(saved.into())
}

#[tauri::command]
pub async fn mcp_delete(state: State<'_, AppState>, id: String) -> Result<(), String> {
    state.mcp.invalidate(Some(&id)).await;
    crate::db::mcp::delete(&state.db, &id).map_err(err)
}

#[tauri::command]
pub async fn mcp_test(state: State<'_, AppState>, id: String) -> Result<McpTestReport, String> {
    Ok(McpManager::test(&state.db, &id).await)
}

/// Tool names the next turn would advertise for a permission mode. The workspace bar
/// shows the count so "0 tools" versus "8 tools" is visible before the first message.
#[tauri::command]
pub fn tool_catalog(mode: String) -> Vec<String> {
    crate::tools::names(crate::models::PermissionMode::parse(&mode))
}
