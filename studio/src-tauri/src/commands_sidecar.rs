// Local engine commands: the platform-gated manager once again, plus the original
// sidecar_* aliases kept for existing UI callers.

use tauri::{AppHandle, Manager, State};

use crate::commands::AppState;
use crate::local_engine;
use crate::sidecar::SidecarStatus;

#[tauri::command]
pub fn sidecar_status(state: State<'_, AppState>) -> SidecarStatus {
    state.sidecar.status()
}

#[tauri::command]
pub fn local_engine_status(state: State<'_, AppState>) -> SidecarStatus {
    state.sidecar.status()
}

#[tauri::command]
pub async fn sidecar_start(
    app: AppHandle,
    state: State<'_, AppState>,
    binary_path: Option<String>,
    models_dir: Option<String>,
    port: Option<u16>,
) -> Result<SidecarStatus, String> {
    local_engine::start_engine(&app, &state, binary_path, models_dir, port).await
}

#[tauri::command]
pub async fn start_local_engine(
    app: AppHandle,
    state: State<'_, AppState>,
    binary_path: Option<String>,
    models_dir: Option<String>,
    port: Option<u16>,
) -> Result<SidecarStatus, String> {
    local_engine::start_engine(&app, &state, binary_path, models_dir, port).await
}

#[tauri::command]
pub async fn sidecar_stop(app: AppHandle, state: State<'_, AppState>) -> Result<SidecarStatus, String> {
    let _ = state.sidecar.stop().await;
    crate::tray::refresh(&app);
    Ok(state.sidecar.status())
}

#[tauri::command]
pub async fn stop_local_engine(app: AppHandle, state: State<'_, AppState>) -> Result<SidecarStatus, String> {
    let _ = state.sidecar.stop().await;
    crate::tray::refresh(&app);
    Ok(state.sidecar.status())
}

/// Tray entry point: toggle without the webview.
pub async fn toggle_engine(app: &AppHandle) -> Result<(), String> {
    let state = app.state::<AppState>();
    if state.sidecar.is_running() {
        let _ = state.sidecar.stop().await;
    } else {
        local_engine::start_engine(app, &state, None, None, None).await?;
    }
    crate::tray::refresh(app);
    Ok(())
}

/// Exit hook: gracefully stop the engine Studio owns; an adopted external server stays up.
pub fn shutdown(state: &AppState) {
    let sidecar = state.sidecar.clone();
    let _ = tauri::async_runtime::block_on(async move { sidecar.stop().await });
}

/// Rows the profile switcher can show: the local engine status plus the profile it owns.
pub fn sidecar_row(app: &AppHandle) -> serde_json::Value {
    let status = app.state::<AppState>().sidecar.status();
    serde_json::json!({
        "running": status.running,
        "starting": status.starting,
        "managed": status.managed,
        "external": status.external,
        "sidecar_available": status.sidecar_available,
        "platform": status.platform,
        "port": status.port,
        "pid": status.pid,
        "profile_id": status.profile_id,
        "log": status.log,
    })
}
