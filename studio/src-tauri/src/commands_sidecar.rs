// Local engine commands: start/stop the sidecar and keep one "Local Engine" profile pointed
// at it so switching between the workstation and this machine is a single click.

use std::path::PathBuf;

use tauri::{AppHandle, Manager, State};

use crate::commands::AppState;
use crate::db::{profiles, settings};
use crate::models::{ProfileInput, ProfileKind};
use crate::sidecar::{self, SidecarStatus};
use crate::util::new_id;

#[tauri::command]
pub fn sidecar_status(state: State<'_, AppState>) -> SidecarStatus {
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
    let status = start_engine(&app, &state, binary_path, models_dir, port).await?;
    Ok(status)
}

#[tauri::command]
pub async fn sidecar_stop(app: AppHandle, state: State<'_, AppState>) -> Result<SidecarStatus, String> {
    state.sidecar.stop().await;
    crate::tray::refresh(&app);
    Ok(state.sidecar.status())
}

/// Tray entry point: toggle without the webview.
pub async fn toggle_engine(app: &AppHandle) -> Result<(), String> {
    let state = app.state::<AppState>();
    if state.sidecar.is_running() {
        state.sidecar.stop().await;
    } else {
        start_engine(app, &state, None, None, None).await?;
    }
    crate::tray::refresh(app);
    Ok(())
}

async fn start_engine(
    app: &AppHandle,
    state: &AppState,
    binary_path: Option<String>,
    models_dir: Option<String>,
    port: Option<u16>,
) -> Result<SidecarStatus, String> {
    if state.sidecar.is_running() {
        return Ok(state.sidecar.status());
    }
    let configured = binary_path
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| settings::get(&state.db, settings::SIDECAR_BIN));
    let binary = sidecar::discover(&configured).ok_or_else(|| {
        "no `weft` binary found. Build it (build_m4b/weft) or set an explicit path.".to_string()
    })?;

    let dir = models_dir
        .map(PathBuf::from)
        .or_else(|| {
            let saved = settings::get(&state.db, settings::MODELS_DIR);
            if saved.trim().is_empty() { None } else { Some(PathBuf::from(saved)) }
        })
        .unwrap_or_else(|| {
            let data = app.path().app_data_dir().unwrap_or_else(|_| std::env::temp_dir());
            crate::downloader::default_dir(&data)
        });

    let wanted = port
        .or_else(|| settings::get(&state.db, settings::SIDECAR_PORT).parse::<u16>().ok())
        .unwrap_or(sidecar::DEFAULT_PORT);
    let chosen = sidecar::free_port(wanted);
    if chosen == 0 {
        return Err(format!("no free port near {wanted}"));
    }

    let key = sidecar::new_key();
    let profile_id = {
        let stored = settings::get(&state.db, settings::SIDECAR_PROFILE);
        if stored.trim().is_empty() { new_id("prof") } else { stored }
    };
    let status = state.sidecar.start(&binary, &dir, chosen, &key, &profile_id).await?;
    // The engine is up: now point a profile at it. The key lives in SQLite only.
    let input = ProfileInput {
        id: Some(profile_id.clone()),
        name: "Local Engine".into(),
        base_url: format!("http://127.0.0.1:{chosen}"),
        api_key: Some(key),
        kind: Some(ProfileKind::Weft),
        default_model: None,
    };
    if let Err(error) = profiles::upsert(&state.db, &input) {
        eprintln!("[sidecar] profile upsert failed: {error}");
    }
    let _ = settings::set(&state.db, settings::SIDECAR_PROFILE, &profile_id);
    let _ = settings::set(&state.db, settings::SIDECAR_BIN, &binary.display().to_string());
    let _ = settings::set(&state.db, settings::SIDECAR_PORT, &chosen.to_string());
    crate::tray::refresh(app);
    Ok(status)
}

/// Rows the profile switcher can show: the sidecar status plus the profile it owns.
pub fn sidecar_row(app: &AppHandle) -> serde_json::Value {
    let state = app.state::<AppState>();
    let status = state.sidecar.status();
    serde_json::json!({
        "running": status.running,
        "port": status.port,
        "pid": status.pid,
        "profile_id": status.profile_id,
        "log": status.log,
    })
}
