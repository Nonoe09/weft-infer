// Identity/diagnostics commands: the smallest surface the UI needs to say where it runs.

use serde_json::json;
use tauri::{AppHandle, Manager};

/// Small identity payload so the UI can show the app/db location in diagnostics.
#[tauri::command]
pub fn host_info(app: AppHandle) -> serde_json::Value {
    let version = app.package_info().version.to_string();
    let db_path = app
        .path()
        .app_data_dir()
        .map(|dir| dir.join("weft-studio.db").to_string_lossy().to_string())
        .unwrap_or_default();
    json!({
        "product": "Weft Studio",
        "version": version,
        "tauri": tauri::VERSION,
        "db": db_path,
    })
}
