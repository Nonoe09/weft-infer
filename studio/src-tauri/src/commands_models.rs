// Model manager commands: catalog + hardware advice, downloads, and the two persisted
// preferences (models directory, mirror) that drive both.

use std::path::PathBuf;

use serde::Serialize;
use tauri::{AppHandle, Manager, State};
use tauri_plugin_dialog::DialogExt;

use crate::advisor::{self, Advice, Hardware};
use crate::catalog;
use crate::commands::AppState;
use crate::db::settings;
use crate::downloader::{self, Progress};

#[derive(Serialize)]
pub struct CatalogView {
    pub hardware: Hardware,
    pub source: String,
    pub models: Vec<Advice>,
    pub mirror: String,
    pub models_dir: String,
}

#[derive(Serialize)]
pub struct ModelSettings {
    pub models_dir: String,
    pub mirror: String,
}

fn data_dir(app: &AppHandle) -> PathBuf {
    app.path().app_data_dir().unwrap_or_else(|_| std::env::temp_dir())
}

fn models_dir(app: &AppHandle, state: &AppState) -> PathBuf {
    let saved = settings::get(&state.db, settings::MODELS_DIR);
    if saved.trim().is_empty() {
        downloader::default_dir(&data_dir(app))
    } else {
        PathBuf::from(saved)
    }
}

fn mirror_of(state: &AppState) -> String {
    let stored = settings::get(&state.db, settings::MIRROR);
    if stored.trim().is_empty() {
        "mirror".to_string()
    } else {
        stored
    }
}

fn view(state: &AppState) -> ModelSettings {
    ModelSettings {
        models_dir: settings::get(&state.db, settings::MODELS_DIR),
        mirror: mirror_of(state),
    }
}

/// Rank the catalog against the chosen hardware. `active_profile` reads the live engine,
/// `local_machine` reads this computer (unified memory on macOS).
#[tauri::command]
pub async fn catalog_recommend(
    app: AppHandle,
    state: State<'_, AppState>,
    scope: String,
) -> Result<CatalogView, String> {
    let dir = data_dir(&app);
    let (entries, source) = catalog::load(&dir);
    let hardware = if scope == "local_machine" {
        advisor::local_hardware()
    } else {
        let profile = crate::db::profiles::active(&state.db)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "no active profile".to_string())?;
        let telemetry =
            fetch_json(&state.http, &profile.base_url, &profile.api_key, "/v1/system/telemetry")
                .await
                .unwrap_or(serde_json::Value::Null);
        let cluster =
            fetch_json(&state.http, &profile.base_url, &profile.api_key, "/v1/cluster/status")
                .await
                .unwrap_or(serde_json::Value::Null);
        let peers = if cluster.get("peer_node").map(|v| !v.is_null()).unwrap_or(false) { 1 } else { 0 };
        advisor::profile_hardware(&profile.name, &telemetry, peers)
    };
    let models_path = models_dir(&app, &state);
    let models = advisor::rank(&hardware, &entries, |id| {
        entries
            .iter()
            .find(|entry| entry.id == id)
            .map(|entry| models_path.join(&entry.filename).is_file())
            .unwrap_or(false)
    });
    Ok(CatalogView {
        hardware,
        source,
        mirror: mirror_of(&state),
        models_dir: models_path.display().to_string(),
        models,
    })
}

async fn fetch_json(
    client: &reqwest::Client,
    base: &str,
    key: &str,
    path: &str,
) -> Option<serde_json::Value> {
    let url = format!("{}{path}", base.trim_end_matches('/'));
    let mut request = client.get(url).timeout(std::time::Duration::from_secs(4));
    if !key.trim().is_empty() {
        request = request.bearer_auth(key);
    }
    request.send().await.ok()?.json().await.ok()
}

#[tauri::command]
pub fn downloads_list(state: State<'_, AppState>) -> Vec<Progress> {
    state.downloads.list()
}

#[tauri::command]
pub async fn download_start(
    app: AppHandle,
    state: State<'_, AppState>,
    id: String,
    sha256: Option<String>,
) -> Result<String, String> {
    let (entries, _) = catalog::load(&data_dir(&app));
    let entry = entries.into_iter().find(|entry| entry.id == id).ok_or("unknown model id")?;
    let dir = models_dir(&app, &state);
    let mirror = mirror_of(&state) == "mirror";
    let url = catalog::url(&entry, mirror);
    state.downloads.start(&entry, url, &dir, sha256.unwrap_or_default(), Some(app))
}

#[tauri::command]
pub fn download_pause(state: State<'_, AppState>, id: String) {
    state.downloads.pause(&id);
}

#[tauri::command]
pub fn download_cancel(state: State<'_, AppState>, id: String) {
    state.downloads.cancel(&id);
}

#[tauri::command]
pub fn model_settings(state: State<'_, AppState>) -> ModelSettings {
    view(&state)
}

#[tauri::command]
pub fn model_settings_set(
    state: State<'_, AppState>,
    models_dir: Option<String>,
    mirror: Option<String>,
) -> ModelSettings {
    if let Some(dir) = models_dir {
        let _ = settings::set(&state.db, settings::MODELS_DIR, dir.trim());
    }
    if let Some(value) = mirror {
        let normalized = if value == "hf" { "hf" } else { "mirror" };
        let _ = settings::set(&state.db, settings::MIRROR, normalized);
    }
    view(&state)
}

/// Folder picker for the models directory (same native dialog the workspace uses).
#[tauri::command]
pub async fn models_dir_pick(app: AppHandle) -> Option<String> {
    let picked = app.dialog().file().blocking_pick_folder()?;
    Some(picked.to_string())
}
