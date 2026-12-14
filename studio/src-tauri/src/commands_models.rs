// Model manager commands: catalog + hardware advice, downloads, and the two persisted
// preferences (models directory, mirror) that drive both.

use std::path::PathBuf;

use serde::Serialize;
use tauri::{AppHandle, Manager, State};
use tauri_plugin_dialog::DialogExt;

use crate::advisor::{self, Advice, Hardware, SceneAdvice};
use crate::catalog;
use crate::commands::AppState;
use crate::db::settings;
use crate::downloader::{self, Progress};

const DEFAULT_CATALOG_URL: &str =
    "https://raw.githubusercontent.com/Nonoe09/weft-infer/main/studio/src-tauri/resources/model_catalog.json";

#[derive(Serialize)]
pub struct CatalogView {
    pub hardware: Hardware,
    pub source: String,
    pub models: Vec<Advice>,
    pub scenes: Vec<SceneAdvice>,
    pub mirror: String,
    pub models_dir: String,
}

#[derive(Serialize)]
pub struct CatalogUpdateResult {
    pub updated: bool,
    pub source: String,
    pub models: usize,
    pub message: String,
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
    let mut remote_paths: Vec<String> = Vec::new();
    let mut remote_mmproj: Vec<String> = Vec::new();
    let mut hardware = if scope == "local_machine" {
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
        let mut hw = advisor::profile_hardware(&profile.name, &telemetry, peers);
        if let Some(adv) =
            fetch_json(&state.http, &profile.base_url, &profile.api_key, "/v1/models/advisor")
                .await
        {
            advisor::apply_calibration(&mut hw, &adv);
        }
        if let Some(local) =
            fetch_json(&state.http, &profile.base_url, &profile.api_key, "/v1/models/local").await
        {
            if let Some(items) = local.get("data").and_then(|v| v.as_array()) {
                for item in items {
                    if let Some(path) = item.get("path").and_then(|v| v.as_str()) {
                        remote_paths.push(path.to_string());
                    }
                    if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                        remote_paths.push(id.to_string());
                    }
                    if item.get("has_mmproj").and_then(|v| v.as_bool()).unwrap_or(false) {
                        if let Some(path) = item.get("path").and_then(|v| v.as_str()) {
                            remote_mmproj.push(path.to_string());
                        }
                    }
                }
            }
        }
        hw
    };
    if hardware.bw_gbps <= 0.0 && scope == "local_machine" {
        hardware.bw_gbps = 60.0;
    }
    let models_path = models_dir(&app, &state);
    let models = advisor::rank(&hardware, &entries, |id| {
        entries
            .iter()
            .find(|entry| entry.id == id)
            .map(|entry| {
                let local_main = models_path.join(&entry.filename).is_file();
                let local_mmproj = !entry.vision
                    || entry.mmproj_filename.trim().is_empty()
                    || models_path.join(&entry.mmproj_filename).is_file();
                if local_main && local_mmproj {
                    return true;
                }
                let remote_main = remote_paths.iter().any(|path| {
                    path == &entry.filename || path.ends_with(&format!("/{}", entry.filename))
                });
                if !remote_main {
                    return false;
                }
                if !entry.vision || entry.mmproj_filename.trim().is_empty() {
                    return true;
                }
                remote_mmproj.iter().any(|dir| {
                    std::path::Path::new(dir)
                        .parent()
                        .map(|parent| parent.join(&entry.mmproj_filename).is_file() || !dir.is_empty())
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false)
    });
    let scenes = advisor::select_scenes(&models);
    Ok(CatalogView {
        hardware,
        source,
        mirror: mirror_of(&state),
        models_dir: models_path.display().to_string(),
        models,
        scenes,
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
    let main_path = dir.join(&entry.filename);
    let mut started = Vec::new();
    if !main_path.is_file() {
        let url = catalog::url(&entry, mirror);
        started.push(state.downloads.start(
            &entry,
            url,
            &dir,
            sha256.unwrap_or_default(),
            Some(app.clone()),
        )?);
    }
    if entry.vision && !entry.mmproj_filename.trim().is_empty() {
        let mmproj_path = dir.join(&entry.mmproj_filename);
        if !mmproj_path.is_file() {
            let mut mm = entry.clone();
            mm.id = format!("{}:mmproj", entry.id);
            mm.filename = entry.mmproj_filename.clone();
            mm.sha256 = String::new();
            let url = catalog::url(&mm, mirror);
            started.push(state.downloads.start(&mm, url, &dir, String::new(), Some(app))?);
        }
    }
    if started.is_empty() {
        return Err("model files are already downloaded".into());
    }
    Ok(started.remove(0))
}

#[tauri::command]
pub async fn catalog_update(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<CatalogUpdateResult, String> {
    let dir = data_dir(&app);
    let url = std::env::var("WEFT_CATALOG_URL")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_CATALOG_URL.to_string());
    let response = state
        .http
        .get(&url)
        .timeout(std::time::Duration::from_secs(6))
        .send()
        .await;
    let failed = |message: String| CatalogUpdateResult {
        updated: false,
        source: "built-in".into(),
        models: catalog::builtin().len(),
        message,
    };
    match response {
        Ok(resp) if resp.status().is_success() => {
            let body = resp.text().await.unwrap_or_default();
            match catalog::save_user(&dir, &body) {
                Ok(count) => Ok(CatalogUpdateResult {
                    updated: true,
                    source: format!("remote: {url}"),
                    models: count,
                    message: format!("updated {count} models"),
                }),
                Err(err) => Ok(failed(err)),
            }
        }
        Ok(resp) => Ok(failed(format!("catalog returned {}", resp.status()))),
        Err(err) => Ok(failed(format!("offline: {err}"))),
    }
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
