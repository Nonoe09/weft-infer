// Model manager commands: catalog + hardware advice, downloads, and the two persisted
// preferences (models directory, mirror) that drive both.

use std::path::PathBuf;

use serde::Serialize;
use tauri::{AppHandle, Manager, State};
use tauri_plugin_dialog::DialogExt;

use crate::advisor::{self, Advice, Hardware, SceneAdvice};
use crate::catalog;
use crate::catalog_update;
use crate::commands::AppState;
use crate::db::settings;
use crate::downloader::{self, Progress};

#[derive(Serialize)]
pub struct CatalogView {
    pub hardware: Hardware,
    pub source: String,
    pub models: Vec<Advice>,
    pub scenes: Vec<SceneAdvice>,
    pub mirror: String,
    pub models_dir: String,
    pub disk_free_bytes: u64,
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
    downloader::configured_dir(&data_dir(app), &saved)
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
    let active_profile = scope != "local_machine";
    let mut remote_files: Vec<String> = Vec::new();
    let local_path = models_dir(&app, &state);
    let mut models_dir_out = local_path.display().to_string();
    let mut disk_free_out = 0u64;
    let mut hardware = if !active_profile {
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
        if let Some(dir) = telemetry.get("models_dir").and_then(|v| v.as_str()) {
            if !dir.trim().is_empty() {
                models_dir_out = dir.to_string();
            }
        }
        disk_free_out = telemetry
            .get("disk_free_bytes")
            .and_then(|v| v.as_u64())
            .or_else(|| telemetry.pointer("/kv/disk_free_bytes").and_then(|v| v.as_u64()))
            .unwrap_or(0);
        if let Some(local) =
            fetch_json(&state.http, &profile.base_url, &profile.api_key, "/v1/models/local").await
        {
            if let Some(root) = local.get("root").and_then(|v| v.as_str()) {
                if !root.trim().is_empty() {
                    models_dir_out = root.to_string();
                }
            }
            if let Some(items) = local.get("data").and_then(|v| v.as_array()) {
                for item in items {
                    if let Some(path) = item.get("path").and_then(|v| v.as_str()) {
                        remote_files.push(path.to_string());
                    }
                    if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                        remote_files.push(id.to_string());
                    }
                    if let Some(mm) = item.get("mmproj").and_then(|v| v.as_str()) {
                        if !mm.trim().is_empty() {
                            remote_files.push(mm.to_string());
                        }
                    }
                }
            }
        }
        hw
    };
    if hardware.bw_gbps <= 0.0 && !active_profile {
        hardware.bw_gbps = 60.0;
    }
    let models = advisor::rank(&hardware, &entries, |id| {
        let Some(entry) = entries.iter().find(|entry| entry.id == id) else {
            return false;
        };
        if active_profile {
            let main = remote_files.iter().any(|path| {
                path == &entry.filename || path.ends_with(&format!("/{}", entry.filename))
            });
            if !main {
                return false;
            }
            if !entry.vision || entry.mmproj_filename.trim().is_empty() {
                return true;
            }
            remote_files.iter().any(|path| {
                path == &entry.mmproj_filename
                    || path.ends_with(&format!("/{}", entry.mmproj_filename))
            })
        } else {
            let local_main = local_path.join(&entry.filename).is_file();
            let local_mmproj = !entry.vision
                || entry.mmproj_filename.trim().is_empty()
                || local_path.join(&entry.mmproj_filename).is_file();
            local_main && local_mmproj
        }
    });
    let scenes = advisor::select_scenes(&models);
    Ok(CatalogView {
        hardware,
        source,
        mirror: mirror_of(&state),
        models_dir: models_dir_out,
        disk_free_bytes: disk_free_out,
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
    let mirror = mirror_of(&state);
    let main_path = dir.join(&entry.filename);
    let mut started = Vec::new();
    if !main_path.is_file() {
        let url = catalog::url_for_mirror(&entry, &mirror);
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
            let url = catalog::url_for_mirror(&mm, &mirror);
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
    let urls = catalog_update::candidate_urls();
    let failed = || CatalogUpdateResult {
        updated: false,
        source: "built-in".into(),
        models: catalog::builtin().len(),
        message: catalog_update::failure_message(),
    };
    match catalog_update::fetch_valid(&state.http, &urls).await {
        Some(body) => match catalog::save_user(&dir, &body) {
            Ok(count) => Ok(CatalogUpdateResult {
                updated: true,
                source: "online".into(),
                models: count,
                message: catalog_update::success_message(count),
            }),
            Err(_) => Ok(failed()),
        },
        None => Ok(failed()),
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

async fn apply_models_dir(app: &AppHandle, state: &AppState, value: &str) -> Result<String, String> {
    let trimmed = value.trim();
    let path = downloader::configured_dir(&data_dir(app), trimmed);
    std::fs::create_dir_all(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let before = crate::local_engine::effective_models_dir(app, state);
    settings::set(&state.db, settings::MODELS_DIR, trimmed).map_err(|e| e.to_string())?;
    if before != path {
        crate::local_engine::restart_if_managed(app, state).await?;
    }
    Ok(path.display().to_string())
}

/// Save the local models directory and restart a Studio-managed sidecar with the new path.
#[tauri::command]
pub async fn set_local_models_dir(
    app: AppHandle,
    state: State<'_, AppState>,
    models_dir: String,
) -> Result<String, String> {
    apply_models_dir(&app, &state, &models_dir).await
}

#[tauri::command]
pub async fn model_settings_set(
    app: AppHandle,
    state: State<'_, AppState>,
    models_dir: Option<String>,
    mirror: Option<String>,
) -> Result<ModelSettings, String> {
    if let Some(dir) = models_dir {
        apply_models_dir(&app, &state, &dir).await?;
    }
    if let Some(value) = mirror {
        let normalized = match value.trim() {
            "hf" => "hf",
            "modelscope" => "modelscope",
            _ => "mirror",
        };
        let _ = settings::set(&state.db, settings::MIRROR, normalized);
    }
    Ok(view(&state))
}

/// Folder picker for the models directory (same native dialog the workspace uses).
#[tauri::command]
pub async fn models_dir_pick(app: AppHandle) -> Option<String> {
    let picked = app.dialog().file().blocking_pick_folder()?;
    Some(picked.to_string())
}
