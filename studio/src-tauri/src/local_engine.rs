// Bundled local engine manager: platform availability, loopback health probing, local
// profile and models-dir bookkeeping, and managed/external startup decisions.
// Process supervision itself lives in `sidecar.rs`.

use std::path::PathBuf;
use std::time::Duration;

use tauri::{AppHandle, Manager};

use crate::commands::AppState;
#[cfg(any(target_os = "macos", target_os = "linux"))]
use crate::db::{profiles, Db};
use crate::db::settings;
use crate::downloader;
#[cfg(any(target_os = "macos", target_os = "linux"))]
use crate::models::{ProfileInput, ProfileKind};
use crate::sidecar::SidecarStatus;
#[cfg(any(target_os = "macos", target_os = "linux"))]
use crate::util::new_id;

/// Platform label shown in diagnostics and used by the UI to choose offline copy.
pub const fn platform() -> &'static str {
    if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else {
        "other"
    }
}

/// Only macOS and Linux ship the bundled `weft` sidecar.
pub const fn sidecar_available() -> bool {
    cfg!(any(target_os = "macos", target_os = "linux"))
}

pub const fn unavailable_hint() -> &'static str {
    "The bundled local engine is unavailable on Windows. Connect a remote Linux server or a local WSL2 Weft server in connection profiles."
}

#[derive(Clone, Debug)]
pub struct HealthInfo {
    pub version: String,
    pub status: String,
}

/// Probe `GET 127.0.0.1:<port>/health`; only a JSON Weft health payload is accepted.
pub async fn probe_health(port: u16) -> Option<HealthInfo> {
    let client = reqwest::Client::builder().timeout(Duration::from_millis(900)).build().ok()?;
    let response = client.get(format!("http://127.0.0.1:{port}/health")).send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    let value: serde_json::Value = response.json().await.ok()?;
    let version = value.get("version").and_then(|v| v.as_str())?.trim().to_string();
    if version.is_empty() {
        return None;
    }
    let status = value.get("status").and_then(|v| v.as_str()).unwrap_or("ok").to_string();
    Some(HealthInfo { version, status })
}

/// Effective models directory shared with the "This machine" download page.
pub fn effective_models_dir(app: &AppHandle, state: &AppState) -> PathBuf {
    let data = app.path().app_data_dir().unwrap_or_else(|_| std::env::temp_dir());
    let saved = settings::get(&state.db, settings::MODELS_DIR);
    downloader::configured_dir(&data, &saved)
}

pub async fn start_engine(
    app: &AppHandle,
    state: &AppState,
    binary_path: Option<String>,
    models_dir: Option<String>,
    port: Option<u16>,
) -> Result<SidecarStatus, String> {
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (app, state, binary_path, models_dir, port);
        Err(unavailable_hint().to_string())
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let current = state.sidecar.status();
        if current.running {
            if !current.external || probe_health(current.port).await.is_some() {
                return Ok(current);
            }
            state.sidecar.reset_external();
        }
        let wanted = wanted_port(&state.db, port);
        if let Some(info) = probe_health(wanted).await {
            let target = profile_target(&state.db);
            save_local_profile(&state.db, &target, wanted, None)?;
            settings::set(&state.db, settings::SIDECAR_PROFILE, &target.id).map_err(|e| e.to_string())?;
            settings::set(&state.db, settings::SIDECAR_PORT, &wanted.to_string()).map_err(|e| e.to_string())?;
            state.sidecar.adopt_external(wanted, &target.id)?;
            state.sidecar.push_log(format!(
                "[studio] external weft serve {} on 127.0.0.1:{wanted}",
                info.version
            ));
            crate::tray::refresh(app);
            return Ok(state.sidecar.status());
        }
        state.sidecar.reset_external();
        let configured = binary_path
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| settings::get(&state.db, settings::SIDECAR_BIN));
        let binary = crate::sidecar::discover(&configured).ok_or_else(|| {
            "no bundled `weft` engine found. Reinstall Weft Studio, or connect a remote server in profiles.".to_string()
        })?;
        let explicit_dir = models_dir
            .filter(|value| !value.trim().is_empty())
            .map(PathBuf::from);
        let dir = explicit_dir.clone().unwrap_or_else(|| effective_models_dir(app, state));
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        if let Some(explicit) = explicit_dir.as_ref() {
            let _ = settings::set(&state.db, settings::MODELS_DIR, &explicit.display().to_string());
        }
        let chosen = crate::sidecar::free_port(wanted);
        if chosen == 0 {
            return Err(format!("no free port near {wanted}"));
        }
        let key = crate::sidecar::new_key();
        let target = profile_target(&state.db);
        let status = state.sidecar.start(&binary, &dir, chosen, &key, &target.id).await?;
        if let Err(error) = save_local_profile(&state.db, &target, chosen, Some(key)) {
            let _ = state.sidecar.stop().await;
            return Err(error);
        }
        settings::set(&state.db, settings::SIDECAR_PROFILE, &target.id).map_err(|e| e.to_string())?;
        settings::set(&state.db, settings::SIDECAR_BIN, &binary.display().to_string()).map_err(|e| e.to_string())?;
        settings::set(&state.db, settings::SIDECAR_PORT, &chosen.to_string()).map_err(|e| e.to_string())?;
        crate::tray::refresh(app);
        Ok(status)
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
struct ProfileTarget {
    id: String,
    name: String,
    default_model: String,
}

/// Only an engine owned by Studio can be restarted when the models directory changes.
pub fn should_restart_local(status: &SidecarStatus) -> bool {
    status.running && status.managed
}

/// Restart the managed sidecar after a models-dir change so it scans the new directory.
pub async fn restart_if_managed(
    app: &AppHandle,
    state: &AppState,
) -> Result<Option<SidecarStatus>, String> {
    if !should_restart_local(&state.sidecar.status()) {
        return Ok(None);
    }
    let _ = state.sidecar.stop().await;
    let status = start_engine(app, state, None, None, None).await?;
    Ok(Some(status))
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn is_loopback_base(base: &str) -> bool {
    let base = base.trim().to_ascii_lowercase();
    base.starts_with("http://127.0.0.1") || base.starts_with("http://localhost") || base.starts_with("http://[::1]")
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn port_from_url(base: &str) -> Option<u16> {
    let authority = base.split("://").nth(1)?.split('/').next()?;
    authority.rsplit_once(':')?.1.parse::<u16>().ok()
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn profile_target(db: &Db) -> ProfileTarget {
    let all = profiles::list(db).unwrap_or_default();
    let stored = settings::get(db, settings::SIDECAR_PROFILE);
    let local = all
        .iter()
        .find(|p| p.is_active && (p.name == "Local weft" || is_loopback_base(&p.base_url)))
        .or_else(|| all.iter().find(|p| !stored.trim().is_empty() && p.id == stored))
        .or_else(|| all.iter().find(|p| p.name == "Local weft" || is_loopback_base(&p.base_url)));
    match local {
        Some(p) => ProfileTarget {
            id: p.id.clone(),
            name: p.name.clone(),
            default_model: p.default_model.clone(),
        },
        None => ProfileTarget {
            id: new_id("prof"),
            name: "Local weft".into(),
            default_model: String::new(),
        },
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn save_local_profile(db: &Db, target: &ProfileTarget, port: u16, key: Option<String>) -> Result<(), String> {
    let input = ProfileInput {
        id: Some(target.id.clone()),
        name: target.name.clone(),
        base_url: format!("http://127.0.0.1:{port}"),
        api_key: key,
        kind: Some(ProfileKind::Weft),
        default_model: Some(target.default_model.clone()),
    };
    profiles::upsert(db, &input).map(|_| ()).map_err(|e| e.to_string())
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn wanted_port(db: &Db, explicit: Option<u16>) -> u16 {
    if let Some(port) = explicit.filter(|port| *port > 0) {
        return port;
    }
    if let Ok(port) = settings::get(db, settings::SIDECAR_PORT).parse::<u16>() {
        if port > 0 {
            return port;
        }
    }
    let all = profiles::list(db).unwrap_or_default();
    all.iter()
        .find(|p| p.is_active && is_loopback_base(&p.base_url))
        .or_else(|| all.iter().find(|p| p.name == "Local weft"))
        .and_then(|p| port_from_url(&p.base_url))
        .unwrap_or(crate::sidecar::DEFAULT_PORT)
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn serve_once(body: &'static str, status: &'static str) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            if let Ok((mut socket, _)) = listener.accept().await {
                let mut buf = [0u8; 512];
                let _ = socket.read(&mut buf).await;
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
            }
        });
        port
    }

    #[tokio::test]
    async fn probe_health_requires_a_weft_json_payload() {
        let healthy = serve_once(r#"{"status":"ok","version":"0.3.0"}"#, "200 OK").await;
        let info = probe_health(healthy).await.expect("weft health");
        assert_eq!((info.version.as_str(), info.status.as_str()), ("0.3.0", "ok"));
        let html = serve_once("<html>not weft</html>", "200 OK").await;
        assert!(probe_health(html).await.is_none());
        let closed = crate::sidecar::free_port(19290);
        assert!(probe_health(closed).await.is_none());
    }

    #[test]
    fn configured_models_dir_stays_in_sync_with_downloads() {
        let app_data = std::env::temp_dir().join(format!("weft-models-{}", uuid::Uuid::new_v4().simple()));
        assert_eq!(downloader::configured_dir(&app_data, ""), downloader::default_dir(&app_data));
        assert_eq!(downloader::configured_dir(&app_data, "  /custom/models "), PathBuf::from("/custom/models"));
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn local_profile_is_reused_and_updated_without_losing_defaults() {
        let db = Db::memory().unwrap();
        db.seed_default_profile().unwrap();
        let seeded = profiles::list(&db).unwrap().remove(0);
        let target = profile_target(&db);
        assert_eq!(target.id, seeded.id);
        assert_eq!(target.name, "Local weft");
        save_local_profile(&db, &target, 8081, Some("secret-key".into())).unwrap();
        let saved = profiles::get(&db, &seeded.id).unwrap().unwrap();
        assert_eq!(saved.base_url, "http://127.0.0.1:8081");
        assert_eq!(saved.api_key, "secret-key");
        assert_eq!(saved.name, "Local weft");
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn port_parsing_and_wanted_port_prefer_explicit_then_saved() {
        assert_eq!(port_from_url("http://127.0.0.1:8080"), Some(8080));
        assert_eq!(port_from_url("http://localhost:18080/"), Some(18080));
        let db = Db::memory().unwrap();
        db.seed_default_profile().unwrap();
        assert_eq!(wanted_port(&db, Some(19999)), 19999);
        assert_eq!(wanted_port(&db, None), 8080);
        settings::set(&db, settings::SIDECAR_PORT, "18080").unwrap();
        assert_eq!(wanted_port(&db, None), 18080);
    }

    #[test]
    fn models_dir_change_restarts_only_a_managed_local_engine() {
        let side = crate::sidecar::Sidecar::new();
        assert!(!should_restart_local(&side.status()));
        let external = side.adopt_external(19301, "prof_ext").unwrap();
        assert!(!should_restart_local(&external));
        let mut managed = crate::sidecar::SidecarStatus::stopped();
        managed.running = true;
        managed.managed = true;
        assert!(should_restart_local(&managed));
    }

    #[test]
    fn models_dir_setting_is_read_back_for_the_next_start() {
        let db = crate::db::Db::memory().unwrap();
        let app_data = std::env::temp_dir().join(format!("weft-dir-{}", uuid::Uuid::new_v4().simple()));
        let picked = app_data.join("models-picked");
        settings::set(&db, settings::MODELS_DIR, &picked.display().to_string()).unwrap();
        let saved = settings::get(&db, settings::MODELS_DIR);
        assert_eq!(downloader::configured_dir(&app_data, &saved), picked);
    }
}
