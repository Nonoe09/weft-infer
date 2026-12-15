// Identity/diagnostics commands: the smallest surface the UI needs to say where it runs,
// plus opening safe external links in the system browser instead of navigating the WebView.

use std::process::Command;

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

/// Only http(s) URLs may leave the app. Anything else (file:, javascript:, data:, shell
/// metacharacters or control characters) is refused before a browser process is spawned.
pub fn validate_external_url(url: &str) -> Result<String, String> {
    let value = url.trim();
    if value.is_empty() || value.len() > 4096 {
        return Err("invalid external URL".into());
    }
    if value.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return Err("external URL contains whitespace or control characters".into());
    }
    let lower = value.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("https://")
        .or_else(|| lower.strip_prefix("http://"))
        .ok_or_else(|| "only http:// and https:// URLs are allowed".to_string())?;
    if rest.is_empty() || rest.starts_with('/') {
        return Err("external URL has no host".into());
    }
    Ok(value.to_string())
}

#[tauri::command]
pub fn open_external_url(url: String) -> Result<(), String> {
    let safe = validate_external_url(&url)?;
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut command = Command::new("open");
        command.arg(&safe);
        command
    };
    #[cfg(target_os = "windows")]
    let mut command = {
        let mut command = Command::new("rundll32");
        command.args(["url.dll,FileProtocolHandler", &safe]);
        command
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut command = {
        let mut command = Command::new("xdg-open");
        command.arg(&safe);
        command
    };
    command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("could not open the system browser: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_http_and_https_urls_are_allowed() {
        assert_eq!(validate_external_url("https://example.com/a?b=1").unwrap(), "https://example.com/a?b=1");
        assert_eq!(validate_external_url(" HTTP://127.0.0.1:8080/x ").unwrap(), "HTTP://127.0.0.1:8080/x");
        for bad in [
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,hi",
            "ftp://example.com/x",
            "https://example.com/a b",
            "https://example.com/\nrm",
            "//example.com/no-scheme",
            "https:///nohost",
            "",
        ] {
            assert!(validate_external_url(bad).is_err(), "must reject {bad:?}");
        }
    }
}
