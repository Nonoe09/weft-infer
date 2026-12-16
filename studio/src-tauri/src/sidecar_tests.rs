use super::*;
use crate::local_engine::{sidecar_available, unavailable_hint};

#[test]
fn a_free_port_is_returned_and_keys_are_long_enough() {
    let port = free_port(DEFAULT_PORT);
    assert!(port >= DEFAULT_PORT, "{port}");
    let key = new_key();
    assert_eq!(key.len(), 32);
    assert!(key.chars().all(|c| c.is_ascii_hexdigit()));
}

#[test]
fn discovery_prefers_a_configured_binary() {
    let dir = std::env::temp_dir().join(format!("weft-side-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    let fake = dir.join(if cfg!(windows) { "weft.exe" } else { "weft" });
    std::fs::write(&fake, b"#!/bin/sh\nexit 0\n").unwrap();
    let found = discover(&fake.display().to_string());
    assert_eq!(found.as_deref(), Some(fake.as_path()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stopped_status_reports_platform_and_availability() {
    let status = Sidecar::new().status();
    assert!(!status.running && !status.starting && !status.managed && !status.external);
    assert_eq!(status.platform, std::env::consts::OS);
    assert_eq!(status.sidecar_available, sidecar_available());
    assert_eq!(sidecar_available(), cfg!(any(target_os = "macos", target_os = "linux")));
    if !status.sidecar_available {
        assert!(status.hint.contains("WSL2"), "windows hint: {}", status.hint);
    }
    let json = serde_json::to_value(&status).unwrap();
    assert_eq!(json["sidecar_available"], sidecar_available());
    assert_eq!(json["platform"], std::env::consts::OS);
}

#[test]
fn offline_hint_explains_remote_and_wsl2() {
    let hint = unavailable_hint();
    assert!(hint.contains("Windows") && hint.contains("WSL2") && hint.contains("remote"), "{hint}");
}

#[tokio::test]
async fn external_engine_is_adopted_and_not_killed_on_stop() {
    let side = Sidecar::new();
    let status = side.adopt_external(19201, "prof_local").unwrap();
    assert!(status.running && status.external && !status.managed);
    assert_eq!(status.port, 19201);
    assert!(!side.stop().await, "stop must not claim to stop an external engine");
    assert!(side.is_running(), "external engine stays running");
    side.reset_external();
    assert!(!side.is_running());
}
