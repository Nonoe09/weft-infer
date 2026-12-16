// Lifecycle test for the local engine: a real `weft serve` child, a real /health poll, a
// real kill, and no zombie holding the port afterwards.
#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::path::PathBuf;
use std::time::Duration;

use weft_studio_lib::sidecar::{free_port, new_key, Sidecar};

/// Only the repository build is used: an arbitrary `weft` on PATH could be something else.
fn engine() -> Option<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    [
        manifest.join("../../build/m4b/weft"),
        manifest.join("../../build_m4b/weft"),
        manifest.join("../../build/weft/weft"),
    ]
    .into_iter()
    .find(|path| path.is_file())
}

async fn status_of(port: u16, path: &str, key: Option<&str>) -> u16 {
    let client = reqwest::Client::builder().timeout(Duration::from_secs(3)).build().unwrap();
    let mut request = client.get(format!("http://127.0.0.1:{port}{path}"));
    if let Some(key) = key {
        request = request.bearer_auth(key);
    }
    request.send().await.map(|r| r.status().as_u16()).unwrap_or(0)
}

#[tokio::test]
async fn the_local_engine_starts_answers_health_and_is_reaped() {
    let Some(binary) = engine() else {
        eprintln!("skip: build/m4b/weft is absent");
        return;
    };
    let dir = std::env::temp_dir().join(format!("weft-side-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let port = free_port(19190);
    assert!(port > 0);
    let key = new_key();
    let side = Sidecar::new();

    let status = side.start(&binary, &dir, port, &key, "prof_test").await.expect("engine start");
    assert!(status.running);
    assert!(status.pid > 0);
    assert_eq!(status.port, port);

    assert_eq!(status_of(port, "/health", None).await, 200, "health is public");
    assert_eq!(status_of(port, "/v1/models", None).await, 401, "the loopback key is enforced");
    assert_eq!(status_of(port, "/v1/models", Some(&key)).await, 200);
    assert!(side.log_lines().iter().any(|line| line.contains("listening")), "log captured");

    // A second start must not spawn a twin.
    assert!(side.start(&binary, &dir, port, &key, "prof_test").await.is_err());

    assert!(side.stop().await);
    assert!(!side.is_running());
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(
        std::net::TcpListener::bind(("127.0.0.1", port)).is_ok(),
        "the engine must not survive stop() holding the port"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn stopping_an_idle_supervisor_is_a_no_op() {
    let side = Sidecar::new();
    assert!(!side.is_running());
    assert!(!side.stop().await);
    side.stop_now();
    assert!(!side.is_running());
}
