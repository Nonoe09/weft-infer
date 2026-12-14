// Local engine supervision: find a `weft` binary, run it on a free loopback port with a
// random key, keep its log, and make sure it never outlives the app.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Serialize;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

pub const DEFAULT_PORT: u16 = 18080;
pub const LOG_LINES: usize = 200;
const READY_TIMEOUT: Duration = Duration::from_secs(40);

#[derive(Clone, Debug, Serialize)]
pub struct SidecarStatus {
    pub running: bool,
    pub port: u16,
    pub binary: String,
    pub profile_id: String,
    pub pid: u32,
    pub log: Vec<String>,
}

impl SidecarStatus {
    pub fn stopped() -> Self {
        Self { running: false, port: 0, binary: String::new(), profile_id: String::new(), pid: 0, log: Vec::new() }
    }
}

struct Running {
    child: Child,
    port: u16,
    binary: String,
    profile_id: String,
    pid: u32,
}

pub struct Sidecar {
    inner: Mutex<Option<Running>>,
    log: Arc<Mutex<VecDeque<String>>>,
    stopping: AtomicBool,
}

impl Default for Sidecar {
    fn default() -> Self {
        Self::new()
    }
}

impl Sidecar {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(None),
            log: Arc::new(Mutex::new(VecDeque::new())),
            stopping: AtomicBool::new(false),
        }
    }

    pub fn status(&self) -> SidecarStatus {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let log = self.log_lines();
        match guard.as_ref() {
            Some(run) => SidecarStatus {
                running: true,
                port: run.port,
                binary: run.binary.clone(),
                profile_id: run.profile_id.clone(),
                pid: run.pid,
                log,
            },
            None => SidecarStatus { log, ..SidecarStatus::stopped() },
        }
    }

    pub fn log_lines(&self) -> Vec<String> {
        self.log.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
    }

    fn push_log(&self, line: String) {
        let mut log = self.log.lock().unwrap_or_else(|e| e.into_inner());
        log.push_back(line);
        while log.len() > LOG_LINES {
            log.pop_front();
        }
    }

    /// Spawn `weft serve` and wait until `/health` answers. The caller owns port selection
    /// and profile bookkeeping; this only manages the process.
    pub async fn start(
        &self,
        binary: &Path,
        models_dir: &Path,
        port: u16,
        key: &str,
        profile_id: &str,
    ) -> Result<SidecarStatus, String> {
        if self.inner.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            return Err("the local engine is already running".into());
        }
        self.stopping.store(false, Ordering::SeqCst);
        self.log.lock().unwrap_or_else(|e| e.into_inner()).clear();
        std::fs::create_dir_all(models_dir).map_err(|e| format!("{}: {e}", models_dir.display()))?;

        let mut command = Command::new(binary);
        command
            .arg("serve")
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--models-dir")
            .arg(models_dir)
            .arg("--api-key")
            .arg(key)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = command
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", binary.display()))?;
        let pid = child.id().unwrap_or(0);
        self.push_log(format!("[studio] started {} on 127.0.0.1:{port}", binary.display()));

        if let Some(stdout) = child.stdout.take() {
            let log = self.log.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    push(&log, line);
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let log = self.log.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    push(&log, line);
                }
            });
        }

        let ready = wait_ready(port).await;
        if !ready {
            let _ = child.start_kill();
            let _ = child.wait().await;
            let tail = self.log_lines().join("\n");
            return Err(format!("the local engine did not answer /health in time:\n{tail}"));
        }
        self.push_log("[studio] engine is ready".to_string());
        let status = SidecarStatus {
            running: true,
            port,
            binary: binary.display().to_string(),
            profile_id: profile_id.to_string(),
            pid,
            log: self.log_lines(),
        };
        *self.inner.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(Running { child, port, binary: binary.display().to_string(), profile_id: profile_id.to_string(), pid });
        Ok(status)
    }

    /// Stop the engine and wait for it; returns whether something was running.
    pub async fn stop(&self) -> bool {
        let running = self.inner.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(mut run) = running else { return false };
        self.stopping.store(true, Ordering::SeqCst);
        let _ = run.child.start_kill();
        let _ = tokio::time::timeout(Duration::from_secs(5), run.child.wait()).await;
        self.push_log("[studio] engine stopped".to_string());
        true
    }

    /// Exit hook (sync): kill without waiting, so quitting never hangs on the engine.
    pub fn stop_now(&self) {
        if let Some(mut run) = self.inner.lock().unwrap_or_else(|e| e.into_inner()).take() {
            self.stopping.store(true, Ordering::SeqCst);
            let _ = run.child.start_kill();
        }
    }

    pub fn is_running(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }
}

fn push(log: &Arc<Mutex<VecDeque<String>>>, line: String) {
    let mut log = log.lock().unwrap_or_else(|e| e.into_inner());
    log.push_back(line);
    while log.len() > LOG_LINES {
        log.pop_front();
    }
}

async fn wait_ready(port: u16) -> bool {
    let Ok(client) = reqwest::Client::builder().timeout(Duration::from_secs(2)).build() else {
        return false;
    };
    let url = format!("http://127.0.0.1:{port}/health");
    let deadline = tokio::time::Instant::now() + READY_TIMEOUT;
    while tokio::time::Instant::now() < deadline {
        if let Ok(response) = client.get(&url).send().await {
            if response.status().is_success() {
                return true;
            }
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    false
}

/// Pick a free loopback port, preferring `wanted` and walking upwards on a clash.
pub fn free_port(wanted: u16) -> u16 {
    for offset in 0..64u16 {
        let candidate = wanted.saturating_add(offset);
        if candidate == 0 {
            continue;
        }
        if std::net::TcpListener::bind(("127.0.0.1", candidate)).is_ok() {
            return candidate;
        }
    }
    0
}

/// Find the engine: explicit setting, the app bundle, the repo build trees, then PATH.
pub fn discover(configured: &str) -> Option<PathBuf> {
    if !configured.trim().is_empty() {
        let path = PathBuf::from(configured.trim());
        if path.is_file() {
            return Some(path);
        }
    }
    let exe_name = if cfg!(windows) { "weft.exe" } else { "weft" };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for candidate in [
                dir.join(exe_name),
                dir.join("..").join("Resources").join(exe_name),
                dir.join("..").join("Resources").join("bin").join(exe_name),
            ] {
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for candidate in [
        manifest.join("../../build_m4b").join(exe_name),
        manifest.join("../../build/m4b").join(exe_name),
        manifest.join("../../build").join(exe_name),
        manifest.join("../../build/weft").join(exe_name),
    ] {
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let path_var = std::env::var_os("PATH")?;
    std::env::split_paths(&path_var).map(|dir| dir.join(exe_name)).find(|p| p.is_file())
}

/// A 32-character key for the loopback engine. It lives in SQLite only; never logged.
pub fn new_key() -> String {
    let raw = format!("{}{}", uuid::Uuid::new_v4().simple(), uuid::Uuid::new_v4().simple());
    raw.chars().take(32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
