// Resumable GGUF downloads: HTTP Range into a `.part` file, then a SHA-256 check and an
// atomic rename. Hugging Face and its mirror are the only hosts allowed, and a target name
// can never escape the models directory.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::catalog::{host_allowed, safe_filename, CatalogEntry};

const EMIT_EVERY: Duration = Duration::from_millis(250);

#[derive(Clone, Debug, Serialize)]
pub struct Progress {
    pub id: String,
    pub filename: String,
    /// downloading | paused | verifying | done | error | canceled
    pub status: String,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub error: String,
    pub path: String,
}

struct Job {
    progress: Mutex<Progress>,
    cancel: AtomicBool,
    pause: AtomicBool,
    last_emit: Mutex<Instant>,
}

impl Job {
    fn set(&self, f: impl FnOnce(&mut Progress)) {
        f(&mut self.progress.lock().unwrap_or_else(|e| e.into_inner()));
    }

    fn snapshot(&self) -> Progress {
        self.progress.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

#[derive(Default)]
pub struct Downloader {
    jobs: Mutex<HashMap<String, Arc<Job>>>,
}

impl Downloader {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn list(&self) -> Vec<Progress> {
        let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let mut list: Vec<Progress> = jobs.values().map(|job| job.snapshot()).collect();
        list.sort_by(|a, b| a.id.cmp(&b.id));
        list
    }

    pub fn get(&self, id: &str) -> Option<Progress> {
        self.job(id).map(|job| job.snapshot())
    }

    pub fn pause(&self, id: &str) {
        if let Some(job) = self.job(id) {
            job.pause.store(true, Ordering::SeqCst);
        }
    }

    pub fn cancel(&self, id: &str) {
        if let Some(job) = self.job(id) {
            job.cancel.store(true, Ordering::SeqCst);
        }
    }

    /// App exit: stop every stream but keep the `.part` so the next launch resumes.
    pub fn shutdown(&self) {
        let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs.values() {
            job.cancel.store(true, Ordering::SeqCst);
            job.pause.store(true, Ordering::SeqCst);
        }
    }

    fn job(&self, id: &str) -> Option<Arc<Job>> {
        self.jobs.lock().unwrap_or_else(|e| e.into_inner()).get(id).cloned()
    }

    /// Start (or resume) one entry; the job id is the catalog entry id.
    pub fn start(
        &self,
        entry: &CatalogEntry,
        url: String,
        dir: &Path,
        sha256: String,
        emitter: Option<tauri::AppHandle>,
    ) -> Result<String, String> {
        safe_filename(&entry.filename)?;
        if !host_allowed(&url) {
            return Err("only huggingface.co and hf-mirror.com downloads are allowed".into());
        }
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let final_path = dir.join(&entry.filename);
        if final_path.is_file() {
            return Err(format!("{} is already downloaded", entry.filename));
        }
        let want_sha = if sha256.trim().is_empty() { entry.sha256.clone() } else { sha256 };
        let job = Arc::new(Job {
            progress: Mutex::new(Progress {
                id: entry.id.clone(),
                filename: entry.filename.clone(),
                status: "downloading".into(),
                done_bytes: 0,
                total_bytes: 0,
                speed_bps: 0,
                error: String::new(),
                path: final_path.display().to_string(),
            }),
            cancel: AtomicBool::new(false),
            pause: AtomicBool::new(false),
            last_emit: Mutex::new(Instant::now() - EMIT_EVERY),
        });
        self.jobs.lock().unwrap_or_else(|e| e.into_inner()).insert(entry.id.clone(), job.clone());

        let part = part_path(&final_path);
        tokio::spawn(async move {
            match run(&job, &url, &part, &final_path, &want_sha, emitter.as_ref()).await {
                Ok(()) => job.set(|p| {
                    p.status = "done".into();
                    p.done_bytes = p.total_bytes.max(p.done_bytes);
                    p.speed_bps = 0;
                }),
                Err(error) => {
                    let cancelled = job.cancel.load(Ordering::SeqCst);
                    let paused = job.pause.load(Ordering::SeqCst);
                    job.set(|p| {
                        p.status = if cancelled {
                            "canceled".into()
                        } else if paused {
                            "paused".into()
                        } else {
                            "error".into()
                        };
                        p.speed_bps = 0;
                        p.error = if cancelled || paused { String::new() } else { error };
                    });
                    if cancelled {
                        let _ = std::fs::remove_file(&part);
                    }
                }
            }
            emit(&job, emitter.as_ref(), true);
        });
        Ok(entry.id.clone())
    }
}

fn emit(job: &Job, emitter: Option<&tauri::AppHandle>, force: bool) {
    let Some(app) = emitter else { return };
    let snapshot = job.snapshot();
    {
        let mut last = job.last_emit.lock().unwrap_or_else(|e| e.into_inner());
        if !force && snapshot.status == "downloading" && last.elapsed() < EMIT_EVERY {
            return;
        }
        *last = Instant::now();
    }
    let _ = tauri::Emitter::emit(app, "download:progress", &snapshot);
}

pub fn part_path(final_path: &Path) -> PathBuf {
    let name = final_path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    final_path.with_file_name(format!("{name}.part"))
}

async fn run(
    job: &Job,
    url: &str,
    part: &Path,
    final_path: &Path,
    sha: &str,
    emitter: Option<&tauri::AppHandle>,
) -> Result<(), String> {
    let existing = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3600))
        .build()
        .map_err(|e| e.to_string())?;
    let mut request = client.get(url);
    if existing > 0 {
        request = request.header(reqwest::header::RANGE, format!("bytes={existing}-"));
    }
    let response = request.send().await.map_err(|e| format!("request failed: {e}"))?;
    let status = response.status();
    if !(status.is_success() || status == reqwest::StatusCode::PARTIAL_CONTENT) {
        return Err(format!("{url} answered {status}"));
    }
    // A server that ignores Range answers 200 with the whole body: start over.
    let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT;
    let offset = if resumed { existing } else { 0 };
    let length = response.content_length().unwrap_or(0);
    let total = if resumed { existing + length } else { length };
    job.set(|p| {
        p.done_bytes = offset;
        p.total_bytes = total;
    });
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed)
        .truncate(!resumed)
        .open(part)
        .map_err(|e| format!("{}: {e}", part.display()))?;

    let mut stream = response.bytes_stream();
    let mut done = offset;
    let mut last_tick = Instant::now();
    let mut last_bytes = done;
    while let Some(chunk) = stream.next().await {
        if job.cancel.load(Ordering::SeqCst) {
            return Err("canceled".into());
        }
        if job.pause.load(Ordering::SeqCst) {
            file.flush().ok();
            return Err("paused".into());
        }
        let chunk = chunk.map_err(|e| format!("stream: {e}"))?;
        file.write_all(&chunk).map_err(|e| format!("write: {e}"))?;
        done += chunk.len() as u64;
        job.set(|p| {
            p.done_bytes = done;
            if p.total_bytes < done {
                p.total_bytes = done;
            }
        });
        if last_tick.elapsed() >= Duration::from_millis(500) {
            let speed =
                ((done.saturating_sub(last_bytes)) as f64 / last_tick.elapsed().as_secs_f64()) as u64;
            job.set(|p| p.speed_bps = speed);
            last_tick = Instant::now();
            last_bytes = done;
            emit(job, emitter, false);
        }
    }
    file.flush().ok();
    drop(file);

    if !sha.trim().is_empty() {
        job.set(|p| p.status = "verifying".into());
        emit(job, emitter, true);
        let actual = sha256_file(part)?;
        if !actual.eq_ignore_ascii_case(sha.trim()) {
            return Err(format!("sha256 mismatch: expected {}, got {actual}", sha.trim()));
        }
    }
    std::fs::rename(part, final_path).map_err(|e| format!("rename: {e}"))?;
    Ok(())
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

/// Lowercase hex, written by hand: sha2 0.11 returns a hybrid-array that has no LowerHex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest.iter() {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Best-effort models directory: `<app data>/models`.
pub fn default_dir(app_data: &Path) -> PathBuf {
    app_data.join("models")
}

/// Resolve the effective models directory from a saved preference and app-data default.
pub fn configured_dir(app_data: &Path, saved: &str) -> PathBuf {
    let saved = saved.trim();
    if saved.is_empty() {
        default_dir(app_data)
    } else {
        PathBuf::from(saved)
    }
}

#[cfg(test)]
#[path = "downloader_tests.rs"]
mod tests;
