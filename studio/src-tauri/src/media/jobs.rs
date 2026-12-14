// The async media job engine.
//
// One row in `media_jobs` is the truth for a generation. The adapter reports progress into
// it, the event stream mirrors it (throttled, so a fast sampler cannot flood IPC), and the
// bytes land in a sandboxed directory: `<workspace>/weft_media/` when a folder is bound,
// the app-data attachment store otherwise. Cancel flips a flag the adapter polls, which is
// what makes a ComfyUI `/interrupt` or a killed `sd` process possible at all.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::json;

use super::models::{
    Adapter, JobStatus, MediaJob, MediaKind, MediaProvider, MediaRequest,
};
use crate::agent::AgentSink;
use crate::attachments::Store;
use crate::db::{media_jobs, sessions, Db};
use crate::sandbox::Workspace;
use crate::util::{atomic_write, new_id, now_ms};

pub struct MediaJobs {
    db: Arc<Db>,
    store: Arc<Store>,
    sink: Arc<dyn AgentSink>,
    inflight: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

impl MediaJobs {
    pub fn new(db: Arc<Db>, store: Arc<Store>, sink: Arc<dyn AgentSink>) -> Self {
        Self { db, store, sink, inflight: Mutex::new(HashMap::new()) }
    }

    /// Persist a queued job and register its cancel flag. The caller then drives it (the
    /// agent tool awaits its own job) or hands it to `spawn`.
    pub fn create(
        &self,
        session_id: &str,
        turn_id: &str,
        provider: &MediaProvider,
        request: &MediaRequest,
    ) -> Result<MediaJob, String> {
        let job = MediaJob {
            id: new_id("mj"),
            session_id: session_id.to_string(),
            turn_id: turn_id.to_string(),
            provider_id: provider.id.clone(),
            kind: request.kind,
            prompt: request.prompt.clone(),
            params_json: request.params_json(),
            status: JobStatus::Queued,
            progress: 0,
            output_rel_path: String::new(),
            output_mime: String::new(),
            error: String::new(),
            created_at: now_ms(),
            updated_at: now_ms(),
        };
        media_jobs::insert(&self.db, &job).map_err(|e| e.to_string())?;
        self.inflight
            .lock()
            .map_err(|_| "media queue is poisoned".to_string())?
            .insert(job.id.clone(), Arc::new(AtomicBool::new(false)));
        self.emit(&job);
        Ok(job)
    }

    /// Run a created job to a terminal state. Never returns an error: the outcome is in the
    /// job row, because a failed generation is data the UI must render, not an exception.
    pub async fn run(&self, mut job: MediaJob, provider: MediaProvider) -> MediaJob {
        let flag = self.flag(&job.id);
        job.status = JobStatus::Running;
        job.progress = 1;
        job.updated_at = now_ms();
        self.emit(&job);
        let _ = media_jobs::update(&self.db, &job);

        let result = match self.output_dir(&job.session_id).await {
            Ok((dir, prefix)) => {
                let request = request_of(&job);
                match run_adapter(&provider, &request, &dir, &flag, self, &job).await {
                    Ok(output) => {
                        let ext = super::ext_for_mime(&output.mime);
                        let name = format!("{}_{}.{}", now_ms(), job.id, ext);
                        let path = dir.join(&name);
                        match atomic_write(&path, &output.bytes) {
                            Ok(()) => {
                                harden(&path, 0o600);
                                job.output_rel_path = format!("{prefix}/{name}");
                                job.output_mime = output.mime;
                                job.progress = 100;
                                job.status = JobStatus::Done;
                                Ok(())
                            }
                            Err(e) => Err(format!("could not save the generated file: {e}")),
                        }
                    }
                    Err(e) => Err(e),
                }
            }
            Err(e) => Err(e),
        };

        if let Err(error) = result {
            if flag.load(Ordering::SeqCst) || error == "canceled" {
                job.status = JobStatus::Canceled;
                job.error = "canceled".into();
            } else {
                job.status = JobStatus::Failed;
                job.error = error;
            }
        }
        job.updated_at = now_ms();
        let _ = media_jobs::update(&self.db, &job);
        self.emit(&job);
        if let Ok(mut map) = self.inflight.lock() {
            map.remove(&job.id);
        }
        job
    }

    /// Fire-and-forget entry used by the manual `media_generate` command.
    pub fn spawn(self: &Arc<Self>, job: MediaJob, provider: MediaProvider) {
        let engine = self.clone();
        tauri::async_runtime::spawn(async move {
            engine.run(job, provider).await;
        });
    }

    pub fn cancel(&self, id: &str) -> bool {
        let mut found = false;
        if let Ok(map) = self.inflight.lock() {
            if let Some(flag) = map.get(id) {
                flag.store(true, Ordering::SeqCst);
                found = true;
            }
        }
        if !found {
            // A queued job that never started still deserves a terminal row.
            if let Ok(Some(mut job)) = media_jobs::get(&self.db, id) {
                if !job.status.terminal() {
                    job.status = JobStatus::Canceled;
                    job.error = "canceled".into();
                    job.updated_at = now_ms();
                    let _ = media_jobs::update(&self.db, &job);
                    self.emit(&job);
                    found = true;
                }
            }
        }
        found
    }

    /// Quitting must not leave a sampler running: every in-flight job is flagged.
    pub fn cancel_all(&self) {
        if let Ok(map) = self.inflight.lock() {
            for flag in map.values() {
                flag.store(true, Ordering::SeqCst);
            }
        }
    }

    pub fn list(&self, session_id: &str, limit: i64) -> Vec<MediaJob> {
        media_jobs::list(&self.db, session_id, limit.clamp(1, 200)).unwrap_or_default()
    }

    /// A job whose app session ended can never finish; close those rows at boot.
    pub fn recover(&self) {
        let _ = media_jobs::fail_interrupted(&self.db);
    }

    fn flag(&self, id: &str) -> Arc<AtomicBool> {
        match self.inflight.lock() {
            Ok(map) => map.get(id).cloned().unwrap_or_else(|| Arc::new(AtomicBool::new(false))),
            Err(_) => Arc::new(AtomicBool::new(false)),
        }
    }

    fn emit(&self, job: &MediaJob) {
        self.sink.emit("media:job_update", json!(job));
    }

    /// Sandboxed destination plus the prefix stored in `output_rel_path`.
    async fn output_dir(&self, session_id: &str) -> Result<(PathBuf, String), String> {
        let session = sessions::get(&self.db, session_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "the session no longer exists".to_string())?;
        if !session.workspace_root.trim().is_empty() {
            let workspace = Workspace::open(&session.workspace_root).map_err(|e| e.to_string())?;
            let dir = workspace.resolve("weft_media").map_err(|e| e.to_string())?;
            std::fs::create_dir_all(&dir).map_err(|e| format!("weft_media: {e}"))?;
            return Ok((dir, "weft_media".to_string()));
        }
        if !session_id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
            return Err("invalid session id".into());
        }
        let dir = self.store.root().join(session_id);
        std::fs::create_dir_all(&dir).map_err(|e| format!("attachments dir: {e}"))?;
        harden(&dir, 0o700);
        Ok((dir, format!("attachments/{session_id}")))
    }
}

fn request_of(job: &MediaJob) -> MediaRequest {
    let params: serde_json::Value = serde_json::from_str(&job.params_json).unwrap_or(json!({}));
    let number = |key: &str, fallback: u32| {
        params.get(key).and_then(serde_json::Value::as_u64).map(|v| v as u32).unwrap_or(fallback)
    };
    MediaRequest {
        kind: job.kind,
        prompt: job.prompt.clone(),
        negative_prompt: params
            .get("negative_prompt")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string(),
        width: number("width", 1024),
        height: number("height", 1024),
        seed: params.get("seed").and_then(serde_json::Value::as_i64).unwrap_or(-1),
        frames: number("frames", 0),
        duration_sec: number("duration_sec", 0),
    }
}

async fn run_adapter(
    provider: &MediaProvider,
    request: &MediaRequest,
    dir: &Path,
    flag: &Arc<AtomicBool>,
    engine: &MediaJobs,
    job: &MediaJob,
) -> Result<super::models::MediaOutput, String> {
    // Throttled reporting: an event at most every 250 ms, a database write every second.
    let last = AtomicU64::new(0);
    let last_db = AtomicU64::new(0);
    let started = Instant::now();
    let report = |percent: u8, note: &str| {
        let tick = started.elapsed().as_millis() as u64;
        if percent < 100 && tick.saturating_sub(last.load(Ordering::Relaxed)) < 250 {
            return;
        }
        last.store(tick, Ordering::Relaxed);
        let mut mirror = job.clone();
        mirror.status = JobStatus::Running;
        mirror.progress = percent;
        mirror.error = note.to_string();
        mirror.updated_at = now_ms();
        engine.sink.emit(
            "media:job_update",
            json!({
                "id": mirror.id, "session_id": mirror.session_id, "turn_id": mirror.turn_id,
                "provider_id": mirror.provider_id, "kind": mirror.kind, "prompt": mirror.prompt,
                "params_json": mirror.params_json, "status": mirror.status, "progress": percent,
                "output_rel_path": "", "output_mime": "", "note": note, "error": "",
                "created_at": mirror.created_at, "updated_at": mirror.updated_at,
            }),
        );
        if tick.saturating_sub(last_db.load(Ordering::Relaxed)) >= 1_000 {
            last_db.store(tick, Ordering::Relaxed);
            let mut stored = job.clone();
            stored.status = JobStatus::Running;
            stored.progress = percent;
            stored.updated_at = now_ms();
            let _ = media_jobs::update(&engine.db, &stored);
        }
    };

    match provider.adapter {
        Adapter::OpenAiImages => {
            super::openai_images::generate(provider, request, dir, flag, &report).await
        }
        Adapter::ComfyUi => super::comfyui::generate(provider, request, dir, flag, &report).await,
        Adapter::AsyncVideoHttp => {
            super::async_video::generate(provider, request, dir, flag, &report).await
        }
        Adapter::LocalSdCli => super::local_sd::generate(provider, request, dir, flag, &report).await,
    }
}

#[cfg(unix)]
fn harden(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    if path.exists() {
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode));
    }
}

#[cfg(not(unix))]
fn harden(_path: &Path, _mode: u32) {}

/// The tool result text: paths and facts the model can quote back.
pub fn describe(job: &MediaJob, duration_ms: u64) -> String {
    format!(
        "generated {kind} via provider {provider}\npath: {path}\nmime: {mime}\njob_id: {id}\nduration_ms: {duration_ms}\nsize: {size}",
        kind = job.kind.as_str(),
        provider = job.provider_id,
        path = job.output_rel_path,
        mime = job.output_mime,
        id = job.id,
        size = job.prompt.len(),
    )
}

/// Attachment metadata for the assistant message that produced this job, so the chat can
/// render the artefact after a reload without a second lookup.
pub fn attachment_of(job: &MediaJob) -> Option<crate::attachments::Attachment> {
    if job.status != JobStatus::Done || job.output_rel_path.is_empty() {
        return None;
    }
    let name = job.output_rel_path.rsplit('/').next().unwrap_or("media").to_string();
    let kind = match job.kind {
        MediaKind::Image => "image",
        MediaKind::Video => "video",
    };
    Some(crate::attachments::Attachment {
        id: job.id.clone(),
        kind: kind.to_string(),
        mime: job.output_mime.clone(),
        rel_path: job.output_rel_path.clone(),
        name,
        bytes: 0,
        width: None,
        height: None,
        pages: None,
        chars: None,
    })
}
