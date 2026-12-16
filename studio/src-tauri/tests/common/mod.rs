// Shared harness for the ReAct end-to-end tests: a tiny OpenAI-compatible mock engine,
// a channel-backed event sink, and a workspace with real files on disk.

#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

use weft_studio_lib::agent::{Agent, AgentSink};
use weft_studio_lib::approval::{Approvals, Decision};
use weft_studio_lib::attachments::Store as AttachmentStore;
use weft_studio_lib::db::{profiles, sessions, Db};
use weft_studio_lib::media::jobs::MediaJobs;
use weft_studio_lib::models::{PermissionMode, ProfileInput};
use weft_studio_lib::mcp::McpManager;
use weft_studio_lib::runtime::SessionRuntime;

mod media_mock;
mod mock;
#[allow(unused_imports)]
pub use media_mock::*;
pub use mock::*;

/// Loopback tests each need a listener, a client and a SQLite file. A default `cargo test`
/// runs one thread per core, and macOS's default descriptor budget is small enough that a
/// dozen concurrent socket tests made connects fail intermittently. Four at a time is
/// plenty for wall-clock time and removes the flake entirely.
static NET_SLOTS: std::sync::OnceLock<tokio::sync::Semaphore> = std::sync::OnceLock::new();

pub async fn net_slot() -> tokio::sync::SemaphorePermit<'static> {
    let semaphore = NET_SLOTS.get_or_init(|| tokio::sync::Semaphore::new(4));
    semaphore.acquire().await.expect("net semaphore")
}

/// Join a `/` or `\` separated relative path onto a root with native components.
pub fn join_rel(root: &std::path::Path, rel: &str) -> PathBuf {
    rel.split(['/', '\\'])
        .filter(|part| !part.is_empty())
        .fold(root.to_path_buf(), |path, part| path.join(part))
}

pub struct ChannelSink(pub UnboundedSender<(String, Value)>);

impl AgentSink for ChannelSink {
    fn emit(&self, event: &str, payload: Value) {
        let _ = self.0.send((event.to_string(), payload));
    }
}

pub struct Harness {
    pub engine: MockEngine,
    pub db: Arc<Db>,
    pub runtime: Arc<SessionRuntime>,
    pub approvals: Arc<Approvals>,
    pub session_id: String,
    pub dir: PathBuf,
    pub mcp: Arc<McpManager>,
    /// Attachment sandbox rooted in this harness's scratch directory.
    pub store: Arc<AttachmentStore>,
    pub jobs: Arc<MediaJobs>,
    tx: UnboundedSender<(String, Value)>,
    rx: UnboundedReceiver<(String, Value)>,
    turn: usize,
    pub context_length: usize,
}

impl Harness {
    pub async fn new(mode: PermissionMode, files: &[(&str, &str)], context_length: usize) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "weft-agent-{}-{}",
            mode.as_str(),
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for (rel, body) in files {
            let path = join_rel(&dir, rel);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(path, body).unwrap();
        }
        let engine = MockEngine::start(context_length).await;
        let db = Arc::new(Db::memory().unwrap());
        let profile = profiles::upsert(
            &db,
            &ProfileInput {
                id: None,
                name: "mock".into(),
                base_url: engine.base_url.clone(),
                api_key: Some("sk-mock".into()),
                kind: None,
                default_model: None,
            },
        )
        .unwrap();
        let session = sessions::create(&db, &profile.id, "mock-7b").unwrap();
        sessions::update(
            &db,
            &session.id,
            &sessions::SessionPatch {
                workspace_root: Some(dir.to_string_lossy().to_string()),
                permission_mode: Some(mode.as_str().to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let (tx, rx) = mpsc::unbounded_channel();
        let store = Arc::new(AttachmentStore::new(&dir.join("appdata")));
        let jobs = Arc::new(MediaJobs::new(
            db.clone(),
            store.clone(),
            Arc::new(ChannelSink(tx.clone())),
        ));
        Self {
            engine,
            db,
            runtime: Arc::new(SessionRuntime::default()),
            approvals: Arc::new(Approvals::new()),
            session_id: session.id,
            dir,
            mcp: Arc::new(McpManager::new()),
            store,
            jobs,
            tx,
            rx,
            turn: 0,
            context_length,
        }
    }

    /// A session with no folder bound, and optionally no model: exactly the state
    /// `session_create` leaves behind. This used to hard-error before the first token.
    pub async fn chat(model: &str) -> Self {
        let engine = MockEngine::start(8192).await;
        let db = Arc::new(Db::memory().unwrap());
        let profile = profiles::upsert(
            &db,
            &ProfileInput {
                id: None,
                name: "mock".into(),
                base_url: engine.base_url.clone(),
                api_key: Some("sk-mock".into()),
                kind: None,
                default_model: None,
            },
        )
        .unwrap();
        let session = sessions::create(&db, &profile.id, model).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "weft-agent-chat-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let (tx, rx) = mpsc::unbounded_channel();
        let store = Arc::new(AttachmentStore::new(&dir.join("appdata")));
        let jobs = Arc::new(MediaJobs::new(
            db.clone(),
            store.clone(),
            Arc::new(ChannelSink(tx.clone())),
        ));
        Self {
            engine,
            db,
            runtime: Arc::new(SessionRuntime::default()),
            approvals: Arc::new(Approvals::new()),
            session_id: session.id,
            dir,
            mcp: Arc::new(McpManager::new()),
            store,
            jobs,
            tx,
            rx,
            turn: 0,
            context_length: 8192,
        }
    }

    pub fn insert_message(&self, role: &str, content: &str) {
        weft_studio_lib::db::messages::insert(
            &self.db,
            &self.session_id,
            "seed",
            role,
            content,
            "",
            &[],
            "",
            "{}",
        )
        .unwrap();
    }

    pub fn update_session(&self, patch: sessions::SessionPatch) {
        sessions::update(&self.db, &self.session_id, &patch).unwrap();
    }

    pub async fn run(&mut self, prompt: &str, auto: Auto) -> Vec<(String, Value)> {
        self.run_with(prompt, auto, Vec::new()).await
    }

    pub async fn run_with(
        &mut self,
        prompt: &str,
        auto: Auto,
        attachments: Vec<weft_studio_lib::attachments::Attachment>,
    ) -> Vec<(String, Value)> {
        self.run_with_skills(prompt, auto, attachments, Vec::new()).await
    }

    pub async fn run_with_skills(
        &mut self,
        prompt: &str,
        auto: Auto,
        attachments: Vec<weft_studio_lib::attachments::Attachment>,
        skills: Vec<String>,
    ) -> Vec<(String, Value)> {
        self.run_inner(prompt, auto, attachments, skills, None).await
    }

    /// Abort as soon as the event stream delivers a delta containing `needle`.
    pub async fn run_and_abort_on_delta(
        &mut self,
        prompt: &str,
        needle: &str,
    ) -> Vec<(String, Value)> {
        self.run_inner(prompt, Auto::Manual, Vec::new(), Vec::new(), Some(needle)).await
    }

    async fn run_inner(
        &mut self,
        prompt: &str,
        auto: Auto,
        attachments: Vec<weft_studio_lib::attachments::Attachment>,
        skills: Vec<String>,
        abort_delta: Option<&str>,
    ) -> Vec<(String, Value)> {
        self.turn += 1;
        let turn_id = format!("turn_{}", self.turn);
        // Mirror the production command layer: arm the cancel channel before spawning.
        self.runtime.prepare_turn(&self.session_id);
        let agent = Agent {
            db: self.db.clone(),
            runtime: self.runtime.clone(),
            approvals: self.approvals.clone(),
            sink: Arc::new(ChannelSink(self.tx.clone())),
            mcp: self.mcp.clone(),
            store: self.store.clone(),
            media: self.jobs.clone(),
        };
        let session_id = self.session_id.clone();
        let prompt = prompt.to_string();
        tokio::spawn(async move {
            agent
                .run_with_skills(session_id, prompt, turn_id, attachments, skills)
                .await;
        });
        let mut events = Vec::new();
        loop {
            let next = tokio::time::timeout(Duration::from_secs(30), self.rx.recv()).await;
            let Ok(Some((name, payload))) = next else { break };
            if payload["type"] == "turn_end" {
                eprintln!("turn_end: {payload}");
            }
            events.push((name, payload.clone()));
            match payload["type"].as_str() {
                Some("delta")
                    if abort_delta.is_some_and(|needle| {
                        payload["text"].as_str().is_some_and(|text| text.contains(needle))
                    }) =>
                {
                    self.runtime.abort(&self.session_id);
                }
                Some("approval") if auto != Auto::Manual => {
                    let id = payload["request"]["id"].as_str().unwrap_or("").to_string();
                    let decision = if auto == Auto::Approve {
                        Decision::Approved { trust_prefix: None }
                    } else {
                        Decision::Rejected
                    };
                    self.approvals.resolve(&id, decision);
                }
                Some("turn_end") => break,
                _ => {}
            }
        }
        events
    }

    /// Mirror `agent_regenerate`: drop the answer tail and reuse the persisted last user row.
    pub async fn run_reuse_last(&mut self) -> Vec<(String, Value)> {
        self.turn += 1;
        let turn_id = format!("turn_{}", self.turn);
        weft_studio_lib::db::messages::mark_tail_superseded(&self.db, &self.session_id).unwrap();
        self.runtime.prepare_turn(&self.session_id);
        let agent = Agent {
            db: self.db.clone(),
            runtime: self.runtime.clone(),
            approvals: self.approvals.clone(),
            sink: Arc::new(ChannelSink(self.tx.clone())),
            mcp: self.mcp.clone(),
            store: self.store.clone(),
            media: self.jobs.clone(),
        };
        let session_id = self.session_id.clone();
        tokio::spawn(async move {
            agent.run_reuse_last(session_id, turn_id).await;
        });
        let mut events = Vec::new();
        loop {
            let next = tokio::time::timeout(Duration::from_secs(30), self.rx.recv()).await;
            let Ok(Some((name, payload))) = next else { break };
            events.push((name, payload.clone()));
            if payload["type"] == "turn_end" {
                break;
            }
        }
        events
    }

    /// Where a stored `rel_path` really lives: generated media uses `weft_media/` inside
    /// the bound folder, while a pure-chat job lands under the app-data attachment store.
    pub fn media_path(&self, rel: &str) -> PathBuf {
        if rel.starts_with("attachments/") {
            let appdata = self.store.root().parent().unwrap_or(self.store.root());
            return join_rel(appdata, rel);
        }
        join_rel(&self.dir, rel)
    }

    pub fn path(&self, rel: &str) -> PathBuf {
        join_rel(&self.dir, rel)
    }

    pub fn read(&self, rel: &str) -> String {
        std::fs::read_to_string(self.path(rel)).unwrap_or_default()
    }

    pub fn turn_id(events: &[(String, Value)]) -> String {
        events
            .iter()
            .rev()
            .find_map(|(_, payload)| {
                if payload["type"] == "turn_end" {
                    payload["turn_id"].as_str().map(str::to_string)
                } else {
                    None
                }
            })
            .unwrap_or_default()
    }

    pub fn tools(events: &[(String, Value)]) -> Vec<Value> {
        events
            .iter()
            .filter(|(_, payload)| payload["type"] == "tool")
            .map(|(_, payload)| payload["tool"].clone())
            .collect()
    }

    pub fn status(events: &[(String, Value)]) -> String {
        events
            .iter()
            .rev()
            .find_map(|(_, payload)| {
                if payload["type"] == "turn_end" {
                    payload["status"].as_str().map(str::to_string)
                } else {
                    None
                }
            })
            .unwrap_or_default()
    }

    pub fn count_type(events: &[(String, Value)], kind: &str, event: &str) -> usize {
        events
            .iter()
            .filter(|(name, payload)| name == event && payload["type"] == kind)
            .count()
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}
