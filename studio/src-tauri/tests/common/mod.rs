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
use weft_studio_lib::db::{profiles, sessions, Db};
use weft_studio_lib::models::{PermissionMode, ProfileInput};
use weft_studio_lib::mcp::McpManager;
use weft_studio_lib::runtime::SessionRuntime;

mod mock;
pub use mock::*;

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
            let path = dir.join(rel);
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
        Self {
            engine,
            db,
            runtime: Arc::new(SessionRuntime::default()),
            approvals: Arc::new(Approvals::new()),
            session_id: session.id,
            dir,
            mcp: Arc::new(McpManager::new()),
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
        Self {
            engine,
            db,
            runtime: Arc::new(SessionRuntime::default()),
            approvals: Arc::new(Approvals::new()),
            session_id: session.id,
            dir,
            mcp: Arc::new(McpManager::new()),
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
        self.turn += 1;
        let turn_id = format!("turn_{}", self.turn);
        let agent = Agent {
            db: self.db.clone(),
            runtime: self.runtime.clone(),
            approvals: self.approvals.clone(),
            sink: Arc::new(ChannelSink(self.tx.clone())),
            mcp: self.mcp.clone(),
        };
        let session_id = self.session_id.clone();
        let prompt = prompt.to_string();
        tokio::spawn(async move {
            agent.run(session_id, prompt, turn_id).await;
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

    pub async fn run_and_abort(&mut self, prompt: &str, after: Duration) -> Vec<(String, Value)> {
        let runtime = self.runtime.clone();
        let session_id = self.session_id.clone();
        tokio::spawn(async move {
            tokio::time::sleep(after).await;
            runtime.abort(&session_id);
        });
        self.run(prompt, Auto::Manual).await
    }

    pub fn read(&self, rel: &str) -> String {
        std::fs::read_to_string(self.dir.join(rel)).unwrap_or_default()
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
