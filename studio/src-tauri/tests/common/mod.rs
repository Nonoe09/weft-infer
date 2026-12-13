// Shared harness for the ReAct end-to-end tests: a tiny OpenAI-compatible mock engine,
// a channel-backed event sink, and a workspace with real files on disk.

#![allow(dead_code)]

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

use weft_studio_lib::agent::{Agent, AgentSink};
use weft_studio_lib::approval::{Approvals, Decision};
use weft_studio_lib::db::{profiles, sessions, Db};
use weft_studio_lib::models::{PermissionMode, ProfileInput};
use weft_studio_lib::runtime::SessionRuntime;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Auto {
    Approve,
    Reject,
    Manual,
}

#[derive(Default, Clone)]
pub struct Script {
    pub frames: Vec<String>,
    pub hang: bool,
}

pub fn text_script(text: &str) -> Script {
    Script {
        frames: vec![
            json!({"choices": [{"delta": {"content": text}, "finish_reason": null}]}).to_string(),
            json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}).to_string(),
        ],
        hang: false,
    }
}

pub fn reasoning_script(reasoning: &str, text: &str) -> Script {
    Script {
        frames: vec![
            json!({"choices": [{"delta": {"reasoning_content": reasoning}, "finish_reason": null}]})
                .to_string(),
            json!({"choices": [{"delta": {"content": text}, "finish_reason": null}]}).to_string(),
            json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}).to_string(),
        ],
        hang: false,
    }
}

pub fn reasoning_tool_script(reasoning: &str, call_id: &str, name: &str, args: Value) -> Script {
    Script {
        frames: vec![
            json!({"choices": [{"delta": {"reasoning_content": reasoning}, "finish_reason": null}]})
                .to_string(),
            json!({"choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": call_id,
                "function": {"name": name, "arguments": args.to_string()}
            }]}, "finish_reason": null}]})
            .to_string(),
            json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}).to_string(),
        ],
        hang: false,
    }
}

pub fn tool_script(call_id: &str, name: &str, args: Value) -> Script {
    Script {
        frames: vec![
            json!({"choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": call_id,
                "function": {"name": name, "arguments": args.to_string()}
            }]}, "finish_reason": null}]})
            .to_string(),
            json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}).to_string(),
        ],
        hang: false,
    }
}

pub fn hang_script(text: &str) -> Script {
    Script {
        frames: vec![json!({"choices": [{"delta": {"content": text}, "finish_reason": null}]})
            .to_string()],
        hang: true,
    }
}

pub struct MockEngine {
    pub base_url: String,
    queue: Arc<Mutex<VecDeque<Script>>>,
    pub requests: Arc<Mutex<Vec<Value>>>,
}

impl MockEngine {
    pub async fn start(context_length: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock engine");
        let addr = listener.local_addr().expect("mock addr");
        let queue: Arc<Mutex<VecDeque<Script>>> = Arc::new(Mutex::new(VecDeque::new()));
        let requests: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let q = queue.clone();
        let r = requests.clone();
        tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else { break };
                let q = q.clone();
                let r = r.clone();
                tokio::spawn(async move {
                    serve(socket, q, r, context_length).await;
                });
            }
        });
        Self {
            base_url: format!("http://{addr}"),
            queue,
            requests,
        }
    }

    pub fn push(&self, script: Script) {
        self.queue.lock().unwrap().push_back(script);
    }

    pub fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    pub fn last_request(&self) -> Option<Value> {
        self.requests.lock().unwrap().last().cloned()
    }
}

async fn read_request(socket: &mut TcpStream) -> (String, Vec<u8>) {
    let mut data = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = match socket.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        data.extend_from_slice(&buf[..n]);
        let Some(pos) = find_headers_end(&data) else { continue };
        let head = String::from_utf8_lossy(&data[..pos]).to_string();
        let length = head
            .lines()
            .find_map(|line| {
                let lower = line.to_lowercase();
                lower
                    .strip_prefix("content-length:")
                    .and_then(|value| value.trim().parse::<usize>().ok())
            })
            .unwrap_or(0);
        let body_start = pos + 4;
        while data.len() < body_start + length {
            match socket.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => data.extend_from_slice(&buf[..n]),
            }
        }
        let path = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .unwrap_or("/")
            .to_string();
        let body = data[body_start..].to_vec();
        return (path, body);
    }
    ("/".to_string(), Vec::new())
}

fn find_headers_end(data: &[u8]) -> Option<usize> {
    data.windows(4).position(|window| window == b"\r\n\r\n")
}

async fn respond_json(socket: &mut TcpStream, body: Value) {
    let text = body.to_string();
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        text.len(),
        text
    );
    let _ = socket.write_all(response.as_bytes()).await;
    let _ = socket.shutdown().await;
}

async fn serve(
    mut socket: TcpStream,
    queue: Arc<Mutex<VecDeque<Script>>>,
    requests: Arc<Mutex<Vec<Value>>>,
    context_length: usize,
) {
    let (path, body) = read_request(&mut socket).await;
    if path.starts_with("/health") {
        respond_json(&mut socket, json!({"status": "ready", "model": "mock-7b"})).await;
        return;
    }
    if path.starts_with("/v1/models") {
        respond_json(
            &mut socket,
            json!({"object": "list", "data": [{"id": "mock-7b", "context_length": context_length}]}),
        )
        .await;
        return;
    }
    if !path.starts_with("/v1/chat/completions") {
        respond_json(&mut socket, json!({"error": {"message": "not found"}})).await;
        return;
    }
    if let Ok(value) = serde_json::from_slice::<Value>(&body) {
        requests.lock().unwrap().push(value);
    }
    let script = queue.lock().unwrap().pop_front().unwrap_or_else(|| text_script("done"));
    let _ = socket
        .write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        )
        .await;
    for frame in &script.frames {
        let _ = socket.write_all(format!("data: {frame}\n\n").as_bytes()).await;
        let _ = socket.flush().await;
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    if script.hang {
        tokio::time::sleep(Duration::from_secs(10)).await;
        return;
    }
    let _ = socket.write_all(b"data: [DONE]\n\n").await;
    let _ = socket.shutdown().await;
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
