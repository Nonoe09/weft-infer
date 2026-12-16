// The mock engine and the scripted replies used by every e2e test.

#![allow(dead_code)]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// Upper bound for cancellation reactions so Windows/CI scheduling jitter cannot flake.
pub const CANCEL_BOUND: Duration = Duration::from_millis(2500);

/// Bounded condition polling for asynchronous integration tests (no fixed sleeps).
pub async fn wait_until<F>(timeout: Duration, mut ready: F) -> bool
where
    F: FnMut() -> bool,
{
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if ready() {
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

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
    /// Never send response headers or a first byte (simulates a stuck prefill/network).
    pub hang_headers: bool,
}

pub fn hang_headers_script() -> Script {
    Script { hang_headers: true, ..Default::default() }
}

pub fn text_script(text: &str) -> Script {
    Script {
        frames: vec![
            json!({"choices": [{"delta": {"content": text}, "finish_reason": null}]}).to_string(),
            json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}).to_string(),
        ],
        hang: false,
        hang_headers: false,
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
        hang_headers: false,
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
        hang_headers: false,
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
        hang_headers: false,
    }
}

pub fn hang_script(text: &str) -> Script {
    Script {
        frames: vec![json!({"choices": [{"delta": {"content": text}, "finish_reason": null}]})
            .to_string()],
        hang: true,
        hang_headers: false,
    }
}

#[derive(Clone)]
pub struct MockEngine {
    pub base_url: String,
    queue: Arc<Mutex<VecDeque<Script>>>,
    pub requests: Arc<Mutex<Vec<Value>>>,
    hang_tokenize: Arc<AtomicBool>,
    tokenize_requests: Arc<AtomicUsize>,
}

impl MockEngine {
    pub async fn start(context_length: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock engine");
        let addr = listener.local_addr().expect("mock addr");
        let queue: Arc<Mutex<VecDeque<Script>>> = Arc::new(Mutex::new(VecDeque::new()));
        let requests: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let q = queue.clone();
        let r = requests.clone();
        let hang_tokenize = Arc::new(AtomicBool::new(false));
        let ht = hang_tokenize.clone();
        let tokenize_requests = Arc::new(AtomicUsize::new(0));
        let tr = tokenize_requests.clone();
        tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else { break };
                let q = q.clone();
                let r = r.clone();
                let ht = ht.clone();
                let tr = tr.clone();
                tokio::spawn(async move {
                    serve(socket, q, r, context_length, ht, tr).await;
                });
            }
        });
        Self {
            base_url: format!("http://{addr}"),
            queue,
            requests,
            hang_tokenize,
            tokenize_requests,
        }
    }

    pub fn push(&self, script: Script) {
        self.queue.lock().unwrap().push_back(script);
    }

    /// Make the next `/v1/tokenize` request hang for 30s (simulates stuck prep).
    pub fn hang_tokenize_once(&self) {
        self.hang_tokenize.store(true, Ordering::SeqCst);
    }

    pub fn tokenize_request_count(&self) -> usize {
        self.tokenize_requests.load(Ordering::SeqCst)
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
    hang_tokenize: Arc<AtomicBool>,
    tokenize_requests: Arc<AtomicUsize>,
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
    if path.starts_with("/v1/tokenize") {
        tokenize_requests.fetch_add(1, Ordering::SeqCst);
        if hang_tokenize.swap(false, Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_secs(30)).await;
            return;
        }
        let value: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
        let count = |text: &str| -> usize {
            let total = text.chars().count();
            let ascii = text.chars().filter(|ch| ch.is_ascii()).count();
            let wide = total.saturating_sub(ascii);
            (ascii / 4 + wide).max(1)
        };
        let counts: Vec<usize> = if let Some(items) = value.get("texts").and_then(Value::as_array) {
            items
                .iter()
                .map(|v| count(v.as_str().unwrap_or("")))
                .collect()
        } else if let Some(text) = value.get("text").and_then(Value::as_str) {
            vec![count(text)]
        } else if value.get("messages").is_some() {
            vec![count(&value["messages"].to_string())]
        } else {
            Vec::new()
        };
        let total: usize = counts.iter().sum();
        respond_json(
            &mut socket,
            json!({"counts": counts, "total": total, "model": "mock-7b"}),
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
    if script.hang_headers {
        tokio::time::sleep(Duration::from_secs(30)).await;
        return;
    }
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

