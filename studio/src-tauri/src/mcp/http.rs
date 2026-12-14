// `http` MCP transport: Streamable HTTP.
//
// One POST per JSON-RPC message. The response may be plain JSON or an SSE stream, and the
// server may hand back an `Mcp-Session-Id` that every later request must echo. Configured
// headers (an Authorization token, say) are attached verbatim and never logged.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::sync::Mutex;

use super::{McpServer, RpcReply};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

pub struct HttpConn {
    client: reqwest::Client,
    url: String,
    headers: BTreeMap<String, String>,
    session: Mutex<Option<String>>,
    next_id: AtomicU64,
}

impl HttpConn {
    pub fn new(server: &McpServer) -> Result<Self, String> {
        if !server.url.starts_with("http://") && !server.url.starts_with("https://") {
            return Err(format!("'{}' is not an http(s) URL", server.url));
        }
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            client,
            url: server.url.trim_end_matches('/').to_string(),
            headers: server.headers.clone(),
            session: Mutex::new(None),
            next_id: AtomicU64::new(1),
        })
    }

    async fn send(&self, body: &Value) -> Result<reqwest::Response, String> {
        let mut request = self
            .client
            .post(&self.url)
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream")
            .json(body);
        for (key, value) in &self.headers {
            request = request.header(key, value);
        }
        if let Some(session) = self.session.lock().await.clone() {
            request = request.header("mcp-session-id", session);
        }
        let response = request.send().await.map_err(|e| format!("request failed: {e}"))?;
        if let Some(session) = response.headers().get("mcp-session-id") {
            if let Ok(text) = session.to_str() {
                *self.session.lock().await = Some(text.to_string());
            }
        }
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            let text: String = text.chars().take(300).collect();
            return Err(format!("{status}: {text}"));
        }
        Ok(response)
    }

    pub async fn request(&self, method: &str, params: Value) -> Result<RpcReply, String> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let body = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        let response = self.send(&body).await?;
        let sse = response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .map(|value| value.contains("text/event-stream"))
            .unwrap_or(false);
        if !sse {
            let value: Value = response
                .json()
                .await
                .map_err(|e| format!("invalid JSON response: {e}"))?;
            return Ok(RpcReply::from_value(value));
        }
        self.read_sse(response, id).await
    }

    /// The stream may carry notifications before the reply; scan until the matching id.
    async fn read_sse(&self, response: reqwest::Response, id: u64) -> Result<RpcReply, String> {
        let mut stream = response.bytes_stream();
        let mut buffer = String::new();
        let deadline = tokio::time::Instant::now() + REQUEST_TIMEOUT;
        loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return Err("the SSE stream did not deliver a response in time".into());
            }
            let chunk = tokio::time::timeout(remaining, stream.next()).await;
            let Some(chunk) = (match chunk {
                Ok(next) => next,
                Err(_) => return Err("the SSE stream timed out".into()),
            }) else {
                return Err("the SSE stream closed before a response arrived".into());
            };
            let bytes = chunk.map_err(|e| format!("stream error: {e}"))?;
            buffer.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(newline) = buffer.find('\n') {
                let line = buffer[..newline].trim_end_matches('\r').to_string();
                buffer.drain(..=newline);
                let Some(payload) = line.strip_prefix("data:") else { continue };
                let payload = payload.trim();
                if payload.is_empty() || payload == "[DONE]" {
                    continue;
                }
                let Ok(value) = serde_json::from_str::<Value>(payload) else { continue };
                let matches = value.get("id").and_then(Value::as_u64) == Some(id);
                if matches {
                    return Ok(RpcReply::from_value(value));
                }
            }
        }
    }

    pub async fn notify(&self, method: &str, params: Value) -> Result<(), String> {
        let body = json!({ "jsonrpc": "2.0", "method": method, "params": params });
        let _ = self.send(&body).await?;
        Ok(())
    }

    pub fn shutdown(&self) {
        // Stateless: nothing to terminate. Present so both transports share one shape.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::mcp::McpServer;

    fn server(url: &str) -> McpServer {
        McpServer {
            id: "m".into(),
            name: "m".into(),
            transport: "http".into(),
            command: String::new(),
            args: Vec::new(),
            env: BTreeMap::new(),
            url: url.into(),
            headers: BTreeMap::new(),
            enabled: true,
            created_at: 0,
            updated_at: 0,
        }
    }

    #[test]
    fn rejects_a_non_http_url() {
        assert!(HttpConn::new(&server("ftp://x")).is_err());
        assert!(HttpConn::new(&server("not a url")).is_err());
        assert!(HttpConn::new(&server("http://127.0.0.1:1/mcp")).is_ok());
    }
}
