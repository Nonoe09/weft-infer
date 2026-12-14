// Model Context Protocol client: discovery and invocation of external tool servers.
//
// Two transports share one shape (`request` / `notify` / `shutdown`), so the agent never
// branches on how a server is reached. Every exposed tool is renamed to
// `mcp__<server>__<tool>` — a stable, OpenAI-safe identifier that also tells the model (and
// the transcript) which server answered.

mod http;
mod naming;
mod stdio;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{json, Value};

use crate::db::mcp::McpServer;
use crate::db::Db;
use crate::models::{McpTestReport, PermissionMode};

use naming::{flatten_content, parse_tools, safe_name, slugify, spec};

const PROTOCOL_VERSION: &str = "2024-11-05";

/// JSON-RPC reply, reduced to the two outcomes the caller cares about.
pub struct RpcReply {
    result: Option<Value>,
    error: Option<String>,
}

impl RpcReply {
    fn from_value(value: Value) -> Self {
        let error = value
            .get("error")
            .map(|err| {
                err.get("message")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| err.to_string())
            });
        Self { result: value.get("result").cloned(), error }
    }

    fn into_result(self) -> Result<Value, String> {
        match self {
            Self { error: Some(error), .. } => Err(error),
            Self { result: Some(result), .. } => Ok(result),
            Self { result: None, error: None } => Ok(Value::Null),
        }
    }
}

enum Conn {
    Stdio(stdio::StdioConn),
    Http(http::HttpConn),
}

impl Conn {
    async fn request(&self, method: &str, params: Value) -> Result<Value, String> {
        let reply = match self {
            Self::Stdio(conn) => conn.request(method, params).await?,
            Self::Http(conn) => conn.request(method, params).await?,
        };
        reply.into_result()
    }

    async fn notify(&self, method: &str, params: Value) -> Result<(), String> {
        match self {
            Self::Stdio(conn) => conn.notify(method, params).await,
            Self::Http(conn) => conn.notify(method, params).await,
        }
    }

    fn shutdown(&self) {
        match self {
            Self::Stdio(conn) => conn.shutdown(),
            Self::Http(conn) => conn.shutdown(),
        }
    }
}

/// One tool as the server described it.
#[derive(Clone, Debug)]
pub struct ToolInfo {
    pub name: String,
    pub description: String,
    pub schema: Value,
    pub read_only: bool,
}

/// What the agent needs to know about an injected name.
#[derive(Clone, Debug)]
pub struct ToolMeta {
    pub server_id: String,
    pub server_name: String,
    pub tool: String,
    pub read_only: bool,
}

struct Serving {
    server: McpServer,
    conn: Conn,
    tools: Vec<ToolInfo>,
}

/// Result of a discovery pass: OpenAI specs to advertise plus their resolved metadata.
#[derive(Default)]
pub struct Catalog {
    pub specs: Vec<Value>,
    pub names: Vec<String>,
    pub errors: Vec<String>,
}

pub struct McpManager {
    cache: tokio::sync::Mutex<HashMap<String, Arc<Serving>>>,
    /// Sync mirror of the last catalog so the tool loop can classify a call cheaply.
    meta: Mutex<HashMap<String, ToolMeta>>,
}

impl Default for McpManager {
    fn default() -> Self {
        Self::new()
    }
}

impl McpManager {
    pub fn new() -> Self {
        Self {
            cache: tokio::sync::Mutex::new(HashMap::new()),
            meta: Mutex::new(HashMap::new()),
        }
    }

    /// Connect (or reuse) one server and complete the MCP handshake.
    async fn serving(&self, server: &McpServer) -> Result<Arc<Serving>, String> {
        let mut cache = self.cache.lock().await;
        if let Some(existing) = cache.get(&server.id) {
            if existing.server.updated_at == server.updated_at
                && existing.server.enabled == server.enabled
            {
                return Ok(existing.clone());
            }
            existing.conn.shutdown();
            cache.remove(&server.id);
        }
        let conn = match server.transport.as_str() {
            "http" => Conn::Http(http::HttpConn::new(server)?),
            _ => Conn::Stdio(stdio::StdioConn::spawn(server)?),
        };
        let serving = Arc::new(Serving { server: server.clone(), conn, tools: Vec::new() });
        // Handshake must succeed before the server is considered usable.
        let init = serving
            .conn
            .request(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": { "name": "weft-studio", "version": env!("CARGO_PKG_VERSION") }
                }),
            )
            .await
            .map_err(|e| format!("{}: initialize failed: {e}", server.name))?;
        let _ = init;
        serving
            .conn
            .notify("notifications/initialized", json!({}))
            .await?;
        let listed = serving
            .conn
            .request("tools/list", json!({}))
            .await
            .map_err(|e| format!("{}: tools/list failed: {e}", server.name))?;
        let tools = parse_tools(&listed);
        // `serving` is still the only owner here, so replacing it is a plain move.
        let serving = Arc::new(Serving {
            server: server.clone(),
            conn: match Arc::try_unwrap(serving) {
                Ok(inner) => inner.conn,
                Err(_) => return Err("internal: MCP connection escaped its lock".into()),
            },
            tools,
        });
        cache.insert(server.id.clone(), serving.clone());
        Ok(serving)
    }

    /// Advertise every enabled, reachable server. In `plan` mode only tools that declare
    /// `readOnlyHint == true` are injected, so a read-only session cannot even see a writer.
    pub async fn catalog(&self, db: &Db, mode: PermissionMode) -> Catalog {
        let mut servers = crate::db::mcp::enabled(db).unwrap_or_default();
        servers.sort_by(|a, b| {
            a.name
                .to_lowercase()
                .cmp(&b.name.to_lowercase())
                .then_with(|| a.name.cmp(&b.name))
                .then_with(|| a.id.cmp(&b.id))
        });
        let mut catalog = Catalog::default();
        let mut meta = HashMap::new();
        for server in servers {
            match self.serving(&server).await {
                Ok(serving) => {
                    let slug = slugify(&server.name);
                    for tool in &serving.tools {
                        if !mode.allows_writes() && !tool.read_only {
                            continue;
                        }
                        let safe = safe_name(&slug, &tool.name, &mut catalog.names);
                        catalog.specs.push(spec(&safe, tool));
                        catalog.names.push(safe.clone());
                        meta.insert(
                            safe,
                            ToolMeta {
                                server_id: server.id.clone(),
                                server_name: server.name.clone(),
                                tool: tool.name.clone(),
                                read_only: tool.read_only,
                            },
                        );
                    }
                }
                Err(error) => catalog.errors.push(error),
            }
        }
        *self.meta.lock().unwrap_or_else(|e| e.into_inner()) = meta;
        catalog
    }

    pub fn meta(&self, name: &str) -> Option<ToolMeta> {
        self.meta
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .cloned()
    }

    pub async fn call(&self, db: &Db, name: &str, arguments: &Value) -> Result<String, String> {
        let Some(meta) = self.meta(name) else {
            return Err(format!("`{name}` is not an available MCP tool"));
        };
        let server = crate::db::mcp::get(db, &meta.server_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("MCP server '{}' no longer exists", meta.server_name))?;
        let serving = self.serving(&server).await?;
        let result = serving
            .conn
            .request(
                "tools/call",
                json!({ "name": meta.tool, "arguments": arguments }),
            )
            .await?;
        let is_error = result.get("isError").and_then(Value::as_bool).unwrap_or(false);
        let text = flatten_content(&result);
        if is_error {
            return Err(if text.is_empty() { "the MCP tool reported an error".into() } else { text });
        }
        Ok(text)
    }

    /// Connect, list tools and report — used by the manager dialog's "test" button.
    pub async fn test(db: &Db, id: &str) -> McpTestReport {
        let started = Instant::now();
        let mut report = McpTestReport {
            ok: false,
            server: String::new(),
            protocol: String::new(),
            tools: Vec::new(),
            latency_ms: 0,
            error: String::new(),
        };
        let Some(server) = crate::db::mcp::get(db, id).unwrap_or(None) else {
            report.error = "server not found".into();
            return report;
        };
        report.server = server.name.clone();
        let conn = match server.transport.as_str() {
            "http" => http::HttpConn::new(&server).map(Conn::Http),
            _ => stdio::StdioConn::spawn(&server).map(Conn::Stdio),
        };
        let conn = match conn {
            Ok(conn) => conn,
            Err(error) => {
                report.error = error;
                return report;
            }
        };
        let outcome = async {
            let init = conn
                .request(
                    "initialize",
                    json!({
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": { "name": "weft-studio", "version": env!("CARGO_PKG_VERSION") }
                    }),
                )
                .await?;
            let _ = init;
            conn.notify("notifications/initialized", json!({})).await?;
            conn.request("tools/list", json!({})).await
        }
        .await;
        match outcome {
            Ok(listed) => {
                report.protocol = PROTOCOL_VERSION.to_string();
                report.tools = parse_tools(&listed).into_iter().map(|tool| tool.name).collect();
                report.ok = true;
            }
            Err(error) => report.error = error,
        }
        conn.shutdown();
        report.latency_ms = started.elapsed().as_millis() as u64;
        report
    }

    /// Drop one server's connection (save/disable/delete) or all of them (quit).
    pub async fn invalidate(&self, id: Option<&str>) {
        let mut cache = self.cache.lock().await;
        match id {
            Some(id) => {
                if let Some(serving) = cache.remove(id) {
                    serving.conn.shutdown();
                }
            }
            None => {
                for (_, serving) in cache.drain() {
                    serving.conn.shutdown();
                }
            }
        }
    }

    pub async fn shutdown(&self) {
        self.invalidate(None).await;
        self.meta.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

