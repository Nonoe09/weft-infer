// End-to-end MCP tests: a real child process speaking JSON-RPC over stdio, plus a real
// loopback HTTP server answering plain JSON and SSE. No mocked transport: the same client
// code the app ships is exercised here.

mod common;

use std::collections::BTreeMap;
use std::time::Duration;

use common::{text_script, tool_script, wait_until, Auto, Harness};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use weft_studio_lib::db::{audit, mcp as mcp_db, sessions};
use weft_studio_lib::models::{McpServerInput, PermissionMode};

/// Python fixture interpreter (`python` on Windows runners).
fn python_exe() -> &'static str {
    if cfg!(windows) { "python" } else { "python3" }
}

/// A minimal MCP server. `echo` is explicitly read-only; `bump` writes a file and declares
/// no annotation, so it must always need a human.
const SERVER_PY: &str = r#"
import json, os, sys

def send(obj):
    sys.stdout.buffer.write((json.dumps(obj) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()

with open(os.environ["PIDFILE"], "w", encoding="utf-8", newline="\n") as pid_file:
    pid_file.write(str(os.getpid()))

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    if "id" not in msg:
        continue                      # notifications/initialized
    rid = msg["id"]
    method = msg.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "qa-stdio", "version": "1"}}})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": rid, "result": {"tools": [
            {"name": "echo", "description": "repeat the text",
             "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
             "annotations": {"readOnlyHint": True}},
            {"name": "bump", "description": "append a line to a file",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}}]}})
    elif method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "echo":
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "content": [{"type": "text", "text": "echo:" + str(args.get("text", ""))}]}})
        elif name == "bump":
            with open(args.get("path", os.devnull), "ab") as handle:
                handle.write(b"bump\n")
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "content": [{"type": "text", "text": "bumped"}]}})
        else:
            send({"jsonrpc": "2.0", "id": rid, "error": {"message": "unknown tool"}})
    else:
        send({"jsonrpc": "2.0", "id": rid, "error": {"message": "unknown method"}})
"#;

fn stdio_server(dir: &std::path::Path) -> (String, std::path::PathBuf) {
    let script = dir.join("mcp_server.py");
    std::fs::write(&script, SERVER_PY).unwrap();
    let pidfile = dir.join("server.pid");
    (script.to_string_lossy().to_string(), pidfile)
}

fn server_input(name: &str, command: &str, args: Vec<String>, pidfile: &std::path::Path) -> McpServerInput {
    let mut env = BTreeMap::new();
    env.insert("PIDFILE".to_string(), pidfile.to_string_lossy().to_string());
    McpServerInput {
        id: None,
        name: name.into(),
        transport: "stdio".into(),
        command: command.into(),
        args,
        url: String::new(),
        env: Some(env),
        headers: None,
        enabled: Some(true),
    }
}

#[tokio::test]
async fn stdio_server_is_discovered_called_and_reaped() {
    let mut h = Harness::chat("mock-7b").await;
    let (script, pidfile) = stdio_server(&h.dir);
    let saved = mcp_db::upsert(
        &h.db,
        &server_input("qa stdio", python_exe(), vec![script], &pidfile),
    )
    .unwrap();

    // Read-only tool: no approval, and it is injected even in pure chat.
    h.engine.push(tool_script(
        "call_echo",
        "mcp__qa_stdio__echo",
        json!({ "text": "hi" }),
    ));
    h.engine.push(text_script("done"));
    let events = h.run("use the echo tool", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    let tools = Harness::tools(&events);
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["name"], "mcp__qa_stdio__echo");
    assert_eq!(tools[0]["status"], "ok");
    assert_eq!(tools[0]["decision"], "auto", "readOnlyHint must skip the dialog");
    assert!(tools[0]["output"].as_str().unwrap().contains("echo:hi"));

    let request = h.engine.last_request().expect("a model request was made");
    let names: Vec<&str> = request["tools"]
        .as_array()
        .map(|list| {
            list.iter()
                .filter_map(|t| t["function"]["name"].as_str())
                .collect()
        })
        .unwrap_or_default();
    assert!(names.contains(&"mcp__qa_stdio__echo"));
    assert!(names.contains(&"mcp__qa_stdio__bump"));

    // The audit ledger names the tool.
    let ledger = audit::list(&h.db, &h.session_id, 20).unwrap();
    assert!(ledger.iter().any(|row| row.tool_name == "mcp__qa_stdio__echo"));

    // Writing tool under `ask`: the dialog is shown and the approval is honoured.
    let target = h.dir.join("bumped.txt");
    h.engine.push(tool_script(
        "call_bump",
        "mcp__qa_stdio__bump",
        json!({ "path": target.to_string_lossy() }),
    ));
    h.engine.push(text_script("ok"));
    let events = h.run("append a line", Auto::Approve).await;
    let approval = events
        .iter()
        .find(|(_, payload)| payload["type"] == "approval")
        .expect("a non-read-only MCP call must ask");
    let label = approval.1["request"]["tool_name"].as_str().unwrap();
    assert!(label.contains("[MCP: qa stdio]"), "{label}");
    assert_eq!(approval.1["request"]["trustable"], false);
    assert_eq!(Harness::tools(&events)[0]["decision"], "approved");
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "bump\n", "LF file content on every host");

    // Rejecting must reach the model as a refusal, and must not touch the file.
    let target2 = h.dir.join("rejected.txt");
    h.engine.push(tool_script(
        "call_bump2",
        "mcp__qa_stdio__bump",
        json!({ "path": target2.to_string_lossy() }),
    ));
    h.engine.push(text_script("ok"));
    let events = h.run("append again", Auto::Reject).await;
    assert_eq!(Harness::tools(&events)[0]["status"], "rejected");
    assert!(!target2.exists());

    // plan mode: the writer is not even advertised, and a stray call is refused.
    h.update_session(sessions::SessionPatch {
        permission_mode: Some("plan".into()),
        ..Default::default()
    });
    h.engine.push(tool_script(
        "call_bump3",
        "mcp__qa_stdio__bump",
        json!({ "path": target2.to_string_lossy() }),
    ));
    h.engine.push(text_script("ok"));
    let events = h.run("try to write in plan mode", Auto::Approve).await;
    let request = h.engine.last_request().unwrap();
    let names: Vec<&str> = request["tools"]
        .as_array()
        .map(|list| list.iter().filter_map(|t| t["function"]["name"].as_str()).collect())
        .unwrap_or_default();
    assert!(!names.contains(&"mcp__qa_stdio__bump"), "plan hides writers: {names:?}");
    assert_eq!(Harness::tools(&events)[0]["status"], "error");
    assert_eq!(Harness::tools(&events)[0]["decision"], "refused");

    // Shutdown must terminate the child, not orphan it.
    let pid: i32 = std::fs::read_to_string(&pidfile).unwrap().trim().parse().unwrap();
    assert!(process_alive(pid), "the server should be running");
    h.mcp.shutdown().await;
    let exited = wait_until(Duration::from_secs(15), || !process_alive(pid)).await;
    assert!(exited, "shutdown left the MCP child alive (pid {pid})");

    let _ = std::fs::remove_dir_all(&h.dir);
    let _ = mcp_db::delete(&h.db, &saved.id);
}

#[cfg(unix)]
fn process_alive(pid: i32) -> bool {
    unsafe { libc::kill(pid, 0) == 0 }
}

#[cfg(windows)]
fn process_alive(pid: i32) -> bool {
    let needle = format!("\"{pid}\"");
    std::process::Command::new("tasklist").args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
        .output().map(|out| String::from_utf8_lossy(&out.stdout).split(',').any(|v| v.trim() == needle))
        .unwrap_or(false)
}

/// One loopback server answering both a JSON endpoint and an SSE endpoint.
async fn http_server() -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else { break };
            tokio::spawn(async move {
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let (path, body) = loop {
                    let n = match socket.read(&mut buf).await {
                        Ok(0) | Err(_) => break ("".to_string(), Vec::new()),
                        Ok(n) => n,
                    };
                    raw.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&raw).to_string();
                    let Some(head) = text.find("\r\n\r\n") else { continue };
                    let head_text = &text[..head];
                    let path = head_text
                        .lines()
                        .next()
                        .and_then(|line| line.split_whitespace().nth(1))
                        .unwrap_or("/")
                        .to_string();
                    let length: usize = head_text
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .and_then(|value| value.trim().parse().ok())
                        })
                        .unwrap_or(0);
                    while raw.len() < head + 4 + length {
                        match socket.read(&mut buf).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => raw.extend_from_slice(&buf[..n]),
                        }
                    }
                    break (path, raw[head + 4..].to_vec());
                };
                let request: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let method = request["method"].as_str().unwrap_or("");
                let id = request["id"].clone();
                if request["id"].is_null() {
                    let _ = socket
                        .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                    return;
                }
                let result = match method {
                    "initialize" => json!({ "protocolVersion": "2024-11-05", "capabilities": {} }),
                    "tools/list" => json!({ "tools": [{
                        "name": "lookup",
                        "description": "read something",
                        "inputSchema": {"type":"object","properties":{"q":{"type":"string"}}},
                        "annotations": {"readOnlyHint": true}
                    }]}),
                    "tools/call" => json!({ "content": [{
                        "type": "text",
                        "text": format!("lookup:{}", request["params"]["arguments"]["q"].as_str().unwrap_or(""))
                    }]}),
                    _ => json!({ "error": { "message": "unknown method" } }),
                };
                let payload = json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string();
                if path.starts_with("/sse") {
                    let body = format!("event: message\ndata: {payload}\n\n");
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: sess-1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                } else {
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                        payload.len()
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                }
                let _ = socket.shutdown().await;
            });
        }
    });
    (format!("http://{addr}"), handle)
}

fn http_input(name: &str, url: &str) -> McpServerInput {
    McpServerInput {
        id: None,
        name: name.into(),
        transport: "http".into(),
        command: String::new(),
        args: Vec::new(),
        url: url.into(),
        env: None,
        headers: None,
        enabled: Some(true),
    }
}

#[tokio::test]
async fn http_json_and_sse_transports_both_work() {
    let (base, handle) = http_server().await;
    for (path, label) in [("/json", "http json"), ("/sse", "http sse")] {
        let mut h = Harness::chat("mock-7b").await;
        let slug = label.replace(' ', "_");
        let tool = format!("mcp__{slug}__lookup");
        mcp_db::upsert(&h.db, &http_input(label, &format!("{base}{path}"))).unwrap();

        h.engine.push(tool_script("call_lookup", &tool, json!({ "q": "hello" })));
        h.engine.push(text_script("done"));
        let events = h.run("look it up", Auto::Approve).await;
        assert_eq!(Harness::status(&events), "done", "{label}");
        let tools = Harness::tools(&events);
        assert_eq!(tools.len(), 1, "{label}: {tools:?}");
        assert_eq!(tools[0]["name"], tool);
        assert_eq!(tools[0]["status"], "ok", "{label}: {tools:?}");
        assert!(tools[0]["output"].as_str().unwrap().contains("lookup:hello"), "{label}");
        assert_eq!(tools[0]["decision"], "auto", "{label}: readOnlyHint means no dialog");
    }
    handle.abort();
}

#[tokio::test]
async fn a_disabled_server_is_never_advertised() {
    let mut h = Harness::chat("mock-7b").await;
    let (script, pidfile) = stdio_server(&h.dir);
    mcp_db::upsert(
        &h.db,
        &McpServerInput {
            enabled: Some(false),
            ..server_input("off", python_exe(), vec![script.clone()], &pidfile)
        },
    )
    .unwrap();
    h.engine.push(text_script("plain answer"));
    let _ = h.run("hello", Auto::Approve).await;
    let request = h.engine.last_request().unwrap();
    let has_mcp = request["tools"]
        .as_array()
        .map(|list| list.iter().any(|t| t["function"]["name"].as_str().unwrap_or("").starts_with("mcp__")))
        .unwrap_or(false);
    assert!(!has_mcp, "a disabled server must not contribute tools");
    let _ = std::fs::remove_dir_all(&h.dir);
}

#[tokio::test]
async fn plan_mode_catalog_only_contains_read_only_tools() {
    let h = Harness::chat("mock-7b").await;
    let (script, pidfile) = stdio_server(&h.dir);
    mcp_db::upsert(&h.db, &server_input("qa plan", python_exe(), vec![script], &pidfile)).unwrap();
    let catalog = h.mcp.catalog(&h.db, PermissionMode::Plan).await;
    assert!(catalog.errors.is_empty(), "{:?}", catalog.errors);
    assert!(catalog.names.iter().any(|n| n.ends_with("__echo")));
    assert!(!catalog.names.iter().any(|n| n.ends_with("__bump")));
    let pid: i32 = std::fs::read_to_string(&pidfile).unwrap().trim().parse().unwrap();
    h.mcp.shutdown().await;
    let exited = wait_until(Duration::from_secs(15), || !process_alive(pid)).await;
    assert!(exited, "shutdown left the plan-mode MCP child alive (pid {pid})");
    let _ = std::fs::remove_dir_all(&h.dir);
}

/// A server that dies during the handshake must be reported at once, not after the 30 s
/// request timeout — the reviewer should see the exit reason, not "timed out".
#[tokio::test]
async fn a_dead_server_fails_fast_with_its_stderr() {
    let h = Harness::chat("mock-7b").await;
    let pidfile = h.dir.join("crasher.pid");
    let boom = "import sys; sys.stderr.buffer.write(b'boom\\n'); sys.stderr.buffer.flush(); sys.exit(3)".to_string();
    let saved = mcp_db::upsert(
        &h.db,
        &server_input("crasher", python_exe(), vec!["-c".into(), boom], &pidfile),
    )
    .unwrap();
    let started = std::time::Instant::now();
    let report = weft_studio_lib::mcp::McpManager::test(&h.db, &saved.id).await;
    let elapsed = started.elapsed();
    assert!(!report.ok);
    assert!(
        report.error.contains("boom") || report.error.contains("closed the stream"),
        "unexpected error: {}",
        report.error
    );
    assert!(elapsed < Duration::from_secs(5), "took {elapsed:?}");
    let _ = std::fs::remove_dir_all(&h.dir);
}
