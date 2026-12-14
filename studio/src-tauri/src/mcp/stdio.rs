// `stdio` MCP transport: one child process, newline-delimited JSON-RPC.
//
// The child is killed on drop, so disabling a server, deleting it or quitting the app can
// never leave a zombie behind. stderr is drained into a bounded buffer: a server that logs
// to stderr must not corrupt the protocol stream.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{oneshot, Mutex as AsyncMutex};

use super::{McpServer, RpcReply};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const STDERR_KEEP: usize = 4 * 1024;

pub struct StdioConn {
    child: Mutex<Child>,
    stdin: AsyncMutex<ChildStdin>,
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
    next_id: AtomicU64,
    stderr: Arc<Mutex<String>>,
    /// Set once the child's stdout reaches EOF, so later calls fail instantly.
    closed: Arc<AtomicBool>,
}

impl StdioConn {
    pub fn spawn(server: &McpServer) -> Result<Self, String> {
        if server.command.trim().is_empty() {
            return Err(format!("server '{}' has no command", server.name));
        }
        let mut command = Command::new(&server.command);
        command
            .args(&server.args)
            .envs(server.env.iter())
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        let mut child = command
            .spawn()
            .map_err(|e| format!("cannot start `{}`: {e}", server.command))?;
        let stdin = child.stdin.take().ok_or("child stdin unavailable")?;
        let stdout = child.stdout.take().ok_or("child stdout unavailable")?;
        let stderr_pipe = child.stderr.take();

        let pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let stderr = Arc::new(Mutex::new(String::new()));
        let closed = Arc::new(AtomicBool::new(false));

        {
            let pending = pending.clone();
            let stderr = stderr.clone();
            let closed = closed.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
                        // A non-JSON line is a misbehaving server; keep it as diagnostics.
                        push_stderr(&stderr, trimmed);
                        continue;
                    };
                    if let Some(id) = value.get("id").and_then(Value::as_u64) {
                        let sender = pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
                        if let Some(sender) = sender {
                            let _ = sender.send(value);
                        }
                    }
                    // Server-initiated requests and notifications are ignored: the studio
                    // does not expose sampling or roots.
                }
                // EOF: the child exited (or closed stdout). Dropping the senders wakes
                // every in-flight caller at once, so a crashed server reports "closed the
                // stream" plus its stderr instead of burning the full request timeout.
                closed.store(true, Ordering::SeqCst);
                pending.lock().unwrap_or_else(|e| e.into_inner()).clear();
            });
        }
        if let Some(pipe) = stderr_pipe {
            let stderr = stderr.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(pipe).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    push_stderr(&stderr, &line);
                }
            });
        }

        Ok(Self {
            child: Mutex::new(child),
            stdin: AsyncMutex::new(stdin),
            pending,
            next_id: AtomicU64::new(1),
            stderr,
            closed,
        })
    }

    pub async fn request(&self, method: &str, params: Value) -> Result<RpcReply, String> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, tx);
        if self.closed.load(Ordering::SeqCst) {
            self.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
            return Err(self.diagnose("the server closed the stream"));
        }
        let frame = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        {
            let mut stdin = self.stdin.lock().await;
            let line = format!("{frame}\n");
            if let Err(e) = stdin.write_all(line.as_bytes()).await {
                self.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
                return Err(self.diagnose(&format!("write failed: {e}")));
            }
            if let Err(e) = stdin.flush().await {
                return Err(format!("flush failed: {e}"));
            }
        }
        match tokio::time::timeout(REQUEST_TIMEOUT, rx).await {
            Ok(Ok(value)) => Ok(RpcReply::from_value(value)),
            Ok(Err(_)) => Err(self.diagnose("the server closed the stream")),
            Err(_) => {
                self.pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&id);
                Err(format!("`{method}` timed out after {}s", REQUEST_TIMEOUT.as_secs()))
            }
        }
    }

    pub async fn notify(&self, method: &str, params: Value) -> Result<(), String> {
        let frame = json!({ "jsonrpc": "2.0", "method": method, "params": params });
        let mut stdin = self.stdin.lock().await;
        stdin
            .write_all(format!("{frame}\n").as_bytes())
            .await
            .map_err(|e| format!("write failed: {e}"))?;
        stdin.flush().await.map_err(|e| format!("flush failed: {e}"))
    }

    fn diagnose(&self, base: &str) -> String {
        let tail = self.stderr.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let tail = tail.trim();
        if tail.is_empty() {
            base.to_string()
        } else {
            format!("{base} (stderr: {})", tail.chars().take(300).collect::<String>())
        }
    }

    pub fn shutdown(&self) {
        let mut child = self.child.lock().unwrap_or_else(|e| e.into_inner());
        let _ = child.start_kill();
    }
}

fn push_stderr(buffer: &Arc<Mutex<String>>, line: &str) {
    let mut guard = buffer.lock().unwrap_or_else(|e| e.into_inner());
    guard.push_str(line);
    guard.push('\n');
    if guard.len() > STDERR_KEEP {
        let cut = guard.len() - STDERR_KEEP;
        let cut = guard
            .char_indices()
            .map(|(i, _)| i)
            .find(|i| *i >= cut)
            .unwrap_or(0);
        *guard = guard[cut..].to_string();
    }
}

impl Drop for StdioConn {
    fn drop(&mut self) {
        // `kill_on_drop` handles the process itself; this also makes the intent explicit
        // for the reader tasks, which end when the pipes close.
        if let Ok(mut child) = self.child.lock() {
            let _ = child.start_kill();
        }
    }
}
