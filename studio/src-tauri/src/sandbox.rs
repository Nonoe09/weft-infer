// Workspace containment and process execution.
//
// Every tool path goes through `resolve`, which rejects absolute paths, `..` traversal
// and symlinks whose real target sits outside the workspace. Shell commands run with
// the workspace as cwd, under a hard timeout and a killable process group.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::io::AsyncReadExt;
use tokio::process::Command;

use crate::util::truncate_middle;

#[derive(Debug, thiserror::Error)]
pub enum SandboxError {
    #[error("path escapes the workspace: {0}")]
    Escape(String),
    #[error("invalid path: {0}")]
    Invalid(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Clone, Debug)]
pub struct Workspace {
    root: PathBuf,
}

impl Workspace {
    pub fn open(root: impl AsRef<Path>) -> Result<Self, SandboxError> {
        let raw = root.as_ref();
        let canonical = raw
            .canonicalize()
            .map_err(|_| SandboxError::Invalid(format!("workspace not found: {}", raw.display())))?;
        if !canonical.is_dir() {
            return Err(SandboxError::Invalid(format!("not a directory: {}", raw.display())));
        }
        Ok(Self { root: strip_verbatim(&canonical) })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolve a model-supplied relative path, refusing anything outside the root.
    pub fn resolve(&self, rel: &str) -> Result<PathBuf, SandboxError> {
        resolve_in(&self.root, rel)
    }

    pub fn rel(&self, path: &Path) -> String {
        let path = strip_verbatim(path);
        let rel = path.strip_prefix(&self.root).unwrap_or(&path);
        rel.components()
            .filter_map(|c| c.as_os_str().to_str())
            .collect::<Vec<_>>()
            .join("/")
    }
}

/// `\\?\C:\ws` and `\\?\UNC\host\share` are the extended-length forms Windows returns
/// from `canonicalize`; dropping the prefix keeps comparisons and diffs readable.
pub fn strip_verbatim_string(input: &str) -> String {
    if let Some(rest) = input.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = input.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        input.to_string()
    }
}

pub fn strip_verbatim(path: &Path) -> PathBuf {
    PathBuf::from(strip_verbatim_string(&path.to_string_lossy()))
}

fn is_absolute_like(value: &str) -> bool {
    let bytes = value.as_bytes();
    value.starts_with('/')
        || value.starts_with('\\')
        || (bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':')
}

pub fn resolve_in(root: &Path, rel: &str) -> Result<PathBuf, SandboxError> {
    let cleaned = rel.trim();
    if cleaned.is_empty() {
        return Err(SandboxError::Invalid("empty path".into()));
    }
    if cleaned.contains('\0') {
        return Err(SandboxError::Invalid("NUL byte in path".into()));
    }
    if is_absolute_like(cleaned) {
        return Err(SandboxError::Escape(cleaned.to_string()));
    }
    let mut out = root.to_path_buf();
    for part in cleaned.split(['/', '\\']) {
        match part {
            "" | "." => continue,
            ".." => {
                out.pop();
                if !path_starts_with(&out, root) {
                    return Err(SandboxError::Escape(rel.to_string()));
                }
            }
            _ => out.push(part),
        }
    }
    if !path_starts_with(&out, root) {
        return Err(SandboxError::Escape(rel.to_string()));
    }
    ensure_real_target_inside(root, &out)?;
    Ok(out)
}

/// Follow symlinks of the nearest existing ancestor: `link/created-later.txt` must
/// still be refused when `link` points outside the workspace.
fn ensure_real_target_inside(root: &Path, candidate: &Path) -> Result<(), SandboxError> {
    let mut probe = Some(candidate);
    while let Some(path) = probe {
        if path.exists() {
            let real = strip_verbatim(&path.canonicalize()?);
            if !path_starts_with(&real, &strip_verbatim(root)) {
                return Err(SandboxError::Escape(candidate.display().to_string()));
            }
            return Ok(());
        }
        probe = path.parent();
    }
    Err(SandboxError::Invalid("no existing ancestor".into()))
}

fn path_starts_with(path: &Path, base: &Path) -> bool {
    let path = strip_verbatim(path);
    let base = strip_verbatim(base);
    #[cfg(windows)]
    {
        let p = path.to_string_lossy().to_lowercase();
        let b = base.to_string_lossy().to_lowercase();
        p == b || p.starts_with(&format!("{b}\\")) || p.starts_with(&format!("{b}/"))
    }
    #[cfg(not(windows))]
    {
        path == base || path.starts_with(&base)
    }
}

// ---------------------------------------------------------------- shell execution

#[derive(Debug, Default, Clone)]
pub struct ShellOutcome {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub aborted: bool,
    pub truncated: bool,
    pub duration_ms: u64,
}

fn shell_command(line: &str) -> Command {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("powershell");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", line]);
        cmd
    }
    #[cfg(not(windows))]
    {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", line]);
        cmd
    }
}

#[cfg(unix)]
fn kill_tree(pid: u32) {
    // The child is its own process-group leader, so the negative pid kills descendants.
    unsafe {
        libc::kill(-(pid as i32), libc::SIGKILL);
        libc::kill(pid as i32, libc::SIGKILL);
    }
}

#[cfg(windows)]
fn kill_tree(pid: u32) {
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

pub async fn run_shell(
    workspace: &Workspace,
    line: &str,
    timeout: Duration,
    abort: Arc<AtomicBool>,
) -> Result<ShellOutcome, SandboxError> {
    if line.trim().is_empty() {
        return Err(SandboxError::Invalid("empty command".into()));
    }
    let mut cmd = shell_command(line);
    cmd.current_dir(workspace.root())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let started = Instant::now();
    let mut child = cmd.spawn()?;
    let pid = child.id().unwrap_or(0);
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let stdout_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(pipe) = stdout_pipe.as_mut() {
            let _ = pipe.take(4 * 1024 * 1024).read_to_end(&mut buf).await;
        }
        buf
    });
    let stderr_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(pipe) = stderr_pipe.as_mut() {
            let _ = pipe.take(4 * 1024 * 1024).read_to_end(&mut buf).await;
        }
        buf
    });

    let mut outcome = ShellOutcome::default();
    let status = loop {
        match child.try_wait()? {
            Some(status) => break Some(status),
            None => {
                if abort.load(Ordering::SeqCst) {
                    outcome.aborted = true;
                    kill_tree(pid);
                    break child.wait().await.ok();
                }
                if started.elapsed() > timeout {
                    outcome.timed_out = true;
                    kill_tree(pid);
                    break child.wait().await.ok();
                }
                tokio::time::sleep(Duration::from_millis(40)).await;
            }
        }
    };

    outcome.duration_ms = started.elapsed().as_millis() as u64;
    outcome.exit_code = status.and_then(|s| s.code()).unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&stdout_task.await.unwrap_or_default()).to_string();
    let stderr = String::from_utf8_lossy(&stderr_task.await.unwrap_or_default()).to_string();
    let (out, t1) = truncate_middle(&stdout, 48 * 1024);
    let (err, t2) = truncate_middle(&stderr, 24 * 1024);
    outcome.stdout = out;
    outcome.stderr = err;
    outcome.truncated = t1 || t2;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_workspace(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "weft-sandbox-{tag}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn rejects_traversal_and_absolute_paths() {
        let dir = temp_workspace("escape");
        let ws = Workspace::open(&dir).unwrap();
        assert!(matches!(ws.resolve("../secret"), Err(SandboxError::Escape(_))));
        assert!(matches!(ws.resolve("a/../../b"), Err(SandboxError::Escape(_))));
        assert!(matches!(ws.resolve("/etc/passwd"), Err(SandboxError::Escape(_))));
        assert!(matches!(ws.resolve("C:\\Windows"), Err(SandboxError::Escape(_))));
        assert!(ws.resolve("src/main.rs").unwrap().ends_with("src/main.rs"));
        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_escape() {
        let dir = temp_workspace("link");
        let outside = temp_workspace("outside");
        fs::write(outside.join("secret.txt"), "top secret").unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("link")).unwrap();
        let ws = Workspace::open(&dir).unwrap();
        assert!(matches!(ws.resolve("link/secret.txt"), Err(SandboxError::Escape(_))));
        assert!(matches!(ws.resolve("link/new-file.txt"), Err(SandboxError::Escape(_))));
        fs::remove_dir_all(&dir).ok();
        fs::remove_dir_all(&outside).ok();
    }

    #[test]
    fn strips_windows_verbatim_prefixes() {
        assert_eq!(strip_verbatim_string(r"\\?\C:\ws\a.txt"), r"C:\ws\a.txt");
        assert_eq!(strip_verbatim_string(r"\\?\UNC\host\share\a"), r"\\host\share\a");
        assert_eq!(strip_verbatim_string("/tmp/a"), "/tmp/a");
    }

    #[tokio::test]
    async fn captures_exit_code_and_output() {
        let dir = temp_workspace("shell");
        let ws = Workspace::open(&dir).unwrap();
        let abort = Arc::new(AtomicBool::new(false));
        let ok = run_shell(&ws, "echo hello", Duration::from_secs(10), abort.clone())
            .await
            .unwrap();
        assert_eq!(ok.exit_code, 0);
        assert!(ok.stdout.contains("hello"));

        let bad = run_shell(&ws, "exit 3", Duration::from_secs(10), abort)
            .await
            .unwrap();
        assert_eq!(bad.exit_code, 3);
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn enforces_the_timeout() {
        let dir = temp_workspace("timeout");
        let ws = Workspace::open(&dir).unwrap();
        let abort = Arc::new(AtomicBool::new(false));
        let out = run_shell(&ws, "sleep 5", Duration::from_millis(300), abort)
            .await
            .unwrap();
        assert!(out.timed_out);
        assert!(out.duration_ms < 3_000);
        fs::remove_dir_all(&dir).ok();
    }
}
