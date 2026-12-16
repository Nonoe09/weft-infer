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
    #[error("Path '{0}' is outside the bound workspace. Use a relative path inside the workspace (e.g., 'example.txt') and retry.")]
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

/// Canonical/display string for a path with any Windows verbatim prefix removed.
pub fn normalize_path_for_display(path: &Path) -> String {
    strip_verbatim(path).to_string_lossy().into_owned()
}

/// Compare two recorded path strings across platforms: verbatim prefixes are always
/// stripped, and Windows also folds separators and ASCII case.
pub fn path_text_eq(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let a = strip_verbatim_string(a);
    let b = strip_verbatim_string(b);
    #[cfg(windows)]
    {
        let norm = |s: &str| s.replace('/', "\\").to_ascii_lowercase();
        norm(&a) == norm(&b)
    }
    #[cfg(not(windows))]
    {
        a == b
    }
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

    // A model that already knows the folder often echoes the full path. That is not an
    // escape attempt: accept it as long as it really lands inside the workspace, and hand
    // the caller the normalised path (callers display `Workspace::rel`).
    let candidate = if is_absolute_like(cleaned) {
        lexical_normalize(&strip_verbatim(Path::new(cleaned)))
    } else {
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
        out
    };

    // Compare real locations, not spellings: `/tmp/ws` and `/private/tmp/ws` are the same
    // folder on macOS, and a symlinked ancestor must be followed before the verdict.
    let real = canonicalize_lenient(&candidate).unwrap_or(candidate);
    if !path_starts_with(&real, root) {
        return Err(SandboxError::Escape(rel.to_string()));
    }
    Ok(real)
}

/// Remove `.` / `..` without touching the filesystem, keeping the path absolute.
fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Canonicalise the nearest existing ancestor and re-append the not-yet-created tail, so a
/// symlinked parent is resolved even when the leaf file does not exist yet.
fn canonicalize_lenient(path: &Path) -> Option<PathBuf> {
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor = Some(path);
    while let Some(current) = cursor {
        if current.exists() {
            let real = strip_verbatim(&current.canonicalize().ok()?);
            let mut out = real;
            for part in tail.iter().rev() {
                out.push(part);
            }
            return Some(out);
        }
        if let Some(name) = current.file_name() {
            tail.push(name.to_os_string());
        }
        cursor = current.parent();
    }
    None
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
        // Windows PowerShell writes the console code page by default, which mangles any
        // non-ASCII path or output. Force UTF-8 and hand the line through unchanged.
        let wrapped = format!(
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $OutputEncoding = [System.Text.Encoding]::UTF8; {line}"
        );
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", &wrapped]);
        cmd.env("PYTHONIOENCODING", "utf-8");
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
#[path = "sandbox_tests.rs"]
mod tests;
