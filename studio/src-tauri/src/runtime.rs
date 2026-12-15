// Per-session runtime state that must not be persisted: in-flight abort flags, shell
// command prefixes the user chose to trust, the live todo board, a context-length cache
// and the one-turn-per-session guard.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use crate::cancel::CancelSignal;
use crate::models::TodoItem;
use crate::util::now_ms;

const CONTEXT_TTL_MS: i64 = 5 * 60 * 1000;

#[derive(Default)]
pub struct SessionRuntime {
    aborts: Mutex<HashMap<String, CancelSignal>>,
    /// Sessions whose turn was armed synchronously by the command layer; `begin_signal`
    /// must not reset a cancel that arrived before the spawned task started.
    prepared: Mutex<HashSet<String>>,
    trust: Mutex<HashMap<String, Vec<String>>>,
    todos: Mutex<HashMap<String, Vec<TodoItem>>>,
    contexts: Mutex<HashMap<String, (usize, i64)>>,
    running: Mutex<HashSet<String>>,
}

impl SessionRuntime {
    pub fn signal(&self, session_id: &str) -> CancelSignal {
        let mut guard = self.aborts.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(session_id.to_string())
            .or_insert_with(CancelSignal::new)
            .clone()
    }

    pub fn abort_handle(&self, session_id: &str) -> Arc<AtomicBool> {
        self.signal(session_id).flag()
    }

    /// Arm a fresh cancel channel before spawning the turn task.
    pub fn prepare_turn(&self, session_id: &str) -> CancelSignal {
        let signal = self.signal(session_id);
        signal.reset();
        let mut guard = self.prepared.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(session_id.to_string());
        signal
    }

    pub fn begin_signal(&self, session_id: &str) -> CancelSignal {
        let signal = self.signal(session_id);
        let was_prepared = {
            let mut guard = self.prepared.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(session_id)
        };
        if !was_prepared {
            signal.reset();
        }
        signal
    }

    pub fn is_prepared(&self, session_id: &str) -> bool {
        let guard = self.prepared.lock().unwrap_or_else(|e| e.into_inner());
        guard.contains(session_id)
    }

    pub fn clear_prepared(&self, session_id: &str) {
        let mut guard = self.prepared.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(session_id);
    }

    pub fn begin(&self, session_id: &str) -> Arc<AtomicBool> {
        self.begin_signal(session_id).flag()
    }

    pub fn abort(&self, session_id: &str) {
        self.signal(session_id).cancel();
    }

    /// Mark a session busy for the duration of one turn. The guard clears the flag even
    /// when the loop returns early or panics.
    pub fn start_turn(self: &Arc<Self>, session_id: &str) -> Option<TurnGuard> {
        {
            let mut guard = self.running.lock().unwrap_or_else(|e| e.into_inner());
            if !guard.insert(session_id.to_string()) {
                return None;
            }
        }
        Some(TurnGuard {
            runtime: Arc::clone(self),
            session: session_id.to_string(),
        })
    }

    pub fn is_running(&self, session_id: &str) -> bool {
        let guard = self.running.lock().unwrap_or_else(|e| e.into_inner());
        guard.contains(session_id)
    }

    fn finish_turn(&self, session_id: &str) {
        let mut guard = self.running.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(session_id);
    }

    /// Idempotent release used by the RAII turn guard even if a task unwinds early.
    pub(crate) fn release_turn(&self, session_id: &str) {
        self.finish_turn(session_id);
    }

    pub fn forget(&self, session_id: &str) {
        {
            let mut guard = self.aborts.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(session_id);
        }
        {
            let mut guard = self.prepared.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(session_id);
        }
        {
            let mut guard = self.trust.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(session_id);
        }
        {
            let mut guard = self.todos.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(session_id);
        }
        self.finish_turn(session_id);
    }

    pub fn trust_prefix(&self, session_id: &str, prefix: &str) {
        let prefix = prefix.trim();
        if prefix.is_empty() {
            return;
        }
        let mut guard = self.trust.lock().unwrap_or_else(|e| e.into_inner());
        let list = guard.entry(session_id.to_string()).or_default();
        if !list.iter().any(|p| p == prefix) {
            list.push(prefix.to_string());
        }
    }

    /// A trusted prefix only matches on whole-token boundaries and only for a command
    /// with no shell metacharacters. `cargo test` therefore never covers
    /// `cargo testing`, `cargo test && rm -rf /`, `cargo test; id` or `cargo test | sh`.
    pub fn is_trusted(&self, session_id: &str, command: &str) -> bool {
        if has_shell_metachars(command) {
            return false;
        }
        let tokens = tokenize(command);
        if tokens.is_empty() {
            return false;
        }
        let guard = self.trust.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get(session_id)
            .map(|list| {
                list.iter().any(|prefix| {
                    let wanted = tokenize(prefix);
                    !wanted.is_empty()
                        && tokens.len() >= wanted.len()
                        && tokens[..wanted.len()] == wanted[..]
                })
            })
            .unwrap_or(false)
    }

    pub fn set_todos(&self, session_id: &str, todos: Vec<TodoItem>) {
        let mut guard = self.todos.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(session_id.to_string(), todos);
    }

    pub fn todos(&self, session_id: &str) -> Vec<TodoItem> {
        let guard = self.todos.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(session_id).cloned().unwrap_or_default()
    }

    pub fn cached_context(&self, key: &str) -> Option<usize> {
        let guard = self.contexts.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get(key)
            .filter(|(_, at)| now_ms() - at < CONTEXT_TTL_MS)
            .map(|(value, _)| *value)
    }

    pub fn cache_context(&self, key: &str, value: usize) {
        let mut guard = self.contexts.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(key.to_string(), (value, now_ms()));
    }
}

pub struct TurnGuard {
    runtime: Arc<SessionRuntime>,
    session: String,
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        self.runtime.finish_turn(&self.session);
    }
}

fn tokenize(command: &str) -> Vec<&str> {
    command.split_whitespace().collect()
}

/// Whether a command may even be offered as a trustable prefix. A command with shell
/// metacharacters always requires a fresh approval, so the UI must not suggest trusting it.
pub fn command_is_trustable(command: &str) -> bool {
    !command.trim().is_empty() && !has_shell_metachars(command)
}

fn has_shell_metachars(command: &str) -> bool {
    command.contains("&&")
        || command.contains("||")
        || command.contains(';')
        || command.contains('|')
        || command.contains('&')
        || command.contains('`')
        || command.contains("$(")
        || command.contains('<')
        || command.contains('>')
        || command.contains('\n')
        || command.contains('\r')
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    #[test]
    fn abort_flags_are_per_session_and_reset_on_begin() {
        let rt = SessionRuntime::default();
        rt.abort("a");
        assert!(rt.abort_handle("a").load(Ordering::SeqCst));
        assert!(!rt.abort_handle("b").load(Ordering::SeqCst));
        let handle = rt.begin("a");
        assert!(!handle.load(Ordering::SeqCst));
    }

    #[test]
    fn trusted_prefixes_use_token_boundaries() {
        let rt = SessionRuntime::default();
        assert!(!rt.is_trusted("s", "cargo test"));
        rt.trust_prefix("s", "cargo test");
        assert!(rt.is_trusted("s", "cargo test --all"));
        assert!(rt.is_trusted("s", "cargo test"));
        assert!(!rt.is_trusted("s", "cargo testing"));
        assert!(!rt.is_trusted("s", "cargo testx --all"));
        assert!(!rt.is_trusted("other", "cargo test"));
    }

    #[test]
    fn shell_metacharacters_always_defeat_trust() {
        let rt = SessionRuntime::default();
        rt.trust_prefix("s", "cargo test");
        for command in [            "cargo test && rm -rf /",
            "cargo test; id",
            "cargo test $(whoami)",
            "cargo test | sh",
            "cargo test\nid",
            "cargo test & id",
            "cargo test > /tmp/x",
            "cargo test < /etc/passwd",
            "cargo test `id`",
            "cargo test || true",
        ] {
            assert!(!rt.is_trusted("s", command), "must require approval: {command:?}");
        }
    }

    #[test]
    fn trustable_commands_have_no_shell_syntax() {
        assert!(command_is_trustable("cargo test --all"));
        assert!(!command_is_trustable("cargo test && rm -rf /"));
        assert!(!command_is_trustable("cargo test; id"));
        assert!(!command_is_trustable("   "));
    }

    #[test]
    fn one_turn_per_session_is_enforced_and_released() {        let rt = Arc::new(SessionRuntime::default());
        let first = rt.start_turn("s");
        assert!(first.is_some());
        assert!(rt.is_running("s"));
        assert!(rt.start_turn("s").is_none());
        drop(first);
        assert!(!rt.is_running("s"));
        assert!(rt.start_turn("s").is_some());
    }

    #[test]
    fn forget_clears_all_per_session_state() {
        let rt = Arc::new(SessionRuntime::default());
        rt.trust_prefix("s", "cargo test");
        rt.set_todos("s", vec![TodoItem { content: "x".into(), status: "pending".into() }]);
        rt.abort("s");
        let _guard = rt.start_turn("s").unwrap();
        rt.forget("s");
        assert!(!rt.is_trusted("s", "cargo test"));
        assert!(rt.todos("s").is_empty());
        assert!(!rt.is_running("s"));
        assert!(!rt.abort_handle("s").load(Ordering::SeqCst));
    }
}
