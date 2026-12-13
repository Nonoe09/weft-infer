// Per-session runtime state that must not be persisted: in-flight abort flags, shell
// command prefixes the user chose to trust, the live todo board and a context-length
// cache. Dropping the app forgets all of it, by design.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::models::TodoItem;
use crate::util::now_ms;

const CONTEXT_TTL_MS: i64 = 5 * 60 * 1000;

#[derive(Default)]
pub struct SessionRuntime {
    aborts: Mutex<HashMap<String, Arc<AtomicBool>>>,
    trust: Mutex<HashMap<String, Vec<String>>>,
    todos: Mutex<HashMap<String, Vec<TodoItem>>>,
    contexts: Mutex<HashMap<String, (usize, i64)>>,
}

impl SessionRuntime {
    pub fn abort_handle(&self, session_id: &str) -> Arc<AtomicBool> {
        let mut guard = self.aborts.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(session_id.to_string())
            .or_insert_with(|| Arc::new(AtomicBool::new(false)))
            .clone()
    }

    pub fn begin(&self, session_id: &str) -> Arc<AtomicBool> {
        let handle = self.abort_handle(session_id);
        handle.store(false, Ordering::SeqCst);
        handle
    }

    pub fn abort(&self, session_id: &str) {
        let handle = self.abort_handle(session_id);
        handle.store(true, Ordering::SeqCst);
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

    pub fn is_trusted(&self, session_id: &str, command: &str) -> bool {
        let guard = self.trust.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get(session_id)
            .map(|list| list.iter().any(|prefix| command.trim_start().starts_with(prefix)))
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn trusted_prefixes_match_from_the_start_of_the_command() {
        let rt = SessionRuntime::default();
        assert!(!rt.is_trusted("s", "cargo test"));
        rt.trust_prefix("s", "cargo");
        assert!(rt.is_trusted("s", "cargo test --all"));
        assert!(!rt.is_trusted("s", "npm test"));
        assert!(!rt.is_trusted("other", "cargo test"));
    }

    #[test]
    fn todos_and_context_cache_round_trip() {
        let rt = SessionRuntime::default();
        rt.set_todos("s", vec![TodoItem { content: "x".into(), status: "in_progress".into() }]);
        assert_eq!(rt.todos("s").len(), 1);
        rt.cache_context("http://x|m", 32768);
        assert_eq!(rt.cached_context("http://x|m"), Some(32768));
        assert_eq!(rt.cached_context("http://y|m"), None);
    }
}
