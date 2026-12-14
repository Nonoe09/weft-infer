// Turn helpers extracted from the main loop: compaction checkpoints, todos persistence
// and the error notice shown when a turn fails before streaming starts.

use std::sync::{Arc, Mutex};

use crate::agent::Agent;
use crate::context;
use crate::db::{messages, profiles};
use crate::llm;
use crate::models::{Profile, Session, TodoItem};

impl Agent {
    pub(crate) fn profile_for(&self, session: &Session) -> Result<Profile, String> {
        if !session.profile_id.is_empty() {
            if let Some(p) = profiles::get(&self.db, &session.profile_id).map_err(|e| e.to_string())? {
                return Ok(p);
            }
        }
        profiles::active(&self.db)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "no active profile: add one in the profile switcher".to_string())
    }

    pub(crate) async fn context_window(&self, profile: &Profile, model: &str) -> usize {
        let key = format!("{}|{model}", profile.base_url);
        if let Some(value) = self.runtime.cached_context(&key) {
            return value;
        }
        let value = llm::context_length(&profile.base_url, &profile.api_key, model).await;
        self.runtime.cache_context(&key, value);
        value
    }

    pub(crate) fn sync_todos(
        &self,
        session_id: &str,
        todos: &Arc<Mutex<Vec<TodoItem>>>,
    ) {
        let list = todos.lock().map(|guard| guard.clone()).unwrap_or_default();
        if !list.is_empty() {
            self.runtime.set_todos(session_id, list.clone());
            let _ = crate::db::todos::set(&self.db, session_id, &list);
            self.emit_todos(session_id, &list);
        }
    }

    pub(crate) fn persist_stop_notice(&self, session_id: &str, turn_id: &str, error: &str) {
        let notice = format!("[agent stopped] {error}");
        let _ = messages::insert(
            &self.db,
            session_id,
            turn_id,
            "assistant",
            &notice,
            "",
            &[],
            "",
            r#"{"error":true}"#,
        );
    }

    pub(crate) fn compact(
        &self,
        session_id: &str,
        system: &str,
        context_len: usize,
    ) -> Result<bool, String> {
        let live = messages::live(&self.db, session_id).map_err(|e| e.to_string())?;
        let used = context::estimate_messages(&live) + context::estimate_tokens(system);
        if !context::needs_compaction(used, context_len) {
            return Ok(false);
        }
        let split = context::compaction_split(&live);
        if split == 0 || split >= live.len() {
            return Ok(false);
        }
        let mut summary = context::deterministic_summary(&live[..split]);
        if live.first().map(|m| m.role == "summary").unwrap_or(false) {
            summary = format!("{}\n\n{}", live[0].content, summary);
        }
        let cutoff = live[split].seq.saturating_sub(1);
        messages::insert_summary(&self.db, session_id, &summary, cutoff)
            .map_err(|e| e.to_string())?;
        Ok(true)
    }
}
