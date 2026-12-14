// Built-in read-only `load_skill` tool: available in pure chat and every permission
// mode. Execution goes through the normal recording path so audit_logs gets a row.

use std::time::Instant;

use serde_json::Value;

use crate::agent::Agent;
use crate::db::sessions;
use crate::models::ToolCall;
use crate::skills;

impl Agent {
    pub(crate) async fn execute_load_skill(
        &self,
        call: &ToolCall,
        args: &Value,
        session_id: &str,
        turn_id: &str,
        started: Instant,
    ) {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let workspace_root = sessions::get(&self.db, session_id)
            .ok()
            .flatten()
            .map(|session| session.workspace_root)
            .unwrap_or_default();
        let output = skills::load_skill_output(
            &self.db,
            self.store.app_data(),
            &workspace_root,
            &name,
        );
        let (status, summary) = if output.starts_with("[skill error]") {
            ("error", format!("skill `{name}` unavailable"))
        } else {
            ("ok", format!("loaded skill `{name}`"))
        };
        let duration = started.elapsed().as_millis() as u64;
        self.record(
            session_id,
            turn_id,
            call,
            args,
            "auto",
            &summary,
            duration,
            &output,
            None,
            None,
            status,
        );
    }
}
