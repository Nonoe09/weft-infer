// Wire types shared by the SQLite layer, the agent and the webview. Field names are
// snake_case on purpose: this is what `serde_json` hands to the TypeScript client.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionMode {
    Plan,
    Ask,
    AutoEdit,
}

impl Default for PermissionMode {
    fn default() -> Self {
        Self::Ask
    }
}

impl PermissionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Ask => "ask",
            Self::AutoEdit => "auto_edit",
        }
    }

    pub fn parse(value: &str) -> Self {
        match value {
            "plan" => Self::Plan,
            "auto_edit" => Self::AutoEdit,
            _ => Self::Ask,
        }
    }

    /// Writes are refused outright in plan mode; they also need approval in ask mode.
    pub fn allows_writes(self) -> bool {
        !matches!(self, Self::Plan)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Profile {
    pub id: String,
    pub name: String,
    pub base_url: String,
    #[serde(skip_serializing)]
    pub api_key: String,
    pub is_active: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

/// What the webview may see: the key never leaves the Rust side.
#[derive(Clone, Debug, Serialize)]
pub struct ProfileView {
    pub id: String,
    pub name: String,
    pub base_url: String,
    pub has_key: bool,
    pub is_active: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

impl From<Profile> for ProfileView {
    fn from(p: Profile) -> Self {
        Self {
            id: p.id,
            name: p.name,
            base_url: p.base_url,
            has_key: !p.api_key.is_empty(),
            is_active: p.is_active,
            created_at: p.created_at,
            updated_at: p.updated_at,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileInput {
    pub id: Option<String>,
    pub name: String,
    pub base_url: String,
    /// `None` keeps the stored key, so the UI can save without ever echoing it.
    pub api_key: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ProfileProbe {
    pub ok: bool,
    pub status: u16,
    pub health: String,
    pub models: Vec<String>,
    pub context_length: usize,
    pub latency_ms: u64,
    pub error: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    pub title: String,
    pub profile_id: String,
    pub model: String,
    pub system_prompt: String,
    pub params_json: String,
    pub workspace_root: String,
    pub permission_mode: PermissionMode,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub profile_id: String,
    pub model: String,
    pub workspace_root: String,
    pub permission_mode: PermissionMode,
    pub message_count: i64,
    pub updated_at: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub id: String,
    pub session_id: String,
    pub turn_id: String,
    pub seq: i64,
    pub role: String,
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: String,
    pub stats_json: String,
    pub created_at: i64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SessionDetail {
    pub session: Session,
    pub messages: Vec<Message>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SearchHit {
    pub session_id: String,
    pub session_title: String,
    pub message_id: Option<String>,
    pub role: String,
    pub snippet: String,
    pub created_at: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TodoItem {
    pub content: String,
    pub status: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct DiffPayload {
    pub path: String,
    pub diff: String,
    pub added: usize,
    pub removed: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ToolEvent {
    pub id: String,
    pub name: String,
    pub args_summary: String,
    pub status: String,
    pub decision: String,
    pub output: String,
    pub diff: Option<DiffPayload>,
    pub duration_ms: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RevertReport {
    pub restored: Vec<String>,
    pub deleted: Vec<String>,
    pub failed: Vec<String>,
    /// Files whose current hash/workspace no longer matches the snapshot preflight.
    pub conflicts: Vec<String>,
    /// The turn was already reverted; nothing was written.
    pub already_reverted: bool,
}

/// One turn's snapshot state, for disabling the Revert button after it has run.
#[derive(Clone, Debug, Serialize)]
pub struct TurnState {
    pub turn_id: String,
    pub files: i64,
    pub reverted: bool,
}

/// Result of a proxied HTTP call. The API key never crosses into JavaScript: only the
/// response status, selected headers and body do.
#[derive(Clone, Debug, Serialize)]
pub struct ProxyResponse {
    pub status: u16,
    pub headers: std::collections::HashMap<String, String>,
    pub body: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct WorkspaceSummary {
    pub root: String,
    pub stack: Vec<String>,
    pub git_branch: String,
    pub git_status: Vec<String>,
    pub docs: Vec<String>,
    pub entries: usize,
}

/// Sent to the webview when a mutating tool needs a human decision.
#[derive(Clone, Debug, Serialize)]
pub struct ApprovalRequest {
    pub id: String,
    pub session_id: String,
    pub turn_id: String,
    pub tool_name: String,
    pub path: String,
    pub command: String,
    pub args_summary: String,
    pub diff: String,
    pub added: usize,
    pub removed: usize,
    /// Shell commands may be trusted by prefix for the rest of the session.
    pub trustable: bool,
}
