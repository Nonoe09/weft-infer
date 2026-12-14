// Native media tools for the ReAct loop: `generate_image` and `generate_video`.
//
// They are advertised only when a default, enabled, capable provider exists, and never in
// plan mode. Approval follows the same three-way policy as the file tools, so `ask` shows
// the provider, prompt and size in the existing dialog and `auto_edit` runs straight to an
// audited result. Neither tool needs a bound folder: pure chat can generate media.

use std::time::Instant;

use serde_json::{json, Value};

use crate::agent::Agent;
use crate::approval::Decision;
use crate::db::{media_providers, messages};
use crate::media::jobs::{self, MediaJobs};
use crate::media::{self, MediaKind, MediaProvider, MediaRequest};
use crate::models::{ApprovalRequest, PermissionMode, ToolCall};
use crate::tools::ToolOutcome;
use crate::util::new_id;

/// Tool schemas plus the names the salvage stage may accept.
pub fn specs(db: &crate::db::Db, mode: PermissionMode) -> (Vec<Value>, Vec<String>) {
    if mode == PermissionMode::Plan {
        return (Vec::new(), Vec::new());
    }
    let mut schemas = Vec::new();
    let mut names = Vec::new();
    if available(db, MediaKind::Image) {
        schemas.push(spec(
            media::TOOL_IMAGE,
            "Generate an image and save it to disk. Use this whenever the user asks for a picture, a poster, an illustration or a mockup. The image is attached to your reply automatically, so describe it afterwards instead of pasting a path.",
            json!({
                "type": "object",
                "properties": {
                    "prompt": { "type": "string", "description": "What to draw, in detail." },
                    "negative_prompt": { "type": "string", "description": "What to avoid." },
                    "width": { "type": "integer", "description": "Default 1024" },
                    "height": { "type": "integer", "description": "Default 1024" },
                    "filename": { "type": "string", "description": "Optional hint for the saved file" }
                },
                "required": ["prompt"]
            }),
        ));
        names.push(media::TOOL_IMAGE.to_string());
    }
    if available(db, MediaKind::Video) {
        schemas.push(spec(
            media::TOOL_VIDEO,
            "Generate a short video clip and save it to disk. Use it when the user asks for a video, an animation or a moving shot. The clip is attached to your reply automatically.",
            json!({
                "type": "object",
                "properties": {
                    "prompt": { "type": "string", "description": "What should happen in the clip." },
                    "duration_sec": { "type": "integer", "description": "Default 4, max 120" },
                    "width": { "type": "integer", "description": "Default 832" },
                    "height": { "type": "integer", "description": "Default 480" },
                    "filename": { "type": "string", "description": "Optional hint for the saved file" }
                },
                "required": ["prompt"]
            }),
        ));
        names.push(media::TOOL_VIDEO.to_string());
    }
    (schemas, names)
}

fn available(db: &crate::db::Db, kind: MediaKind) -> bool {
    matches!(media_providers::default_for(db, kind), Ok(Some(_)))
}

fn spec(name: &str, description: &str, parameters: Value) -> Value {
    json!({
        "type": "function",
        "function": { "name": name, "description": description, "parameters": parameters }
    })
}

/// One line the model reads in its system prompt when media tools are on.
pub const PROMPT_NOTE: &str = "- Media generation tools (generate_image / generate_video) are available in this \
     turn even without a folder: call them directly, then mention the result in one line.\n";

/// `provider · size · prompt` for the approval card and the tool line.
pub fn args_summary(name: &str, provider: &MediaProvider, request: &MediaRequest) -> String {
    let what = if name == media::TOOL_VIDEO {
        format!("{}s {}x{}", request.duration_sec.max(1), request.width, request.height)
    } else {
        format!("{}x{}", request.width, request.height)
    };
    let prompt: String = request.prompt.chars().take(90).collect();
    format!("{} · {what} · {prompt}", provider.name)
}

impl Agent {
    /// Runs one media tool call and records it exactly like a local tool.
    pub(crate) async fn execute_media(
        &self,
        call: &ToolCall,
        args: &Value,
        mode: PermissionMode,
        session_id: &str,
        turn_id: &str,
        started: Instant,
    ) {
        let Some(kind) = media::tool_kind(&call.name) else { return };
        if mode == PermissionMode::Plan {
            self.finish_call(
                session_id,
                turn_id,
                call,
                "rejected",
                "plan",
                format!("{} is not available in plan mode", call.name),
                None,
                started,
            )
            .await;
            return;
        }
        let prompt = args.get("prompt").and_then(Value::as_str).unwrap_or("").trim().to_string();
        if prompt.is_empty() {
            self.finish_call(
                session_id,
                turn_id,
                call,
                "error",
                "refused",
                "the tool needs a non-empty prompt".to_string(),
                None,
                started,
            )
            .await;
            return;
        }
        let provider = match media_providers::default_for(&self.db, kind) {
            Ok(Some(provider)) => provider,
            Ok(None) => {
                let label = if kind == MediaKind::Image { "image" } else { "video" };
                self.finish_call(
                    session_id,
                    turn_id,
                    call,
                    "error",
                    "refused",
                    format!("no default media provider is configured for {label}."),
                    None,
                    started,
                )
                .await;
                return;
            }
            Err(e) => {
                self.finish_call(
                    session_id,
                    turn_id,
                    call,
                    "error",
                    "refused",
                    e.to_string(),
                    None,
                    started,
                )
                .await;
                return;
            }
        };

        let request = request_from(args, kind, prompt).sanitized();
        let summary = args_summary(&call.name, &provider, &request);
        let mut decision = if mode == PermissionMode::AutoEdit { "auto" } else { "approved" };
        if crate::agent_policy::needs_approval_media(mode) {
            let approval = ApprovalRequest {
                id: new_id("appr"),
                session_id: session_id.to_string(),
                turn_id: turn_id.to_string(),
                tool_name: call.name.clone(),
                path: String::new(),
                command: format!("{} → {summary}", provider.adapter.as_str()),
                args_summary: summary.clone(),
                diff: String::new(),
                added: 0,
                removed: 0,
                trustable: false,
            };
            let abort = self.runtime.abort_handle(session_id);
            match self.approvals.ask(approval, abort, |req| self.announce(req)).await {
                Decision::Approved { .. } => decision = "approved",
                Decision::Rejected => {
                    self.finish_call(
                        session_id,
                        turn_id,
                        call,
                        "rejected",
                        "rejected",
                        "the user rejected this generation; do not retry it unchanged".to_string(),
                        None,
                        started,
                    )
                    .await;
                    return;
                }
            }
        }

        let job = match self.media.create(session_id, turn_id, &provider, &request) {
            Ok(job) => job,
            Err(e) => {
                self.finish_call(session_id, turn_id, call, "error", decision, e, None, started)
                    .await;
                return;
            }
        };
        let outcome = self.media.clone().run(job, provider).await;
        let duration = started.elapsed().as_millis() as u64;
        match jobs::attachment_of(&outcome) {
            Some(attachment) => {
                let _ =
                    messages::attach_to_latest_assistant(&self.db, session_id, turn_id, &attachment);
                let text = jobs::describe(&outcome, duration);
                let media = json!({
                    "kind": attachment.kind,
                    "rel_path": attachment.rel_path,
                    "mime": attachment.mime,
                    "job_id": outcome.id,
                    "width": request.width,
                    "height": request.height,
                    "duration_ms": duration,
                });
                self.record(
                    session_id,
                    turn_id,
                    call,
                    args,
                    decision,
                    &summary,
                    duration,
                    &text,
                    None,
                    Some(media),
                    "ok",
                );
            }
            None => {
                let status = if outcome.status == media::JobStatus::Canceled {
                    "rejected"
                } else {
                    "error"
                };
                let message = if outcome.error.is_empty() {
                    "the provider finished without producing a file".to_string()
                } else {
                    format!("media generation failed: {}", outcome.error)
                };
                self.finish_call(
                    session_id, turn_id, call, status, decision, message, None, started,
                )
                .await;
            }
        }
    }
}

fn request_from(args: &Value, kind: MediaKind, prompt: String) -> MediaRequest {
    let mut request = MediaRequest::defaults(kind, prompt);
    let number = |key: &str| args.get(key).and_then(Value::as_u64).map(|value| value as u32);
    if let Some(width) = number("width") {
        request.width = width;
    }
    if let Some(height) = number("height") {
        request.height = height;
    }
    if let Some(negative) = args.get("negative_prompt").and_then(Value::as_str) {
        request.negative_prompt = negative.to_string();
    }
    if let Some(seconds) = number("duration_sec") {
        request.duration_sec = seconds;
    }
    if let Some(seed) = args.get("seed").and_then(Value::as_i64) {
        request.seed = seed;
    }
    request
}

/// The job engine's list, for the session-bound media strip.
pub fn recent(jobs: &MediaJobs, session_id: &str) -> Vec<crate::media::MediaJob> {
    jobs.list(session_id, 20)
}

/// `ToolOutcome` for a media artefact, used by the tests that assert the tool contract.
pub fn outcome(text: impl Into<String>, media: Value) -> ToolOutcome {
    ToolOutcome { output: text.into(), diff: None, media: Some(media), summary: String::new() }
}
