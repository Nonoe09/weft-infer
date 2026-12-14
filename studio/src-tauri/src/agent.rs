// The ReAct loop. One turn = user prompt -> (reason, call tools, observe) * N -> answer.
// The loop owns context budgeting; tool execution lives in `agent_tools.rs`, prompt and
// policy helpers in `agent_policy.rs`.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use crate::agent_policy::{max_steps, tuning};
use crate::agent_sink::TurnReport;
use crate::approval::Approvals;
use crate::attachments::{Attachment, Store};
use crate::context;
use crate::db::{messages, sessions, Db};
use crate::llm::{self, ChatRequest};
use crate::media::jobs::MediaJobs;
use crate::models::TodoItem;
use crate::runtime::SessionRuntime;
use crate::sandbox::Workspace;
use crate::tools::ToolCtx;

pub use crate::agent_sink::{AgentSink, TauriSink};

pub struct Agent {
    pub db: Arc<Db>,
    pub runtime: Arc<SessionRuntime>,
    pub approvals: Arc<Approvals>,
    pub sink: Arc<dyn AgentSink>,
    /// External MCP tools, available even in a session with no folder bound.
    pub mcp: Arc<crate::mcp::McpManager>,
    /// Attachment sandbox: uploads in, data URLs out for the multimodal wire format.
    pub store: Arc<Store>,
    /// Media job engine. Tools and the manual dialog share one queue.
    pub media: Arc<MediaJobs>,
}

impl Agent {
    pub(crate) fn emit(&self, payload: Value) {
        self.sink.emit("agent:event", payload);
    }

    /// The approval card is announced twice: as a typed event for the modal and as the
    /// raw request for diagnostics.
    pub(crate) fn announce(&self, request: &crate::models::ApprovalRequest) {
        self.emit(json!({
            "type": "approval",
            "session_id": request.session_id,
            "request": request,
        }));
        if let Ok(value) = serde_json::to_value(request) {
            self.sink.emit("agent:approval", value);
        }
    }

    pub(crate) fn emit_todos(&self, session_id: &str, todos: &[TodoItem]) {
        let payload = json!({ "session_id": session_id, "todos": todos });
        self.sink.emit("agent:todos", payload);
        self.emit(json!({ "type": "todos", "session_id": session_id, "todos": todos }));
    }

    pub async fn run(
        self,
        session_id: String,
        prompt: String,
        turn_id: String,
        attachments: Vec<Attachment>,
    ) {
        self.run_with_skills(session_id, prompt, turn_id, attachments, Vec::new())
            .await;
    }

    pub async fn run_with_skills(
        self,
        session_id: String,
        prompt: String,
        turn_id: String,
        attachments: Vec<Attachment>,
        skill_names: Vec<String>,
    ) {
        let report = self
            .drive(&session_id, &prompt, &turn_id, &attachments, &skill_names)
            .await;
        let (status, steps, compressed, error) = match report {
            Ok(r) => (r.status, r.steps, r.compressed, r.error),
            Err(e) => {
                self.persist_stop_notice(&session_id, &turn_id, &e);
                ("error", 0, false, e)
            }
        };
        self.emit(json!({
            "type": "turn_end",
            "session_id": session_id,
            "turn_id": turn_id,
            "status": status,
            "steps": steps,
            "compressed": compressed,
            "error": error,
        }));
    }

    async fn drive(
        &self,
        session_id: &str,
        prompt: &str,
        turn_id: &str,
        attachments: &[Attachment],
        skill_names: &[String],
    ) -> Result<TurnReport, String> {
        let mut session = sessions::get(&self.db, session_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("session {session_id} not found"))?;
        let (slash_skill, clean_prompt) = crate::skills::parse_slash(prompt);
        let prompt = clean_prompt.as_str();
        if prompt.trim().is_empty() {
            return Err("empty prompt".into());
        }
        let profile = self.profile_for(&session)?;
        // Resolve the model before anything workspace-dependent: an empty `session.model`
        // is the normal state after `session_create`, and pure chat must still work.
        if session.model.trim().is_empty() {
            // Priority: the session's own choice, then the profile default, then whatever
            // the endpoint lists first. A compat profile usually pins `default_model`.
            let preferred = profile.default_model.trim().to_string();
            session.model = if !preferred.is_empty() {
                preferred
            } else {
                let (ids, _) = llm::models(&profile.base_url, &profile.api_key).await?;
                ids.first().cloned().unwrap_or_default()
            };
            if session.model.is_empty() {
                return Err("the profile exposes no model; load one first".into());
            }
            let _ = sessions::update(
                &self.db,
                session_id,
                &sessions::SessionPatch { model: Some(session.model.clone()), ..Default::default() },
            );
        }

        // A session without a folder is pure chat: no tools are offered and the loop never
        // touches the filesystem. Binding a folder is optional, not a send precondition.
        let workspace = if session.workspace_root.trim().is_empty() {
            None
        } else {
            Some(
                Workspace::open(&session.workspace_root)
                    .map_err(|e| format!("workspace: {e}"))?,
            )
        };

        let Some(_turn_guard) = self.runtime.start_turn(session_id) else {
            return Err("a turn is already running for this session".into());
        };
        let abort = self.runtime.begin(session_id);
        self.emit(json!({ "type": "turn_start", "session_id": session_id, "turn_id": turn_id }));

        messages::insert_with(
            &self.db,
            session_id,
            turn_id,
            "user",
            prompt,
            "",
            &[],
            "",
            "{}",
            attachments,
        )
        .map_err(|e| e.to_string())?;

        let context_len = self.context_window(&profile, &session.model).await;
        let todos = Arc::new(Mutex::new(self.runtime.todos(session_id)));
        let ctx = workspace.map(|workspace| ToolCtx {
            workspace,
            mode: session.permission_mode,
            session_id: session_id.to_string(),
            turn_id: turn_id.to_string(),
            todos: todos.clone(),
            db: self.db.clone(),
            abort: abort.clone(),
        });
        let prep = crate::turn_prep::build_turn_prep(
            self,
            &session,
            &profile,
            context_len,
            ctx.as_ref(),
            slash_skill.as_deref(),
            skill_names,
        )
        .await?;
        for notice in &prep.notices {
            self.emit(json!({ "type": "notice", "session_id": session_id, "text": notice }));
        }

        let steps_limit = max_steps(&session.params_json);
        let settings = tuning(&session.params_json);
        let temperature = settings.temperature.unwrap_or(0.2).clamp(0.0, 2.0);
        let configured_max = settings.max_tokens.unwrap_or(4096).clamp(64, 32_768);
        let mut compressed = false;
        let mut steps = 0usize;
        let loaders = crate::turn_prep::loaders(self, &session.workspace_root);

        while steps < steps_limit {
            if abort.load(Ordering::SeqCst) {
                return Ok(TurnReport { status: "aborted", steps, compressed, error: String::new() });
            }
            let live = messages::live(&self.db, session_id).map_err(|e| e.to_string())?;
            let raw = crate::context_wire::raw_wire(
                &live,
                &prep.system,
                &prep.explicit_skills,
                &prep.tail_context,
                &prep.tool_schemas,
                &*loaders.load_image,
                &*loaders.load_doc,
                context_len,
            );
            if context::needs_compaction(raw.buckets.total_tokens, context_len) {
                let changed = self
                    .compact(session_id, &profile, &session.model, context_len, &abort)
                    .await?;
                if abort.load(Ordering::SeqCst) {
                    return Ok(TurnReport { status: "aborted", steps, compressed, error: String::new() });
                }
                if changed {
                    compressed = true;
                    self.emit(json!({ "type": "compacted", "session_id": session_id }));
                }
            }
            let live = messages::live(&self.db, session_id).map_err(|e| e.to_string())?;
            let fitted = crate::context_wire::fit_wire(
                &live,
                &prep.system,
                &prep.explicit_skills,
                &prep.tail_context,
                &prep.tool_schemas,
                &*loaders.load_image,
                &*loaders.load_doc,
                context_len,
            );
            let remaining = context_len.saturating_sub(fitted.buckets.total_tokens);
            let max_tokens = configured_max.min(remaining.max(64) as u32);
            let has_images = context::has_images(&live);
            let mut on_delta = |kind: &str, text: &str| {
                self.emit(json!({
                    "type": "delta", "session_id": session_id, "turn_id": turn_id,
                    "kind": kind, "text": text,
                }));
            };
            let request = ChatRequest {
                base_url: &profile.base_url,
                api_key: &profile.api_key,
                model: &session.model,
                messages: &fitted.wire,
                tools: &prep.tool_schemas,
                temperature,
                max_tokens,
                abort: abort.clone(),
                has_images,
                thinking_mode: &session.thinking_mode,
            };
            let mut outcome = match llm::stream_chat(request, &mut on_delta).await {
                Ok(outcome) => outcome,
                Err(e) if abort.load(Ordering::SeqCst) || e == "aborted" => {
                    return Ok(TurnReport { status: "aborted", steps, compressed, error: String::new() });
                }
                Err(e) => {
                    self.persist_stop_notice(session_id, turn_id, &e);
                    return Ok(TurnReport { status: "error", steps, compressed, error: e });
                }
            };
            steps += 1;
            // Templates that leak the textual tool protocol still get their calls executed.
            if outcome.tool_calls.is_empty() {
                let (clean, salvaged) = crate::salvage::salvage(&outcome.content, &prep.tool_names);
                if !salvaged.is_empty() {
                    outcome.content = clean;
                    outcome.tool_calls = salvaged;
                }
            }
            // Never persist a reasoning-only empty bubble as a successful turn.
            if outcome.tool_calls.is_empty() && outcome.content.trim().is_empty() {
                let reason = empty_answer_reason(&outcome.finish_reason, &outcome.reasoning);
                self.persist_stop_notice(session_id, turn_id, &reason);
                return Ok(TurnReport { status: "error", steps, compressed, error: reason });
            }
            let stats = json!({
                "finish_reason": outcome.finish_reason,
                "step": steps,
                "prompt_tokens": outcome.prompt_tokens,
                "completion_tokens": outcome.completion_tokens,
                "cached_tokens": outcome.cached_tokens,
                "estimated_tokens": fitted.buckets.total_tokens,
            });
            messages::insert(
                &self.db,
                session_id,
                turn_id,
                "assistant",
                &outcome.content,
                &outcome.reasoning,
                &outcome.tool_calls,
                "",
                &stats.to_string(),
            )
            .map_err(|e| e.to_string())?;

            if outcome.tool_calls.is_empty() {
                self.sync_todos(session_id, &todos);
                return Ok(TurnReport { status: "done", steps, compressed, error: String::new() });
            }
            for call in outcome.tool_calls {
                if abort.load(Ordering::SeqCst) {
                    return Ok(TurnReport { status: "aborted", steps, compressed, error: String::new() });
                }
                self.execute_call(
                    ctx.as_ref(),
                    &call,
                    session.permission_mode,
                    session_id,
                    turn_id,
                    &abort,
                )
                .await;
                self.sync_todos(session_id, &todos);
            }
        }
        Ok(TurnReport { status: "max_steps", steps, compressed, error: String::new() })
    }
}

fn empty_answer_reason(finish: &str, reasoning: &str) -> String {
    if finish == "length" {
        if !reasoning.trim().is_empty() {
            "The model exhausted its output budget while thinking and produced no final answer. Increase max tokens, turn thinking off, or compact the context, then retry.".into()
        } else {
            "The model hit the output limit before producing an answer. Increase max tokens or compact the context, then retry.".into()
        }
    } else if !reasoning.trim().is_empty() {
        "The model stopped after thinking without producing a final answer. Retry the turn.".into()
    } else {
        "The model returned an empty response. Retry the turn.".into()
    }
}
