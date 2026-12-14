// The ReAct loop. One turn = user prompt -> (reason, call tools, observe) * N -> answer.
// The loop owns context budgeting; tool execution lives in `agent_tools.rs`, prompt and
// policy helpers in `agent_policy.rs`.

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
        // Start the turn guard and arm cancellation before any async setup so an
        // immediate Stop click cannot be lost while the turn is still starting.
        let Some(_turn_guard) = self.runtime.start_turn(session_id) else {
            return Err("a turn is already running for this session".into());
        };
        let cancel = self.runtime.begin_signal(session_id);
        let abort = cancel.flag();
        self.emit(json!({ "type": "turn_start", "session_id": session_id, "turn_id": turn_id }));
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
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {
                        return Ok(TurnReport { status: "cancelled", steps: 0, compressed: false, error: String::new() });
                    }
                    res = llm::models(&profile.base_url, &profile.api_key) => res?.0,
                }
                .first().cloned().unwrap_or_default()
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

        let context_len = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Ok(TurnReport { status: "cancelled", steps: 0, compressed: false, error: String::new() }),
            len = self.context_window(&profile, &session.model) => len,
        };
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
        let prep = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Ok(TurnReport { status: "cancelled", steps: 0, compressed: false, error: String::new() }),
            prep = crate::turn_prep::build_turn_prep(
                self,
                &session,
                &profile,
                context_len,
                ctx.as_ref(),
                slash_skill.as_deref(),
                skill_names,
            ) => prep?,
        };
        for notice in &prep.notices {
            self.emit(json!({ "type": "notice", "session_id": session_id, "text": notice }));
        }

        let steps_limit = max_steps(&session.params_json);
        let settings = tuning(&session.params_json);
        let temperature = settings.temperature.unwrap_or(0.2).clamp(0.0, 2.0);
        let mut compressed = false;
        let mut steps = 0usize;
        let loaders = crate::turn_prep::loaders(self, &session.workspace_root);

        while steps < steps_limit {
            if cancel.is_cancelled() {
                return Ok(TurnReport { status: "cancelled", steps, compressed, error: String::new() });
            }
            let live = messages::live(&self.db, session_id).map_err(|e| e.to_string())?;
            if profile.kind == crate::models::ProfileKind::Weft {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Ok(TurnReport { status: "cancelled", steps, compressed, error: String::new() }),
                    _ = crate::llm_tokenize::prefetch_context(&profile, &prep, &live) => {}
                }
            }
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
                    .compact(session_id, &profile, &session.model, context_len, &cancel)
                    .await?;
                if cancel.is_cancelled() {
                    return Ok(TurnReport { status: "cancelled", steps, compressed, error: String::new() });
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
            let remaining = context_len.saturating_sub(fitted.buckets.total_tokens).saturating_sub(1);
            let budget_cap = remaining.max(64).min(32_768) as u32;
            let max_tokens = match settings.max_tokens {
                Some(value) => value.clamp(64, 32_768).min(budget_cap),
                None => budget_cap,
            };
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
                cancel: cancel.clone(),
                has_images,
                thinking_mode: &session.thinking_mode,
            };
            let mut outcome = match llm::stream_chat(request, &mut on_delta).await {
                Ok(outcome) => outcome,
                Err(e) if cancel.is_cancelled() || e == "aborted" => {
                    return Ok(TurnReport { status: "cancelled", steps, compressed, error: String::new() });
                }
                Err(e) => {
                    self.persist_stop_notice(session_id, turn_id, &e);
                    return Ok(TurnReport { status: "error", steps, compressed, error: e });
                }
            };
            if cancel.is_cancelled() {
                // Persist the visible fragment before emitting turn_end(cancelled).
                if !outcome.content.trim().is_empty() || !outcome.reasoning.trim().is_empty() {
                    let stats = json!({
                        "finish_reason": "cancelled",
                        "step": steps + 1,
                        "estimated_tokens": fitted.buckets.total_tokens,
                    });
                    let _ = messages::insert(
                        &self.db,
                        session_id,
                        turn_id,
                        "assistant",
                        &outcome.content,
                        &outcome.reasoning,
                        &[],
                        "",
                        &stats.to_string(),
                    );
                }
                return Ok(TurnReport { status: "cancelled", steps: steps + 1, compressed, error: String::new() });
            }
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
                let reason = crate::agent_turn::empty_answer_reason(&outcome.finish_reason, &outcome.reasoning);
                self.persist_stop_notice(session_id, turn_id, &reason);
                return Ok(TurnReport { status: "error", steps, compressed, error: reason });
            }
            if outcome.finish_reason == "length" && outcome.tool_calls.is_empty() {
                let notice = "\n\n---\n⚠️ 输出达到上限而截断 / Output truncated at max_tokens (length). 点击「继续生成」或发送「继续」以续写。";
                outcome.content.push_str(notice);
                self.emit(json!({
                    "type": "delta", "session_id": session_id, "turn_id": turn_id,
                    "kind": "content", "text": notice,
                }));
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
                if cancel.is_cancelled() {
                    return Ok(TurnReport { status: "cancelled", steps, compressed, error: String::new() });
                }
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Ok(TurnReport { status: "cancelled", steps, compressed, error: String::new() }),
                    _ = self.execute_call(
                        ctx.as_ref(),
                        &call,
                        session.permission_mode,
                        session_id,
                        turn_id,
                        &abort,
                    ) => {}
                }
                self.sync_todos(session_id, &todos);
            }
        }
        Ok(TurnReport { status: "max_steps", steps, compressed, error: String::new() })
    }
}
