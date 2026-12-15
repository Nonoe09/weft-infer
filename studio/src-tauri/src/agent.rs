// The ReAct loop. One turn = user prompt -> (reason, call tools, observe) * N -> answer.
// The loop owns context budgeting; tool execution lives in `agent_tools.rs`, prompt and
// policy helpers in `agent_policy.rs`, breaker/cancel helpers in `agent_loop.rs`.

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

    pub(crate) async fn run_turn(
        self,
        session_id: String,
        prompt: String,
        turn_id: String,
        attachments: Vec<Attachment>,
        skill_names: Vec<String>,
        reuse_user: bool,
    ) {
        // Arm a fresh cancel channel before anything else can block; the RAII guard emits
        // exactly one turn_end and releases the active slot even on panic or early return.
        crate::turn_guard::install_panic_hook();
        crate::turn_guard::clear_panic_detail();
        let cancel = self.runtime.begin_signal(&session_id);
        // Acquire the one-turn-per-session slot before constructing the emitter guard, so
        // a rejected duplicate task can never clear another task's active slot.
        let Some(_turn_guard) = self.runtime.start_turn(&session_id) else {
            self.sink.emit(
                "agent:event",
                json!({
                    "type": "turn_end", "session_id": session_id, "turn_id": turn_id,
                    "status": "error", "steps": 0, "compressed": false,
                    "error": "a turn is already running for this session",
                }),
            );
            return;
        };
        let emitter = crate::turn_guard::TurnEmitGuard::new(
            self.sink.clone(),
            self.runtime.clone(),
            session_id.clone(),
            turn_id.clone(),
            cancel.clone(),
        );
        let report = match crate::turn_guard::catch_panic(self.drive(
            &session_id,
            &prompt,
            &turn_id,
            &attachments,
            &skill_names,
            &cancel,
            reuse_user,
        ))
        .await
        {
            Ok(report) => report,
            Err(detail) => {
                let cancelled = cancel.is_cancelled();
                let error = if cancelled {
                    String::new()
                } else {
                    let error =
                        format!("{} ({detail})", crate::turn_guard::INTERRUPTED_NOTICE);
                    self.persist_stop_notice(&session_id, &turn_id, &error);
                    error
                };
                Ok(crate::agent_sink::TurnReport {
                    status: if cancelled { "cancelled" } else { "error" },
                    steps: 0,
                    compressed: false,
                    error,
                })
            }
        };
        let (status, steps, compressed, error) = match report {
            Ok(r) => (r.status, r.steps, r.compressed, r.error),
            Err(e) => {
                if !cancel.is_cancelled() {
                    self.persist_stop_notice(&session_id, &turn_id, &e);
                }
                (if cancel.is_cancelled() { "cancelled" } else { "error" }, 0, false, e)
            }
        };
        emitter.finish(status, steps, compressed, error);
    }

    async fn drive(
        &self,
        session_id: &str,
        prompt: &str,
        turn_id: &str,
        attachments: &[Attachment],
        skill_names: &[String],
        cancel: &crate::cancel::CancelSignal,
        reuse_user: bool,
    ) -> Result<TurnReport, String> {
        self.emit(json!({ "type": "turn_start", "session_id": session_id, "turn_id": turn_id }));
        if cancel.is_cancelled() {
            return Ok(crate::agent_loop::cancelled(0, false));
        }
        let mut session = sessions::get(&self.db, session_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("session {session_id} not found"))?;
        let (slash_skill, clean_prompt) =
            crate::agent_turn::turn_prompt(&self.db, session_id, prompt, reuse_user)?;
        let prompt = clean_prompt.as_str();
        if prompt.trim().is_empty() {
            return Err("empty prompt".into());
        }
        if cancel.is_cancelled() {
            return Ok(crate::agent_loop::cancelled(0, false));
        }
        let profile = self.profile_for(&session)?;
        // Resolve the model before anything workspace-dependent: an empty `session.model`
        // is the normal state after `session_create`, and pure chat must still work.
        if session.model.trim().is_empty() {
            let preferred = profile.default_model.trim().to_string();
            session.model = if !preferred.is_empty() {
                preferred
            } else {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Ok(crate::agent_loop::cancelled(0, false)),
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
        let workspace = if session.workspace_root.trim().is_empty() {
            None
        } else {
            Some(Workspace::open(&session.workspace_root).map_err(|e| format!("workspace: {e}"))?)
        };
        // Auto-title only the very first effective turn of a still-default session. Retry
        // reuses the persisted tail user row and must never insert a second user bubble.
        if !reuse_user {
            let existing = messages::count(&self.db, session_id).unwrap_or(1);
            if existing == 0 && crate::title::is_default_title(&session.title) {
                let title = crate::title::auto_title(prompt);
                if !title.is_empty() {
                    if let Ok(Some(updated)) = sessions::update(
                        &self.db,
                        session_id,
                        &sessions::SessionPatch { title: Some(title), ..Default::default() },
                    ) {
                        session = updated;
                    }
                }
            }
            messages::insert_with(
                &self.db, session_id, turn_id, "user", prompt, "", &[], "", "{}", attachments,
            ).map_err(|e| e.to_string())?;
        }
        if cancel.is_cancelled() {
            return Ok(crate::agent_loop::cancelled(0, false));
        }
        let context_len = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Ok(crate::agent_loop::cancelled(0, false)),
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
            abort: cancel.flag(),
        });
        let mut prep = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Ok(crate::agent_loop::cancelled(0, false)),
            prep = crate::turn_prep::build_turn_prep(
                self, &session, &profile, context_len, ctx.as_ref(), slash_skill.as_deref(), skill_names,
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
        let mut breaker = crate::agent_breaker::ToolLoopBreaker::new();
        let mut breaker_note = String::new();
        while steps < steps_limit {
            if cancel.is_cancelled() {
                return Ok(crate::agent_loop::cancelled(steps, compressed));
            }
            if !breaker_note.is_empty() && !prep.system.contains(&breaker_note) {
                prep.system.push_str("\n\n");
                prep.system.push_str(&breaker_note);
            }
            let active_tools: &[Value] = if breaker.is_tripped() { &[] } else { &prep.tool_schemas };
            let active_names: &[String] = if breaker.is_tripped() { &[] } else { &prep.tool_names };
            let live = messages::live(&self.db, session_id).map_err(|e| e.to_string())?;
            if profile.kind == crate::models::ProfileKind::Weft {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Ok(crate::agent_loop::cancelled(steps, compressed)),
                    _ = crate::llm_tokenize::prefetch_context(&profile, &prep, &live, cancel) => {}
                }
            }
            let raw = crate::context_wire::raw_wire(
                &live, &prep.system, &prep.explicit_skills, &prep.tail_context, active_tools,
                &*loaders.load_image, &*loaders.load_doc, context_len,
            );
            if context::needs_compaction(raw.buckets.total_tokens, context_len) {
                let changed = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Ok(crate::agent_loop::cancelled(steps, compressed)),
                    res = self.compact(session_id, &profile, &session.model, context_len, cancel) => res?,
                };
                if cancel.is_cancelled() {
                    return Ok(crate::agent_loop::cancelled(steps, compressed));
                }
                if changed {
                    compressed = true;
                    self.emit(json!({ "type": "compacted", "session_id": session_id }));
                }
            }
            let live = messages::live(&self.db, session_id).map_err(|e| e.to_string())?;
            let fit = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Ok(crate::agent_loop::cancelled(steps, compressed)),
                res = crate::context_fit::fit_for_turn(
                    &profile, &live, &prep, &loaders, context_len, cancel,
                ) => res?,
            };
            if cancel.is_cancelled() {
                return Ok(crate::agent_loop::cancelled(steps, compressed));
            }
            let fitted = fit.fitted;
            let exact_prompt = fit.exact_prompt_tokens.unwrap_or(fitted.buckets.total_tokens);
            let remaining = context_len.saturating_sub(exact_prompt)
                .min(context_len.saturating_sub(fitted.buckets.total_tokens));
            let budget_cap = remaining.min(32_768) as u32;
            let max_tokens = match settings.max_tokens {
                Some(value) => value.clamp(64, 32_768).min(budget_cap),
                None => budget_cap,
            }
            .max(64);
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
                tools: active_tools,
                temperature,
                max_tokens,
                cancel: cancel.clone(),
                has_images,
                thinking_mode: &session.thinking_mode,
            };
            let mut outcome = match llm::stream_chat(request, &mut on_delta).await {
                Ok(outcome) => outcome,
                Err(e) if cancel.is_cancelled() || e == "aborted" => {
                    return Ok(crate::agent_loop::cancelled(steps, compressed));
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
                        "prompt_tokens_exact": exact_prompt,
                    });
                    let _ = messages::insert(
                        &self.db, session_id, turn_id, "assistant",
                        &outcome.content, &outcome.reasoning, &[], "", &stats.to_string(),
                    );
                }
                return Ok(crate::agent_loop::cancelled(steps + 1, compressed));
            }
            steps += 1;
            if outcome.tool_calls.is_empty() {
                let (clean, salvaged) = crate::salvage::salvage(&outcome.content, active_names);
                if !salvaged.is_empty() {
                    outcome.content = clean;
                    outcome.tool_calls = salvaged;
                }
            }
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
                "prompt_tokens_exact": exact_prompt,
            });
            messages::insert(
                &self.db, session_id, turn_id, "assistant",
                &outcome.content, &outcome.reasoning, &outcome.tool_calls, "", &stats.to_string(),
            ).map_err(|e| e.to_string())?;
            if outcome.tool_calls.is_empty() {
                self.sync_todos(session_id, &todos);
                return Ok(TurnReport { status: "done", steps, compressed, error: String::new() });
            }
            let completed = crate::agent_loop::run_tools(
                self, ctx.as_ref(), outcome.tool_calls, session.permission_mode,
                session_id, turn_id, cancel, &cancel.flag(), &mut breaker, &todos, &mut breaker_note,
            ).await;
            if !completed {
                return Ok(crate::agent_loop::cancelled(steps, compressed));
            }
        }
        Ok(TurnReport { status: "max_steps", steps, compressed, error: String::new() })
    }
}
