// The ReAct loop. One turn = user prompt -> (reason, call tools, observe) * N -> answer.
// The loop owns context budgeting; tool execution lives in `agent_tools.rs`, prompt and
// policy helpers in `agent_policy.rs`.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use crate::agent_policy::{build_system, max_steps, tuning};
use crate::agent_sink::TurnReport;
use crate::approval::Approvals;
use crate::attachments::{Attachment, Store};
use crate::context;
use crate::db::{messages, profiles, sessions, Db};
use crate::llm::{self, ChatRequest};
use crate::media::jobs::MediaJobs;
use crate::models::{Profile, Session, TodoItem};
use crate::runtime::SessionRuntime;
use crate::sandbox::Workspace;
use crate::tools::{self, ToolCtx};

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
        let report = self.drive(&session_id, &prompt, &turn_id, &attachments).await;
        let (status, steps, compressed, error) = match report {
            Ok(r) => (r.status, r.steps, r.compressed, r.error),
            Err(e) => ("error", 0, false, e),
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

    fn profile_for(&self, session: &Session) -> Result<Profile, String> {
        if !session.profile_id.is_empty() {
            if let Some(p) = profiles::get(&self.db, &session.profile_id).map_err(|e| e.to_string())? {
                return Ok(p);
            }
        }
        profiles::active(&self.db)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "no active profile: add one in the profile switcher".to_string())
    }

    async fn context_window(&self, profile: &Profile, model: &str) -> usize {
        let key = format!("{}|{model}", profile.base_url);
        if let Some(value) = self.runtime.cached_context(&key) {
            return value;
        }
        let value = llm::context_length(&profile.base_url, &profile.api_key, model).await;
        self.runtime.cache_context(&key, value);
        value
    }

    async fn drive(
        &self,
        session_id: &str,
        prompt: &str,
        turn_id: &str,
        attachments: &[Attachment],
    ) -> Result<TurnReport, String> {
        let mut session = sessions::get(&self.db, session_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("session {session_id} not found"))?;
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
        let mut system = build_system(&session, &profile, context_len);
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

        let user_turns: i64 = self
            .db
            .with(|conn| {
                conn.query_row(
                    "SELECT COUNT(*) FROM messages WHERE session_id = ?1 AND role = 'user'",
                    [session_id],
                    |row| row.get(0),
                )
            })
            .unwrap_or(1);
        // A folder can gain files between turns (the user drops a paper in while the app is
        // open), so the listing is refreshed on every turn, not just the first.
        if let Some(ctx) = ctx.as_ref() {
            let listing = tools::fs_tools::snapshot(ctx.workspace.root(), 40);
            if !listing.is_empty() {
                system.push_str(&format!("\n{listing}"));
            }
        }
        if user_turns <= 1 {
            if let Some(ctx) = ctx.as_ref() {
                if let Ok(outcome) = tools::project::project_context(ctx).await {
                    system.push_str(&format!("\n\n--- auto-injected project context ---\n{}", outcome.output));
                }
            }
        }

        let steps_limit = max_steps(&session.params_json);
        let settings = tuning(&session.params_json);
        let temperature = settings.temperature.unwrap_or(0.2).clamp(0.0, 2.0);
        let configured_max = settings.max_tokens.unwrap_or(4096).clamp(64, 32_768);
        let mut compressed = false;
        let mut steps = 0usize;
        // A bound folder offers the local tools; MCP tools are independent of it, so a
        // pure-chat session can still call an enabled server.
        let mut tool_schemas = if ctx.is_some() {
            tools::specs(session.permission_mode)
        } else {
            Vec::new()
        };
        let mut tool_names: Vec<String> = if ctx.is_some() {
            tools::names(session.permission_mode)
        } else {
            Vec::new()
        };
        // Media tools are injected only when a capable default provider is configured; a
        // plan-mode turn never sees them, so the model cannot even try.
        let (media_schemas, media_names) =
            crate::agent_media::specs(&self.db, session.permission_mode);
        if !media_names.is_empty() {
            tool_schemas.extend(media_schemas);
            tool_names.extend(media_names);
            system.push_str(crate::agent_media::PROMPT_NOTE);
        }
        let mcp_catalog = self.mcp.catalog(&self.db, session.permission_mode).await;
        if !mcp_catalog.errors.is_empty() {
            for error in &mcp_catalog.errors {
                self.emit(json!({ "type": "notice", "session_id": session_id, "text": error }));
            }
        }
        if !mcp_catalog.specs.is_empty() {
            tool_schemas.extend(mcp_catalog.specs);
            tool_names.extend(mcp_catalog.names);
            // The pure-chat prompt says no tools exist; correct it when MCP is in play.
            if ctx.is_none() {
                system.push_str(
                    "\n- MCP tools listed in this request are available even though no folder is \
                     bound: call them normally.\n",
                );
            }
        }

        while steps < steps_limit {
            if abort.load(Ordering::SeqCst) {
                return Ok(TurnReport { status: "aborted", steps, compressed, error: String::new() });
            }
            match self.compact(session_id, &system, context_len) {
                Ok(true) => {
                    compressed = true;
                    self.emit(json!({ "type": "compacted", "session_id": session_id }));
                }
                Ok(false) => {}
                Err(e) => return Err(e),
            }

            let live = messages::live(&self.db, session_id).map_err(|e| e.to_string())?;
            // Images are resolved lazily: a text-only thread pays nothing, and a broken
            // attachment file degrades to a text-only request instead of failing the turn.
            let workspace_root = session.workspace_root.clone();
            let store = self.store.clone();
            let load_image = move |attachment: &Attachment| {
                attachment.data_url(&store, &workspace_root).ok()
            };
            let docs_store = self.store.clone();
            let docs_root = session.workspace_root.clone();
            let load_doc = move |attachment: &Attachment| {
                let text = docs_store.text_for(attachment, &docs_root).ok()?;
                if text.is_empty() { None } else { Some(text) }
            };
            let doc_budget = (context_len / 8).saturating_mul(2).clamp(1_000, 24_000);
            let wire = context::build_chat_rich(&live, &system, &load_image, &load_doc, doc_budget);
            let has_images = context::has_images(&live);
            // Leave room for the reply: a 75% history plus 4K output cannot fit an 8K model.
            let used = context::estimate_messages(&live) + context::estimate_tokens(&system);
            let budget = context_len.saturating_sub(used).saturating_sub(512);
            let max_tokens = configured_max.min(budget.max(64) as u32);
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
                messages: &wire,
                tools: &tool_schemas,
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
                    let notice = format!("[agent stopped] {e}");
                    messages::insert(&self.db, session_id, turn_id, "assistant", &notice, "", &[], "", "{}")
                        .map_err(|e| e.to_string())?;
                    return Ok(TurnReport { status: "error", steps, compressed, error: e });
                }
            };

            steps += 1;
            // Templates that leak the textual tool protocol still get their calls executed.
            if outcome.tool_calls.is_empty() {
                let (clean, salvaged) = crate::salvage::salvage(&outcome.content, &tool_names);
                if !salvaged.is_empty() {
                    outcome.content = clean;
                    outcome.tool_calls = salvaged;
                }
            }
            let stats = json!({ "finish_reason": outcome.finish_reason, "step": steps });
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

    fn sync_todos(&self, session_id: &str, todos: &Arc<Mutex<Vec<TodoItem>>>) {
        let list = todos.lock().map(|guard| guard.clone()).unwrap_or_default();
        if !list.is_empty() {
            self.runtime.set_todos(session_id, list.clone());
            // Persisted so a session switch or an app restart keeps the board.
            let _ = crate::db::todos::set(&self.db, session_id, &list);
            self.emit_todos(session_id, &list);
        }
    }

    fn compact(&self, session_id: &str, system: &str, context_len: usize) -> Result<bool, String> {
        let live = messages::live(&self.db, session_id).map_err(|e| e.to_string())?;
        let used = context::estimate_messages(&live) + context::estimate_tokens(system);
        if !context::needs_compaction(used, context_len) {
            return Ok(false);
        }
        let split = context::compaction_split(&live);
        if split == 0 {
            return Ok(false);
        }
        let mut summary = context::deterministic_summary(&live[..split]);
        if live.first().map(|m| m.role == "summary").unwrap_or(false) {
            summary = format!("{}\n\n{}", live[0].content, summary);
        }
        messages::insert(&self.db, session_id, "", "summary", &summary, "", &[], "", "{}")
            .map_err(|e| e.to_string())?;
        Ok(true)
    }
}
