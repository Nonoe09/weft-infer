// Turn helpers extracted from the main loop: profile/context lookup, compaction
// checkpoints (model summary with deterministic fallback), todos persistence and the
// error notice shown when a turn fails before streaming starts.

use std::sync::{Arc, Mutex};

use serde_json::json;

use crate::agent::Agent;
use crate::cancel::CancelSignal;
use crate::context;
use crate::db::{messages, profiles};
use crate::llm::{self, ChatRequest};
use crate::models::{Message, Profile, Session, TodoItem};
use crate::util::truncate_middle;

const COMPACT_SYSTEM: &str = "You compact earlier conversation history for an ongoing coding session. Preserve the user's constraints, decisions, modified file paths, key facts, findings and open tasks. Reply with only a concise factual summary in the conversation's language; do not use tools.";

impl Agent {
    pub async fn run(
        self,
        session_id: String,
        prompt: String,
        turn_id: String,
        attachments: Vec<crate::attachments::Attachment>,
    ) {
        self.run_with_skills(session_id, prompt, turn_id, attachments, Vec::new())
            .await;
    }

    pub async fn run_with_skills(
        self,
        session_id: String,
        prompt: String,
        turn_id: String,
        attachments: Vec<crate::attachments::Attachment>,
        skill_names: Vec<String>,
    ) {
        self.run_turn(session_id, prompt, turn_id, attachments, skill_names, false)
            .await;
    }

    /// Retry/regenerate: reuse the last persisted user row instead of inserting a duplicate.
    pub async fn run_reuse_last(self, session_id: String, turn_id: String) {
        self.run_turn(session_id, String::new(), turn_id, Vec::new(), Vec::new(), true)
            .await;
    }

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

    /// Compact older live messages into a structured summary checkpoint. The model call
    /// carries `enable_thinking: false` and its stream callback is a no-op so its
    /// reasoning/deltas can never leak into the user's current turn. Any failure or empty
    /// reply falls back to the deterministic summary.
    pub(crate) async fn compact(
        &self,
        session_id: &str,
        profile: &Profile,
        model: &str,
        context_len: usize,
        cancel: &CancelSignal,
    ) -> Result<bool, String> {
        let live = messages::live(&self.db, session_id).map_err(|e| e.to_string())?;
        let split = context::compaction_split_budgeted(&live, context_len);
        if split == 0 || split >= live.len() {
            return Ok(false);
        }
        let previous = live
            .first()
            .filter(|m| m.role == "summary")
            .map(|m| m.content.as_str());
        let summary = self
            .summarize_prefix(profile, model, &live[..split], previous, context_len, cancel)
            .await;
        if cancel.is_cancelled() {
            return Ok(false);
        }
        let cutoff = live[split].seq.saturating_sub(1);
        messages::insert_summary(&self.db, session_id, &summary, cutoff)
            .map_err(|e| e.to_string())?;
        Ok(true)
    }

    async fn summarize_prefix(
        &self,
        profile: &Profile,
        model: &str,
        prefix: &[Message],
        previous: Option<&str>,
        context_len: usize,
        cancel: &CancelSignal,
    ) -> String {
        let mut deterministic = context::deterministic_summary(prefix);
        if let Some(prev) = previous {
            deterministic = format!("{prev}\n\n{deterministic}");
        }
        let deterministic = context::cap_summary(&deterministic);
        if cancel.is_cancelled() {
            return deterministic;
        }
        let transcript = render_transcript(prefix);
        let reserve = context::reserve_output_tokens(context_len);
        let summary_max = reserve.min(768).max(64) as u32;
        let input_tokens = context::input_budget(context_len).saturating_sub(summary_max as usize + 64);
        let max_bytes = input_tokens.saturating_mul(3).max(1_024);
        let (transcript, _) = truncate_middle(&transcript, max_bytes);
        let mut prompt = String::from(
            "Compress the earlier conversation transcript below into a concise factual summary \
             for continuing this coding session.\nPreserve user constraints, decisions, \
             modified file paths, key facts, findings and open tasks.\nReply with only the \
             summary in the conversation language. Do not call tools.\n",
        );
        if let Some(prev) = previous.filter(|p| !p.trim().is_empty()) {
            let (prev, _) = truncate_middle(prev.trim(), 2_000);
            prompt.push_str(&format!("\n<previous_summary>\n{prev}\n</previous_summary>\n"));
        }
        prompt.push_str(&format!("\n<transcript>\n{transcript}\n</transcript>"));
        let wire = vec![
            json!({ "role": "system", "content": COMPACT_SYSTEM }),
            json!({ "role": "user", "content": prompt }),
        ];
        let request = ChatRequest {
            base_url: &profile.base_url,
            api_key: &profile.api_key,
            model,
            messages: &wire,
            tools: &[],
            temperature: 0.1,
            max_tokens: summary_max,
            cancel: cancel.clone(),
            has_images: false,
            thinking_mode: "off",
        };
        // Strict isolation: internal compaction never emits deltas/reasoning to the UI
        // or into the active turn's message stream.
        match tokio::select! {
            biased;
            _ = cancel.cancelled() => return deterministic,
            result = llm::stream_chat(request, |_, _| {}) => result,
        } {
            Ok(outcome) => {
                if cancel.is_cancelled() {
                    return deterministic;
                }
                let content = outcome.content.trim();
                let echoed = content.is_empty()
                    || content.len() > 20_000
                    || content.starts_with("Compress the earlier conversation transcript")
                    || content.starts_with("Previous summary")
                    || content.contains("<transcript>")
                    || content.contains("</transcript>");
                if echoed {
                    deterministic
                } else {
                    context::cap_summary(content)
                }
            }
            Err(_) => deterministic,
        }
    }
}

pub(crate) fn turn_prompt(
    db: &crate::db::Db,
    session_id: &str,
    prompt: &str,
    reuse_user: bool,
) -> Result<(Option<String>, String), String> {
    let raw = if reuse_user {
        let rows = messages::list(db, session_id).map_err(|e| e.to_string())?;
        rows.iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.clone())
            .ok_or_else(|| "this session has no prompt to reuse".to_string())?
    } else {
        prompt.to_string()
    };
    Ok(crate::skills::parse_slash(&raw))
}

pub(crate) fn empty_answer_reason(finish: &str, reasoning: &str) -> String {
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

fn render_transcript(messages: &[Message]) -> String {
    let mut out = String::new();
    for m in messages {
        match m.role.as_str() {
            "summary" => {}
            "assistant" => {
                if !m.content.trim().is_empty() {
                    out.push_str(&format!("Assistant: {}\n\n", truncate_middle(&m.content, 4_000).0));
                }
                for call in &m.tool_calls {
                    out.push_str(&format!(
                        "Tool call: {}({})\n",
                        call.name,
                        truncate_middle(&call.arguments, 400).0
                    ));
                }
            }
            "tool" => {
                out.push_str(&format!("Tool result: {}\n\n", truncate_middle(&m.content, 2_000).0));
            }
            _ => {
                let names: Vec<&str> = m.attachments.iter().map(|a| a.name.as_str()).collect();
                out.push_str(&format!("User: {}", truncate_middle(&m.content, 4_000).0));
                if !names.is_empty() {
                    out.push_str(&format!(" [attachments: {}]", names.join(", ")));
                }
                out.push_str("\n\n");
            }
        }
    }
    out
}
