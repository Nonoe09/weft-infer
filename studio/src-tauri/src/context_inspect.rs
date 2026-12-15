// Context inspector: real wire-based token accounting (calibrated against the last
// engine-reported prompt/cache usage) plus safe manual compaction.

use serde::Serialize;
use serde_json::json;
use tauri::{AppHandle, State};

use crate::agent::Agent;
use crate::commands::AppState;
use crate::context;
use crate::context_wire;
use crate::db::messages;
use crate::db::sessions;
use crate::models::{Profile, Session};

#[derive(Clone, Debug, Serialize)]
pub struct ContextAttachment {
    pub name: String,
    pub kind: String,
    pub mime: String,
    pub tokens: usize,
    pub total_tokens: usize,
    pub total_chars: usize,
    pub included_chars: usize,
    pub truncated: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ContextInspect {
    pub context_limit: usize,
    pub reserve_output_tokens: usize,
    pub auto_compact_threshold_pct: f64,
    pub threshold_tokens: usize,
    pub total_tokens: usize,
    pub remaining_tokens: usize,
    pub used_pct: f64,
    pub cached_tokens: u32,
    pub compacted_count: usize,
    pub system_tokens: usize,
    pub tools_tokens: usize,
    pub attachments_tokens: usize,
    pub history_tokens: usize,
    pub attachments: Vec<ContextAttachment>,
    pub calibrated: bool,
    /// True when the counts came from the engine's real GGUF tokenizer.
    pub exact: bool,
    pub last_prompt_tokens: u32,
    pub model: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct CompactResult {
    pub compacted: bool,
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub released_tokens: usize,
    pub compacted_count: usize,
    pub summary_chars: usize,
}

struct UsageStats {
    prompt_tokens: u32,
    cached_tokens: u32,
    calibration: Option<f64>,
    compacted_count: usize,
}

fn usage_stats(db: &crate::db::Db, session_id: &str) -> UsageStats {
    let rows = messages::list(db, session_id).unwrap_or_default();
    let compacted_count = rows.iter().filter(|m| m.role == "summary").count();
    for row in rows.iter().rev() {
        if row.role != "assistant" {
            continue;
        }
        let Ok(stats) = serde_json::from_str::<serde_json::Value>(&row.stats_json) else {
            continue;
        };
        let prompt = stats.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        if prompt == 0 {
            continue;
        }
        let cached = stats.get("cached_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let estimated = stats
            .get("estimated_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let calibration = if estimated > 0 {
            Some(prompt as f64 / estimated as f64)
        } else {
            None
        };
        return UsageStats {
            prompt_tokens: prompt as u32,
            cached_tokens: cached,
            calibration,
            compacted_count,
        };
    }
    UsageStats { prompt_tokens: 0, cached_tokens: 0, calibration: None, compacted_count }
}

fn scaled(n: usize, ratio: Option<f64>) -> usize {
    match ratio {
        Some(r) if r.is_finite() && r > 0.0 => (n as f64 * r).round().max(0.0) as usize,
        _ => n,
    }
}

pub(crate) fn exact_bucket_texts(
    prep: &crate::turn_prep::TurnPrep,
    fitted: &context_wire::FittedWire,
    live: &[crate::models::Message],
    load_doc: &dyn Fn(&crate::attachments::Attachment) -> Option<String>,
) -> (Vec<String>, usize, usize) {
    let parts: Vec<&str> = [prep.system.as_str(), prep.explicit_skills.as_str(), prep.tail_context.as_str()]
        .into_iter()
        .filter(|part| !part.trim().is_empty())
        .collect();
    let system_text = parts.join("\n\n");
    let tools_text = if prep.tool_schemas.is_empty() {
        String::new()
    } else {
        serde_json::to_string(&prep.tool_schemas).unwrap_or_default()
    };
    let mut full_docs: Vec<String> = Vec::new();
    for message in live {
        for attachment in &message.attachments {
            if attachment.is_document() {
                full_docs.push(load_doc(attachment).unwrap_or_default());
            }
        }
    }
    let mut texts = vec![system_text, tools_text];
    let mut full_idx = 0usize;
    for doc in &fitted.docs {
        texts.push(doc.injected_text.clone());
        if doc.kind == "document" {
            texts.push(full_docs.get(full_idx).cloned().unwrap_or_default());
            full_idx += 1;
        } else {
            texts.push(String::new());
        }
    }
    let mut history = String::new();
    for message in live {
        history.push_str(&message.role);
        history.push(':');
        history.push_str(&message.content);
        history.push('\n');
        if !message.reasoning_content.trim().is_empty() {
            history.push_str(&message.reasoning_content);
            history.push('\n');
        }
        for call in &message.tool_calls {
            history.push_str(&call.name);
            history.push('(');
            history.push_str(&call.arguments);
            history.push_str(")\n");
        }
    }
    texts.push(history);
    (texts, 2usize, fitted.docs.len())
}

pub async fn inspect_with_agent(
    agent: &Agent,
    session: &Session,
    profile: &Profile,
    context_len: usize,
) -> Result<ContextInspect, String> {
    let ctx = crate::turn_prep::inspector_ctx(agent, session)?;
    let prep = crate::turn_prep::build_turn_prep(
        agent,
        session,
        profile,
        context_len,
        ctx.as_ref(),
        None,
        &[],
    )
    .await?;
    let loaders = crate::turn_prep::loaders(agent, &session.workspace_root);
    let live = messages::live(&agent.db, &session.id).map_err(|e| e.to_string())?;
    let fitted = context_wire::fit_wire(
        &live,
        &prep.system,
        &prep.explicit_skills,
        &prep.tail_context,
        &prep.tool_schemas,
        &*loaders.load_image,
        &*loaders.load_doc,
        context_len,
    );
    let stats = usage_stats(&agent.db, &session.id);
    let ratio = stats.calibration;
    let mut exact = false;
    let mut system_tokens = scaled(fitted.buckets.system_tokens, ratio);
    let mut tools_tokens = scaled(fitted.buckets.tools_tokens, ratio);
    let mut attachments_tokens = scaled(fitted.buckets.attachments_tokens, ratio);
    let mut history_tokens = scaled(fitted.buckets.history_tokens, ratio);
    let mut attachments: Vec<ContextAttachment> = fitted
        .docs
        .iter()
        .map(|doc| ContextAttachment {
            name: doc.name.clone(),
            kind: doc.kind.clone(),
            mime: doc.mime.clone(),
            tokens: scaled(doc.tokens, ratio),
            total_tokens: scaled(doc.tokens, ratio),
            total_chars: doc.total_chars,
            included_chars: doc.included_chars,
            truncated: doc.truncated,
        })
        .collect();
    if profile.kind == crate::models::ProfileKind::Weft {
        let (texts, docs_start, doc_count) =
            exact_bucket_texts(&prep, &fitted, &live, &*loaders.load_doc);
        if let Ok(counts) =
            crate::llm_tokenize::tokenize_texts(&profile.base_url, &profile.api_key, &texts).await
        {
            if counts.len() == texts.len() {
                let mut index = docs_start;
                let mut rows = Vec::with_capacity(doc_count);
                let mut total_att = 0usize;
                for doc in &fitted.docs {
                    let injected = counts.get(index).copied().unwrap_or(0);
                    let full = counts.get(index + 1).copied().unwrap_or(injected);
                    index += 2;
                    let tokens = if doc.kind == "document" { injected } else { 1_100 };
                    let total_tokens = if doc.kind == "document" { full } else { 1_100 };
                    total_att += tokens;
                    rows.push(ContextAttachment {
                        name: doc.name.clone(),
                        kind: doc.kind.clone(),
                        mime: doc.mime.clone(),
                        tokens,
                        total_tokens,
                        total_chars: doc.total_chars,
                        included_chars: doc.included_chars,
                        truncated: doc.truncated,
                    });
                }
                system_tokens = counts[0];
                tools_tokens = counts[1];
                attachments_tokens = total_att;
                history_tokens = counts.get(index).copied().unwrap_or(0);
                attachments = rows;
                exact = true;
                for (text, count) in texts.iter().zip(counts.iter()) {
                    crate::token_cache::store(text, *count);
                }
            }
        }
    }
    let total_tokens = system_tokens + tools_tokens + attachments_tokens + history_tokens;
    let context_limit = context_len.max(1);
    let used_pct = ((total_tokens as f64 * 1000.0 / context_limit as f64).round()) / 10.0;
    Ok(ContextInspect {
        context_limit,
        reserve_output_tokens: context::reserve_output_tokens(context_len),
        auto_compact_threshold_pct: context::AUTO_COMPACT_THRESHOLD_PCT,
        threshold_tokens: context::auto_compact_threshold_tokens(context_len),
        total_tokens,
        remaining_tokens: context_limit.saturating_sub(total_tokens),
        used_pct,
        cached_tokens: stats.cached_tokens,
        compacted_count: stats.compacted_count,
        system_tokens,
        tools_tokens,
        attachments_tokens,
        history_tokens,
        attachments,
        calibrated: ratio.is_some(),
        exact,
        last_prompt_tokens: stats.prompt_tokens,
        model: session.model.clone(),
    })
}

#[cfg(feature = "qa-harness")]
pub(crate) async fn probe_exact_totals(
    agent: &Agent,
    session: &Session,
    profile: &Profile,
    context_len: usize,
) -> Result<(usize, usize), String> {
    let inspected = inspect_with_agent(agent, session, profile, context_len).await?.total_tokens;
    let ctx = crate::turn_prep::inspector_ctx(agent, session)?;
    let prep = crate::turn_prep::build_turn_prep(
        agent, session, profile, context_len, ctx.as_ref(), None, &[],
    )
    .await?;
    let loaders = crate::turn_prep::loaders(agent, &session.workspace_root);
    let live = messages::live(&agent.db, &session.id).map_err(|e| e.to_string())?;
    let fitted = context_wire::fit_wire(
        &live,
        &prep.system,
        &prep.explicit_skills,
        &prep.tail_context,
        &prep.tool_schemas,
        &*loaders.load_image,
        &*loaders.load_doc,
        context_len,
    );
    let (texts, docs_start, _) = exact_bucket_texts(&prep, &fitted, &live, &*loaders.load_doc);
    let counts =
        crate::llm_tokenize::tokenize_texts(&profile.base_url, &profile.api_key, &texts).await?;
    if counts.len() != texts.len() {
        return Err("tokenize returned a mismatched count array".into());
    }
    let mut direct = counts[0] + counts[1];
    let mut index = docs_start;
    for doc in &fitted.docs {
        direct += if doc.kind == "document" {
            counts.get(index).copied().unwrap_or(0)
        } else {
            1_100
        };
        index += 2;
    }
    direct += counts.get(index).copied().unwrap_or(0);
    Ok((inspected, direct))
}

pub async fn compact_for_session(
    agent: &Agent,
    session: &Session,
    profile: &Profile,
    context_len: usize,
) -> Result<bool, String> {
    let cancel = crate::cancel::CancelSignal::new();
    agent
        .compact(&session.id, profile, &session.model, context_len, &cancel)
        .await
}

async fn resolve_session_agent(
    app: &AppHandle,
    state: &AppState,
    session_id: &str,
) -> Result<(Agent, Session, Profile, usize), String> {
    let agent = crate::commands_agent::build_agent(app, state);
    let session = sessions::get(&agent.db, session_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("session {session_id} not found"))?;
    let profile = agent.profile_for(&session)?;
    let context_len = agent.context_window(&profile, &session.model).await;
    Ok((agent, session, profile, context_len))
}

#[tauri::command]
pub async fn session_context_inspect(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
) -> Result<ContextInspect, String> {
    let (agent, session, profile, context_len) =
        resolve_session_agent(&app, &state, &session_id).await?;
    inspect_with_agent(&agent, &session, &profile, context_len).await
}

#[tauri::command]
pub async fn session_compact_now(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
) -> Result<CompactResult, String> {
    if state.runtime.is_running(&session_id) {
        return Err("a turn is currently running; stop it before compacting".into());
    }
    let (agent, session, profile, context_len) =
        resolve_session_agent(&app, &state, &session_id).await?;
    let before = inspect_with_agent(&agent, &session, &profile, context_len).await?;
    let compacted = compact_for_session(&agent, &session, &profile, context_len).await?;
    let after = inspect_with_agent(&agent, &session, &profile, context_len).await?;
    let summary_chars = if compacted {
        messages::latest_summary(&agent.db, &session_id)
            .ok()
            .flatten()
            .map(|m| m.content.chars().count())
            .unwrap_or(0)
    } else {
        0
    };
    if compacted {
        agent.emit(json!({ "type": "compacted", "session_id": session_id }));
    }
    Ok(CompactResult {
        compacted,
        before_tokens: before.total_tokens,
        after_tokens: after.total_tokens,
        released_tokens: before.total_tokens.saturating_sub(after.total_tokens),
        compacted_count: after.compacted_count,
        summary_chars,
    })
}
