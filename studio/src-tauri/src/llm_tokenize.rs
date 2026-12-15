// Exact tokenization through the Weft engine's POST /v1/tokenize endpoint.
// Kept out of `llm.rs` so the OpenAI client stays focused on chat streaming.

use std::time::Duration;

use serde_json::{json, Value};

use crate::cancel::CancelSignal;
use crate::models::{Message, Profile};
use crate::turn_prep::TurnPrep;

/// Tokenize a batch of raw texts in one HTTP round trip (no GPU inference, no KV slot).
/// Every await is select-able so a Stop click drops the in-flight request immediately.
pub async fn tokenize_texts_cancellable(
    base_url: &str,
    api_key: &str,
    texts: &[String],
    cancel: &CancelSignal,
) -> Result<Vec<usize>, String> {
    let url = format!("{}/v1/tokenize", base_url.trim_end_matches('/'));
    let client = crate::llm::http();
    let mut request = client
        .post(&url)
        .timeout(Duration::from_secs(5))
        .json(&json!({ "texts": texts }));
    if !api_key.trim().is_empty() {
        request = request.header("Authorization", format!("Bearer {api_key}"));
    }
    if cancel.is_cancelled() {
        return Err("aborted".into());
    }
    let response = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err("aborted".into()),
        res = request.send() => res.map_err(|e| format!("tokenize request failed: {e}"))?,
    };
    if !response.status().is_success() {
        return Err(format!("tokenize returned {}", response.status()));
    }
    let body: Value = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err("aborted".into()),
        res = response.json() => res.map_err(|e| format!("tokenize decode failed: {e}"))?,
    };
    let list = body
        .get("counts")
        .and_then(Value::as_array)
        .ok_or_else(|| "tokenize response missing counts".to_string())?;
    if list.len() != texts.len() {
        return Err(format!("tokenize returned {} counts for {} texts", list.len(), texts.len()));
    }
    Ok(list
        .iter()
        .map(|value| value.as_u64().unwrap_or(0) as usize)
        .collect())
}

pub async fn tokenize_texts(
    base_url: &str,
    api_key: &str,
    texts: &[String],
) -> Result<Vec<usize>, String> {
    tokenize_texts_cancellable(base_url, api_key, texts, &CancelSignal::new()).await
}

/// Best-effort prefetch of the static wire parts into the shared exact-token cache.
pub(crate) async fn prefetch_context(
    profile: &Profile,
    prep: &TurnPrep,
    live: &[Message],
    cancel: &CancelSignal,
) {
    let mut texts: Vec<String> = Vec::new();
    texts.push(prep.system.clone());
    texts.push(prep.explicit_skills.clone());
    texts.push(prep.tail_context.clone());
    if !prep.tool_schemas.is_empty() {
        texts.push(serde_json::to_string(&prep.tool_schemas).unwrap_or_default());
    }
    for message in live {
        if !message.content.is_empty() {
            texts.push(message.content.clone());
        }
        if !message.reasoning_content.is_empty() {
            texts.push(message.reasoning_content.clone());
        }
        for call in &message.tool_calls {
            if !call.arguments.is_empty() {
                texts.push(call.arguments.clone());
            }
        }
    }
    if let Ok(counts) =
        tokenize_texts_cancellable(&profile.base_url, &profile.api_key, &texts, cancel).await
    {
        for (text, count) in texts.iter().zip(counts) {
            crate::token_cache::store(text, count);
        }
    }
}
