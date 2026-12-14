// OpenAI-compatible client: model discovery and one streaming chat completion.
//
// The engine is reached from Rust, not the webview, so no CORS handshake and no key ever
// enters JavaScript. Only the deltas cross the IPC boundary.

use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde_json::{json, Value};

use crate::cancel::CancelSignal;
use crate::context::DEFAULT_CONTEXT;
pub use crate::llm_stream::{Accumulator, ChatOutcome};
use crate::llm_think::ThinkSplitter;
use crate::models::ProfileProbe;

pub struct ChatRequest<'a> {
    pub base_url: &'a str,
    pub api_key: &'a str,
    pub model: &'a str,
    pub messages: &'a [Value],
    pub tools: &'a [Value],
    pub temperature: f64,
    pub max_tokens: u32,
    pub cancel: CancelSignal,
    /// True when this request carries `image_url` parts, so a 400 can be explained as a
    /// missing vision encoder instead of a generic protocol failure.
    pub has_images: bool,
    /// auto sends nothing; on/off add enable_thinking hints.
    pub thinking_mode: &'a str,
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(600))
        .build()
        .unwrap_or_default()
}

pub fn http() -> reqwest::Client {
    client()
}

fn bearer(key: &str) -> String {
    format!("Bearer {key}")
}
pub(crate) fn build_body(
    model: &str,
    messages: &[Value],
    tools: &[Value],
    temperature: f64,
    max_tokens: u32,
    thinking_mode: &str,
) -> Value {
    let mut body = json!({
        "model": model,
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
        "temperature": temperature,
        "max_tokens": max_tokens,
    });
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools.to_vec());
        body["tool_choice"] = json!("auto");
    }
    match thinking_mode {
        "on" => {
            body["enable_thinking"] = json!(true);
            body["chat_template_kwargs"] = json!({ "enable_thinking": true });
        }
        "off" => {
            body["enable_thinking"] = json!(false);
            body["chat_template_kwargs"] = json!({ "enable_thinking": false });
        }
        _ => {}
    }
    body
}

pub async fn stream_chat<F>(request: ChatRequest<'_>, mut on_delta: F) -> Result<ChatOutcome, String>
where
    F: FnMut(&str, &str),
{
    let url = format!("{}/v1/chat/completions", request.base_url.trim_end_matches('/'));
    let body = build_body(
        request.model,
        request.messages,
        request.tools,
        request.temperature,
        request.max_tokens,
        request.thinking_mode,
    );

    let mut builder = client().post(&url).json(&body);
    if !request.api_key.is_empty() {
        builder = builder.header("Authorization", bearer(request.api_key));
    }
    // Both connection establishment and waiting for the first byte/headers are
    // cancellable: dropping the reqwest future closes the TCP socket immediately.
    let response = tokio::select! {
        biased;
        _ = request.cancel.cancelled() => return Err("aborted".to_string()),
        res = builder.send() => res.map_err(|e| format!("request failed: {e}"))?,
    };
    if !response.status().is_success() {
        let status = response.status();
        let text = tokio::select! {
            biased;
            _ = request.cancel.cancelled() => return Err("aborted".to_string()),
            text = response.text() => text.unwrap_or_default(),
        };
        if let Some(message) = vision_error(status.as_u16(), request.has_images, request.model) {
            return Err(format!("{message} ({})", text.chars().take(300).collect::<String>()));
        }
        let text = text.chars().take(600).collect::<String>();
        return Err(format!("engine returned {status}: {text}"));
    }

    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    let mut acc = Accumulator::default();
    let mut splitter = ThinkSplitter::new();
    let mut done = false;
    let mut cancelled = false;

    while !done && !cancelled {
        let chunk = tokio::select! {
            biased;
            _ = request.cancel.cancelled() => {
                cancelled = true;
                None
            }
            next = stream.next() => next,
        };
        if cancelled {
            break;
        }
        let Some(chunk) = chunk else { break };
        let bytes = chunk.map_err(|e| format!("stream error: {e}"))?;
        buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(newline) = buffer.find('\n') {
            let line = buffer[..newline].trim_end_matches('\r').to_string();
            buffer.drain(..=newline);
            let Some(payload) = line.strip_prefix("data:") else { continue };
            let payload = payload.trim();
            if payload.is_empty() {
                continue;
            }
            if payload == "[DONE]" {
                done = true;
                break;
            }
            let Ok(value) = serde_json::from_str::<Value>(payload) else { continue };
            if let Some(error) = value.get("error") {
                return Err(format!("engine error: {error}"));
            }
            if let Some(usage) = value.get("usage") {
                acc.apply_usage(usage);
            }
            if let Some(weft) = value.get("weft") {
                acc.apply_weft(weft);
            }
            let Some(choice) = value.get("choices").and_then(|c| c.get(0)) else { continue };
            if let Some(delta) = choice.get("delta") {
                let content = delta.get("content").and_then(Value::as_str).unwrap_or("");
                let reasoning = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                acc.apply_tools(delta);
                if !reasoning.is_empty() {
                    acc.push_reasoning(reasoning);
                    on_delta("reasoning", reasoning);
                }
                if !content.is_empty() {
                    for (kind, text) in splitter.push(content) {
                        if kind == "reasoning" {
                            acc.push_reasoning(&text);
                            on_delta("reasoning", &text);
                        } else {
                            acc.push_content(&text);
                            on_delta("content", &text);
                        }
                    }
                }
            }
            acc.finish_reason(choice);
        }
        if request.cancel.is_cancelled() {
            cancelled = true;
        }
    }
    for (kind, text) in splitter.finish() {
        if kind == "reasoning" {
            acc.push_reasoning(&text);
            on_delta("reasoning", &text);
        } else {
            acc.push_content(&text);
            on_delta("content", &text);
        }
    }
    let mut outcome = acc.into_outcome();
    if cancelled && outcome.finish_reason.is_empty() {
        outcome.finish_reason = "cancelled".into();
    }
    Ok(outcome)
}

/// Read `/v1/models` and return (ids, context_length). Uses the advertised
/// `context_length`, falling back to `max_model_len` and then 8192.
pub async fn models(base_url: &str, api_key: &str) -> Result<(Vec<String>, usize), String> {
    let url = format!("{}/v1/models", base_url.trim_end_matches('/'));
    let mut builder = client().get(&url);
    if !api_key.is_empty() {
        builder = builder.header("Authorization", bearer(api_key));
    }
    let response = builder.send().await.map_err(|e| format!("models request failed: {e}"))?;
    if !response.status().is_success() {
        return Err(format!("models returned {}", response.status()));
    }
    let body: Value = response.json().await.map_err(|e| format!("models decode failed: {e}"))?;
    let entries = body.get("data").and_then(Value::as_array).cloned().unwrap_or_default();
    let mut ids = Vec::new();
    let mut ctx = 0usize;
    for entry in &entries {
        if let Some(id) = entry.get("id").and_then(Value::as_str) {
            ids.push(id.to_string());
        }
        let advertised = ["context_length", "max_model_len", "max_seq_len"]
            .iter()
            .find_map(|key| entry.get(key).and_then(Value::as_u64))
            .unwrap_or(0);
        ctx = ctx.max(advertised as usize);
    }
    Ok((ids, if ctx == 0 { DEFAULT_CONTEXT } else { ctx }))
}

pub async fn probe(base_url: &str, api_key: &str, has_console: bool) -> ProfileProbe {
    let started = Instant::now();
    let mut probe = ProfileProbe {
        ok: false,
        status: 0,
        health: String::new(),
        models: Vec::new(),
        context_length: 0,
        latency_ms: 0,
        error: String::new(),
    };
    let health_url = format!("{}/health", base_url.trim_end_matches('/'));
    // A generic /v1 endpoint (Ollama, vLLM, a hosted API) has no Weft `/health`; probing it
    // would report a healthy server as broken. Only the Weft console answers that route.
    if !has_console {
        match models(base_url, api_key).await {
            Ok((ids, ctx)) => {
                probe.models = ids;
                probe.context_length = ctx;
                probe.status = 200;
                probe.health = format!("v1/models · {} available", probe.models.len());
                probe.ok = true;
            }
            Err(e) => probe.error = e,
        }
        probe.latency_ms = started.elapsed().as_millis() as u64;
        return probe;
    }
    match client().get(&health_url).send().await {
        Ok(response) => {
            probe.status = response.status().as_u16();
            let text = response.text().await.unwrap_or_default();
            probe.health = if let Ok(value) = serde_json::from_str::<Value>(&text) {
                let status = value.get("status").and_then(Value::as_str).unwrap_or("unknown");
                let model = value.get("model").and_then(Value::as_str).unwrap_or("");
                format!("{status} · {model}")
            } else {
                text.chars().take(120).collect()
            };
        }
        Err(e) => probe.error = format!("health: {e}"),
    }
    match models(base_url, api_key).await {
        Ok((ids, ctx)) => {
            probe.models = ids;
            probe.context_length = ctx;
            probe.ok = true;
        }
        Err(e) => {
            if probe.error.is_empty() {
                probe.error = e;
            }
        }
    }
    probe.latency_ms = started.elapsed().as_millis() as u64;
    probe
}

/// Resolve the effective window for the model the session is pinned to.
pub async fn context_length(base_url: &str, api_key: &str, model: &str) -> usize {
    let Ok((ids, ctx)) = models(base_url, api_key).await else {
        return DEFAULT_CONTEXT;
    };
    if model.is_empty() || ids.iter().any(|id| id == model) {
        ctx
    } else {
        DEFAULT_CONTEXT
    }
}

/// A text-only chat template answers an `image_url` part with a protocol error, not with
/// advice. Turn that into the sentence the user needs: the model has no vision encoder.
pub fn vision_error(status: u16, has_images: bool, model: &str) -> Option<String> {
    if !has_images || !matches!(status, 400 | 415 | 422) {
        return None;
    }
    Some(format!(
        "当前模型不支持视觉输入 (image input rejected by `{model}`, HTTP {status}). This \
         endpoint is serving a text-only model; switch to a multimodal VLM model such as \
         Qwen2.5-VL with its mmproj vision encoder, or send the message without attachments."
    ))
}

#[cfg(test)]
#[path = "llm_tests.rs"]
mod tests;
