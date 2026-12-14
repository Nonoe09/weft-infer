// OpenAI-compatible client: model discovery and one streaming chat completion.
//
// The engine is reached from Rust, not the webview, so no CORS handshake and no key ever
// enters JavaScript. Only the deltas cross the IPC boundary.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde_json::{json, Value};

use crate::context::DEFAULT_CONTEXT;
use crate::models::{ProfileProbe, ToolCall};

#[derive(Default)]
pub struct Accumulator {
    content: String,
    reasoning: String,
    calls: BTreeMap<u64, ToolCall>,
    finish: String,
}

impl Accumulator {
    pub fn apply(&mut self, delta: &Value) {
        if let Some(text) = delta.get("content").and_then(Value::as_str) {
            self.content.push_str(text);
        }
        // Weft emits `reasoning_content`; some gateways use `reasoning`.
        for key in ["reasoning_content", "reasoning"] {
            if let Some(text) = delta.get(key).and_then(Value::as_str) {
                self.reasoning.push_str(text);
            }
        }
        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for (fallback, call) in calls.iter().enumerate() {
                let index = call
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or(fallback as u64);
                let entry = self
                    .calls
                    .entry(index)
                    .or_insert_with(|| ToolCall { id: String::new(), name: String::new(), arguments: String::new() });
                if let Some(id) = call.get("id").and_then(Value::as_str) {
                    if !id.is_empty() {
                        entry.id = id.to_string();
                    }
                }
                if let Some(function) = call.get("function") {
                    if let Some(name) = function.get("name").and_then(Value::as_str) {
                        entry.name.push_str(name);
                    }
                    if let Some(args) = function.get("arguments").and_then(Value::as_str) {
                        entry.arguments.push_str(args);
                    }
                }
            }
        }
    }

    pub fn finish_reason(&mut self, value: &Value) {
        if let Some(reason) = value.get("finish_reason").and_then(Value::as_str) {
            if !reason.is_empty() {
                self.finish = reason.to_string();
            }
        }
    }

    pub fn into_outcome(self) -> ChatOutcome {
        let mut calls: Vec<ToolCall> = self
            .calls
            .into_values()
            .filter(|c| !c.name.is_empty())
            .collect();
        for (idx, call) in calls.iter_mut().enumerate() {
            if call.id.is_empty() {
                call.id = format!("call_{}", idx + 1);
            }
            if call.arguments.trim().is_empty() {
                call.arguments = "{}".to_string();
            }
        }
        ChatOutcome {
            content: self.content,
            reasoning: self.reasoning,
            tool_calls: calls,
            finish_reason: self.finish,
        }
    }
}

#[derive(Default, Debug)]
pub struct ChatOutcome {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: String,
}

pub struct ChatRequest<'a> {
    pub base_url: &'a str,
    pub api_key: &'a str,
    pub model: &'a str,
    pub messages: &'a [Value],
    pub tools: &'a [Value],
    pub temperature: f64,
    pub max_tokens: u32,
    pub abort: Arc<AtomicBool>,
    /// True when this request carries `image_url` parts, so a 400 can be explained as a
    /// missing vision encoder instead of a generic protocol failure.
    pub has_images: bool,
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

pub async fn stream_chat<F>(request: ChatRequest<'_>, mut on_delta: F) -> Result<ChatOutcome, String>
where
    F: FnMut(&str, &str),
{
    let url = format!("{}/v1/chat/completions", request.base_url.trim_end_matches('/'));
    let mut body = json!({
        "model": request.model,
        "messages": request.messages,
        "stream": true,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    });
    if !request.tools.is_empty() {
        body["tools"] = Value::Array(request.tools.to_vec());
        body["tool_choice"] = json!("auto");
    }

    let mut builder = client().post(&url).json(&body);
    if !request.api_key.is_empty() {
        builder = builder.header("Authorization", bearer(request.api_key));
    }
    let response = builder.send().await.map_err(|e| format!("request failed: {e}"))?;
    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        if let Some(message) = vision_error(status.as_u16(), request.has_images, request.model) {
            return Err(format!("{message} ({})", text.chars().take(300).collect::<String>()));
        }
        let text = text.chars().take(600).collect::<String>();
        return Err(format!("engine returned {status}: {text}"));
    }

    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    let mut acc = Accumulator::default();
    let mut done = false;

    while !done {
        let chunk = tokio::select! {
            next = stream.next() => next,
            _ = tokio::time::sleep(Duration::from_millis(150)) => {
                if request.abort.load(Ordering::SeqCst) {
                    return Err("aborted".to_string());
                }
                continue;
            }
        };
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
            let Some(choice) = value.get("choices").and_then(|c| c.get(0)) else { continue };
            if let Some(delta) = choice.get("delta") {
                let content = delta.get("content").and_then(Value::as_str).unwrap_or("");
                let reasoning = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                acc.apply(delta);
                if !reasoning.is_empty() {
                    on_delta("reasoning", reasoning);
                }
                if !content.is_empty() {
                    on_delta("content", content);
                }
            }
            acc.finish_reason(choice);
        }
        if request.abort.load(Ordering::SeqCst) {
            return Err("aborted".to_string());
        }
    }
    Ok(acc.into_outcome())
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
        for key in ["context_length", "max_model_len", "max_seq_len"] {
            if let Some(value) = entry.get(key).and_then(Value::as_u64) {
                ctx = ctx.max(value as usize);
            }
        }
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
        "The model `{model}` rejected the image input (HTTP {status}). This endpoint is \
         serving a text-only model: switch to a multimodal model (for example Qwen2.5-VL or \
         a vision-capable gateway) or send the message without attachments. Native vision \
         inside the Weft engine arrives in the next checkpoint."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_interleaved_content_reasoning_and_parallel_calls() {
        let mut acc = Accumulator::default();
        acc.apply(&json!({"reasoning_content": "think ", "content": "Hel"}));
        acc.apply(&json!({"content": "lo"}));
        acc.apply(&json!({"reasoning_content": "ing"}));
        acc.apply(&json!({"tool_calls": [{"index": 0, "id": "a", "function": {"name": "read_file", "arguments": "{\"pa"}}]}));
        acc.apply(&json!({"tool_calls": [{"index": 1, "id": "b", "function": {"name": "list_dir", "arguments": "{}"}}]}));
        acc.apply(&json!({"tool_calls": [{"index": 0, "function": {"arguments": "th\":\"x\"}"}}]}));
        acc.finish_reason(&json!({"finish_reason": "tool_calls"}));
        let out = acc.into_outcome();
        assert_eq!(out.content, "Hello");
        assert_eq!(out.reasoning, "think ing");
        assert_eq!(out.tool_calls.len(), 2);
        assert_eq!(out.tool_calls[0].name, "read_file");
        assert_eq!(out.tool_calls[0].arguments, "{\"path\":\"x\"}");
        assert_eq!(out.finish_reason, "tool_calls");
    }

    #[test]
    fn missing_ids_and_arguments_get_safe_defaults() {
        let mut acc = Accumulator::default();
        acc.apply(&json!({"tool_calls": [{"index": 0, "function": {"name": "list_dir"}}]}));
        let out = acc.into_outcome();
        assert_eq!(out.tool_calls[0].id, "call_1");
        assert_eq!(out.tool_calls[0].arguments, "{}");
    }

    #[test]
    fn a_vision_rejection_is_explained_not_echoed() {
        let message = vision_error(400, true, "qwen2.5-7b-instruct").unwrap();
        assert!(message.contains("text-only model"), "{message}");
        assert!(message.contains("Qwen2.5-VL"), "{message}");
        assert!(vision_error(422, true, "m").is_some());
        // A plain text request keeps the raw engine error: nothing to explain.
        assert!(vision_error(400, false, "m").is_none());
        assert!(vision_error(500, true, "m").is_none());
    }
}
