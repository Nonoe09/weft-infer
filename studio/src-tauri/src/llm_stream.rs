// Streaming SSE accumulator for OpenAI-compatible chat completions. Kept out of
// `llm.rs` so usage parsing and the budgeted context/compaction helpers fit in their files.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::models::ToolCall;

#[derive(Default)]
pub struct Accumulator {
    content: String,
    reasoning: String,
    calls: BTreeMap<u64, ToolCall>,
    finish: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
}

impl Accumulator {
    pub fn push_content(&mut self, text: &str) {
        self.content.push_str(text);
    }

    pub fn push_reasoning(&mut self, text: &str) {
        self.reasoning.push_str(text);
    }

    pub fn apply(&mut self, delta: &Value) {
        if let Some(text) = delta.get("content").and_then(Value::as_str) {
            self.push_content(text);
        }
        // Weft emits `reasoning_content`; some gateways use `reasoning`.
        for key in ["reasoning_content", "reasoning"] {
            if let Some(text) = delta.get(key).and_then(Value::as_str) {
                self.push_reasoning(text);
            }
        }
        self.apply_tools(delta);
    }

    pub fn apply_tools(&mut self, delta: &Value) {
        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for (fallback, call) in calls.iter().enumerate() {
                let index = call
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or(fallback as u64);
                let entry = self.calls.entry(index).or_insert_with(|| ToolCall {
                    id: String::new(),
                    name: String::new(),
                    arguments: String::new(),
                });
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

    /// OpenAI `usage` object; Weft also exposes `cached_tokens` at the top level of the
    /// non-stream body and inside the final stream chunk's `weft` receipt.
    pub fn apply_usage(&mut self, usage: &Value) {
        let number = |value: &Value, key: &str| -> Option<u32> {
            value.get(key).and_then(Value::as_u64).map(|v| v as u32)
        };
        if let Some(v) = number(usage, "prompt_tokens") {
            self.prompt_tokens = v;
        }
        if let Some(v) = number(usage, "completion_tokens") {
            self.completion_tokens = v;
        }
        if let Some(v) = number(usage, "cached_tokens") {
            self.cached_tokens = v;
        }
        if let Some(v) = usage
            .get("prompt_tokens_details")
            .and_then(|details| number(details, "cached_tokens"))
        {
            self.cached_tokens = v;
        }
    }

    pub fn apply_weft(&mut self, weft: &Value) {
        if let Some(v) = weft.get("radix_reused").and_then(Value::as_u64) {
            self.cached_tokens = v as u32;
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
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            cached_tokens: self.cached_tokens,
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct ChatOutcome {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
}

impl ChatOutcome {
    pub fn usage_json(&self) -> Value {
        json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
        })
    }
}
