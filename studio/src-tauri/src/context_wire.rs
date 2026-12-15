// Wire token accounting and dynamic document-budget fitting. Uses the real wire produced
// by `context_docs` (never a synthetic estimate) and keeps the input strictly inside the
// model's real window with an output reserve.

use serde_json::Value;

use crate::attachments::Attachment;
use crate::context;
use crate::context_docs::{self, BuiltChat};
use crate::doc_budget::DocInclusion;
use crate::models::Message;

#[derive(Clone, Debug, Default)]
pub struct WireBuckets {
    pub system_tokens: usize,
    pub tools_tokens: usize,
    pub attachments_tokens: usize,
    pub history_tokens: usize,
    pub total_tokens: usize,
}

pub struct FittedWire {
    pub wire: Vec<Value>,
    pub docs: Vec<DocInclusion>,
    pub buckets: WireBuckets,
    pub over_budget: bool,
}

fn content_tokens(content: &Value) -> usize {
    match content {
        Value::String(text) => context::estimate_tokens(text),
        Value::Array(parts) => parts
            .iter()
            .map(|part| match part.get("type").and_then(Value::as_str) {
                Some("text") => context::estimate_tokens(
                    part.get("text").and_then(Value::as_str).unwrap_or_default(),
                ),
                Some("image_url") => 1_100,
                _ => context::estimate_tokens(&part.to_string()),
            })
            .sum(),
        _ => 0,
    }
}

/// Estimate tokens for one OpenAI wire message without ever counting base64 image bytes.
pub fn message_tokens(message: &Value) -> usize {
    let mut total = 4 + content_tokens(message.get("content").unwrap_or(&Value::Null));
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            total += context::estimate_tokens(&call.to_string());
        }
    }
    total
}

pub fn wire_tokens(wire: &[Value]) -> usize {
    wire.iter().map(message_tokens).sum()
}

pub fn tools_tokens(tools: &[Value]) -> usize {
    if tools.is_empty() {
        return 0;
    }
    let serialized = serde_json::to_string(tools).unwrap_or_default();
    context::estimate_tokens(&serialized)
}

/// Split an assembled wire into the four inspector buckets plus total. The system bucket
/// covers the system prompt, conventions, skills index and per-turn tail context; tools
/// are the advertised schemas; attachments are the included document/image payloads;
/// history is everything else (active messages and compaction summaries).
pub fn buckets_for(
    wire: &[Value],
    docs: &[DocInclusion],
    system: &str,
    explicit: &str,
    tail: &str,
    tools: &[Value],
) -> WireBuckets {
    let system_tokens = context::estimate_tokens(system)
        + context::estimate_tokens(explicit)
        + context::estimate_tokens(tail);
    let tools_tokens = tools_tokens(tools);
    let attachments_tokens: usize = docs.iter().map(|d| d.tokens).sum();
    let total_tokens = wire_tokens(wire) + tools_tokens;
    let history_tokens = total_tokens
        .saturating_sub(system_tokens)
        .saturating_sub(attachments_tokens)
        .saturating_sub(tools_tokens);
    WireBuckets {
        system_tokens,
        tools_tokens,
        attachments_tokens,
        history_tokens,
        total_tokens: system_tokens + tools_tokens + attachments_tokens + history_tokens,
    }
}

fn assemble(
    live: &[Message],
    system: &str,
    explicit: &str,
    tail: &str,
    tools: &[Value],
    image_url: &dyn Fn(&Attachment) -> Option<String>,
    doc_text: &dyn Fn(&Attachment) -> Option<String>,
    doc_budget_chars: usize,
    context_len: usize,
) -> FittedWire {
    let BuiltChat { mut wire, docs } = context_docs::build_chat_with_docs_stats(
        live,
        system,
        image_url,
        doc_text,
        doc_budget_chars,
        context_len,
    );
    context::append_to_last_user(&mut wire, explicit);
    context::append_to_last_user(&mut wire, tail);
    let buckets = buckets_for(&wire, &docs, system, explicit, tail, tools);
    FittedWire { wire, docs, buckets, over_budget: false }
}

/// Build the wire with an explicit shared document character budget and mark whether
/// the estimate still exceeds the safe input budget. Used by the exact-token fitter.
#[allow(clippy::too_many_arguments)]
pub fn build_wire_with_budget(
    live: &[Message],
    system: &str,
    explicit: &str,
    tail: &str,
    tools: &[Value],
    image_url: &dyn Fn(&Attachment) -> Option<String>,
    doc_text: &dyn Fn(&Attachment) -> Option<String>,
    doc_budget_chars: usize,
    context_limit: usize,
) -> FittedWire {
    let mut fitted = assemble(
        live,
        system,
        explicit,
        tail,
        tools,
        image_url,
        doc_text,
        doc_budget_chars,
        context_limit,
    );
    let budget = context::input_budget(context_limit).max(256);
    fitted.over_budget = fitted.buckets.total_tokens > budget;
    fitted
}

/// Raw wire with every document included in full (no truncation), used to decide whether
/// automatic compaction should run before the budget fit trims attachments.
#[allow(clippy::too_many_arguments)]
pub fn raw_wire(
    live: &[Message],
    system: &str,
    explicit: &str,
    tail: &str,
    tools: &[Value],
    image_url: &dyn Fn(&Attachment) -> Option<String>,
    doc_text: &dyn Fn(&Attachment) -> Option<String>,
    context_limit: usize,
) -> FittedWire {
    let mut full = assemble(
        live,
        system,
        explicit,
        tail,
        tools,
        image_url,
        doc_text,
        0,
        context_limit,
    );
    full.over_budget =
        full.buckets.total_tokens > context::input_budget(context_limit).max(256);
    full
}

/// Build the wire and, when needed, shrink document injection budgets until the total
/// fits `context_limit - reserve_output_tokens`. Full documents are preserved whenever
/// they fit; only the overflowing case trims with head + key sections + tail.
#[allow(clippy::too_many_arguments)]
pub fn fit_wire(
    live: &[Message],
    system: &str,
    explicit: &str,
    tail: &str,
    tools: &[Value],
    image_url: &dyn Fn(&Attachment) -> Option<String>,
    doc_text: &dyn Fn(&Attachment) -> Option<String>,
    context_limit: usize,
) -> FittedWire {
    let budget = context::input_budget(context_limit).max(256);
    let full = assemble(
        live,
        system,
        explicit,
        tail,
        tools,
        image_url,
        doc_text,
        0,
        context_limit,
    );
    if full.buckets.total_tokens <= budget {
        return full;
    }
    let docs_chars: usize = full.docs.iter().map(|d| d.total_chars).sum();
    if docs_chars == 0 {
        let mut over = full;
        over.over_budget = true;
        return over;
    }
    let mut lo = 256usize;
    let mut hi = docs_chars.max(256);
    let mut best: Option<FittedWire> = None;
    for _ in 0..12 {
        if lo > hi {
            break;
        }
        let mid = lo + (hi - lo) / 2;
        let candidate = assemble(
            live,
            system,
            explicit,
            tail,
            tools,
            image_url,
            doc_text,
            mid,
            context_limit,
        );
        if candidate.buckets.total_tokens <= budget {
            best = Some(candidate);
            lo = mid + 1;
        } else {
            hi = mid.saturating_sub(1);
        }
    }
    if let Some(found) = best {
        return found;
    }
    let mut minimal = assemble(
        live,
        system,
        explicit,
        tail,
        tools,
        image_url,
        doc_text,
        256,
        context_limit,
    );
    minimal.over_budget = minimal.buckets.total_tokens > budget;
    minimal
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Message;

    fn msg(role: &str, content: &str) -> Message {
        Message {
            id: "m".into(),
            session_id: "s".into(),
            turn_id: "t".into(),
            seq: 1,
            role: role.into(),
            content: content.into(),
            reasoning_content: String::new(),
            tool_calls: Vec::new(),
            tool_call_id: String::new(),
            stats_json: "{}".into(),
            attachments: Vec::new(),
            created_at: 0,
        }
    }

    #[test]
    fn buckets_add_up_and_image_payload_is_not_counted_as_base64() {
        let live = vec![msg("user", "hello world")];
        let data = format!("data:image/png;base64,{}", "A".repeat(10_000));
        let wire = vec![
            serde_json::json!({"role":"system","content":"sys"}),
            serde_json::json!({"role":"user","content":[
                {"type":"text","text":"look"},
                {"type":"image_url","image_url":{"url": data}}
            ]}),
        ];
        let docs = vec![DocInclusion {
            name: "shot.png".into(),
            kind: "image".into(),
            mime: "image/png".into(),
            tokens: 1_100,
            total_chars: 0,
            included_chars: 0,
            truncated: false,
            injected_text: String::new(),
        }];
        let b = buckets_for(&wire, &docs, "sys", "", "", &[]);
        assert_eq!(b.attachments_tokens, 1_100);
        assert!(b.total_tokens < 1_300, "{}", b.total_tokens);
        assert_eq!(
            b.total_tokens,
            b.system_tokens + b.tools_tokens + b.attachments_tokens + b.history_tokens
        );
        let _ = live;
    }
}
