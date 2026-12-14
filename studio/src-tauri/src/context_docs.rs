// Document injection and history budgeting for the chat wire format. Kept apart from
// `context.rs` so the core token estimates and compaction rules stay easy to read.

use serde_json::{json, Value};

use crate::attachments::Attachment;
use crate::context::estimate_tokens;
use crate::models::Message;
use crate::util::truncate_middle;

/// The most recent uploaded document set: the latest doc-bearing user turn, or the
/// previous upload when the latest user message is a pure-text follow-up.
pub fn active_documents(messages: &[Message]) -> Vec<Attachment> {
    messages
        .iter()
        .rev()
        .filter(|m| m.role == "user")
        .find_map(|m| {
            let docs: Vec<Attachment> = m
                .attachments
                .iter()
                .filter(|a| a.is_document())
                .cloned()
                .collect();
            if docs.is_empty() {
                None
            } else {
                Some(docs)
            }
        })
        .unwrap_or_default()
}

fn latest_user_index(messages: &[Message]) -> Option<usize> {
    messages
        .iter()
        .rposition(|m| !matches!(m.role.as_str(), "summary" | "assistant" | "tool"))
}

fn content_tokens(m: &Message) -> usize {
    estimate_tokens(&m.content)
        + estimate_tokens(&m.reasoning_content)
        + m.tool_calls
            .iter()
            .map(|c| estimate_tokens(&c.arguments) + 8)
            .sum::<usize>()
        + m.attachments.iter().filter(|a| a.is_image()).count() * 1_100
        + 6
}

fn wire_tokens(messages: &[Message], latest: Option<usize>, doc_chars: usize) -> usize {
    let mut total = if doc_chars > 0 { (doc_chars / 3).max(1) } else { 0 };
    for (i, m) in messages.iter().enumerate() {
        total += if m.role == "summary" {
            estimate_tokens(&m.content)
        } else {
            content_tokens(m)
        };
        if Some(i) == latest {
            total += 0;
        }
    }
    total
}

fn shorten(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push('…');
    out
}

/// Keep the newest turn and its document budget first; shrink older history until it fits
/// under the 75% compaction threshold. Older turns are shortened in place so tool-call
/// pairing stays valid, while the current user message is never touched.
fn fit_history(
    messages: &mut [Message],
    system: &str,
    latest: Option<usize>,
    context_len: usize,
    doc_chars: usize,
) {
    if context_len == 0 {
        return;
    }
    let budget = context_len.saturating_mul(3) / 4;
    let fixed = estimate_tokens(system) + wire_tokens(messages, latest, doc_chars);
    if fixed <= budget {
        return;
    }
    for i in 0..messages.len() {
        if Some(i) == latest || messages[i].role == "summary" {
            continue;
        }
        {
            let m = &mut messages[i];
            m.content = shorten(&m.content, 240);
            m.reasoning_content = shorten(&m.reasoning_content, 160);
            for call in &mut m.tool_calls {
                call.arguments = shorten(&call.arguments, 160);
            }
        }
        let now = estimate_tokens(system) + wire_tokens(messages, latest, doc_chars);
        if now <= budget {
            return;
        }
    }
}

pub fn build_chat_with_docs(
    messages: &[Message],
    system: &str,
    image_url: &dyn Fn(&Attachment) -> Option<String>,
    doc_text: &dyn Fn(&Attachment) -> Option<String>,
    doc_budget_chars: usize,
    context_len: usize,
) -> Vec<Value> {
    let active_docs = active_documents(messages);
    let inherited = latest_user_index(messages)
        .map(|idx| {
            !messages[idx]
                .attachments
                .iter()
                .any(|a| a.is_document())
        })
        .unwrap_or(false);
    let latest = latest_user_index(messages);
    let mut fitted = messages.to_vec();
    fit_history(&mut fitted, system, latest, context_len, doc_budget_chars);

    let mut out: Vec<Value> = Vec::new();
    if !system.trim().is_empty() {
        out.push(json!({ "role": "system", "content": system }));
    }
    for (index, m) in fitted.iter().enumerate() {
        match m.role.as_str() {
            "summary" => out.push(json!({
                "role": "system",
                "content": format!("Compacted earlier work (authoritative):\n{}", m.content),
            })),
            "assistant" => {
                let mut value = json!({ "role": "assistant", "content": m.content });
                if !m.tool_calls.is_empty() {
                    let calls: Vec<Value> = m
                        .tool_calls
                        .iter()
                        .map(|c| {
                            json!({
                                "id": c.id,
                                "type": "function",
                                "function": { "name": c.name, "arguments": normalise_args(&c.arguments) }
                            })
                        })
                        .collect();
                    value["tool_calls"] = Value::Array(calls);
                }
                out.push(value);
            }
            "tool" => out.push(json!({
                "role": "tool",
                "tool_call_id": m.tool_call_id,
                "content": m.content,
            })),
            _ => {
                let docs: &[Attachment] = if Some(index) == latest { &active_docs } else { &[] };
                out.push(user_message(m, image_url, doc_text, docs, doc_budget_chars, inherited));
            }
        }
    }
    out
}

fn user_message(
    m: &Message,
    image_url: &dyn Fn(&Attachment) -> Option<String>,
    doc_text: &dyn Fn(&Attachment) -> Option<String>,
    docs: &[Attachment],
    doc_budget_chars: usize,
    inherited: bool,
) -> Value {
    let images: Vec<String> = m
        .attachments
        .iter()
        .filter(|a| a.is_image())
        .filter_map(image_url)
        .collect();
    let per_doc = if doc_budget_chars > 0 && !docs.is_empty() {
        (doc_budget_chars / docs.len()).max(512)
    } else {
        0
    };
    let mut body = m.content.clone();
    for attachment in docs {
        let text = doc_text(attachment)
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| "[Document text could not be extracted.]".to_string());
        let meta = match (attachment.pages, attachment.chars) {
            (Some(pages), Some(chars)) => format!("{}, {pages} pages, {chars} chars", attachment.mime),
            (Some(pages), None) => format!("{}, {pages} pages", attachment.mime),
            (None, Some(chars)) => format!("{}, {chars} chars", attachment.mime),
            (None, None) => attachment.mime.clone(),
        };
        let total = text.chars().count();
        let (shown, cut) = if per_doc > 0 && total > per_doc {
            let (trimmed, _) = truncate_middle(&text, per_doc);
            (trimmed, true)
        } else {
            (text, false)
        };
        if !body.is_empty() {
            body.push_str("\n\n");
        }
        let retained = if inherited { " (retained from an earlier upload)" } else { "" };
        body.push_str(&format!(
            "[Attached document: {} ({}){} — full/excerpted text is provided directly below; DO NOT ask the user for a file path]\n<<<DOCUMENT {}>>>\n{}\n<<<END DOCUMENT>>>",
            attachment.name,
            meta,
            retained,
            attachment.name,
            shown.trim_end()
        ));
        if cut {
            body.push_str(&format!(
                "\n[document truncated to fit the context budget: showing ~{} of {total} chars]",
                shown.chars().count()
            ));
        }
    }
    if images.is_empty() {
        return json!({ "role": "user", "content": body });
    }
    let mut parts: Vec<Value> = Vec::new();
    if !body.trim().is_empty() {
        parts.push(json!({ "type": "text", "text": body }));
    }
    for url in images {
        parts.push(json!({ "type": "image_url", "image_url": { "url": url } }));
    }
    json!({ "role": "user", "content": parts })
}

fn normalise_args(raw: &str) -> String {
    if raw.trim().is_empty() {
        "{}".to_string()
    } else {
        raw.to_string()
    }
}
