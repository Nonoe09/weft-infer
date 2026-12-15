// Document injection and history budgeting for the chat wire format. Kept apart from
// `context.rs` so the core token estimates and compaction rules stay easy to read.

use serde_json::{json, Value};

use crate::attachments::Attachment;
use crate::context::estimate_tokens;
use crate::doc_budget::{doc_tokens, trim_document, DocInclusion};
use crate::models::Message;

pub struct BuiltChat {
    pub wire: Vec<Value>,
    pub docs: Vec<DocInclusion>,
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

fn wire_tokens(messages: &[Message], doc_chars: usize) -> usize {
    let mut total = if doc_chars > 0 { (doc_chars / 3).max(1) } else { 0 };
    for m in messages {
        total += if m.role == "summary" {
            estimate_tokens(&m.content)
        } else {
            content_tokens(m)
        };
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
/// pairing stays valid, while the current user message and document-bearing turns are
/// never touched (documents already carry their own budget).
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
    let fixed = estimate_tokens(system) + wire_tokens(messages, doc_chars);
    if fixed <= budget {
        return;
    }
    for i in 0..messages.len() {
        if Some(i) == latest
            || messages[i].role == "summary"
            || messages[i].attachments.iter().any(|a| a.is_document())
        {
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
        let now = estimate_tokens(system) + wire_tokens(messages, doc_chars);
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
    build_chat_with_docs_stats(
        messages,
        system,
        image_url,
        doc_text,
        doc_budget_chars,
        context_len,
    )
    .wire
}

/// Full builder: returns the OpenAI wire plus per-document inclusion stats (how many
/// chars were kept from each PDF/text attachment and whether it was truncated). A
/// `doc_budget_chars` of 0 means unlimited; otherwise the budget is shared across every
/// document attachment in the active history.
pub fn build_chat_with_docs_stats(
    messages: &[Message],
    system: &str,
    image_url: &dyn Fn(&Attachment) -> Option<String>,
    doc_text: &dyn Fn(&Attachment) -> Option<String>,
    doc_budget_chars: usize,
    context_len: usize,
) -> BuiltChat {
    let latest = latest_user_index(messages);
    let mut fitted = messages.to_vec();
    fit_history(&mut fitted, system, latest, context_len, doc_budget_chars);
    let total_docs: usize = fitted
        .iter()
        .map(|m| m.attachments.iter().filter(|a| a.is_document()).count())
        .sum();
    let per_doc = if doc_budget_chars == 0 || total_docs == 0 {
        usize::MAX
    } else {
        (doc_budget_chars / total_docs).max(256)
    };

    let mut out: Vec<Value> = Vec::new();
    let mut docs: Vec<DocInclusion> = Vec::new();
    if !system.trim().is_empty() {
        out.push(json!({ "role": "system", "content": system }));
    }
    for m in fitted.iter() {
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
                let (value, mut found) = user_message(m, image_url, doc_text, per_doc);
                docs.append(&mut found);
                out.push(value);
            }
        }
    }
    BuiltChat { wire: out, docs }
}

fn user_message(
    m: &Message,
    image_url: &dyn Fn(&Attachment) -> Option<String>,
    doc_text: &dyn Fn(&Attachment) -> Option<String>,
    per_doc: usize,
) -> (Value, Vec<DocInclusion>) {
    let mut stats: Vec<DocInclusion> = Vec::new();
    let mut images: Vec<String> = Vec::new();
    for attachment in m.attachments.iter().filter(|a| a.is_image()) {
        if let Some(url) = image_url(attachment) {
            images.push(url);
            stats.push(DocInclusion {
                name: attachment.name.clone(),
                kind: "image".into(),
                mime: attachment.mime.clone(),
                tokens: 1_100,
                total_chars: 0,
                included_chars: 0,
                truncated: false,
                injected_text: String::new(),
            });
        }
    }
    let mut body = m.content.clone();
    for attachment in m.attachments.iter().filter(|a| a.is_document()) {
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
        let (shown, included, cut) = trim_document(&text, per_doc);
        if !body.is_empty() {
            body.push_str("\n\n");
        }
        body.push_str(&format!(
            "[Attached document: {} ({}) — DO NOT ask the user for a file path; full/excerpted text is provided directly below, use it directly and do NOT call read_file or list_dir for this attachment]\n<<<DOCUMENT {}>>>\n{}\n<<<END DOCUMENT>>>",
            attachment.name,
            meta,
            attachment.name,
            shown.trim_end()
        ));
        if cut {
            body.push_str(&format!(
                "\n[document truncated to fit the context budget: showing ~{} of {total} chars]",
                included
            ));
        }
        stats.push(DocInclusion {
            name: attachment.name.clone(),
            kind: attachment.kind.clone(),
            mime: attachment.mime.clone(),
            tokens: doc_tokens(&shown),
            total_chars: total,
            included_chars: included,
            truncated: cut,
            injected_text: shown.clone(),
        });
    }
    if images.is_empty() {
        return (json!({ "role": "user", "content": body }), stats);
    }
    let mut parts: Vec<Value> = Vec::new();
    if !body.trim().is_empty() {
        parts.push(json!({ "type": "text", "text": body }));
    }
    for url in images {
        parts.push(json!({ "type": "image_url", "image_url": { "url": url } }));
    }
    (json!({ "role": "user", "content": parts }), stats)
}

fn normalise_args(raw: &str) -> String {
    if raw.trim().is_empty() {
        "{}".to_string()
    } else {
        raw.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Message;

    fn msg(id: &str, role: &str, content: &str, attachments: Vec<Attachment>) -> Message {
        Message {
            id: id.into(),
            session_id: "s".into(),
            turn_id: "t".into(),
            seq: 0,
            role: role.into(),
            content: content.into(),
            reasoning_content: String::new(),
            tool_calls: Vec::new(),
            tool_call_id: String::new(),
            stats_json: "{}".into(),
            attachments,
            created_at: 0,
        }
    }

    fn doc_attachment() -> Attachment {
        Attachment {
            id: "att_1".into(),
            kind: "document".into(),
            mime: "application/pdf".into(),
            rel_path: "attachments/s/att_1__paper.pdf".into(),
            name: "paper.pdf".into(),
            bytes: 1024,
            width: None,
            height: None,
            pages: Some(3),
            chars: Some(19),
        }
    }

    #[test]
    fn follow_up_keeps_the_document_message_byte_identical() {
        let attachment = doc_attachment();
        let first = vec![msg("u1", "user", "summarize", vec![attachment])];
        let image_url = |_: &Attachment| None;
        let doc_text = |_: &Attachment| Some("DOC_BODY_UNIQUE".to_string());
        let wire1 = build_chat_with_docs(&first, "SYSTEM", &image_url, &doc_text, 32_000, 8192);
        let mut second = first.clone();
        second.push(msg("a1", "assistant", "summary", Vec::new()));
        second.push(msg("u2", "user", "follow up", Vec::new()));
        let wire2 = build_chat_with_docs(&second, "SYSTEM", &image_url, &doc_text, 32_000, 8192);
        assert_eq!(
            serde_json::to_string(&wire1[0]).unwrap(),
            serde_json::to_string(&wire2[0]).unwrap()
        );
        assert_eq!(
            serde_json::to_string(&wire1[1]).unwrap(),
            serde_json::to_string(&wire2[1]).unwrap(),
            "document-bearing history must stay byte-identical for radix prefix reuse"
        );
        assert!(wire1[1]["content"].as_str().unwrap().contains("DOC_BODY_UNIQUE"));
        // The follow-up must not copy the document onto its tail: the original message
        // already holds it and stays byte-identical, so only the small new turn is prefilled.
        let tail = serde_json::to_string(wire2.last().unwrap()).unwrap();
        assert!(tail.contains("follow up"), "{tail}");
        assert!(!tail.contains("DOC_BODY_UNIQUE"), "{tail}");
    }

    #[test]
    fn stats_report_truncated_documents() {
        let attachment = doc_attachment();
        let first = vec![msg("u1", "user", "read", vec![attachment])];
        let image_url = |_: &Attachment| None;
        let body = format!("ABSTRACT {}CONCLUSION done", "detail ".repeat(400));
        let doc_text = move |_: &Attachment| Some(body.clone());
        let built = build_chat_with_docs_stats(&first, "SYSTEM", &image_url, &doc_text, 500, 8192);
        assert_eq!(built.docs.len(), 1);
        let doc = &built.docs[0];
        assert!(doc.truncated);
        assert!(doc.included_chars < doc.total_chars);
        assert!(doc.included_chars > 100);
        assert!(doc.tokens > 0);
        let content = built.wire[1]["content"].as_str().unwrap();
        assert!(content.contains("ABSTRACT"));
        assert!(content.contains("CONCLUSION"));
    }
}
