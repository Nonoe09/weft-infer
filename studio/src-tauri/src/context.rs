// Context budgeting. Token counts are estimates (4 ASCII chars or 1 wide char per
// token), which is all a compaction trigger needs. When the live history approaches the
// model's real `context_length`, older turns collapse into one structured summary row.

use serde_json::{json, Value};

use crate::models::Message;
use crate::util::{one_line, truncate_middle};

pub const DEFAULT_CONTEXT: usize = 8_192;
const KEEP_RECENT: usize = 6;
const SUMMARY_BUDGET: usize = 6_000;

pub fn estimate_tokens(text: &str) -> usize {
    let mut ascii = 0usize;
    let mut wide = 0usize;
    for ch in text.chars() {
        if ch.is_ascii() {
            ascii += 1;
        } else {
            wide += 1;
        }
    }
    (ascii / 4 + wide).max(1)
}

pub fn estimate_messages(messages: &[Message]) -> usize {
    messages
        .iter()
        .map(|m| {
            estimate_tokens(&m.content)
                + estimate_tokens(&m.reasoning_content)
                + m.tool_calls.iter().map(|c| estimate_tokens(&c.arguments) + 8).sum::<usize>()
                // A screenshot costs roughly a thousand tokens once encoded; ignoring it
                // would let a long image thread overflow the window before compaction.
                + m.attachments.iter().filter(|a| a.is_image()).count() * 1_100
                + m.attachments
                    .iter()
                    .filter(|a| a.is_document())
                    .map(|a| (a.chars.unwrap_or(0) as usize / 4).min(6_000))
                    .sum::<usize>()
                + 6
        })
        .sum()
}

/// Does this conversation carry image input? Drives the vision-capability hint in `llm`.
pub fn has_images(messages: &[Message]) -> bool {
    messages
        .iter()
        .any(|m| m.attachments.iter().any(|a| a.is_image()))
}

/// 75% of the advertised window is the compaction trigger, leaving room for the reply.
pub fn needs_compaction(used: usize, context_length: usize) -> bool {
    used > context_length.saturating_mul(3) / 4
}

/// OpenAI wire format, including assistant tool_calls and paired tool results.
pub fn build_chat(messages: &[Message], system: &str) -> Vec<Value> {
    build_chat_with(messages, system, &|_| None)
}

/// Same, but a user message carrying images becomes the standard multimodal array:
/// `content: [{type:text}, {type:image_url, image_url:{url}}]`. A text-only message keeps
/// a plain string, which is what every non-vision backend expects.
pub fn build_chat_with(
    messages: &[Message],
    system: &str,
    image_url: &dyn Fn(&crate::attachments::Attachment) -> Option<String>,
) -> Vec<Value> {
    build_chat_rich(messages, system, image_url, &|_| None, 0)
}

/// Full builder used by the agent: images plus structured document text blocks, capped by
/// the per-user-message character budget derived from the model context window.
pub fn build_chat_rich(
    messages: &[Message],
    system: &str,
    image_url: &dyn Fn(&crate::attachments::Attachment) -> Option<String>,
    doc_text: &dyn Fn(&crate::attachments::Attachment) -> Option<String>,
    doc_budget_chars: usize,
) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    if !system.trim().is_empty() {
        out.push(json!({ "role": "system", "content": system }));
    }
    for m in messages {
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
            _ => out.push(user_message(m, image_url, doc_text, doc_budget_chars)),
        }
    }
    out
}

fn user_message(
    m: &Message,
    image_url: &dyn Fn(&crate::attachments::Attachment) -> Option<String>,
    doc_text: &dyn Fn(&crate::attachments::Attachment) -> Option<String>,
    doc_budget_chars: usize,
) -> Value {
    let images: Vec<String> = m
        .attachments
        .iter()
        .filter(|a| a.is_image())
        .filter_map(image_url)
        .collect();
    let docs: Vec<&crate::attachments::Attachment> = m
        .attachments
        .iter()
        .filter(|a| a.is_document())
        .collect();
    let per_doc = if doc_budget_chars > 0 && !docs.is_empty() {
        (doc_budget_chars / docs.len()).max(512)
    } else {
        0
    };
    let mut body = m.content.clone();
    for attachment in docs {
        let Some(text) = doc_text(attachment) else { continue };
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
        body.push_str(&format!(
            "[Attached document: {} ({})]\n<<<DOCUMENT {}>>>\n{}\n<<<END DOCUMENT>>>",
            attachment.name, meta, attachment.name, shown.trim_end()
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

/// Deterministic summariser: no model call, no network. Keeps the three things that make
/// a long agent session resumable — the user's constraints, the files already touched,
/// and what each earlier turn concluded.
pub fn deterministic_summary(messages: &[Message]) -> String {
    let mut constraints: Vec<String> = Vec::new();
    let mut files: Vec<String> = Vec::new();
    let mut log: Vec<String> = Vec::new();

    for m in messages {
        match m.role.as_str() {
            "user" => {
                for line in m.content.lines() {
                    let lower = line.to_lowercase();
                    let is_constraint = ["must", "never", "do not", "don't", "不要", "必须", "严禁", "保持"]
                        .iter()
                        .any(|k| lower.contains(k));
                    if is_constraint && constraints.len() < 10 {
                        constraints.push(one_line(line, 180));
                    }
                }
            }
            "assistant" => {
                for call in &m.tool_calls {
                    if call.name == "edit_file" || call.name == "write_file" {
                        if let Ok(args) = serde_json::from_str::<Value>(&call.arguments) {
                            if let Some(path) = args.get("path").and_then(Value::as_str) {
                                if !files.iter().any(|f| f == path) {
                                    files.push(path.to_string());
                                }
                            }
                        }
                    }
                }
                let text = m.content.trim();
                if !text.is_empty() && log.len() < 16 {
                    log.push(one_line(text, 200));
                }
            }
            _ => {}
        }
    }

    let mut out = String::from("Compacted history of this session.\n");
    if !files.is_empty() {
        out.push_str("\nFiles modified so far:\n");
        for f in &files {
            out.push_str(&format!("- {f}\n"));
        }
    }
    if !constraints.is_empty() {
        out.push_str("\nUser constraints (still binding):\n");
        for c in &constraints {
            out.push_str(&format!("- {c}\n"));
        }
    }
    if !log.is_empty() {
        out.push_str("\nTurn log:\n");
        for entry in &log {
            out.push_str(&format!("- {entry}\n"));
        }
    }
    let (trimmed, _) = truncate_middle(&out, SUMMARY_BUDGET);
    trimmed
}

/// Split point for compaction: everything older than the last `KEEP_RECENT` messages.
/// The cut never lands on a `tool` row, so a tool result is never orphaned from the
/// assistant call that produced it.
pub fn compaction_split(messages: &[Message]) -> usize {
    let mut split = messages.len().saturating_sub(KEEP_RECENT);
    while split < messages.len() && messages[split].role == "tool" {
        split += 1;
    }
    if split >= messages.len() {
        messages.len().saturating_sub(1)
    } else {
        split
    }
}

/// A tool result that would blow the budget is stored head+tail with an explicit marker.
pub fn cap_tool_output(text: &str) -> (String, bool) {
    truncate_middle(text, 16 * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::messages::insert;
    use crate::db::Db;

    fn sample(db: &Db) -> String {
        let session = crate::db::sessions::create(db, "", "").unwrap();
        insert(
            db,
            &session.id,
            "t1",
            "user",
            "You must never touch core/ and 必须 keep the build green",
            "",
            &[],
            "",
            "{}",
        )
        .unwrap();
        let call = crate::models::ToolCall {
            id: "c1".into(),
            name: "edit_file".into(),
            arguments: r#"{"path":"src/main.rs","old_string":"a","new_string":"b"}"#.into(),
        };
        insert(db, &session.id, "t1", "assistant", "Fixed the overflow in main.", "", &[call], "", "{}")
            .unwrap();
        session.id
    }

    #[test]
    fn wide_characters_cost_more_than_ascii() {
        assert!(estimate_tokens("你好世界") > estimate_tokens("abcd"));
        assert_eq!(estimate_tokens(""), 1);
    }

    #[test]
    fn compaction_triggers_at_seventy_five_percent() {
        assert!(!needs_compaction(7_000, 10_000));
        assert!(needs_compaction(7_600, 10_000));
        assert!(needs_compaction(1_000, 1_000));
    }

    #[test]
    fn summary_keeps_constraints_and_modified_files() {
        let db = Db::memory().unwrap();
        let id = sample(&db);
        let msgs = crate::db::messages::list(&db, &id).unwrap();
        let summary = deterministic_summary(&msgs);
        assert!(summary.contains("src/main.rs"));
        assert!(summary.contains("never touch core/"));
        assert!(summary.contains("Fixed the overflow"));
    }

    #[test]
    fn wire_format_pairs_tool_calls_with_results() {
        let db = Db::memory().unwrap();
        let id = sample(&db);
        insert(&db, &id, "t1", "tool", "ok", "", &[], "c1", "{}").unwrap();
        let msgs = crate::db::messages::list(&db, &id).unwrap();
        let wire = build_chat(&msgs, "system prompt");
        assert_eq!(wire[0]["role"], "system");
        let assistant = wire.iter().find(|m| m["role"] == "assistant").unwrap();
        assert_eq!(assistant["tool_calls"][0]["id"], "c1");
        let tool = wire.iter().find(|m| m["role"] == "tool").unwrap();
        assert_eq!(tool["tool_call_id"], "c1");
        assert_eq!(wire.len(), 4);
    }

    #[test]
    fn oversized_tool_output_is_capped() {
        let (out, capped) = cap_tool_output(&"y".repeat(40_000));
        assert!(capped);
        assert!(out.len() < 40_000);
        assert!(out.contains("omitted"));
    }
}
