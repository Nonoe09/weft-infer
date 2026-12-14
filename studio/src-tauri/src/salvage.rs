// Recovering a tool call that the model printed as prose.
//
// Qwen2.5-Instruct emits the documented `<tool_call>` block when the rendered prompt is
// exactly its training shape; when it regresses it writes the same JSON inside a Markdown
// fence (```python / ```json) or as a bare object. Those turns used to end as plain chat
// and nothing happened. This module promotes such a block to a real call — but only when
// it is unambiguously a call, so an ordinary code answer is never swallowed:
//
//   1. the block body must be a JSON object or array,
//   2. every entry needs a string `name` and an `arguments` value that is an object or a
//      JSON-encoded object,
//   3. every `name` must be in the set the request actually declared.
//
// Accepted blocks are cut from the visible content, so the transcript never shows both a
// raw JSON blob and a tool card.

use serde_json::{Map, Value};

use crate::models::ToolCall;

/// A candidate region in the content plus the JSON body it holds.
struct Candidate {
    start: usize,
    end: usize,
    body: String,
}

/// Index just past the JSON value that starts at `start` (brace/bracket balanced,
/// string- and escape-aware). Returns `None` for an unterminated value.
fn json_end(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if start >= bytes.len() || (bytes[start] != b'{' && bytes[start] != b'[') {
        return None;
    }
    let mut depth: i32 = 0;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, &byte) in bytes[start..].iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(start + offset + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Strips the info string of a fence (`python`, `json`, ...), keeping the body start.
fn fence_body_start(text: &str, from: usize, to: usize) -> usize {
    let slice = &text[from..to];
    match slice.find('\n') {
        Some(newline) => {
            let first = slice[..newline].trim();
            // `{"name": ...` on the fence line is the body, not a language tag.
            if first.is_empty() || first.starts_with('{') || first.starts_with('[') {
                from
            } else {
                from + newline + 1
            }
        }
        None => from,
    }
}

fn find_candidates(text: &str) -> Vec<Candidate> {
    let mut out: Vec<Candidate> = Vec::new();
    let mut cursor = 0usize;

    // The documented textual protocol: some gateways deliver it verbatim instead of
    // converting it into a structured delta, so it is promoted here too.
    while let Some(open) = text[cursor..].find("<tool_call>").map(|i| i + cursor) {
        let body_from = open + "<tool_call>".len();
        let Some(close) = text[body_from..]
            .find("</tool_call>")
            .map(|i| i + body_from)
        else {
            break;
        };
        out.push(Candidate {
            start: open,
            end: close + "</tool_call>".len(),
            body: text[body_from..close].to_string(),
        });
        cursor = close + "</tool_call>".len();
    }
    cursor = 0;
    while let Some(open) = text[cursor..].find("```").map(|i| i + cursor) {
        let body_from = open + 3;
        let Some(close) = text[body_from..].find("```").map(|i| i + body_from) else {
            break;
        };
        let body_start = fence_body_start(text, body_from, close);
        out.push(Candidate {
            start: open,
            end: close + 3,
            body: text[body_start..close].to_string(),
        });
        cursor = close + 3;
    }

    // A reply that *is* the bare object, which is the other shape 7B models fall back to.
    let trimmed_start = text.len() - text.trim_start().len();
    if trimmed_start < text.len() && text.as_bytes()[trimmed_start] == b'{' {
        if let Some(end) = json_end(text, trimmed_start) {
            let already = out
                .iter()
                .any(|c| trimmed_start >= c.start && trimmed_start < c.end);
            if !already {
                out.push(Candidate {
                    start: trimmed_start,
                    end,
                    body: text[trimmed_start..end].to_string(),
                });
            }
        }
    }
    out.sort_by_key(|c| c.start);
    out
}

fn arguments_of(entry: &Map<String, Value>) -> Option<String> {
    let raw = entry.get("arguments").or_else(|| entry.get("parameters"))?;
    match raw {
        Value::Object(_) => Some(raw.to_string()),
        Value::String(text) => {
            let parsed: Value = serde_json::from_str(text).ok()?;
            parsed.is_object().then(|| parsed.to_string())
        }
        _ => None,
    }
}

/// Turns one candidate body into calls, or `None` when it is not unambiguously a call.
fn promote(body: &str, allowed: &[String]) -> Option<Vec<ToolCall>> {
    let value: Value = serde_json::from_str(body.trim()).ok()?;
    let entries: Vec<&Map<String, Value>> = match &value {
        Value::Object(map) => vec![map],
        Value::Array(items) => items
            .iter()
            .map(|item| item.as_object())
            .collect::<Option<Vec<_>>>()?,
        _ => return None,
    };
    if entries.is_empty() {
        return None;
    }
    let mut calls = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let name = entry.get("name")?.as_str()?;
        if !allowed.iter().any(|allowed_name| allowed_name == name) {
            return None;
        }
        let arguments = arguments_of(entry)?;
        calls.push(ToolCall {
            id: format!("call_txt_{}", index + 1),
            name: name.to_string(),
            arguments,
        });
    }
    Some(calls)
}

/// Cuts every accepted span out of `text`, normalising the leftover blank lines.
fn strip(mut text: String, spans: &[(usize, usize)]) -> String {
    for &(start, end) in spans.iter().rev() {
        text.replace_range(start..end, "");
    }
    // A fence usually leaves `prose\n\n\nmore`: collapse the run it created.
    while text.contains("\n\n\n") {
        text = text.replace("\n\n\n", "\n\n");
    }
    text.trim_end().to_string()
}

/// Returns the cleaned content and the recovered calls, in reading order.
pub fn salvage(content: &str, allowed: &[String]) -> (String, Vec<ToolCall>) {
    if allowed.is_empty() || !content.contains('{') {
        return (content.to_string(), Vec::new());
    }
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for candidate in find_candidates(content) {
        if let Some(mut found) = promote(&candidate.body, allowed) {
            calls.append(&mut found);
            spans.push((candidate.start, candidate.end));
        }
    }
    if calls.is_empty() {
        return (content.to_string(), calls);
    }
    // Ids are unique across the whole reply, not just within one block.
    for (index, call) in calls.iter_mut().enumerate() {
        call.id = format!("call_txt_{}", index + 1);
    }
    (strip(content.to_string(), &spans), calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn allowed() -> Vec<String> {
        ["read_file", "write_file", "edit_file", "run_shell"]
            .iter()
            .map(|name| name.to_string())
            .collect()
    }

    #[test]
    fn fenced_python_call_is_promoted_and_stripped() {
        // The exact shape the 7B model produced in the desktop app.
        let text = "好的，我来创建。\n```python\n{\"name\":\"write_file\",\"arguments\":{\"path\":\"hello.txt\",\"content\":\"a\\nb\\nc\"}}\n```\n";
        let (clean, calls) = salvage(text, &allowed());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        assert!(calls[0].arguments.contains("hello.txt"));
        assert!(!clean.contains("write_file"), "raw call leaked: {clean}");
        assert!(!clean.contains("```"), "fence leaked: {clean}");
        assert!(clean.contains("我来创建"), "prose lost: {clean}");
    }

    #[test]
    fn json_fence_and_bare_object_both_work() {
        let (_, fenced) = salvage(
            "```json\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt\"}}\n```",
            &allowed(),
        );
        assert_eq!(fenced.len(), 1);
        let (clean, bare) = salvage("  {\"name\":\"read_file\",\"arguments\":{\"path\":\"a\"}}", &allowed());
        assert_eq!(bare.len(), 1);
        assert!(clean.is_empty(), "a bare call must leave no prose: {clean}");
    }

    #[test]
    fn undeclared_names_and_data_blocks_stay_visible() {
        let (clean, calls) = salvage(
            "```python\n{\"name\":\"delete_everything\",\"arguments\":{\"path\":\"/\"}}\n```",
            &allowed(),
        );
        assert!(calls.is_empty());
        assert!(clean.contains("delete_everything") && clean.contains("```"));

        let (data, none) = salvage("```json\n{\"name\": \"hello.txt\", \"lines\": 3}\n```", &allowed());
        assert!(none.is_empty());
        assert!(data.contains("hello.txt"));
    }

    #[test]
    fn ordinary_code_and_broken_blocks_are_untouched() {
        let code = "```python\nprint('hello')\n```";
        let (clean, calls) = salvage(code, &allowed());
        assert!(calls.is_empty());
        assert_eq!(clean, code, "a normal code block must round-trip");

        let broken = "```python\n{\"name\":\"write_file\"";
        let (kept, none) = salvage(broken, &allowed());
        assert!(none.is_empty());
        assert!(kept.contains("write_file"), "a truncated block must stay readable");
    }

    #[test]
    fn json_encoded_arguments_are_unwrapped() {
        let text = "```json\n{\"name\":\"edit_file\",\"arguments\":\"{\\\"path\\\":\\\"a\\\"}\"}\n```";
        let (_, calls) = salvage(text, &allowed());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, "{\"path\":\"a\"}");
    }

    #[test]
    fn parallel_calls_in_one_fence_keep_their_order() {
        let text = "```json\n[{\"name\":\"read_file\",\"arguments\":{\"path\":\"a\"}},{\"name\":\"read_file\",\"arguments\":{\"path\":\"b\"}}]\n```";
        let (_, calls) = salvage(text, &allowed());
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_txt_1");
        assert_eq!(calls[1].id, "call_txt_2");
    }

    #[test]
    fn the_textual_tag_protocol_is_still_recovered() {
        let text = "I will read it.\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}\n</tool_call>\nThen fix.";
        let (clean, calls) = salvage(text, &allowed());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert!(!clean.contains("<tool_call>"));
        assert!(clean.contains("I will read it.") && clean.contains("Then fix."));
    }

    #[test]
    fn nothing_is_promoted_without_declared_tools() {
        let text = "```json\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a\"}}\n```";
        let (clean, calls) = salvage(text, &[]);
        assert!(calls.is_empty());
        assert_eq!(clean, text);
    }
}
