// Naming and payload shaping for MCP tools: every helper here is pure, so the injected
// vocabulary can be unit-tested without a live server.

use serde_json::{json, Value};

use super::ToolInfo;

pub(super) fn parse_tools(listed: &Value) -> Vec<ToolInfo> {
    let mut out: Vec<ToolInfo> = listed
        .get("tools")
        .and_then(Value::as_array)
        .map(|tools| {
            tools
                .iter()
                .filter_map(|tool| {
                    let name = tool.get("name").and_then(Value::as_str)?.to_string();
                    let read_only = tool
                        .pointer("/annotations/readOnlyHint")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    Some(ToolInfo {
                        description: tool
                            .get("description")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        schema: tool
                            .get("inputSchema")
                            .cloned()
                            .unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
                        name,
                        read_only,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub(super) fn spec(name: &str, tool: &ToolInfo) -> Value {
    let note = if tool.read_only { " (read-only)" } else { "" };
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": format!("[MCP] {}{note}", tool.description),
            "parameters": tool.schema,
        }
    })
}

/// Join text parts; anything structured is serialised so the model still sees it.
pub(super) fn flatten_content(result: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(items) = result.get("content").and_then(Value::as_array) {
        for item in items {
            match item.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(text) = item.get("text").and_then(Value::as_str) {
                        parts.push(text.to_string());
                    }
                }
                _ => parts.push(item.to_string()),
            }
        }
    }
    if parts.is_empty() {
        if let Some(structured) = result.get("structuredContent") {
            parts.push(structured.to_string());
        }
    }
    parts.join("\n")
}

/// Lowercase, ASCII-safe slug used inside the injected tool name.
pub(super) fn slugify(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
        if out.len() >= 20 {
            break;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() { "server".to_string() } else { trimmed }
}

/// `mcp__<server>__<tool>`, deduplicated and clamped to the 64-character function-name
/// limit that OpenAI-shaped endpoints enforce.
pub(super) fn safe_name(slug: &str, tool: &str, taken: &mut Vec<String>) -> String {
    let mut tool_clean = String::new();
    for ch in tool.chars() {
        tool_clean.push(if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            ch
        } else {
            '_'
        });
    }
    let base = format!("mcp__{slug}__{tool_clean}");
    let mut candidate: String = base.chars().take(64).collect();
    let mut counter = 2;
    while taken.iter().any(|name| name == &candidate) {
        let suffix = format!("_{counter}");
        let keep = 64usize.saturating_sub(suffix.len());
        candidate = format!("{}{suffix}", base.chars().take(keep).collect::<String>());
        counter += 1;
    }
    candidate
}

#[cfg(test)]
mod tests {
    use super::{flatten_content, parse_tools, safe_name, slugify};
    use serde_json::json;

    #[test]
    fn names_are_openai_safe_unique_and_bounded() {
        let mut taken = Vec::new();
        let first = safe_name("my_server", "do.thing!", &mut taken);
        assert_eq!(first, "mcp__my_server__do_thing_");
        taken.push(first.clone());
        let second = safe_name("my_server", "do.thing!", &mut taken);
        assert_ne!(first, second);
        assert!(second.ends_with("_2"));
        let long = safe_name(&"s".repeat(20), &"t".repeat(60), &mut taken);
        assert!(long.len() <= 64, "{long}");
        assert!(long.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'));
    }

    #[test]
    fn tool_listing_is_sorted_by_name() {
        let listed = json!({
            "tools": [
                { "name": "zeta", "description": "z" },
                { "name": "alpha", "description": "a" },
                { "name": "beta", "description": "b" }
            ]
        });
        let names: Vec<String> = parse_tools(&listed).into_iter().map(|t| t.name).collect();
        assert_eq!(names, vec!["alpha", "beta", "zeta"]);
    }

    #[test]
    fn tool_listing_honours_the_read_only_hint() {
        let listed = json!({
            "tools": [
                { "name": "echo", "description": "reads", "inputSchema": {"type":"object"},
                  "annotations": { "readOnlyHint": true } },
                { "name": "write", "description": "writes", "inputSchema": {"type":"object"} }
            ]
        });
        let tools = parse_tools(&listed);
        assert_eq!(tools.len(), 2);
        assert!(tools[0].read_only);
        assert!(!tools[1].read_only, "no hint means not read-only");
    }

    #[test]
    fn content_flattening_handles_text_and_structured_parts() {
        let result = json!({ "content": [
            { "type": "text", "text": "hello" },
            { "type": "text", "text": "world" }
        ]});
        assert_eq!(flatten_content(&result), "hello\nworld");
        let structured = json!({ "structuredContent": { "ok": true } });
        assert_eq!(flatten_content(&structured), "{\"ok\":true}");
    }

    #[test]
    fn slugs_survive_hostile_names() {
        assert_eq!(slugify("My Server ✨"), "my_server");
        assert_eq!(slugify("!!!"), "server");
    }
}
