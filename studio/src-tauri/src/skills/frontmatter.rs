// Minimal hand-written YAML frontmatter parser for SKILL.md files.

use crate::util::one_line;

pub const MAX_SKILL_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug, Default)]
pub struct ParsedSkill {
    pub name: Option<String>,
    pub description: Option<String>,
    pub enabled: Option<bool>,
    pub body: String,
}

pub fn valid_slug(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub fn slugify(input: &str) -> String {
    let mut out = String::new();
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('-') {
            out.push('-');
        }
        if out.len() >= 64 {
            break;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "skill".to_string()
    } else {
        trimmed
    }
}

fn unquote(value: &str) -> String {
    let value = value.trim();
    if value.len() >= 2 {
        let bytes = value.as_bytes();
        if (bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[bytes.len() - 1] == b'\'')
        {
            return value[1..value.len() - 1].to_string();
        }
    }
    value.to_string()
}

fn first_line_description(body: &str) -> String {
    let line = body
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    one_line(line.trim_start_matches('#').trim(), 160)
}

/// Parse a SKILL.md body. `fallback_name` is the directory name or file stem used when
/// the frontmatter omits `name`.
pub fn parse(text: &str, fallback_name: &str) -> Result<ParsedSkill, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    if text.len() > MAX_SKILL_BYTES {
        return Err(format!("SKILL.md exceeds {} KB", MAX_SKILL_BYTES / 1024));
    }
    let fallback = slugify(fallback_name);
    let normalized = text.replace("\r\n", "\n");
    if let Some(rest) = normalized.strip_prefix("---\n") {
        let Some((head, body)) = rest.split_once("\n---") else {
            return Err("unterminated frontmatter".into());
        };
        let body = body.strip_prefix('\n').unwrap_or(body).to_string();
        let mut parsed = ParsedSkill {
            body,
            ..Default::default()
        };
        for line in head.lines() {
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            let value = unquote(value);
            match key.trim() {
                "name" => {
                    if !valid_slug(&value) {
                        return Err(format!("invalid skill name `{value}`"));
                    }
                    parsed.name = Some(value);
                }
                "description" => parsed.description = Some(value),
                "enabled" => {
                    let lower = value.to_ascii_lowercase();
                    if matches!(lower.as_str(), "false" | "no" | "0" | "off") {
                        parsed.enabled = Some(false);
                    } else if matches!(lower.as_str(), "true" | "yes" | "1" | "on") {
                        parsed.enabled = Some(true);
                    }
                }
                _ => {}
            }
        }
        if parsed.name.is_none() {
            parsed.name = Some(fallback);
        }
        if parsed.description.as_deref().unwrap_or("").trim().is_empty() {
            parsed.description = Some(first_line_description(&parsed.body));
        }
        return Ok(parsed);
    }
    let body = normalized;
    let description = first_line_description(&body);
    Ok(ParsedSkill {
        name: Some(fallback),
        description: Some(description),
        enabled: None,
        body,
    })
}

/// Stable serialization for `skill_save`: enough frontmatter for humans to edit by hand.
pub fn render(name: &str, description: &str, enabled: bool, body: &str) -> String {
    let desc = one_line(description.trim(), 300);
    format!(
        "---\nname: {name}\ndescription: {desc}\nenabled: {}\n---\n\n{}\n",
        if enabled { "true" } else { "false" },
        body.trim()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_frontmatter_and_falls_back_to_heading() {
        let parsed = parse("---\nname: paper_brief\ndescription: Summarize papers\nenabled: false\n---\n# Heading\nBody", "dir").unwrap();
        assert_eq!(parsed.name.as_deref(), Some("paper_brief"));
        assert_eq!(parsed.description.as_deref(), Some("Summarize papers"));
        assert_eq!(parsed.enabled, Some(false));
        assert!(parsed.body.contains("# Heading"));

        let plain = parse("# My Skill\nDo things", "my-skill").unwrap();
        assert_eq!(plain.name.as_deref(), Some("my-skill"));
        assert_eq!(plain.description.as_deref(), Some("My Skill"));
    }

    #[test]
    fn rejects_invalid_slug() {
        assert!(valid_slug("paper-brief_2"));
        assert!(!valid_slug("../evil"));
        assert!(parse("---\nname: ../evil\n---\nbody", "x").is_err());
    }
}
