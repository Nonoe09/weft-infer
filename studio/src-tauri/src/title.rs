// Clean, short session titles derived from the first effective user prompt.

pub fn is_default_title(title: &str) -> bool {
    let value = title.trim();
    value.is_empty() || value == "New session" || value == "新会话"
}

/// Strip Markdown control characters and line breaks, collapse whitespace, and keep the
/// first ~24 characters so a sidebar row stays readable.
pub fn auto_title(prompt: &str) -> String {
    let mut clean = String::new();
    let mut pending_space = false;
    for ch in prompt.chars() {
        if ch.is_whitespace() {
            pending_space = true;
            continue;
        }
        if matches!(ch, '#' | '*' | '_' | '`' | '>' | '~' | '[' | ']' | '(' | ')' | '{' | '}' | '|') {
            continue;
        }
        if pending_space && !clean.is_empty() {
            clean.push(' ');
        }
        pending_space = false;
        clean.push(ch);
    }
    let cleaned = clean.trim().trim_matches(|ch: char| {
        ch.is_ascii_punctuation() && !matches!(ch, '+' | '-' | '#')
    });
    let trimmed: String = cleaned.chars().take(24).collect();
    trimmed.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_titles_are_recognized_in_both_languages() {
        assert!(is_default_title("New session"));
        assert!(is_default_title("新会话"));
        assert!(is_default_title("  "));
        assert!(!is_default_title("paper"));
    }

    #[test]
    fn markdown_and_newlines_are_removed_and_length_is_capped() {
        assert_eq!(auto_title("# **Hello**\nworld"), "Hello world");
        let long = "请分析这篇非常非常长的论文里面所有的核心贡献与实验数据并给出结论谢谢";
        let title = auto_title(long);
        assert_eq!(title.chars().count(), 24);
        assert!(!title.contains('\n'));
    }
}
