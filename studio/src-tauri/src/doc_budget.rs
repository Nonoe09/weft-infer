// Document budget: deterministic head + key-section + tail trimming and per-attachment
// inclusion metadata shared by the agent wire builder and the context inspector.

use serde::{Deserialize, Serialize};

use crate::context::estimate_tokens;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DocInclusion {
    pub name: String,
    pub kind: String,
    pub mime: String,
    pub tokens: usize,
    pub total_chars: usize,
    pub included_chars: usize,
    pub truncated: bool,
    /// Exact text injected into the wire for this document (empty for images).
    #[serde(skip)]
    pub injected_text: String,
}

fn is_key_section(line: &str) -> bool {
    let lower = line.to_lowercase();
    [
        "abstract",
        "introduction",
        "background",
        "method",
        "approach",
        "experiment",
        "result",
        "evaluation",
        "conclusion",
        "summary",
        "overview",
        "摘要",
        "引言",
        "背景",
        "方法",
        "实验",
        "结果",
        "结论",
        "总结",
        "核心",
    ]
    .iter()
    .any(|term| lower.contains(term))
}

/// Keep the opening (abstract/introduction), keyword-bearing middle sections and the
/// closing conclusion, preserving the original order. Returns the shown text, how many
/// original characters were kept, and whether anything was omitted.
pub fn trim_document(text: &str, max_chars: usize) -> (String, usize, bool) {
    let chars: Vec<char> = text.chars().collect();
    let total = chars.len();
    if max_chars == 0 || total <= max_chars {
        return (text.to_string(), total, false);
    }
    if max_chars < 240 {
        let shown: String = chars.iter().take(max_chars).collect();
        return (shown, max_chars, true);
    }
    let head_budget = max_chars * 40 / 100;
    let tail_budget = max_chars * 30 / 100;
    let mid_budget = max_chars.saturating_sub(head_budget + tail_budget);
    let head_end = head_budget.min(total);
    let tail_start = total.saturating_sub(tail_budget).max(head_end);
    let head: String = chars[..head_end].iter().collect();
    let tail: String = chars[tail_start..].iter().collect();
    let middle: String = chars[head_end..tail_start].iter().collect();
    let lines: Vec<&str> = middle.split_inclusive('\n').collect();
    let mut chosen = vec![false; lines.len()];
    let mut used = 0usize;
    // Prefer complete key-section lines first, in original order.
    for (i, line) in lines.iter().enumerate() {
        let n = line.chars().count();
        if is_key_section(line) && used + n <= mid_budget {
            chosen[i] = true;
            used += n;
        }
    }
    // Fill remaining middle budget from the beginning of the omitted portion so the
    // document still reads continuously right after the opening.
    if used < mid_budget {
        for (i, line) in lines.iter().enumerate() {
            if chosen[i] {
                continue;
            }
            let n = line.chars().count();
            if used + n > mid_budget {
                continue;
            }
            chosen[i] = true;
            used += n;
        }
    }
    let mut middle_out = String::new();
    let mut omitted = 0usize;
    let flush = |out: &mut String, omitted: &mut usize| {
        if *omitted > 0 {
            out.push_str(&format!("\n[... {} chars omitted ...]\n", *omitted));
            *omitted = 0;
        }
    };
    for (i, line) in lines.iter().enumerate() {
        if chosen[i] {
            flush(&mut middle_out, &mut omitted);
            middle_out.push_str(line);
        } else {
            omitted += line.chars().count();
        }
    }
    flush(&mut middle_out, &mut omitted);
    let included = head_end + used + (total - tail_start);
    let mut out = String::with_capacity(head.len() + middle_out.len() + tail.len() + 64);
    out.push_str(&head);
    if !middle_out.is_empty() {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&middle_out);
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&tail);
    (out, included, true)
}

pub fn doc_tokens(text: &str) -> usize {
    estimate_tokens(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_keeps_head_key_sections_and_tail() {
        let mut text = String::from("ABSTRACT first page markers\n");
        for i in 0..80 {
            text.push_str(&format!("filler line {i} ordinary details\n"));
        }
        text.push_str("\nCONCLUSION final result marker\nEND\n");
        let (shown, included, cut) = trim_document(&text, 600);
        assert!(cut);
        assert!(shown.contains("ABSTRACT first page"));
        assert!(shown.contains("CONCLUSION final result"));
        assert!(shown.contains("omitted"));
        assert!(included < text.chars().count());
        assert!(included <= 600 + 80, "included {included}");
    }

    #[test]
    fn trim_passthrough_and_tiny_budget() {
        let text = "short document";
        assert_eq!(trim_document(text, 4096), (text.to_string(), 14, false));
        let (shown, included, cut) = trim_document(&"x".repeat(500), 100);
        assert!(cut);
        assert_eq!(included, 100);
        assert_eq!(shown.chars().count(), 100);
    }
}
