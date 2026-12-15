// Small, dependency-free helpers shared by the storage, sandbox and agent layers.

use std::fs;
use std::io;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

pub fn new_id(prefix: &str) -> String {
    let raw = uuid::Uuid::new_v4().simple().to_string();
    format!("{prefix}_{}", &raw[..12])
}

/// Write through a sibling temp file so an interrupted write never truncates the original.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let tmp = match path.file_name().and_then(|n| n.to_str()) {
        Some(name) => path.with_file_name(format!(".{name}.weft-tmp")),
        None => return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid path")),
    };
    fs::write(&tmp, bytes)?;
    #[cfg(windows)]
    {
        // Windows rename does not replace an existing destination.
        if path.exists() {
            let _ = fs::remove_file(path);
        }
    }
    fs::rename(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

/// Keep the head and tail of oversized tool output: the middle of a build log is noise,
/// the first error and the final verdict are not. All cuts land on UTF-8 char boundaries.
pub fn truncate_middle(text: &str, max_bytes: usize) -> (String, bool) {
    if max_bytes == 0 || text.len() <= max_bytes {
        return (text.to_string(), false);
    }
    let budget = max_bytes.max(64);
    let head_budget = budget / 2;
    let tail_budget = budget.saturating_sub(head_budget);
    let mut head_end = head_budget.min(text.len());
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = text.len().saturating_sub(tail_budget).max(head_end);
    while tail_start < text.len() && !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let omitted = &text[head_end..tail_start];
    let summary = format!(
        "{}\n… [{} lines / {} bytes omitted] …\n{}",
        &text[..head_end],
        omitted.lines().count(),
        omitted.len(),
        &text[tail_start..]
    );
    (summary, true)
}

/// SHA-256 of a file's bytes, lowercase hex. Used to detect out-of-band edits before a
/// turn is reverted.
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

pub fn one_line(text: &str, max_chars: usize) -> String {    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max_chars {
        return flat;
    }
    flat.chars().take(max_chars).collect::<String>() + "…"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_keeps_head_and_tail() {
        let text = format!("HEAD{}TAIL", "x".repeat(10_000));
        let (out, truncated) = truncate_middle(&text, 2_000);
        assert!(truncated);
        assert!(out.starts_with("HEAD"));
        assert!(out.ends_with("TAIL"));
        assert!(out.len() < text.len());
    }

    #[test]
    fn short_text_is_untouched() {
        let (out, truncated) = truncate_middle("hello", 2_000);
        assert!(!truncated);
        assert_eq!(out, "hello");
    }

    #[test]
    fn small_budgets_and_cjk_boundaries_never_panic() {
        for len in 401..2_050usize {
            let text = "中a".repeat(len / 2 + 1);
            for budget in [64usize, 400, 1_024, 2_000] {
                let (out, cut) = truncate_middle(&text, budget);
                if cut {
                    assert!(out.starts_with('中') || out.starts_with('a'));
                    assert!(out.contains("omitted"));
                }
            }
        }
        let exact = "汉".repeat(800);
        let (out, cut) = truncate_middle(&exact, 400);
        assert!(cut);
        assert!(out.len() < exact.len());
    }

    #[test]
    fn sha256_matches_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
