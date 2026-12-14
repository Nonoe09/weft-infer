// Document attachment rules: PDF text extraction cache and the text/code whitelist.

use crate::pdf;

pub const MAX_PDF_BYTES: u64 = 25 * 1024 * 1024;
pub const MAX_TEXT_BYTES: u64 = 5 * 1024 * 1024;

pub const TEXT_EXTS: &[&str] = &[
    "txt", "md", "markdown", "json", "csv", "tsv", "yaml", "yml", "toml", "xml", "html", "css",
    "js", "ts", "tsx", "jsx", "py", "rs", "go", "java", "c", "cpp", "h", "hpp", "sh", "sql", "log",
    "tex",
];

pub fn is_pdf(bytes: &[u8]) -> bool {
    bytes.len() >= 5 && bytes.starts_with(b"%PDF-")
}

pub fn text_ext(name: &str) -> Option<&'static str> {
    let ext = name.rsplit_once('.').map(|(_, ext)| ext)?.to_ascii_lowercase();
    TEXT_EXTS.iter().copied().find(|known| *known == ext)
}

pub fn mime_for(ext: &str) -> &'static str {
    match ext {
        "md" | "markdown" => "text/markdown",
        "json" => "application/json",
        "csv" => "text/csv",
        "tsv" => "text/tab-separated-values",
        "yaml" | "yml" => "application/yaml",
        "toml" => "application/toml",
        "xml" => "application/xml",
        "html" => "text/html",
        "css" => "text/css",
        "js" | "jsx" => "text/javascript",
        "ts" | "tsx" => "text/typescript",
        "py" => "text/x-python",
        "rs" => "text/x-rust",
        "go" => "text/x-go",
        "java" => "text/x-java",
        "c" | "h" => "text/x-c",
        "cpp" | "hpp" => "text/x-c++",
        "sh" => "text/x-shellscript",
        "sql" => "application/sql",
        "tex" => "text/x-tex",
        _ => "text/plain",
    }
}

pub fn decode_text(bytes: &[u8]) -> Result<String, String> {
    if bytes.len() as u64 > MAX_TEXT_BYTES {
        return Err(format!(
            "text file is {} MB; the limit is {} MB",
            bytes.len() / (1024 * 1024),
            MAX_TEXT_BYTES / (1024 * 1024)
        ));
    }
    if bytes.iter().any(|b| *b == 0) {
        return Err("unsupported binary file: documents must be UTF-8 text".into());
    }
    let text = std::str::from_utf8(bytes).map_err(|_| "file is not valid UTF-8 text".to_string())?;
    Ok(text.to_string())
}

/// Render extracted pages into a stable cache text. A scan says so explicitly.
pub fn render_pdf_pages(doc: &pdf::Extracted) -> String {
    let total = doc.page_count();
    if total == 0 {
        return "[PDF declares no readable pages; the file may be corrupt or password-protected.]".into();
    }
    if doc.pages_with_text() == 0 {
        return format!(
            "[PDF: {total} pages, no text layer. This is a scanned/image-only PDF; OCR is not available here, so no text can be extracted.]"
        );
    }
    let mut out = String::new();
    for (index, page) in doc.pages.iter().enumerate() {
        let body = page.trim();
        if body.is_empty() {
            continue;
        }
        out.push_str(&format!("--- page {} ---\n{}\n\n", index + 1, body));
    }
    let (capped, _) = crate::util::truncate_middle(&out, 512 * 1024);
    capped
}
