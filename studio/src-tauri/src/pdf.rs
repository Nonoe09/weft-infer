// Native PDF reading for `read_file`: page-aware text extraction, a hard output budget and
// an explicit answer for scanned documents instead of binary noise in the transcript.
//
// The extractor is pure Rust (`pdf-extract` on top of `lopdf`), so the same code runs on
// Windows, macOS and Linux with no `pdftotext`, Python or shelling out.

use std::path::Path;

use serde_json::Value;

use crate::util::truncate_middle;

/// A PDF bigger than this is almost always a scan or a book: refuse instead of blowing up
/// the tool call. 32 MB is comfortably above a two-column paper.
pub const MAX_PDF_BYTES: u64 = 32 * 1024 * 1024;
/// The transcript budget for one read; the agent's own cap is 16 KB, so this is generous.
pub const OUTPUT_BUDGET: usize = 48 * 1024;
/// Pages returned when the caller gives no range: enough for an abstract + conclusion.
const AUTO_PAGES: usize = 3;

pub struct Extracted {
    pub pages: Vec<String>,
}

impl Extracted {
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// A page counts as text-bearing when it has a non-whitespace character; a scan yields
    /// empty strings from the extractor.
    pub fn pages_with_text(&self) -> usize {
        self.pages.iter().filter(|page| page.chars().any(|c| !c.is_whitespace())).count()
    }
}

pub fn extract(bytes: &[u8]) -> Result<Extracted, String> {
    let pages = pdf_extract::extract_text_from_mem_by_pages(bytes)
        .map_err(|e| format!("cannot extract text: {e}"))?;
    Ok(Extracted { pages })
}

/// Render the requested page range as the tool output the model sees.
pub fn render(label: &str, doc: &Extracted, args: &Value) -> Result<String, String> {
    let total = doc.page_count();
    if total == 0 {
        return Ok(format!(
            "{label} (PDF: the document declares no readable pages; it may be corrupt or \
             password-protected)"
        ));
    }
    if doc.pages_with_text() == 0 {
        return Ok(format!(
            "{label} (PDF, {total} pages): no text layer. This is a scanned/image-only PDF, so \
             there is nothing to read as text and OCR is not available here. Tell the user this \
             honestly and ask for a text or digital-text version instead of guessing its content."
        ));
    }

    let (start, end) = page_range(args, total)?;
    let mut out = format!(
        "{label} (PDF, {total} pages of text, showing pages {start}-{end}). \
         Pass start_page/end_page to read another range.\n"
    );
    let mut used = 0usize;
    let mut shown = 0usize;
    for page in start..=end {
        let body = doc.pages[page - 1].trim();
        if body.is_empty() {
            continue;
        }
        let block = format!("\n--- page {page} ---\n{body}\n");
        if used + block.len() > OUTPUT_BUDGET {
            let left = OUTPUT_BUDGET.saturating_sub(used);
            if left > 512 {
                let (head, _) = truncate_middle(&block, left);
                out.push_str(&head);
                shown += 1;
            }
            out.push_str(&format!(
                "\n[stopped at page {page} to stay inside the {} KB output budget; pages {}-{total} \
                 were not shown]",
                OUTPUT_BUDGET / 1024,
                page.max(start + shown)
            ));
            return Ok(out);
        }
        out.push_str(&block);
        used += block.len();
        shown += 1;
    }
    if shown == 0 {
        out.push_str("\n[the requested pages contain no text]");
    }
    Ok(out)
}

fn page_range(args: &Value, total: usize) -> Result<(usize, usize), String> {
    let start = args
        .get("start_page")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(1)
        .max(1)
        .min(total);
    let end = args
        .get("end_page")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or_else(|| (start + AUTO_PAGES - 1).min(total))
        .clamp(start, total);
    Ok((start, end))
}

/// Entry point used by `read_file`; `path` is already resolved inside the workspace.
pub fn read(path: &Path, label: &str, bytes: &[u8], args: &Value) -> Result<String, String> {
    let _ = path;
    if bytes.len() as u64 > MAX_PDF_BYTES {
        return Err(format!(
            "{label} is a {} MB PDF; refusing to parse above {} MB",
            bytes.len() / (1024 * 1024),
            MAX_PDF_BYTES / (1024 * 1024)
        ));
    }
    let doc = extract(bytes).map_err(|e| format!("{label}: {e}"))?;
    render(label, &doc, args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A real, xref-correct PDF with one text line per page (Helvetica, WinAnsi), so the
    /// tests exercise the actual parser rather than a stub.
    fn build_pdf(lines: &[&str]) -> Vec<u8> {
        let mut objects: Vec<String> = Vec::new();
        let count = lines.len();
        let kids: Vec<String> = (0..count).map(|i| format!("{} 0 R", 3 + i * 2)).collect();
        objects.push("<< /Type /Catalog /Pages 2 0 R >>".to_string());
        objects.push(format!(
            "<< /Type /Pages /Kids [{}] /Count {count} >>",
            kids.join(" ")
        ));
        for (i, line) in lines.iter().enumerate() {
            let content_id = 4 + i * 2;
            objects.push(format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 {} 0 R >> >> /Contents {content_id} 0 R >>",
                3 + (count * 2)
            ));
            let content = format!("BT /F1 16 Tf 72 720 Td ({line}) Tj ET\n");
            objects.push(format!(
                "<< /Length {} >>\nstream\n{content}endstream",
                content.len()
            ));
        }
        objects.push(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_string(),
        );

        let mut out = String::from("%PDF-1.4\n");
        let mut offsets = Vec::new();
        for (index, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", index + 1));
        }
        let xref = out.len();
        out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
        for offset in &offsets {
            out.push_str(&format!("{offset:010} 00000 n \n"));
        }
        out.push_str(&format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        ));
        out.into_bytes()
    }

    #[test]
    fn extracts_pages_and_slices_them_on_request() {
        let bytes = build_pdf(&["Abstract alpha", "Method beta", "Conclusion gamma"]);
        let doc = extract(&bytes).expect("parse");
        assert_eq!(doc.page_count(), 3);
        assert_eq!(doc.pages_with_text(), 3);
        assert!(doc.pages[2].contains("Conclusion gamma"));

        let first = render("paper.pdf", &doc, &json!({})).unwrap();
        assert!(first.contains("pages 1-3"));
        assert!(first.contains("Abstract alpha"));
        assert!(first.contains("--- page 3 ---"));

        let sliced = render("paper.pdf", &doc, &json!({ "start_page": 3 })).unwrap();
        assert!(sliced.contains("pages 3-3"));
        assert!(sliced.contains("Conclusion gamma"));
        assert!(!sliced.contains("Abstract alpha"));

        let clamped = render("paper.pdf", &doc, &json!({ "start_page": 9 })).unwrap();
        assert!(clamped.contains("pages 3-3"), "out-of-range start clamps: {clamped}");
    }

    #[test]
    fn a_scan_reports_no_text_layer_instead_of_garbage() {
        let bytes = build_pdf(&["", ""]);
        let doc = extract(&bytes).expect("parse");
        assert_eq!(doc.page_count(), 2);
        assert_eq!(doc.pages_with_text(), 0);
        let out = render("scan.pdf", &doc, &json!({})).unwrap();
        assert!(out.contains("no text layer"), "{out}");
        assert!(out.contains("2 pages"), "{out}");
        assert!(out.contains("OCR"), "{out}");
    }

    #[test]
    fn a_broken_file_says_so_and_an_oversized_one_is_refused() {
        let err = read(Path::new("x.pdf"), "broken.pdf", b"%PDF-1.4 not really", &json!({}))
            .unwrap_err();
        assert!(err.contains("broken.pdf"), "{err}");

        let big = vec![0u8; (MAX_PDF_BYTES + 1) as usize];
        let err = read(Path::new("x.pdf"), "big.pdf", &big, &json!({})).unwrap_err();
        assert!(err.contains("refusing to parse"), "{err}");
    }

    #[test]
    fn the_output_budget_stops_a_long_document() {
        let page = "filler ".repeat(4_000);
        let lines: Vec<&str> = (0..6).map(|_| page.as_str()).collect();
        let bytes = build_pdf(&lines);
        let doc = extract(&bytes).expect("parse");
        let out = render("long.pdf", &doc, &json!({ "start_page": 1, "end_page": 6 })).unwrap();
        assert!(out.len() <= OUTPUT_BUDGET + 1_024, "{} bytes", out.len());
        assert!(out.contains("output budget"), "{out}");
    }
}
