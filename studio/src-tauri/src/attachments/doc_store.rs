// Document attachment operations kept separate to keep the core store readable.

use std::fs;
use std::path::{Path, PathBuf};

use super::document;
use super::fsutil::harden;
use super::{Attachment, Store, MAX_PDF_BYTES};
use crate::media::b64;

impl Store {
    /// Unified attachment intake: image, PDF (text extracted and cached), or UTF-8 text.
    pub fn save_file(&self, session_id: &str, name: &str, bytes: &[u8]) -> Result<Attachment, String> {
        if super::sniff(bytes).is_some_and(|(mime, _)| mime.starts_with("image/")) {
            return self.save_bytes(session_id, name, bytes);
        }
        if document::is_pdf(bytes) {
            if bytes.len() as u64 > MAX_PDF_BYTES {
                return Err(format!(
                    "PDF is {} MB; the limit is {} MB",
                    bytes.len() / (1024 * 1024),
                    MAX_PDF_BYTES / (1024 * 1024)
                ));
            }
            let doc = crate::pdf::extract(bytes).map_err(|e| format!("invalid PDF: {e}"))?;
            let pages = doc.page_count() as u32;
            let chars = doc.pages.iter().map(|page| page.chars().count() as u64).sum();
            let cached = document::render_pdf_pages(&doc);
            let dir = self.prepare_session(session_id)?;
            let id = crate::util::new_id("att");
            let (display, file) = self.persist(&dir, &id, name, bytes, "pdf")?;
            let cache = dir.join(format!("{file}.txt"));
            fs::write(&cache, cached.as_bytes()).map_err(|e| format!("write PDF text cache: {e}"))?;
            harden(&cache, 0o600);
            return Ok(Attachment {
                id,
                kind: "document".into(),
                mime: "application/pdf".into(),
                rel_path: format!("attachments/{session_id}/{file}"),
                name: display,
                bytes: bytes.len() as u64,
                width: None,
                height: None,
                pages: Some(pages),
                chars: Some(chars),
            });
        }
        let ext = document::text_ext(name).ok_or_else(|| {
            "unsupported file type: attach an image, PDF, or UTF-8 text/code document".to_string()
        })?;
        let text = document::decode_text(bytes)?;
        let dir = self.prepare_session(session_id)?;
        let id = crate::util::new_id("att");
        let (display, file) = self.persist(&dir, &id, name, bytes, ext)?;
        Ok(Attachment {
            id,
            kind: "document".into(),
            mime: document::mime_for(ext).into(),
            rel_path: format!("attachments/{session_id}/{file}"),
            name: display,
            bytes: bytes.len() as u64,
            width: None,
            height: None,
            pages: None,
            chars: Some(text.chars().count() as u64),
        })
    }

    pub fn save_file_base64(&self, session_id: &str, name: &str, data: &str) -> Result<Attachment, String> {
        let raw = b64::strip_data_url(data.trim());
        let bytes = b64::decode(raw)?;
        self.save_file(session_id, name, &bytes)
    }

    pub fn save_file_path(&self, session_id: &str, path: &str) -> Result<Attachment, String> {
        let source = PathBuf::from(path);
        if !source.is_file() {
            return Err(format!("not a file: {path}"));
        }
        let meta = fs::metadata(&source).map_err(|e| format!("stat {path}: {e}"))?;
        if meta.len() > MAX_PDF_BYTES {
            return Err("file is larger than the 25 MB limit".into());
        }
        let bytes = fs::read(&source).map_err(|e| format!("read {path}: {e}"))?;
        let name = source.file_name().and_then(|n| n.to_str()).unwrap_or("document");
        self.save_file(session_id, name, &bytes)
    }

    /// Text preview / model injection for a document attachment or sandboxed file path.
    pub fn read_text(&self, rel_or_id: &str, workspace_root: &str) -> Result<String, String> {
        let path = self.resolve(rel_or_id, workspace_root)?;
        self.text_at(&path)
    }

    pub fn text_for(&self, attachment: &Attachment, workspace_root: &str) -> Result<String, String> {
        let path = self.resolve(&attachment.rel_path, workspace_root)?;
        self.text_at(&path)
    }

    fn text_at(&self, path: &Path) -> Result<String, String> {
        if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("pdf")) {
            if let Ok(cached) = fs::read_to_string(cache_path(path)) {
                return Ok(cached);
            }
        }
        let bytes = fs::read(path).map_err(|e| format!("read: {e}"))?;
        if document::is_pdf(&bytes) {
            let doc = crate::pdf::extract(&bytes).map_err(|e| format!("invalid PDF: {e}"))?;
            return Ok(document::render_pdf_pages(&doc));
        }
        if super::sniff(&bytes).is_some_and(|(mime, _)| mime.starts_with("image/")) {
            return Err("not a text document".into());
        }
        document::decode_text(&bytes)
    }
}

fn cache_path(pdf: &Path) -> PathBuf {
    let name = pdf.file_name().and_then(|n| n.to_str()).unwrap_or("document.pdf");
    pdf.with_file_name(format!("{name}.txt"))
}
