// Local attachment store: images, PDFs and UTF-8 text/code documents.
//
// An upload becomes a file under `<app data>/attachments/<session>/`, and only lightweight
// metadata goes into SQLite. Every read is re-checked against the sandbox: `attachments/`
// inside the app data directory, or a workspace-relative path when a folder is bound.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

mod doc_store;
pub mod document;
mod fsutil;
pub mod image;

pub use image::{dimensions, mime_for_ext, sniff};

use crate::media::b64;
use fsutil::{
    canonicalize_lenient, clean_name, convert_to_png, ensure_inside, harden, join_lexical,
    strip_verbatim, valid_id,
};

pub const MAX_BYTES: u64 = 20 * 1024 * 1024;
pub const MAX_PDF_BYTES: u64 = document::MAX_PDF_BYTES;
pub const MAX_TEXT_BYTES: u64 = document::MAX_TEXT_BYTES;
pub const MAX_READ_BYTES: u64 = 96 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Attachment {
    pub id: String,
    /// `image`, `document` or `video`.
    pub kind: String,
    pub mime: String,
    /// `attachments/<session>/<id>__<stem>.<ext>` or a workspace-relative path.
    pub rel_path: String,
    pub name: String,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pages: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chars: Option<u64>,
}

impl Attachment {
    pub fn is_image(&self) -> bool {
        self.kind == "image"
    }

    pub fn is_document(&self) -> bool {
        self.kind == "document"
    }

    pub fn data_url(&self, store: &Store, workspace_root: &str) -> Result<String, String> {
        let path = store.resolve(&self.rel_path, workspace_root)?;
        let bytes = fs::read(&path).map_err(|e| format!("read: {e}"))?;
        if let Some((mime, _)) = sniff(&bytes) {
            if mime == "image/webp" || mime == "image/avif" {
                let png = convert_to_png(&bytes)?;
                return Ok(format!("data:image/png;base64,{}", b64::encode(&png)));
            }
            if matches!(mime, "image/png" | "image/jpeg" | "image/gif" | "image/bmp") {
                return Ok(format!("data:{mime};base64,{}", b64::encode(&bytes)));
            }
        }
        store.data_url(&self.rel_path, workspace_root)
    }
}

/// Tighten a file or directory permission (0700 dirs, 0600 files).
pub fn harden_path(path: &Path, mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
    }
    #[cfg(not(unix))]
    {
        let _ = (path, mode);
    }
}

pub fn parse_list(json: &str) -> Vec<Attachment> {
    if json.trim().is_empty() {
        return Vec::new();
    }
    serde_json::from_str(json).unwrap_or_default()
}

pub fn list_json(list: &[Attachment]) -> String {
    serde_json::to_string(list).unwrap_or_else(|_| "[]".into())
}

#[derive(Clone, Debug)]
pub struct Store {
    root: PathBuf,
    app_data: PathBuf,
}

impl Store {
    pub fn new(app_data: &Path) -> Self {
        let _ = fs::create_dir_all(app_data);
        let app_data = app_data
            .canonicalize()
            .map(|p| strip_verbatim(&p))
            .unwrap_or_else(|_| app_data.to_path_buf());
        let raw = app_data.join("attachments");
        let _ = fs::create_dir_all(&raw);
        harden(&raw, 0o700);
        let root = raw.canonicalize().map(|p| strip_verbatim(&p)).unwrap_or(raw);
        Self { root, app_data }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Application data root shared by attachments and global skills.
    pub fn app_data(&self) -> &Path {
        &self.app_data
    }

    fn session_dir(&self, session_id: &str) -> Result<PathBuf, String> {
        if !valid_id(session_id) {
            return Err("invalid session id".into());
        }
        Ok(self.root.join(session_id))
    }

    fn prepare_session(&self, session_id: &str) -> Result<PathBuf, String> {
        let dir = self.session_dir(session_id)?;
        fs::create_dir_all(&dir).map_err(|e| format!("attachments dir: {e}"))?;
        harden(&dir, 0o700);
        Ok(dir)
    }

    fn persist(&self, dir: &Path, id: &str, name: &str, bytes: &[u8], ext: &str) -> Result<(String, String), String> {
        let display = clean_name(name, ext);
        let stem = display.strip_suffix(&format!(".{ext}")).unwrap_or(&display).trim_end_matches('.');
        let file = format!("{id}__{stem}.{ext}");
        let path = dir.join(&file);
        fs::write(&path, bytes).map_err(|e| format!("write attachment: {e}"))?;
        harden(&path, 0o600);
        Ok((display, file))
    }

    /// Persist bytes from the clipboard, a drag-and-drop or the picker (images only).
    pub fn save_bytes(&self, session_id: &str, name: &str, bytes: &[u8]) -> Result<Attachment, String> {
        if bytes.len() as u64 > MAX_BYTES {
            return Err(format!(
                "image is {} MB; the limit is {} MB",
                bytes.len() / (1024 * 1024),
                MAX_BYTES / (1024 * 1024)
            ));
        }
        let (mime, ext) = sniff(bytes).ok_or_else(|| "unsupported image: expected PNG, JPEG, WebP or GIF".to_string())?;
        if !mime.starts_with("image/") {
            return Err(format!("unsupported attachment type `{mime}`: only images can be sent"));
        }
        let dir = self.prepare_session(session_id)?;
        let id = crate::util::new_id("att");
        let (display, file) = self.persist(&dir, &id, name, bytes, ext)?;
        let (width, height) = dimensions(bytes).map(|(w, h)| (Some(w), Some(h))).unwrap_or((None, None));
        Ok(Attachment {
            id,
            kind: "image".into(),
            mime: mime.to_string(),
            rel_path: format!("attachments/{session_id}/{file}"),
            name: display,
            bytes: bytes.len() as u64,
            width,
            height,
            pages: None,
            chars: None,
        })
    }

    pub fn save_base64(&self, session_id: &str, name: &str, data: &str) -> Result<Attachment, String> {
        let raw = b64::strip_data_url(data.trim());
        let bytes = b64::decode(raw)?;
        self.save_bytes(session_id, name, &bytes)
    }

    pub fn save_path(&self, session_id: &str, path: &str) -> Result<Attachment, String> {
        let source = PathBuf::from(path);
        if !source.is_file() {
            return Err(format!("not a file: {path}"));
        }
        let meta = fs::metadata(&source).map_err(|e| format!("stat {path}: {e}"))?;
        if meta.len() > MAX_BYTES {
            return Err("image is larger than the 20 MB limit".into());
        }
        let bytes = fs::read(&source).map_err(|e| format!("read {path}: {e}"))?;
        let name = source.file_name().and_then(|n| n.to_str()).unwrap_or("image");
        self.save_bytes(session_id, name, &bytes)
    }

    pub fn data_url(&self, rel_or_id: &str, workspace_root: &str) -> Result<String, String> {
        let path = self.resolve(rel_or_id, workspace_root)?;
        let meta = fs::metadata(&path).map_err(|e| format!("stat: {e}"))?;
        if meta.len() > MAX_READ_BYTES {
            return Err(format!("file is {} MB; too large to preview", meta.len() / (1024 * 1024)));
        }
        let bytes = fs::read(&path).map_err(|e| format!("read: {e}"))?;
        let mime = match sniff(&bytes) {
            Some((mime, _)) => mime.to_string(),
            None => mime_for_ext(&path).to_string(),
        };
        Ok(format!("data:{mime};base64,{}", b64::encode(&bytes)))
    }

    pub fn resolve(&self, rel_or_id: &str, workspace_root: &str) -> Result<PathBuf, String> {
        let cleaned = rel_or_id.trim();
        if cleaned.is_empty() || cleaned.contains('\0') {
            return Err("empty attachment path".into());
        }
        if let Some(tail) = cleaned.strip_prefix("attachments/") {
            let joined = join_lexical(&self.root, tail)?;
            let real = canonicalize_lenient(&joined)?;
            ensure_inside(&real, &strip_verbatim(&self.root))
        } else if cleaned.starts_with("att_") && !cleaned.contains('/') {
            self.find_by_id(cleaned).ok_or_else(|| format!("no attachment `{cleaned}`"))
        } else if workspace_root.trim().is_empty() {
            Err("this file lives outside the app data directory and no folder is bound".into())
        } else {
            let root = Path::new(workspace_root);
            let root = root.canonicalize().map(|p| strip_verbatim(&p)).unwrap_or_else(|_| root.to_path_buf());
            crate::sandbox::resolve_in(&root, cleaned).map_err(|e| e.to_string())
        }
    }

    fn find_by_id(&self, id: &str) -> Option<PathBuf> {
        for session in fs::read_dir(&self.root).ok()?.flatten() {
            let Ok(entries) = fs::read_dir(session.path()) else { continue };
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.ends_with(".pdf.txt") {
                    continue;
                }
                if name.starts_with(id) && matches!(name.as_bytes().get(id.len()), Some(b'.') | Some(b'_')) {
                    return Some(entry.path());
                }
            }
        }
        None
    }

    pub fn lookup(&self, session_id: &str, id: &str) -> Result<Attachment, String> {
        if !valid_id(id) {
            return Err(format!("invalid attachment id `{id}`"));
        }
        let dir = self.session_dir(session_id)?;
        let entries = fs::read_dir(&dir).map_err(|_| "this session has no attachments".to_string())?;
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.ends_with(".pdf.txt") {
                continue;
            }
            let Some((stem, ext)) = name.rsplit_once('.') else { continue };
            let (file_id, display_stem) = stem.split_once("__").unwrap_or(("", stem));
            if file_id != id {
                continue;
            }
            let path = entry.path();
            let bytes = fs::read(&path).map_err(|e| format!("read attachment: {e}"))?;
            let rel_path = format!("attachments/{session_id}/{name}");
            let display = format!("{display_stem}.{ext}");
            if let Some((mime, _)) = sniff(&bytes) {
                if !mime.starts_with("image/") {
                    return Err(format!("attachment `{id}` is {mime}, not an image or document"));
                }
                let (width, height) = dimensions(&bytes).map(|(w, h)| (Some(w), Some(h))).unwrap_or((None, None));
                return Ok(Attachment {
                    id: id.into(),
                    kind: "image".into(),
                    mime: mime.into(),
                    rel_path,
                    name: display,
                    bytes: bytes.len() as u64,
                    width,
                    height,
                    pages: None,
                    chars: None,
                });
            }
            if document::is_pdf(&bytes) {
                let (pages, chars) = match crate::pdf::extract(&bytes) {
                    Ok(doc) => (
                        doc.page_count() as u32,
                        doc.pages.iter().map(|p| p.chars().count() as u64).sum(),
                    ),
                    Err(_) => (0, 0),
                };
                return Ok(Attachment {
                    id: id.into(),
                    kind: "document".into(),
                    mime: "application/pdf".into(),
                    rel_path,
                    name: display,
                    bytes: bytes.len() as u64,
                    width: None,
                    height: None,
                    pages: Some(pages),
                    chars: Some(chars),
                });
            }
            if let Some(text_ext) = document::text_ext(&name) {
                let text = document::decode_text(&bytes)?;
                return Ok(Attachment {
                    id: id.into(),
                    kind: "document".into(),
                    mime: document::mime_for(text_ext).into(),
                    rel_path,
                    name: display,
                    bytes: bytes.len() as u64,
                    width: None,
                    height: None,
                    pages: None,
                    chars: Some(text.chars().count() as u64),
                });
            }
            if let Some(ext) = document::text_ext(&display) {
                let text = document::decode_text(&bytes)?;
                return Ok(Attachment {
                    id: id.into(),
                    kind: "document".into(),
                    mime: document::mime_for(ext).into(),
                    rel_path,
                    name: display,
                    bytes: bytes.len() as u64,
                    width: None,
                    height: None,
                    pages: None,
                    chars: Some(text.chars().count() as u64),
                });
            }
            return Err(format!("attachment `{id}` is not a supported image or document"));
        }
        Err(format!("attachment `{id}` does not belong to this session"))
    }

    pub fn clear_session(&self, session_id: &str) {
        if let Ok(dir) = self.session_dir(session_id) {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

#[cfg(test)]
#[path = "../attachments_tests.rs"]
mod tests;
