// Local attachment store for the multimodal composer.
//
// An upload becomes a file under `<app data>/attachments/<session>/`, and only lightweight
// metadata goes into SQLite. Every byte the webview asks back is re-checked against the
// sandbox: `attachments/` inside the app data directory, or a workspace-relative path when
// a folder is bound. There is no command that reads an arbitrary absolute path.

use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

pub mod image;

pub use image::{dimensions, mime_for_ext, sniff};

use crate::media::b64;

/// 20 MB per image. A screenshot pasted from the clipboard is a few hundred KB; anything
/// near this cap is a camera dump, not a chat attachment.
pub const MAX_BYTES: u64 = 20 * 1024 * 1024;
/// A generated clip can be larger than a still; still bounded so IPC stays sane.
pub const MAX_READ_BYTES: u64 = 96 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Attachment {
    pub id: String,
    /// `image` or `video`.
    pub kind: String,
    pub mime: String,
    /// `attachments/<session>/<id>.<ext>` or a workspace-relative path.
    pub rel_path: String,
    pub name: String,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
}

impl Attachment {
    pub fn is_image(&self) -> bool {
        self.kind == "image"
    }

    /// The `image_url.url` value for the OpenAI multimodal content array.
    /// WebP/AVIF payloads are normalised to PNG because the engine's stb decoder
    /// handles PNG/JPEG/GIF/BMP only.
    pub fn data_url(&self, store: &Store, workspace_root: &str) -> Result<String, String> {
        let path = store.resolve(&self.rel_path, workspace_root)?;
        let bytes = fs::read(&path).map_err(|e| format!("read: {e}"))?;
        if let Some((mime, _)) = sniff(&bytes) {
            if mime == "image/webp" || mime == "image/avif" {
                let png = convert_to_png(&bytes)?;
                return Ok(format!("data:image/png;base64,{}", crate::media::b64::encode(&png)));
            }
            if matches!(mime, "image/png" | "image/jpeg" | "image/gif" | "image/bmp") {
                return Ok(format!("data:{mime};base64,{}", crate::media::b64::encode(&bytes)));
            }
        }
        store.data_url(&self.rel_path, workspace_root)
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
}

impl Store {
    /// `app_data` is the Tauri data directory; the store always lives in `attachments/`.
    /// The root is canonicalised once so macOS's `/var` -> `/private/var` symlink cannot
    /// make a legitimate file look like an escape.
    pub fn new(app_data: &Path) -> Self {
        let raw = app_data.join("attachments");
        let _ = fs::create_dir_all(&raw);
        harden(&raw, 0o700);
        let root = raw
            .canonicalize()
            .map(|path| strip_verbatim(&path))
            .unwrap_or(raw);
        Self { root }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn session_dir(&self, session_id: &str) -> Result<PathBuf, String> {
        if !valid_id(session_id) {
            return Err("invalid session id".into());
        }
        Ok(self.root.join(session_id))
    }

    /// Persist bytes from the clipboard, a drag-and-drop or the picker.
    pub fn save_bytes(&self, session_id: &str, name: &str, bytes: &[u8]) -> Result<Attachment, String> {
        if bytes.len() as u64 > MAX_BYTES {
            return Err(format!(
                "image is {} MB; the limit is {} MB",
                bytes.len() / (1024 * 1024),
                MAX_BYTES / (1024 * 1024)
            ));
        }
        let (mime, ext) =
            sniff(bytes).ok_or_else(|| "unsupported image: expected PNG, JPEG, WebP or GIF".to_string())?;
        if !mime.starts_with("image/") {
            return Err(format!("unsupported attachment type `{mime}`: only images can be sent"));
        }
        let dir = self.session_dir(session_id)?;
        fs::create_dir_all(&dir).map_err(|e| format!("attachments dir: {e}"))?;
        harden(&dir, 0o700);
        let id = crate::util::new_id("att");
        let display = clean_name(name, ext);
        // `<id>__<original stem>.<ext>`: the id makes lookup deterministic and the stem
        // keeps the user's file name for the transcript after a reload.
        let stem = display.strip_suffix(ext).unwrap_or(&display).trim_end_matches('.');
        let file = format!("{id}__{stem}.{ext}");
        let path = dir.join(&file);
        fs::write(&path, bytes).map_err(|e| format!("write attachment: {e}"))?;
        harden(&path, 0o600);
        let (width, height) = match dimensions(bytes) {
            Some((w, h)) => (Some(w), Some(h)),
            None => (None, None),
        };
        Ok(Attachment {
            id,
            kind: "image".into(),
            mime: mime.to_string(),
            rel_path: format!("attachments/{session_id}/{file}"),
            name: display,
            bytes: bytes.len() as u64,
            width,
            height,
        })
    }

    pub fn save_base64(&self, session_id: &str, name: &str, data: &str) -> Result<Attachment, String> {
        let raw = b64::strip_data_url(data.trim());
        let bytes = b64::decode(raw)?;
        self.save_bytes(session_id, name, &bytes)
    }

    /// Copy a file the OS picker or a drag-and-drop handed us. The header still decides:
    /// a non-image path is refused no matter what the webview claims.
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

    /// Read an attachment back as a data URL. `rel_or_id` is either a stored rel path, a
    /// bare attachment id, or (for generated media) a workspace-relative path.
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

    /// Resolve a stored path without ever leaving the two allowed roots.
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
            // The caller passes the bound folder as the user chose it (`/var/...` on macOS,
            // while the real path is `/private/var/...`); the sandbox compares real paths,
            // so hand it the canonical root.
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
                if name.starts_with(id)
                    && matches!(name.as_bytes().get(id.len()), Some(b'.') | Some(b'_'))
                {
                    return Some(entry.path());
                }
            }
        }
        None
    }

    /// Rebuild an attachment from its id inside one session. `agent_send` receives ids,
    /// never paths, so a forged path cannot reach the filesystem.
    pub fn lookup(&self, session_id: &str, id: &str) -> Result<Attachment, String> {
        if !valid_id(id) {
            return Err(format!("invalid attachment id `{id}`"));
        }
        let dir = self.session_dir(session_id)?;
        let entries = fs::read_dir(&dir).map_err(|_| "this session has no attachments".to_string())?;
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let (stem, ext) = match name.rsplit_once('.') {
                Some(parts) => parts,
                None => continue,
            };
            let (file_id, display_stem) = match stem.split_once("__") {
                Some(parts) => parts,
                None => ("", stem),
            };
            if file_id != id {
                continue;
            }
            let path = entry.path();
            let bytes = fs::read(&path).map_err(|e| format!("read attachment: {e}"))?;
            let (mime, _) = sniff(&bytes)
                .ok_or_else(|| format!("attachment `{id}` is not a recognised image"))?;
            if !mime.starts_with("image/") {
                return Err(format!("attachment `{id}` is {mime}, not an image"));
            }
            let (width, height) = match dimensions(&bytes) {
                Some((w, h)) => (Some(w), Some(h)),
                None => (None, None),
            };
            return Ok(Attachment {
                id: id.to_string(),
                kind: "image".into(),
                mime: mime.to_string(),
                rel_path: format!("attachments/{session_id}/{name}"),
                name: format!("{display_stem}.{ext}"),
                bytes: bytes.len() as u64,
                width,
                height,
            });
        }
        Err(format!("attachment `{id}` does not belong to this session"))
    }

    /// Deleting a session must not leave its screenshots on disk.
    pub fn clear_session(&self, session_id: &str) {
        if let Ok(dir) = self.session_dir(session_id) {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

fn valid_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 96
        && value.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn clean_name(name: &str, ext: &str) -> String {
    let trimmed = name.trim();
    let base = Path::new(trimmed)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("image");
    let safe: String = base
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' })
        .take(60)
        .collect();
    format!("{safe}.{ext}")
}

fn join_lexical(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let mut out = root.to_path_buf();
    for part in rel.split(['/', '\\']) {
        match part {
            "" | "." => continue,
            ".." => return Err("attachment path escapes its directory".into()),
            other => out.push(other),
        }
    }
    Ok(out)
}

fn strip_verbatim(path: &Path) -> PathBuf {
    crate::sandbox::strip_verbatim(path)
}

fn canonicalize_lenient(path: &Path) -> Result<PathBuf, String> {
    if let Ok(real) = path.canonicalize() {
        return Ok(strip_verbatim(&real));
    }
    let parent = path.parent().ok_or_else(|| "invalid attachment path".to_string())?;
    let real_parent = parent
        .canonicalize()
        .map_err(|_| "attachment directory is missing".to_string())?;
    let leaf = path.file_name().ok_or_else(|| "invalid attachment path".to_string())?;
    if matches!(Path::new(leaf).components().next(), Some(Component::Normal(_))) {
        Ok(strip_verbatim(&real_parent).join(leaf))
    } else {
        Err("invalid attachment file name".into())
    }
}

fn ensure_inside(path: &Path, root: &Path) -> Result<PathBuf, String> {
    if path == root || path.starts_with(root) {
        Ok(path.to_path_buf())
    } else {
        Err("attachment path is outside the store".into())
    }
}

/// Converts WebP/AVIF to PNG for the engine. macOS ships `sips`; other hosts rely on
/// the composer's canvas conversion and report a clear error here.
#[cfg(target_os = "macos")]
fn convert_to_png(bytes: &[u8]) -> Result<Vec<u8>, String> {
    use std::process::Command;
    let dir = std::env::temp_dir().join(crate::util::new_id("weft_img"));
    fs::create_dir_all(&dir).map_err(|e| format!("tmp dir: {e}"))?;
    let input = dir.join("in.img");
    let output = dir.join("out.png");
    fs::write(&input, bytes).map_err(|e| format!("tmp write: {e}"))?;
    let status = Command::new("/usr/bin/sips")
        .args(["-s", "format", "png"])
        .arg(&input)
        .arg("--out")
        .arg(&output)
        .output();
    let result = match status {
        Ok(out) if out.status.success() => {
            fs::read(&output).map_err(|e| format!("converted image read: {e}"))
        }
        Ok(_) => Err("could not convert WebP image to PNG".into()),
        Err(e) => Err(format!("image converter unavailable: {e}")),
    };
    let _ = fs::remove_dir_all(&dir);
    result
}

#[cfg(not(target_os = "macos"))]
fn convert_to_png(_bytes: &[u8]) -> Result<Vec<u8>, String> {
    Err("WebP images must be converted to PNG/JPEG before sending to this engine".into())
}

#[cfg(unix)]
fn harden(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    if path.exists() {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
    }
}

#[cfg(not(unix))]
fn harden(_path: &Path, _mode: u32) {}

#[cfg(test)]
#[path = "../attachments_tests.rs"]
mod tests;
