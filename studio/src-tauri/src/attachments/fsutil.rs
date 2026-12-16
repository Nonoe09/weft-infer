// Path, naming and permission helpers for the attachment sandbox.

#[cfg(unix)]
use std::fs;
use std::path::{Component, Path, PathBuf};

pub(super) fn valid_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 96
        && value.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

pub(super) fn clean_name(name: &str, ext: &str) -> String {
    let trimmed = name.trim();
    let fallback = if ext == "pdf" { "document" } else { "file" };
    let base = Path::new(trimmed)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback);
    let safe: String = base
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' })
        .take(60)
        .collect();
    format!("{safe}.{ext}")
}

pub(super) fn join_lexical(root: &Path, rel: &str) -> Result<PathBuf, String> {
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

pub(super) fn strip_verbatim(path: &Path) -> PathBuf {
    crate::sandbox::strip_verbatim(path)
}

pub(super) fn canonicalize_lenient(path: &Path) -> Result<PathBuf, String> {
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

pub(super) fn ensure_inside(path: &Path, root: &Path) -> Result<PathBuf, String> {
    if path == root || path.starts_with(root) {
        Ok(path.to_path_buf())
    } else {
        Err("attachment path is outside the store".into())
    }
}

/// Converts WebP/AVIF to PNG for the engine. macOS ships `sips`; other hosts rely on
/// the composer's canvas conversion and report a clear error here.
#[cfg(target_os = "macos")]
pub(super) fn convert_to_png(bytes: &[u8]) -> Result<Vec<u8>, String> {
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
        Ok(out) if out.status.success() => fs::read(&output).map_err(|e| format!("converted image read: {e}")),
        Ok(_) => Err("could not convert WebP image to PNG".into()),
        Err(e) => Err(format!("image converter unavailable: {e}")),
    };
    let _ = fs::remove_dir_all(&dir);
    result
}

#[cfg(not(target_os = "macos"))]
pub(super) fn convert_to_png(_bytes: &[u8]) -> Result<Vec<u8>, String> {
    Err("WebP images must be converted to PNG/JPEG before sending to this engine".into())
}

#[cfg(unix)]
pub(super) fn harden(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    if path.exists() {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
    }
}

#[cfg(not(unix))]
pub(super) fn harden(_path: &Path, _mode: u32) {}
