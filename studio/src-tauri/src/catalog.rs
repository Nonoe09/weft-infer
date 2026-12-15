// Model catalog: a curated, user-overridable list of GGUF builds the studio can recommend
// and download. The JSON lives in `resources/` so it can be edited without a rebuild, and a
// copy in the app data directory wins over the bundled one.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub id: String,
    pub name: String,
    pub family: String,
    pub params_b: f32,
    pub quant: String,
    pub size_gb: f32,
    pub kv_bytes_per_token: u64,
    #[serde(default)]
    pub kv_bytes_per_token_q8: u64,
    pub min_ctx: u32,
    pub recommended_ctx: u32,
    #[serde(default)]
    pub tags: Vec<String>,
    pub hf_repo: String,
    pub filename: String,
    #[serde(default)]
    pub sha256: String,
    #[serde(default)]
    pub vision: bool,
    #[serde(default)]
    pub mmproj_filename: String,
    #[serde(default)]
    pub mmproj_size_gb: f32,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub moe: bool,
    #[serde(default)]
    pub active_size_gb: f32,
    #[serde(default)]
    pub active_params_b: f32,
    #[serde(default)]
    pub moe_experts_total: u32,
    pub default_sampling: Sampling,
}

impl CatalogEntry {
    pub fn kv_per_token_q8(&self) -> u64 {
        if self.kv_bytes_per_token_q8 > 0 {
            self.kv_bytes_per_token_q8
        } else {
            self.kv_bytes_per_token * 53 / 100
        }
    }

    pub fn context_floor(&self) -> u32 {
        let floor = if self.moe || self.is_coding() || self.family.to_lowercase().contains("qwen3") {
            16_384
        } else {
            8_192
        };
        floor.min(self.recommended_ctx).max(self.min_ctx.min(self.recommended_ctx))
    }

    pub fn is_coding(&self) -> bool {
        self.capabilities.iter().any(|c| c == "coder" || c == "coding")
            || self.tags.iter().any(|tag| tag == "coding" || tag == "agent")
    }

    pub fn supports(&self, capability: &str) -> bool {
        self.capabilities.iter().any(|item| item == capability)
    }
}

#[derive(Deserialize)]
struct CatalogFile {
    #[serde(default)]
    #[allow(dead_code)]
    version: u32,
    models: Vec<CatalogEntry>,
}

/// The catalog compiled into the binary.
pub fn builtin() -> Vec<CatalogEntry> {
    parse(include_str!("../resources/model_catalog.json")).unwrap_or_default()
}

pub fn parse(raw: &str) -> Result<Vec<CatalogEntry>, String> {
    let file: CatalogFile = serde_json::from_str(raw).map_err(|e| format!("catalog: {e}"))?;
    let mut models = file.models;
    models.retain(|entry| !entry.id.trim().is_empty() && !entry.filename.trim().is_empty());
    Ok(models)
}

/// Where a user override would live: `<app data>/model_catalog.json`.
pub fn user_path(data_dir: &Path) -> PathBuf {
    data_dir.join("model_catalog.json")
}

/// Load the effective catalog plus a note describing which source won, so the UI can say
/// "built-in" or "custom (file)" honestly.
pub fn load(data_dir: &Path) -> (Vec<CatalogEntry>, String) {
    let path = user_path(data_dir);
    if let Ok(raw) = std::fs::read_to_string(&path) {
        match parse(&raw) {
            Ok(models) if !models.is_empty() => {
                return (models, format!("custom: {}", path.display()));
            }
            Ok(_) => {}
            Err(error) => eprintln!("[catalog] ignoring {}: {error}", path.display()),
        }
    }
    (builtin(), "built-in".to_string())
}

/// Save a fetched/updated catalog into the user override path.
pub fn save_user(data_dir: &Path, raw: &str) -> Result<usize, String> {
    let models = parse(raw)?;
    if models.is_empty() {
        return Err("catalog contains no valid models".into());
    }
    std::fs::create_dir_all(data_dir).map_err(|e| e.to_string())?;
    std::fs::write(user_path(data_dir), raw).map_err(|e| e.to_string())?;
    Ok(models.len())
}

/// Download URL for a file, honouring the mirror preference.
pub fn url(entry: &CatalogEntry, mirror: bool) -> String {
    url_for_mirror(entry, if mirror { "hf-mirror" } else { "hf" })
}

/// Download URL for the explicit mirror setting (`hf`, `hf-mirror`/`mirror`, `modelscope`).
pub fn url_for_mirror(entry: &CatalogEntry, mirror: &str) -> String {
    if mirror == "modelscope" {
        return format!(
            "https://modelscope.cn/api/v1/models/{}/repo?Revision=master&FilePath={}",
            entry.hf_repo, entry.filename
        );
    }
    let host = match mirror {
        "hf" => "huggingface.co",
        _ => "hf-mirror.com",
    };
    format!("https://{host}/{}/resolve/main/{}", entry.hf_repo, entry.filename)
}

/// Hosts the downloader may talk to; anything else is refused before a byte is fetched.
pub const ALLOWED_HOSTS: [&str; 4] = [
    "huggingface.co",
    "hf-mirror.com",
    "modelscope.cn",
    "www.modelscope.cn",
];

pub fn host_allowed(url: &str) -> bool {
    url.split("://").nth(1).and_then(|rest| rest.split('/').next()).map(|host| {
        ALLOWED_HOSTS.iter().any(|allowed| host.eq_ignore_ascii_case(*allowed))
    }) == Some(true)
}

/// A download target must be a bare file name: no separators, no traversal, no drive letter.
pub fn safe_filename(name: &str) -> Result<(), String> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed != name {
        return Err("filename is empty or has surrounding whitespace".into());
    }
    if trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        return Err(format!("filename '{name}' must not contain path separators or '..'"));
    }
    if trimmed.contains(':') || trimmed.starts_with('.') {
        return Err(format!("filename '{name}' is not a plain file name"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bundled_catalog_covers_every_tier() {
        let models = builtin();
        assert!(models.len() >= 12, "{} entries", models.len());
        for band in [(0.0, 3.5), (6.0, 9.0), (13.0, 16.0), (30.0, 34.0), (70.0, 80.0)] {
            assert!(
                models.iter().any(|m| m.params_b >= band.0 && m.params_b <= band.1),
                "no model in {band:?}"
            );
        }
        assert!(models.iter().any(|m| m.is_coding()), "coding tag missing");
        for model in &models {
            assert!(model.kv_bytes_per_token > 0 && model.recommended_ctx >= model.min_ctx);
            safe_filename(&model.filename).expect("every bundled filename is safe");
            assert!(host_allowed(&url(model, false)), "{}", model.id);
        }
    }

    #[test]
    fn a_user_catalog_wins_and_a_broken_one_is_ignored() {
        let dir = std::env::temp_dir().join(format!("weft-cat-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let (builtin_models, source) = load(&dir);
        assert_eq!(source, "built-in");
        assert!(!builtin_models.is_empty());

        std::fs::write(user_path(&dir), "{ not json").unwrap();
        let (still, source) = load(&dir);
        assert_eq!(source, "built-in", "a broken override must not empty the list");
        assert_eq!(still.len(), builtin_models.len());

        let one = r#"{"version":1,"models":[{"id":"mine","name":"Mine","family":"X",
            "params_b":1.0,"quant":"Q4_K_M","size_gb":1.0,"kv_bytes_per_token":1024,
            "min_ctx":2048,"recommended_ctx":4096,"tags":[],"hf_repo":"a/b",
            "filename":"m.gguf","default_sampling":{"temperature":0.5,"top_p":0.9}}]}"#;
        std::fs::write(user_path(&dir), one).unwrap();
        let (mine, source) = load(&dir);
        assert!(source.starts_with("custom"));
        assert_eq!(mine.len(), 1);
        assert_eq!(mine[0].id, "mine");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn traversal_and_foreign_hosts_are_refused() {
        assert!(safe_filename("../evil.gguf").is_err());
        assert!(safe_filename("a/b.gguf").is_err());
        assert!(safe_filename("a\\b.gguf").is_err());
        assert!(safe_filename("C:evil.gguf").is_err());
        assert!(safe_filename("model-q4_k_m.gguf").is_ok());

        assert!(host_allowed("https://huggingface.co/x/y/resolve/main/z.gguf"));
        assert!(host_allowed("https://hf-mirror.com/x/y/resolve/main/z.gguf"));
        assert!(host_allowed("https://modelscope.cn/api/v1/models/x/y/repo?FilePath=z.gguf"));
        assert!(!host_allowed("https://evil.example/x.gguf"));
        assert!(!host_allowed("file:///etc/passwd"));
        let entry = builtin().into_iter().next().unwrap();
        assert!(!url_for_mirror(&entry, "modelscope").is_empty());
        assert!(host_allowed(&url_for_mirror(&entry, "modelscope")));
    }
}
