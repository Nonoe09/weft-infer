// Small key/value store for preferences that must survive a restart: the models directory,
// the mirror choice and the sidecar port. Values are plain text; secrets never live here.

use rusqlite::{params, OptionalExtension};

use super::Db;

/// Root the downloader writes into and the sidecar serves from.
pub const MODELS_DIR: &str = "models_dir";
/// "hf" (huggingface.co) or "mirror" (hf-mirror.com).
pub const MIRROR: &str = "download_mirror";
/// Explicit `weft` binary chosen by the user, if any.
pub const SIDECAR_BIN: &str = "sidecar_binary";
/// Last port the sidecar used, so a restart comes back on the same one when free.
pub const SIDECAR_PORT: &str = "sidecar_port";
/// Profile row maintained for the local engine.
pub const SIDECAR_PROFILE: &str = "sidecar_profile_id";
/// JSON array of skill slugs disabled by the user (survives restarts).
pub const DISABLED_SKILLS: &str = "disabled_skills";

pub fn get(db: &Db, key: &str) -> String {
    db.with(|conn| {
        conn.query_row("SELECT value FROM settings WHERE key = ?1", params![key], |row| row.get(0))
            .optional()
    })
    .ok()
    .flatten()
    .unwrap_or_default()
}

pub fn set(db: &Db, key: &str, value: &str) -> rusqlite::Result<()> {
    db.with(|conn| {
        conn.execute(
            "INSERT INTO settings(key, value) VALUES(?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )
    })
    .map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip_and_overwrite() {
        let db = Db::memory().unwrap();
        assert_eq!(get(&db, MODELS_DIR), "");
        set(&db, MODELS_DIR, "/tmp/models").unwrap();
        assert_eq!(get(&db, MODELS_DIR), "/tmp/models");
        set(&db, MODELS_DIR, "/data/models").unwrap();
        assert_eq!(get(&db, MODELS_DIR), "/data/models");
    }
}
