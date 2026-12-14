// SQLite storage: one connection guarded by a mutex, WAL journalling, idempotent
// migrations and 0600/0700 permissions for the API-key-bearing database.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::Connection;

pub mod audit;
pub mod mcp;
pub mod media_jobs;
pub mod media_providers;
pub mod messages;
pub mod profiles;
pub mod settings;
pub mod sessions;
pub mod snapshots;
pub mod todos;

pub const SCHEMA_VERSION: i64 = 6;

pub const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS profiles (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    base_url    TEXT NOT NULL,
    api_key     TEXT NOT NULL DEFAULT '',
    is_active   INTEGER NOT NULL DEFAULT 0,
    kind        TEXT NOT NULL DEFAULT 'weft',
    default_model TEXT NOT NULL DEFAULT '',
    created_at  INTEGER NOT NULL,
    updated_at  INTEGER NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS profiles_one_active
    ON profiles(is_active) WHERE is_active = 1;

CREATE TABLE IF NOT EXISTS sessions (
    id              TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    profile_id      TEXT NOT NULL DEFAULT '',
    model           TEXT NOT NULL DEFAULT '',
    system_prompt   TEXT NOT NULL DEFAULT '',
    params_json     TEXT NOT NULL DEFAULT '{}',
    workspace_root  TEXT NOT NULL DEFAULT '',
    permission_mode TEXT NOT NULL DEFAULT 'ask'
                    CHECK (permission_mode IN ('plan','ask','auto_edit')),
    thinking_mode   TEXT NOT NULL DEFAULT 'auto'
                    CHECK (thinking_mode IN ('auto','on','off')),
    created_at      INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_updated ON sessions(updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id                TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_id           TEXT NOT NULL DEFAULT '',
    seq               INTEGER NOT NULL,
    role              TEXT NOT NULL,
    content           TEXT NOT NULL DEFAULT '',
    reasoning_content TEXT NOT NULL DEFAULT '',
    tool_calls_json   TEXT NOT NULL DEFAULT '[]',
    tool_call_id      TEXT NOT NULL DEFAULT '',
    stats_json        TEXT NOT NULL DEFAULT '{}',
    -- Lightweight attachment metadata (id, kind, mime, rel_path, name, bytes, width,
    -- height). The bytes live under the app data directory, never in SQLite.
    attachments_json  TEXT NOT NULL DEFAULT '[]',
    created_at        INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_session_seq ON messages(session_id, seq);

CREATE TABLE IF NOT EXISTS file_snapshots (
    id             TEXT PRIMARY KEY,
    session_id     TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_id        TEXT NOT NULL,
    rel_path       TEXT NOT NULL,
    workspace_root TEXT NOT NULL DEFAULT '',
    existed        INTEGER NOT NULL,
    prev_content   TEXT,
    post_hash      TEXT NOT NULL DEFAULT '',
    reverted_at    INTEGER,
    created_at     INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS snapshots_turn ON file_snapshots(session_id, turn_id);

CREATE TABLE IF NOT EXISTS audit_logs (
    id             TEXT PRIMARY KEY,
    session_id     TEXT NOT NULL DEFAULT '',
    turn_id        TEXT NOT NULL DEFAULT '',
    tool_name      TEXT NOT NULL,
    args_json      TEXT NOT NULL DEFAULT '{}',
    decision       TEXT NOT NULL DEFAULT '',
    output_summary TEXT NOT NULL DEFAULT '',
    duration_ms    INTEGER NOT NULL DEFAULT 0,
    created_at     INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_session ON audit_logs(session_id, created_at DESC);

-- MCP servers the agent may call. Secrets stay in env_json/headers_json, which the
-- webview never receives in clear text.
CREATE TABLE IF NOT EXISTS mcp_servers (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    transport    TEXT NOT NULL,
    command      TEXT NOT NULL DEFAULT '',
    args_json    TEXT NOT NULL DEFAULT '[]',
    env_json     TEXT NOT NULL DEFAULT '{}',
    url          TEXT NOT NULL DEFAULT '',
    headers_json TEXT NOT NULL DEFAULT '{}',
    enabled      INTEGER NOT NULL DEFAULT 1,
    created_at   INTEGER NOT NULL,
    updated_at   INTEGER NOT NULL
);

-- Preferences that must survive a restart (models dir, mirror, sidecar port).
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- The plan board survives a restart and a session switch.
CREATE TABLE IF NOT EXISTS session_todos (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    todos_json TEXT NOT NULL DEFAULT '[]',
    updated_at INTEGER NOT NULL
);

-- Media generation endpoints: independent of chat profiles, so a text-only LLM profile
-- can still drive FLUX on another machine. The key never leaves Rust.
CREATE TABLE IF NOT EXISTS media_providers (
    id               TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    capability       TEXT NOT NULL DEFAULT 'image',
    adapter          TEXT NOT NULL,
    base_url         TEXT NOT NULL DEFAULT '',
    api_key          TEXT NOT NULL DEFAULT '',
    model            TEXT NOT NULL DEFAULT '',
    workflow_json    TEXT NOT NULL DEFAULT '',
    binary_path      TEXT NOT NULL DEFAULT '',
    extra_json       TEXT NOT NULL DEFAULT '{}',
    enabled          INTEGER NOT NULL DEFAULT 1,
    is_default_image INTEGER NOT NULL DEFAULT 0,
    is_default_video INTEGER NOT NULL DEFAULT 0,
    created_at       INTEGER NOT NULL,
    updated_at       INTEGER NOT NULL
);

-- One row per generation. It outlives the turn so a cancelled or failed job still has a
-- record, and so a restart can close rows that can never finish.
CREATE TABLE IF NOT EXISTS media_jobs (
    id              TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_id         TEXT NOT NULL DEFAULT '',
    provider_id     TEXT NOT NULL DEFAULT '',
    kind            TEXT NOT NULL DEFAULT 'image',
    prompt          TEXT NOT NULL DEFAULT '',
    params_json     TEXT NOT NULL DEFAULT '{}',
    status          TEXT NOT NULL DEFAULT 'queued',
    progress        INTEGER NOT NULL DEFAULT 0,
    output_rel_path TEXT NOT NULL DEFAULT '',
    output_mime     TEXT NOT NULL DEFAULT '',
    error           TEXT NOT NULL DEFAULT '',
    created_at      INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS media_jobs_session ON media_jobs(session_id, created_at DESC);
"#;

pub struct Db {
    conn: Mutex<Connection>,
}

impl Db {
    pub fn open(path: &Path) -> rusqlite::Result<Self> {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
            harden(dir, 0o700);
        }
        let conn = Connection::open(path)?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
        let db = Self::prepare(conn)?;
        harden(path, 0o600);
        for suffix in ["-wal", "-shm"] {
            if let Some(sidecar) = sibling(path, suffix) {
                harden(&sidecar, 0o600);
            }
        }
        Ok(db)
    }

    /// In-memory database for unit tests.
    pub fn memory() -> rusqlite::Result<Self> {
        Self::prepare(Connection::open_in_memory()?)
    }

    fn prepare(conn: Connection) -> rusqlite::Result<Self> {
        conn.execute_batch("PRAGMA foreign_keys=ON;")?;
        conn.execute_batch(SCHEMA)?;
        migrate(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn with<T>(&self, f: impl FnOnce(&Connection) -> rusqlite::Result<T>) -> rusqlite::Result<T> {
        let guard = self.conn.lock().unwrap_or_else(|poison| poison.into_inner());
        f(&guard)
    }

    pub fn seed_default_profile(&self) -> rusqlite::Result<()> {
        profiles::seed_default(self)
    }
}

/// Upgrade a v1 database in place. `ALTER TABLE ... ADD COLUMN` is additive, so no row is
/// lost; legacy snapshots get an empty `workspace_root`, which revert treats as unsafe.
fn migrate(conn: &Connection) -> rusqlite::Result<()> {
    let version: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if version >= SCHEMA_VERSION {
        return Ok(());
    }
    // Additive column upgrades, each guarded by its own check so a partially migrated file
    // (or a v1 file) converges in one open. No row is ever dropped.
    let snapshot_columns = columns(conn, "file_snapshots")?;
    for (name, ddl) in [
        ("workspace_root", "ALTER TABLE file_snapshots ADD COLUMN workspace_root TEXT NOT NULL DEFAULT '';"),
        ("post_hash", "ALTER TABLE file_snapshots ADD COLUMN post_hash TEXT NOT NULL DEFAULT '';"),
        ("reverted_at", "ALTER TABLE file_snapshots ADD COLUMN reverted_at INTEGER;"),
    ] {
        if !snapshot_columns.iter().any(|column| column == name) {
            conn.execute_batch(ddl)?;
        }
    }
    let profile_columns = columns(conn, "profiles")?;
    for (name, ddl) in [
        ("kind", "ALTER TABLE profiles ADD COLUMN kind TEXT NOT NULL DEFAULT 'weft';"),
        ("default_model", "ALTER TABLE profiles ADD COLUMN default_model TEXT NOT NULL DEFAULT '';"),
    ] {
        if !profile_columns.iter().any(|column| column == name) {
            conn.execute_batch(ddl)?;
        }
    }
    // v5: multimodal metadata and the media tables. `CREATE TABLE IF NOT EXISTS` in
    // SCHEMA already ran above, so only the message column needs an ALTER; the media
    // tables exist for a legacy file by the time this point is reached.
    let message_columns = columns(conn, "messages")?;
    if !message_columns.iter().any(|column| column == "attachments_json") {
        conn.execute_batch(
            "ALTER TABLE messages ADD COLUMN attachments_json TEXT NOT NULL DEFAULT '[]';",
        )?;
    }
    // v6: desktop thinking mode. Additive so v5 sessions keep working.
    let session_columns = columns(conn, "sessions")?;
    if !session_columns.iter().any(|column| column == "thinking_mode") {
        conn.execute_batch(
            "ALTER TABLE sessions ADD COLUMN thinking_mode TEXT NOT NULL DEFAULT 'auto';",
        )?;
    }
    conn.execute_batch(&format!("PRAGMA user_version={SCHEMA_VERSION};"))?;
    Ok(())
}

fn columns(conn: &Connection, table: &str) -> rusqlite::Result<Vec<String>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    rows.collect()
}

fn sibling(path: &Path, suffix: &str) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    Some(path.with_file_name(format!("{name}{suffix}")))
}

#[cfg(unix)]
fn harden(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    if path.exists() {
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode));
    }
}

#[cfg(not(unix))]
fn harden(_path: &Path, _mode: u32) {}

/// SQLite has no boolean type; keep the conversion in one place.
pub fn bool_of(value: i64) -> bool {
    value != 0
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
