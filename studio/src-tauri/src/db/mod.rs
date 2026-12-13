// SQLite storage: one connection guarded by a mutex, WAL journalling and idempotent
// migrations. Everything the desktop app remembers (profiles, sessions, messages,
// per-turn file snapshots, audit trail) lives here.

use std::path::Path;
use std::sync::Mutex;

use rusqlite::Connection;

pub mod audit;
pub mod messages;
pub mod profiles;
pub mod sessions;
pub mod snapshots;

pub const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS profiles (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    base_url    TEXT NOT NULL,
    api_key     TEXT NOT NULL DEFAULT '',
    is_active   INTEGER NOT NULL DEFAULT 0,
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
    created_at        INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_session_seq ON messages(session_id, seq);

CREATE TABLE IF NOT EXISTS file_snapshots (
    id           TEXT PRIMARY KEY,
    session_id   TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_id      TEXT NOT NULL,
    rel_path     TEXT NOT NULL,
    existed      INTEGER NOT NULL,
    prev_content TEXT,
    created_at   INTEGER NOT NULL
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
"#;

pub struct Db {
    conn: Mutex<Connection>,
}

impl Db {
    pub fn open(path: &Path) -> rusqlite::Result<Self> {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let conn = Connection::open(path)?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
        Self::prepare(conn)
    }

    /// In-memory database for unit tests.
    pub fn memory() -> rusqlite::Result<Self> {
        Self::prepare(Connection::open_in_memory()?)
    }

    fn prepare(conn: Connection) -> rusqlite::Result<Self> {
        conn.execute_batch("PRAGMA foreign_keys=ON;")?;
        conn.execute_batch(SCHEMA)?;
        let version: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        if version < 1 {
            conn.execute_batch("PRAGMA user_version=1;")?;
        }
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

/// SQLite has no boolean type; keep the conversion in one place.
pub fn bool_of(value: i64) -> bool {
    value != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_creation_is_idempotent_across_reopens() {
        let path = std::env::temp_dir().join(format!("weft-db-{}.db", uuid::Uuid::new_v4().simple()));
        {
            let db = Db::open(&path).unwrap();
            db.seed_default_profile().unwrap();
        }
        {
            // A second open must not fail, duplicate tables or lose the seed.
            let db = Db::open(&path).unwrap();
            let version: i64 = db
                .with(|c| c.query_row("PRAGMA user_version", [], |row| row.get(0)))
                .unwrap();
            assert_eq!(version, 1);
            let tables: i64 = db
                .with(|c| {
                    c.query_row(
                        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'",
                        [],
                        |row| row.get(0),
                    )
                })
                .unwrap();
            assert_eq!(tables, 5, "profiles, sessions, messages, file_snapshots, audit_logs");
            assert_eq!(profiles::list(&db).unwrap().len(), 1);
            assert!(profiles::active(&db).unwrap().is_some());
        }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(path.with_extension("db-wal"));
        let _ = std::fs::remove_file(path.with_extension("db-shm"));
    }
}
