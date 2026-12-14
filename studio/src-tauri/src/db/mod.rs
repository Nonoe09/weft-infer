// SQLite storage: one connection guarded by a mutex, WAL journalling, idempotent
// migrations and 0600/0700 permissions for the API-key-bearing database.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::Connection;

pub mod audit;
pub mod mcp;
pub mod messages;
pub mod profiles;
pub mod settings;
pub mod sessions;
pub mod snapshots;
pub mod todos;

pub const SCHEMA_VERSION: i64 = 4;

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
            let db = Db::open(&path).unwrap();
            let version: i64 = db
                .with(|c| c.query_row("PRAGMA user_version", [], |row| row.get(0)))
                .unwrap();
            assert_eq!(version, SCHEMA_VERSION);
            let tables: i64 = db
                .with(|c| {
                    c.query_row(
                        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'",
                        [],
                        |row| row.get(0),
                    )
                })
                .unwrap();
            assert_eq!(tables, 8, "profiles, sessions, messages, snapshots, audit, mcp_servers, session_todos, settings");
            assert_eq!(profiles::list(&db).unwrap().len(), 1);
            assert!(profiles::active(&db).unwrap().is_some());
        }
        let _ = std::fs::remove_file(&path);
        for suffix in ["-wal", "-shm"] {
            if let Some(sidecar) = sibling(&path, suffix) {
                let _ = std::fs::remove_file(sidecar);
            }
        }
    }

    #[test]
    fn migrates_a_v1_database_without_losing_rows() {
        let path = std::env::temp_dir().join(format!("weft-db-v1-{}.db", uuid::Uuid::new_v4().simple()));
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                r#"
CREATE TABLE profiles (id TEXT PRIMARY KEY, name TEXT NOT NULL, base_url TEXT NOT NULL,
  api_key TEXT NOT NULL DEFAULT '', is_active INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL, profile_id TEXT NOT NULL DEFAULT '',
  model TEXT NOT NULL DEFAULT '', system_prompt TEXT NOT NULL DEFAULT '',
  params_json TEXT NOT NULL DEFAULT '{}', workspace_root TEXT NOT NULL DEFAULT '',
  permission_mode TEXT NOT NULL DEFAULT 'ask', created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE TABLE messages (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, turn_id TEXT NOT NULL DEFAULT '',
  seq INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL DEFAULT '',
  reasoning_content TEXT NOT NULL DEFAULT '', tool_calls_json TEXT NOT NULL DEFAULT '[]',
  tool_call_id TEXT NOT NULL DEFAULT '', stats_json TEXT NOT NULL DEFAULT '{}', created_at INTEGER NOT NULL);
CREATE TABLE file_snapshots (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, turn_id TEXT NOT NULL,
  rel_path TEXT NOT NULL, existed INTEGER NOT NULL, prev_content TEXT, created_at INTEGER NOT NULL);
CREATE TABLE audit_logs (id TEXT PRIMARY KEY, session_id TEXT NOT NULL DEFAULT '',
  turn_id TEXT NOT NULL DEFAULT '', tool_name TEXT NOT NULL, args_json TEXT NOT NULL DEFAULT '{}',
  decision TEXT NOT NULL DEFAULT '', output_summary TEXT NOT NULL DEFAULT '',
  duration_ms INTEGER NOT NULL DEFAULT 0, created_at INTEGER NOT NULL);
PRAGMA user_version=1;
INSERT INTO profiles VALUES ('p1','legacy','http://127.0.0.1:8080','k',1,1,1);
INSERT INTO sessions VALUES ('s1','legacy session','p1','m','','{}','/tmp/ws','ask',1,1);
INSERT INTO file_snapshots VALUES ('f1','s1','t1','a.txt',1,'old',1);
"#,
            )
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let version: i64 = db.with(|c| c.query_row("PRAGMA user_version", [], |r| r.get(0))).unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        let cols = db.with(|c| columns(c, "file_snapshots")).unwrap();
        assert!(cols.iter().any(|c| c == "workspace_root"));
        assert!(cols.iter().any(|c| c == "post_hash"));
        assert!(cols.iter().any(|c| c == "reverted_at"));
        let kept: (String, String) = db
            .with(|c| {
                c.query_row(
                    "SELECT rel_path, prev_content FROM file_snapshots WHERE id='f1'",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
            })
            .unwrap();
        assert_eq!(kept, ("a.txt".to_string(), "old".to_string()));
        let count: i64 = db.with(|c| c.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0))).unwrap();
        assert_eq!(count, 1);
        // Re-opening must not try to add the columns twice.
        drop(db);
        Db::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        for suffix in ["-wal", "-shm"] {
            if let Some(sidecar) = sibling(&path, suffix) {
                let _ = std::fs::remove_file(sidecar);
            }
        }
    }

    #[test]
    fn migrates_a_v2_database_and_adds_kind_default_model_and_mcp_tables() {
        let path = std::env::temp_dir().join(format!("weft-db-v2-{}.db", uuid::Uuid::new_v4().simple()));
        {
            // A v2 file: profiles without `kind`, no MCP or todos tables.
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                r#"
CREATE TABLE profiles (id TEXT PRIMARY KEY, name TEXT NOT NULL, base_url TEXT NOT NULL,
  api_key TEXT NOT NULL DEFAULT '', is_active INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL, profile_id TEXT NOT NULL DEFAULT '',
  model TEXT NOT NULL DEFAULT '', system_prompt TEXT NOT NULL DEFAULT '',
  params_json TEXT NOT NULL DEFAULT '{}', workspace_root TEXT NOT NULL DEFAULT '',
  permission_mode TEXT NOT NULL DEFAULT 'ask', created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE TABLE file_snapshots (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, turn_id TEXT NOT NULL,
  rel_path TEXT NOT NULL, workspace_root TEXT NOT NULL DEFAULT '',
  existed INTEGER NOT NULL, prev_content TEXT, post_hash TEXT NOT NULL DEFAULT '',
  reverted_at INTEGER, created_at INTEGER NOT NULL);
PRAGMA user_version=2;
INSERT INTO profiles VALUES ('p1','legacy','http://127.0.0.1:8080','k',1,1,1);
INSERT INTO sessions VALUES ('s1','legacy session','p1','m','','{}','/tmp/ws','ask',1,1);
"#,
            )
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let version: i64 = db.with(|c| c.query_row("PRAGMA user_version", [], |r| r.get(0))).unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        let cols = db.with(|c| columns(c, "profiles")).unwrap();
        assert!(cols.iter().any(|c| c == "kind"), "{cols:?}");
        assert!(cols.iter().any(|c| c == "default_model"), "{cols:?}");
        let profile = profiles::get(&db, "p1").unwrap().expect("row kept");
        assert_eq!(profile.name, "legacy");
        assert!(matches!(profile.kind, crate::models::ProfileKind::Weft), "old rows default to weft");
        assert_eq!(profile.default_model, "");
        let tables: i64 = db
            .with(|c| {
                c.query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('mcp_servers','session_todos')",
                    [],
                    |r| r.get(0),
                )
            })
            .unwrap();
        assert_eq!(tables, 2);
        // Opening twice must stay a no-op.
        drop(db);
        Db::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        for suffix in ["-wal", "-shm"] {
            if let Some(sidecar) = sibling(&path, suffix) {
                let _ = std::fs::remove_file(sidecar);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn database_and_directory_are_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("weft-db-perm-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("state.db");
        let db = Db::open(&path).unwrap();
        db.seed_default_profile().unwrap();
        assert_eq!(std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777, 0o700);
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
