// Schema and migration tests. Kept beside `mod.rs` so the schema itself stays readable.

use rusqlite::Connection;

use super::{columns, profiles, sibling, Db, SCHEMA_VERSION};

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
            assert_eq!(tables, 10, "profiles, sessions, messages, snapshots, audit, media_providers, media_jobs, mcp_servers, session_todos, settings");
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

    #[test]
    fn migrates_a_v4_database_and_adds_attachments_and_media_tables() {
        let path =
            std::env::temp_dir().join(format!("weft-db-v4-{}.db", uuid::Uuid::new_v4().simple()));
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                r#"
CREATE TABLE profiles (id TEXT PRIMARY KEY, name TEXT NOT NULL, base_url TEXT NOT NULL,
  api_key TEXT NOT NULL DEFAULT '', is_active INTEGER NOT NULL DEFAULT 0,
  kind TEXT NOT NULL DEFAULT 'weft', default_model TEXT NOT NULL DEFAULT '',
  created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL, profile_id TEXT NOT NULL DEFAULT '',
  model TEXT NOT NULL DEFAULT '', system_prompt TEXT NOT NULL DEFAULT '',
  params_json TEXT NOT NULL DEFAULT '{}', workspace_root TEXT NOT NULL DEFAULT '',
  permission_mode TEXT NOT NULL DEFAULT 'ask', created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE TABLE messages (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, turn_id TEXT NOT NULL DEFAULT '',
  seq INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL DEFAULT '',
  reasoning_content TEXT NOT NULL DEFAULT '', tool_calls_json TEXT NOT NULL DEFAULT '[]',
  tool_call_id TEXT NOT NULL DEFAULT '', stats_json TEXT NOT NULL DEFAULT '{}',
  created_at INTEGER NOT NULL);
PRAGMA user_version=4;
INSERT INTO sessions VALUES ('s1','legacy chat','','m','','{}','','ask',1,1);
INSERT INTO messages VALUES ('m1','s1','t1',1,'user','hello','','[]','','{}',1);
"#,
            )
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let version: i64 = db.with(|c| c.query_row("PRAGMA user_version", [], |r| r.get(0))).unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        let cols = db.with(|c| columns(c, "messages")).unwrap();
        assert!(cols.iter().any(|c| c == "attachments_json"), "{cols:?}");
        let session_cols = db.with(|c| columns(c, "sessions")).unwrap();
        assert!(session_cols.iter().any(|c| c == "thinking_mode"), "{session_cols:?}");
        let legacy = crate::db::sessions::get(&db, "s1").unwrap().unwrap();
        assert_eq!(legacy.thinking_mode, "auto");

        let kept = crate::db::messages::list(&db, "s1").unwrap();
        assert_eq!(kept.len(), 1, "no row is dropped by the upgrade");
        assert_eq!(kept[0].content, "hello");
        assert!(kept[0].attachments.is_empty(), "old rows read as no attachments");

        let tables: i64 = db
            .with(|c| {
                c.query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table'
                     AND name IN ('media_providers','media_jobs')",
                    [],
                    |r| r.get(0),
                )
            })
            .unwrap();
        assert_eq!(tables, 2);

        // The new tables are usable immediately: the queue needs no further setup.
        let provider = crate::db::media_providers::upsert(
            &db,
            &crate::media::MediaProviderInput {
                name: "flux".into(),
                adapter: "comfyui".into(),
                is_default_image: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
        let job = crate::media::MediaJob {
            id: crate::util::new_id("mj"),
            session_id: "s1".into(),
            turn_id: "t1".into(),
            provider_id: provider.id,
            kind: crate::media::MediaKind::Image,
            prompt: "a lighthouse".into(),
            params_json: "{}".into(),
            status: crate::media::JobStatus::Queued,
            progress: 0,
            output_rel_path: String::new(),
            output_mime: String::new(),
            error: String::new(),
            created_at: 1,
            updated_at: 1,
        };
        crate::db::media_jobs::insert(&db, &job).unwrap();
        assert_eq!(crate::db::media_jobs::list(&db, "s1", 10).unwrap().len(), 1);

        // Opening a second time must stay a no-op rather than re-adding the column.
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
fn a_v5_schema_gains_thinking_mode_without_losing_sessions() {
    let path = std::env::temp_dir().join(format!("weft-v5-{}.db", uuid::Uuid::new_v4().simple()));
    {
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(
            r#"
CREATE TABLE profiles (id TEXT PRIMARY KEY, name TEXT NOT NULL, base_url TEXT NOT NULL,
  api_key TEXT NOT NULL DEFAULT '', is_active INTEGER NOT NULL DEFAULT 0,
  kind TEXT NOT NULL DEFAULT 'weft', default_model TEXT NOT NULL DEFAULT '',
  created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL, profile_id TEXT NOT NULL DEFAULT '',
  model TEXT NOT NULL DEFAULT '', system_prompt TEXT NOT NULL DEFAULT '',
  params_json TEXT NOT NULL DEFAULT '{}', workspace_root TEXT NOT NULL DEFAULT '',
  permission_mode TEXT NOT NULL DEFAULT 'ask', created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL);
CREATE TABLE messages (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, turn_id TEXT NOT NULL DEFAULT '',
  seq INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL DEFAULT '',
  reasoning_content TEXT NOT NULL DEFAULT '', tool_calls_json TEXT NOT NULL DEFAULT '[]',
  tool_call_id TEXT NOT NULL DEFAULT '', stats_json TEXT NOT NULL DEFAULT '{}',
  attachments_json TEXT NOT NULL DEFAULT '[]', created_at INTEGER NOT NULL);
PRAGMA user_version=5;
INSERT INTO sessions VALUES ('s5','five c session','','m','','{}','','ask',1,1);
"#,
        )
        .unwrap();
    }
    let db = Db::open(&path).unwrap();
    let version: i64 = db.with(|c| c.query_row("PRAGMA user_version", [], |r| r.get(0))).unwrap();
    assert_eq!(version, 6);
    let session = crate::db::sessions::get(&db, "s5").unwrap().unwrap();
    assert_eq!(session.title, "five c session");
    assert_eq!(session.thinking_mode, "auto");
    assert_eq!(
        crate::db::sessions::update(
            &db,
            "s5",
            &crate::db::sessions::SessionPatch { thinking_mode: Some("off".into()), ..Default::default() },
        )
        .unwrap()
        .unwrap()
        .thinking_mode,
        "off"
    );
    let _ = std::fs::remove_file(&path);
    for suffix in ["-wal", "-shm"] {
        if let Some(sidecar) = sibling(&path, suffix) {
            let _ = std::fs::remove_file(sidecar);
        }
    }
}
