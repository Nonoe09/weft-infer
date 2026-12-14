// The plan board, persisted per session so switching sessions or restarting the app does
// not lose progress.

use rusqlite::{params, OptionalExtension};

use super::Db;
use crate::models::TodoItem;
use crate::util::now_ms;

pub fn get(db: &Db, session_id: &str) -> rusqlite::Result<Vec<TodoItem>> {
    db.with(|conn| {
        let raw: Option<String> = conn
            .query_row(
                "SELECT todos_json FROM session_todos WHERE session_id = ?1",
                params![session_id],
                |row| row.get(0),
            )
            .optional()?;
        Ok(raw
            .and_then(|text| serde_json::from_str::<Vec<TodoItem>>(&text).ok())
            .unwrap_or_default())
    })
}

pub fn set(db: &Db, session_id: &str, todos: &[TodoItem]) -> rusqlite::Result<()> {
    let encoded = serde_json::to_string(todos).unwrap_or_else(|_| "[]".to_string());
    db.with(|conn| {
        conn.execute(
            "INSERT INTO session_todos (session_id, todos_json, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(session_id) DO UPDATE SET
                todos_json = excluded.todos_json, updated_at = excluded.updated_at",
            params![session_id, encoded, now_ms()],
        )?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_survives_a_reopen() {
        let path = std::env::temp_dir().join(format!("weft-todos-{}.db", uuid::Uuid::new_v4().simple()));
        let session_id;
        {
            let db = Db::open(&path).unwrap();
            session_id = crate::db::sessions::create(&db, "", "").unwrap().id;
            assert!(get(&db, &session_id).unwrap().is_empty());
            set(
                &db,
                &session_id,
                &[
                    TodoItem { content: "read".into(), status: "completed".into() },
                    TodoItem { content: "write".into(), status: "in_progress".into() },
                ],
            )
            .unwrap();
        }
        {
            let db = Db::open(&path).unwrap();
            let todos = get(&db, &session_id).unwrap();
            assert_eq!(todos.len(), 2);
            assert_eq!(todos[1].status, "in_progress");
        }
        let _ = std::fs::remove_file(&path);
    }
}
