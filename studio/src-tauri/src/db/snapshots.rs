// Per-turn file snapshots: one row per write, holding the *previous* content. Replaying
// them in reverse order restores the workspace to its state before the turn began.

use rusqlite::params;

use super::{bool_of, Db};
use crate::util::{new_id, now_ms};

#[derive(Clone, Debug)]
pub struct Snapshot {
    pub id: String,
    pub session_id: String,
    pub turn_id: String,
    pub rel_path: String,
    pub existed: bool,
    pub prev_content: Option<String>,
}

pub fn record(
    db: &Db,
    session_id: &str,
    turn_id: &str,
    rel_path: &str,
    existed: bool,
    prev_content: Option<&str>,
) -> rusqlite::Result<()> {
    db.with(|conn| {
        conn.execute(
            "INSERT INTO file_snapshots (id,session_id,turn_id,rel_path,existed,prev_content,created_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7)",
            params![
                new_id("snap"),
                session_id,
                turn_id,
                rel_path,
                if existed { 1 } else { 0 },
                prev_content,
                now_ms()
            ],
        )?;
        Ok(())
    })
}

pub fn for_turn(db: &Db, session_id: &str, turn_id: &str) -> rusqlite::Result<Vec<Snapshot>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(
            "SELECT id,session_id,turn_id,rel_path,existed,prev_content
             FROM file_snapshots WHERE session_id = ?1 AND turn_id = ?2 ORDER BY rowid ASC",
        )?;
        let rows = stmt.query_map(params![session_id, turn_id], |row| {
            Ok(Snapshot {
                id: row.get(0)?,
                session_id: row.get(1)?,
                turn_id: row.get(2)?,
                rel_path: row.get(3)?,
                existed: bool_of(row.get::<_, i64>(4)?),
                prev_content: row.get(5)?,
            })
        })?;
        rows.collect()
    })
}

pub fn count_for_turn(db: &Db, session_id: &str, turn_id: &str) -> rusqlite::Result<i64> {
    db.with(|conn| {
        conn.query_row(
            "SELECT COUNT(*) FROM file_snapshots WHERE session_id = ?1 AND turn_id = ?2",
            params![session_id, turn_id],
            |row| row.get(0),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_are_scoped_to_a_turn() {
        let db = Db::memory().unwrap();
        let session = crate::db::sessions::create(&db, "", "").unwrap();
        record(&db, &session.id, "t1", "a.txt", false, None).unwrap();
        record(&db, &session.id, "t1", "a.txt", true, Some("v1")).unwrap();
        record(&db, &session.id, "t2", "b.txt", true, Some("other")).unwrap();
        let turn = for_turn(&db, &session.id, "t1").unwrap();
        assert_eq!(turn.len(), 2);
        assert!(!turn[0].existed);
        assert_eq!(turn[1].prev_content.as_deref(), Some("v1"));
    }
}
