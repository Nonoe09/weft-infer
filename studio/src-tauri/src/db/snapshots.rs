// Per-turn file snapshots: one row per write, holding the *previous* content, the
// workspace it was written in, and the SHA-256 of the result. Replaying rows in reverse
// restores the pre-turn state, but only after the preflight in `tools::revert`.

use rusqlite::params;

use super::{bool_of, Db};
use crate::models::TurnState;
use crate::util::{new_id, now_ms};

#[derive(Clone, Debug)]
pub struct Snapshot {
    pub id: String,
    pub session_id: String,
    pub turn_id: String,
    pub rel_path: String,
    pub workspace_root: String,
    pub existed: bool,
    pub prev_content: Option<String>,
    pub post_hash: String,
    pub reverted_at: Option<i64>,
}

#[allow(clippy::too_many_arguments)]
pub fn record(
    db: &Db,
    session_id: &str,
    turn_id: &str,
    rel_path: &str,
    workspace_root: &str,
    existed: bool,
    prev_content: Option<&str>,
    post_hash: &str,
) -> rusqlite::Result<()> {
    db.with(|conn| {
        conn.execute(
            "INSERT INTO file_snapshots
             (id,session_id,turn_id,rel_path,workspace_root,existed,prev_content,post_hash,reverted_at,created_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,NULL,?9)",
            params![
                new_id("snap"),
                session_id,
                turn_id,
                rel_path,
                workspace_root,
                if existed { 1 } else { 0 },
                prev_content,
                post_hash,
                now_ms()
            ],
        )?;
        Ok(())
    })
}

pub fn for_turn(db: &Db, session_id: &str, turn_id: &str) -> rusqlite::Result<Vec<Snapshot>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(
            "SELECT id,session_id,turn_id,rel_path,workspace_root,existed,prev_content,post_hash,reverted_at
             FROM file_snapshots WHERE session_id = ?1 AND turn_id = ?2 ORDER BY rowid ASC",
        )?;
        let rows = stmt.query_map(params![session_id, turn_id], |row| {
            Ok(Snapshot {
                id: row.get(0)?,
                session_id: row.get(1)?,
                turn_id: row.get(2)?,
                rel_path: row.get(3)?,
                workspace_root: row.get(4)?,
                existed: bool_of(row.get::<_, i64>(5)?),
                prev_content: row.get(6)?,
                post_hash: row.get(7)?,
                reverted_at: row.get(8)?,
            })
        })?;
        rows.collect()
    })
}

pub fn for_session(db: &Db, session_id: &str) -> rusqlite::Result<Vec<Snapshot>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(
            "SELECT id,session_id,turn_id,rel_path,workspace_root,existed,prev_content,post_hash,reverted_at
             FROM file_snapshots WHERE session_id = ?1 ORDER BY created_at DESC, rowid DESC LIMIT 200",
        )?;
        let rows = stmt.query_map(params![session_id], |row| {
            Ok(Snapshot {
                id: row.get(0)?,
                session_id: row.get(1)?,
                turn_id: row.get(2)?,
                rel_path: row.get(3)?,
                workspace_root: row.get(4)?,
                existed: bool_of(row.get::<_, i64>(5)?),
                prev_content: row.get(6)?,
                post_hash: row.get(7)?,
                reverted_at: row.get(8)?,
            })
        })?;
        rows.collect()
    })
}

pub fn mark_reverted(db: &Db, session_id: &str, turn_id: &str) -> rusqlite::Result<()> {
    db.with(|conn| {
        conn.execute(
            "UPDATE file_snapshots SET reverted_at = ?3
             WHERE session_id = ?1 AND turn_id = ?2 AND reverted_at IS NULL",
            params![session_id, turn_id, now_ms()],
        )?;
        Ok(())
    })
}

/// One row per turn: file count and whether every snapshot has been reverted.
pub fn turn_states(db: &Db, session_id: &str) -> rusqlite::Result<Vec<TurnState>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(
            "SELECT turn_id, COUNT(DISTINCT rel_path),
                    MIN(CASE WHEN reverted_at IS NULL THEN 0 ELSE 1 END)
             FROM file_snapshots WHERE session_id = ?1
             GROUP BY turn_id ORDER BY MAX(created_at) DESC LIMIT 100",
        )?;
        let rows = stmt.query_map(params![session_id], |row| {
            Ok(TurnState {
                turn_id: row.get(0)?,
                files: row.get(1)?,
                reverted: row.get::<_, i64>(2)? != 0,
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
    fn records_are_scoped_to_a_turn_and_track_state() {
        let db = Db::memory().unwrap();
        let session = crate::db::sessions::create(&db, "", "").unwrap();
        record(&db, &session.id, "t1", "a.txt", "/ws/a", false, None, "h1").unwrap();
        record(&db, &session.id, "t1", "a.txt", "/ws/a", true, Some("v1"), "h2").unwrap();
        record(&db, &session.id, "t2", "b.txt", "/ws/a", true, Some("other"), "h3").unwrap();

        let turn = for_turn(&db, &session.id, "t1").unwrap();
        assert_eq!(turn.len(), 2);
        assert_eq!(turn[0].workspace_root, "/ws/a");
        assert!(!turn[0].existed);
        assert_eq!(turn[1].prev_content.as_deref(), Some("v1"));
        assert_eq!(turn[1].post_hash, "h2");

        let states = turn_states(&db, &session.id).unwrap();
        let t1 = states.iter().find(|s| s.turn_id == "t1").unwrap();
        assert_eq!(t1.files, 1);
        assert!(!t1.reverted);

        mark_reverted(&db, &session.id, "t1").unwrap();
        let states = turn_states(&db, &session.id).unwrap();
        assert!(states.iter().find(|s| s.turn_id == "t1").unwrap().reverted);
        assert!(!states.iter().find(|s| s.turn_id == "t2").unwrap().reverted);
    }
}
