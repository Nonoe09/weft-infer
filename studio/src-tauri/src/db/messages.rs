// Message log. Two roles are special: `summary` rows are compaction checkpoints, and
// `tool` rows carry the tool_call_id that pairs them with the assistant's tool call.

use rusqlite::params;

use super::Db;
use crate::models::{Message, ToolCall};
use crate::util::{new_id, now_ms};

fn map(row: &rusqlite::Row<'_>) -> rusqlite::Result<Message> {
    let raw_calls: String = row.get(7)?;
    Ok(Message {
        id: row.get(0)?,
        session_id: row.get(1)?,
        turn_id: row.get(2)?,
        seq: row.get(3)?,
        role: row.get(4)?,
        content: row.get(5)?,
        reasoning_content: row.get(6)?,
        tool_calls: serde_json::from_str(&raw_calls).unwrap_or_default(),
        tool_call_id: row.get(8)?,
        stats_json: row.get(9)?,
        created_at: row.get(10)?,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn insert(
    db: &Db,
    session_id: &str,
    turn_id: &str,
    role: &str,
    content: &str,
    reasoning: &str,
    tool_calls: &[ToolCall],
    tool_call_id: &str,
    stats_json: &str,
) -> rusqlite::Result<Message> {
    let now = now_ms();
    let id = new_id("m");
    let calls_json = serde_json::to_string(tool_calls).unwrap_or_else(|_| "[]".into());
    db.with(|conn| {
        let seq: i64 = conn.query_row(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE session_id = ?1",
            params![session_id],
            |row| row.get(0),
        )?;
        conn.execute(
            "INSERT INTO messages (id,session_id,turn_id,seq,role,content,reasoning_content,
             tool_calls_json,tool_call_id,stats_json,created_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
            params![id, session_id, turn_id, seq, role, content, reasoning, calls_json, tool_call_id, stats_json, now],
        )?;
        conn.execute(
            "UPDATE sessions SET updated_at = ?2 WHERE id = ?1",
            params![session_id, now],
        )?;
        Ok(seq)
    })
    .map(|seq| Message {
        id,
        session_id: session_id.to_string(),
        turn_id: turn_id.to_string(),
        seq,
        role: role.to_string(),
        content: content.to_string(),
        reasoning_content: reasoning.to_string(),
        tool_calls: tool_calls.to_vec(),
        tool_call_id: tool_call_id.to_string(),
        stats_json: stats_json.to_string(),
        created_at: now,
    })
}

pub fn list(db: &Db, session_id: &str) -> rusqlite::Result<Vec<Message>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(
            "SELECT id,session_id,turn_id,seq,role,content,reasoning_content,tool_calls_json,
                    tool_call_id,stats_json,created_at
             FROM messages WHERE session_id = ?1 ORDER BY seq ASC",
        )?;
        let rows = stmt.query_map(params![session_id], map)?;
        rows.collect()
    })
}

pub fn list_turn(db: &Db, session_id: &str, turn_id: &str) -> rusqlite::Result<Vec<Message>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(
            "SELECT id,session_id,turn_id,seq,role,content,reasoning_content,tool_calls_json,
                    tool_call_id,stats_json,created_at
             FROM messages WHERE session_id = ?1 AND turn_id = ?2 ORDER BY seq ASC",
        )?;
        let rows = stmt.query_map(params![session_id, turn_id], map)?;
        rows.collect()
    })
}

pub fn count(db: &Db, session_id: &str) -> rusqlite::Result<i64> {
    db.with(|conn| {
        conn.query_row(
            "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
            params![session_id],
            |row| row.get(0),
        )
    })
}

/// Messages that form the live context: everything after the newest compaction checkpoint.
pub fn live(db: &Db, session_id: &str) -> rusqlite::Result<Vec<Message>> {
    let all = list(db, session_id)?;
    let start = all.iter().rposition(|m| m.role == "summary").map(|i| i).unwrap_or(0);
    Ok(all.into_iter().skip(start).collect())
}

pub fn latest_summary(db: &Db, session_id: &str) -> rusqlite::Result<Option<Message>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(
            "SELECT id,session_id,turn_id,seq,role,content,reasoning_content,tool_calls_json,
                    tool_call_id,stats_json,created_at
             FROM messages WHERE session_id = ?1 AND role = 'summary' ORDER BY seq DESC LIMIT 1",
        )?;
        let mut rows = stmt.query_map(params![session_id], map)?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_is_monotonic_and_live_skips_checkpoints() {
        let db = Db::memory().unwrap();
        let session = crate::db::sessions::create(&db, "", "").unwrap();
        insert(&db, &session.id, "t1", "user", "first", "", &[], "", "{}").unwrap();
        let call = ToolCall { id: "c1".into(), name: "read_file".into(), arguments: "{}".into() };
        let second = insert(&db, &session.id, "t1", "assistant", "", "", &[call], "", "{}").unwrap();
        assert_eq!(second.seq, 2);
        assert_eq!(second.tool_calls[0].name, "read_file");

        insert(&db, &session.id, "t2", "summary", "checkpoint", "", &[], "", "{}").unwrap();
        insert(&db, &session.id, "t2", "user", "after", "", &[], "", "{}").unwrap();
        let live = live(&db, &session.id).unwrap();
        assert_eq!(live.first().unwrap().role, "summary");
        assert_eq!(live.len(), 2);
        assert_eq!(count(&db, &session.id).unwrap(), 4);
    }
}
