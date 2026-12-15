// Message log. Two roles are special: `summary` rows are compaction checkpoints, and
// `tool` rows carry the tool_call_id that pairs them with the assistant's tool call.

use rusqlite::{params, OptionalExtension};

use super::Db;
use crate::models::{Message, ToolCall};
use crate::util::{new_id, now_ms};

const COLUMNS: &str = "id,session_id,turn_id,seq,role,content,reasoning_content,tool_calls_json,\
tool_call_id,stats_json,attachments_json,created_at";

fn map(row: &rusqlite::Row<'_>) -> rusqlite::Result<Message> {
    let raw_calls: String = row.get(7)?;
    let raw_attachments: String = row.get(10)?;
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
        attachments: crate::attachments::parse_list(&raw_attachments),
        created_at: row.get(11)?,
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
    insert_with(
        db,
        session_id,
        turn_id,
        role,
        content,
        reasoning,
        tool_calls,
        tool_call_id,
        stats_json,
        &[],
    )
}

/// Same insert, plus attachments. A user message carrying screenshots is the only caller
/// that needs this, so the nine-argument `insert` stays the common path.
#[allow(clippy::too_many_arguments)]
pub fn insert_with(
    db: &Db,
    session_id: &str,
    turn_id: &str,
    role: &str,
    content: &str,
    reasoning: &str,
    tool_calls: &[ToolCall],
    tool_call_id: &str,
    stats_json: &str,
    attachments: &[crate::attachments::Attachment],
) -> rusqlite::Result<Message> {
    let now = now_ms();
    let id = new_id("m");
    let calls_json = serde_json::to_string(tool_calls).unwrap_or_else(|_| "[]".into());
    let attachments_json = crate::attachments::list_json(attachments);
    db.with(|conn| {
        let seq: i64 = conn.query_row(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE session_id = ?1",
            params![session_id],
            |row| row.get(0),
        )?;
        conn.execute(
            "INSERT INTO messages (id,session_id,turn_id,seq,role,content,reasoning_content,
             tool_calls_json,tool_call_id,stats_json,attachments_json,created_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)",
            params![id, session_id, turn_id, seq, role, content, reasoning, calls_json, tool_call_id, stats_json, attachments_json, now],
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
        attachments: attachments.to_vec(),
        created_at: now,
    })
}

/// Hang a generated artefact on the assistant row of this turn so a reload still renders
/// it. No-op when the turn has no assistant row yet.
pub fn attach_to_latest_assistant(
    db: &Db,
    session_id: &str,
    turn_id: &str,
    attachment: &crate::attachments::Attachment,
) -> rusqlite::Result<bool> {
    db.with(|conn| {
        let current: Option<(String, String)> = conn
            .query_row(
                "SELECT id, attachments_json FROM messages
                 WHERE session_id = ?1 AND turn_id = ?2 AND role = 'assistant'
                 ORDER BY seq DESC LIMIT 1",
                params![session_id, turn_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .ok();
        let Some((id, raw)) = current else { return Ok(false) };
        let mut list = crate::attachments::parse_list(&raw);
        if list.iter().any(|item| item.id == attachment.id) {
            return Ok(true);
        }
        list.push(attachment.clone());
        conn.execute(
            "UPDATE messages SET attachments_json = ?2 WHERE id = ?1",
            params![id, crate::attachments::list_json(&list)],
        )?;
        Ok(true)
    })
}

pub fn list(db: &Db, session_id: &str) -> rusqlite::Result<Vec<Message>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(&format!(
            "SELECT {COLUMNS} FROM messages WHERE session_id = ?1 ORDER BY seq ASC"
        ))?;
        let rows = stmt.query_map(params![session_id], map)?;
        rows.collect()
    })
}

pub fn list_turn(db: &Db, session_id: &str, turn_id: &str) -> rusqlite::Result<Vec<Message>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(&format!(
            "SELECT {COLUMNS} FROM messages WHERE session_id = ?1 AND turn_id = ?2 ORDER BY seq ASC"
        ))?;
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

/// Delete a message and every message that follows it in the session (used by edit and
/// resend). Returns the number of rows removed; 0 means the message was not in the session.
pub fn truncate_from(db: &Db, session_id: &str, message_id: &str) -> rusqlite::Result<usize> {
    db.with(|conn| {
        let seq: Option<i64> = conn
            .query_row(
                "SELECT seq FROM messages WHERE session_id = ?1 AND id = ?2",
                params![session_id, message_id],
                |row| row.get(0),
            )
            .optional()?;
        let Some(seq) = seq else { return Ok(0) };
        let removed = conn.execute(
            "DELETE FROM messages WHERE session_id = ?1 AND seq >= ?2",
            params![session_id, seq],
        )?;
        conn.execute(
            "UPDATE sessions SET updated_at = ?2 WHERE id = ?1",
            params![session_id, now_ms()],
        )?;
        Ok(removed)
    })
}

/// Delete exactly one message owned by the session.
pub fn delete_one(db: &Db, session_id: &str, message_id: &str) -> rusqlite::Result<usize> {
    db.with(|conn| {
        let removed = conn.execute(
            "DELETE FROM messages WHERE session_id = ?1 AND id = ?2",
            params![session_id, message_id],
        )?;
        if removed > 0 {
            conn.execute(
                "UPDATE sessions SET updated_at = ?2 WHERE id = ?1",
                params![session_id, now_ms()],
            )?;
        }
        Ok(removed)
    })
}

/// Store a compaction checkpoint plus the sequence cutoff it replaces. Keeping the cutoff
/// in `stats_json` lets the transcript stay intact while `live()` returns summary + tail,
/// even when newer rows (the current turn) were inserted after the summary.
pub fn insert_summary(
    db: &Db,
    session_id: &str,
    summary: &str,
    cutoff_seq: i64,
) -> rusqlite::Result<Message> {
    let stats = serde_json::json!({ "cutoff_seq": cutoff_seq }).to_string();
    insert(db, session_id, "", "summary", summary, "", &[], "", &stats)
}

/// Messages that form the live context: the newest compaction checkpoint followed by every
/// row after its cutoff (or after the checkpoint itself for legacy rows without one).
pub fn live(db: &Db, session_id: &str) -> rusqlite::Result<Vec<Message>> {
    let all = list(db, session_id)?;
    let Some(idx) = all.iter().rposition(|m| m.role == "summary") else {
        return Ok(all);
    };
    let cutoff = serde_json::from_str::<serde_json::Value>(&all[idx].stats_json)
        .ok()
        .and_then(|value| value.get("cutoff_seq").and_then(|v| v.as_i64()));
    let summary_seq = all[idx].seq;
    let mut out = Vec::with_capacity(all.len() - idx);
    out.push(all[idx].clone());
    for (i, m) in all.iter().enumerate() {
        if i == idx || m.role == "summary" {
            continue;
        }
        let keep = match cutoff {
            Some(seq) => m.seq > seq,
            None => m.seq > summary_seq || (m.seq == summary_seq && i > idx),
        };
        if keep {
            out.push(m.clone());
        }
    }
    Ok(out)
}

pub fn latest_summary(db: &Db, session_id: &str) -> rusqlite::Result<Option<Message>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(&format!(
            "SELECT {COLUMNS} FROM messages WHERE session_id = ?1 AND role = 'summary'
             ORDER BY seq DESC LIMIT 1"
        ))?;
        let mut rows = stmt.query_map(params![session_id], map)?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    })
}

/// The most recent user prompt in a session: what "regenerate" re-runs.
pub fn last_user_prompt(db: &Db, session_id: &str) -> rusqlite::Result<Option<(String, String)>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(
            "SELECT content, turn_id FROM messages
             WHERE session_id = ?1 AND role = 'user' ORDER BY seq DESC LIMIT 1",
        )?;
        let mut rows = stmt.query(params![session_id])?;
        match rows.next()? {
            Some(row) => Ok(Some((row.get(0)?, row.get(1)?))),
            None => Ok(None),
        }
    })
}

/// Drop the previous answer (assistant + tool rows) of the newest turn so a regenerate
/// leaves exactly one reply in the transcript. Snapshots are kept: revert is still valid
/// for files that really changed.
pub fn mark_tail_superseded(db: &Db, session_id: &str) -> rusqlite::Result<usize> {
    db.with(|conn| {
        let seq: Option<i64> = conn
            .query_row(
                "SELECT seq FROM messages WHERE session_id = ?1 AND role = 'user'
                 ORDER BY seq DESC LIMIT 1",
                params![session_id],
                |row| row.get(0),
            )
            .optional()?;
        let Some(seq) = seq else { return Ok(0) };
        // Delete every assistant/tool row that follows the last user prompt, even when
        // earlier retries reused the same user row with a different turn_id.
        conn.execute(
            "DELETE FROM messages
             WHERE session_id = ?1 AND role IN ('assistant','tool') AND seq > ?2",
            params![session_id, seq],
        )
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

    #[test]
    fn summary_cutoff_keeps_newer_turns_even_when_inserted_later() {
        let db = Db::memory().unwrap();
        let session = crate::db::sessions::create(&db, "", "").unwrap();
        let first = insert(&db, &session.id, "t1", "user", "old doc", "", &[], "", "{}").unwrap();
        let kept = insert(&db, &session.id, "t1", "user", "kept", "", &[], "", "{}").unwrap();
        insert(&db, &session.id, "t1", "assistant", "answer", "", &[], "", "{}").unwrap();
        insert_summary(&db, &session.id, "summary", first.seq).unwrap();
        // A newer turn is appended after the summary row (the production compaction order).
        insert(&db, &session.id, "t2", "user", "new pdf turn", "", &[], "", "{}").unwrap();
        let live = live(&db, &session.id).unwrap();
        assert_eq!(live[0].role, "summary");
        assert!(live.iter().any(|m| m.content == "kept"));
        assert!(!live.iter().any(|m| m.content == "old doc"));
        assert_eq!(live.last().unwrap().content, "new pdf turn");
        let _ = kept;
    }

    #[test]
    fn regenerate_finds_the_prompt_and_drops_only_the_answer() {
        let db = Db::memory().unwrap();
        let session = crate::db::sessions::create(&db, "", "").unwrap();
        insert(&db, &session.id, "t1", "user", "first prompt", "", &[], "", "{}").unwrap();
        let call = ToolCall { id: "c1".into(), name: "read_file".into(), arguments: "{}".into() };
        insert(&db, &session.id, "t1", "assistant", "", "", &[call], "", "{}").unwrap();
        insert(&db, &session.id, "t1", "tool", "contents", "", &[], "c1", "{}").unwrap();
        insert(&db, &session.id, "t1", "assistant", "answer", "", &[], "", "{}").unwrap();

        let (prompt, turn) = last_user_prompt(&db, &session.id).unwrap().unwrap();
        assert_eq!(prompt, "first prompt");
        assert_eq!(turn, "t1");
        let removed = mark_tail_superseded(&db, &session.id).unwrap();
        assert_eq!(removed, 3);
        let left = list(&db, &session.id).unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].role, "user", "the prompt stays for the new turn");
    }
}
