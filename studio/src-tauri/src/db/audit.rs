// Audit trail: every tool invocation, its permission decision and a short summary of
// what it produced. Full outputs stay on the message log; this table is the ledger.

use rusqlite::params;
use serde::Serialize;

use super::Db;
use crate::util::{new_id, now_ms, one_line};

#[derive(Clone, Debug, Serialize)]
pub struct AuditEntry {
    pub id: String,
    pub session_id: String,
    pub turn_id: String,
    pub tool_name: String,
    pub args_json: String,
    pub decision: String,
    pub output_summary: String,
    pub duration_ms: u64,
    pub created_at: i64,
}

#[allow(clippy::too_many_arguments)]
pub fn record(
    db: &Db,
    session_id: &str,
    turn_id: &str,
    tool_name: &str,
    args_json: &str,
    decision: &str,
    output_summary: &str,
    duration_ms: u64,
) -> rusqlite::Result<()> {
    db.with(|conn| {
        conn.execute(
            "INSERT INTO audit_logs (id,session_id,turn_id,tool_name,args_json,decision,
             output_summary,duration_ms,created_at) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
            params![
                new_id("audit"),
                session_id,
                turn_id,
                tool_name,
                args_json,
                decision,
                one_line(output_summary, 400),
                duration_ms as i64,
                now_ms()
            ],
        )?;
        Ok(())
    })
}

pub fn list(db: &Db, session_id: &str, limit: i64) -> rusqlite::Result<Vec<AuditEntry>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(
            "SELECT id,session_id,turn_id,tool_name,args_json,decision,output_summary,
                    duration_ms,created_at FROM audit_logs
             WHERE session_id = ?1 ORDER BY created_at DESC, rowid DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![session_id, limit], |row| {
            Ok(AuditEntry {
                id: row.get(0)?,
                session_id: row.get(1)?,
                turn_id: row.get(2)?,
                tool_name: row.get(3)?,
                args_json: row.get(4)?,
                decision: row.get(5)?,
                output_summary: row.get(6)?,
                duration_ms: row.get::<_, i64>(7)? as u64,
                created_at: row.get(8)?,
            })
        })?;
        rows.collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_and_lists_newest_first() {
        let db = Db::memory().unwrap();
        let session = crate::db::sessions::create(&db, "", "").unwrap();
        record(&db, &session.id, "t1", "read_file", "{}", "auto", "ok", 4).unwrap();
        record(&db, &session.id, "t1", "edit_file", "{}", "approved", "diff", 9).unwrap();
        let rows = list(&db, &session.id, 10).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].tool_name, "edit_file");
        assert_eq!(rows[0].decision, "approved");
    }
}
