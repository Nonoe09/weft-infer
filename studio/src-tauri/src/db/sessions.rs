// Session CRUD plus keyword search across titles and message bodies.

use rusqlite::{params, OptionalExtension};

use super::Db;
use crate::models::{PermissionMode, SearchHit, Session, SessionSummary};
use crate::util::{new_id, now_ms};

fn map(row: &rusqlite::Row<'_>) -> rusqlite::Result<Session> {
    Ok(Session {
        id: row.get(0)?,
        title: row.get(1)?,
        profile_id: row.get(2)?,
        model: row.get(3)?,
        system_prompt: row.get(4)?,
        params_json: row.get(5)?,
        workspace_root: row.get(6)?,
        permission_mode: PermissionMode::parse(&row.get::<_, String>(7)?),
        thinking_mode: row.get(10)?,
        created_at: row.get(8)?,
        updated_at: row.get(9)?,
    })
}

const COLUMNS: &str = "id,title,profile_id,model,system_prompt,params_json,workspace_root,permission_mode,created_at,updated_at,thinking_mode";

pub fn create(db: &Db, profile_id: &str, model: &str) -> rusqlite::Result<Session> {
    let now = now_ms();
    let session = Session {
        id: new_id("s"),
        title: "New session".to_string(),
        profile_id: profile_id.to_string(),
        model: model.to_string(),
        system_prompt: String::new(),
        params_json: "{}".to_string(),
        workspace_root: String::new(),
        permission_mode: PermissionMode::Ask,
        thinking_mode: "auto".to_string(),
        created_at: now,
        updated_at: now,
    };
    db.with(|conn| {
        conn.execute(
            "INSERT INTO sessions (id,title,profile_id,model,system_prompt,params_json,workspace_root,permission_mode,thinking_mode,created_at,updated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?10)",
            params![
                session.id,
                session.title,
                session.profile_id,
                session.model,
                session.system_prompt,
                session.params_json,
                session.workspace_root,
                session.permission_mode.as_str(),
                session.thinking_mode,
                now
            ],
        )?;
        Ok(())
    })?;
    Ok(session)
}

pub fn get(db: &Db, id: &str) -> rusqlite::Result<Option<Session>> {
    db.with(|conn| {
        conn.query_row(
            &format!("SELECT {COLUMNS} FROM sessions WHERE id = ?1"),
            params![id],
            map,
        )
        .optional()
    })
}

pub fn delete(db: &Db, id: &str) -> rusqlite::Result<()> {
    db.with(|conn| {
        conn.execute("DELETE FROM sessions WHERE id = ?1", params![id])?;
        Ok(())
    })
}

#[derive(Debug, Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionPatch {
    pub title: Option<String>,
    pub profile_id: Option<String>,
    pub model: Option<String>,
    pub system_prompt: Option<String>,
    pub params_json: Option<String>,
    pub workspace_root: Option<String>,
    pub permission_mode: Option<String>,
    pub thinking_mode: Option<String>,
}

pub fn valid_thinking_mode(value: &str) -> bool {
    matches!(value, "auto" | "on" | "off")
}

pub fn update(db: &Db, id: &str, patch: &SessionPatch) -> rusqlite::Result<Option<Session>> {
    let Some(current) = get(db, id)? else {
        return Ok(None);
    };
    let next = Session {
        title: patch.title.clone().unwrap_or(current.title),
        profile_id: patch.profile_id.clone().unwrap_or(current.profile_id),
        model: patch.model.clone().unwrap_or(current.model),
        system_prompt: patch.system_prompt.clone().unwrap_or(current.system_prompt),
        params_json: patch.params_json.clone().unwrap_or(current.params_json),
        workspace_root: patch.workspace_root.clone().unwrap_or(current.workspace_root),
        permission_mode: patch
            .permission_mode
            .as_deref()
            .map(PermissionMode::parse)
            .unwrap_or(current.permission_mode),
        thinking_mode: patch
            .thinking_mode
            .as_deref()
            .filter(|value| valid_thinking_mode(value))
            .map(str::to_string)
            .unwrap_or(current.thinking_mode),
        ..current
    };
    db.with(|conn| {
        conn.execute(
            "UPDATE sessions SET title=?2, profile_id=?3, model=?4, system_prompt=?5,
             params_json=?6, workspace_root=?7, permission_mode=?8, thinking_mode=?9, updated_at=?10 WHERE id=?1",
            params![
                id,
                next.title,
                next.profile_id,
                next.model,
                next.system_prompt,
                next.params_json,
                next.workspace_root,
                next.permission_mode.as_str(),
                next.thinking_mode,
                now_ms()
            ],
        )?;
        Ok(())
    })?;
    get(db, id)
}

pub fn touch(db: &Db, id: &str) -> rusqlite::Result<()> {
    db.with(|conn| {
        conn.execute(
            "UPDATE sessions SET updated_at = ?2 WHERE id = ?1",
            params![id, now_ms()],
        )?;
        Ok(())
    })
}

pub fn list(db: &Db, query: Option<&str>) -> rusqlite::Result<Vec<SessionSummary>> {
    let needle = query.unwrap_or("").trim().to_lowercase();
    db.with(|conn| {
        let mut stmt = conn.prepare(
            "SELECT s.id,s.title,s.profile_id,s.model,s.workspace_root,s.permission_mode,s.updated_at,
                    (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id AND m.role != 'summary')
             FROM sessions s
             WHERE ?1 = '' OR instr(lower(s.title), ?1) > 0
                OR EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id
                           AND m.role IN ('user','assistant') AND instr(lower(m.content), ?1) > 0)
             ORDER BY s.updated_at DESC LIMIT 200",
        )?;
        let rows = stmt.query_map(params![needle], |row| {
            Ok(SessionSummary {
                id: row.get(0)?,
                title: row.get(1)?,
                profile_id: row.get(2)?,
                model: row.get(3)?,
                workspace_root: row.get(4)?,
                permission_mode: PermissionMode::parse(&row.get::<_, String>(5)?),
                updated_at: row.get(6)?,
                message_count: row.get(7)?,
            })
        })?;
        rows.collect()
    })
}

pub fn search(db: &Db, query: &str) -> rusqlite::Result<Vec<SearchHit>> {
    let needle = query.trim().to_lowercase();
    if needle.is_empty() {
        return Ok(Vec::new());
    }
    db.with(|conn| {
        let mut stmt = conn.prepare(
            "SELECT s.id, s.title, s.updated_at FROM sessions s
             WHERE instr(lower(s.title), ?1) > 0 ORDER BY s.updated_at DESC LIMIT 30",
        )?;
        let mut hits: Vec<SearchHit> = stmt
            .query_map(params![needle], |row| {
                Ok(SearchHit {
                    session_id: row.get(0)?,
                    session_title: row.get(1)?,
                    message_id: None,
                    role: "title".into(),
                    snippet: row.get::<_, String>(1)?,
                    created_at: row.get(2)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;

        let mut msg_stmt = conn.prepare(
            "SELECT m.session_id, s.title, m.id, m.role, m.content, m.created_at
             FROM messages m JOIN sessions s ON s.id = m.session_id
             WHERE m.role IN ('user','assistant') AND instr(lower(m.content), ?1) > 0
             ORDER BY m.created_at DESC LIMIT 40",
        )?;
        let rows = msg_stmt.query_map(params![needle], |row| {
            let content: String = row.get(4)?;
            Ok(SearchHit {
                session_id: row.get(0)?,
                session_title: row.get(1)?,
                message_id: Some(row.get(2)?),
                role: row.get(3)?,
                snippet: snippet(&content, &needle, 120),
                created_at: row.get(5)?,
            })
        })?;
        hits.extend(rows.collect::<rusqlite::Result<Vec<_>>>()?);
        Ok(hits)
    })
}

fn snippet(content: &str, needle: &str, radius: usize) -> String {
    let lower = content.to_lowercase();
    let Some(found) = lower.find(needle) else {
        return content.chars().take(radius).collect();
    };
    // Lowercasing can change byte/char counts for some Unicode letters, so map through
    // character ordinals instead of reusing a byte offset from `lower` on `content`.
    let chars: Vec<(usize, char)> = content.char_indices().collect();
    let max_chars = chars.len();
    let pos = (lower[..found].chars().count()).min(max_chars);
    let start = chars.get(pos.saturating_sub(radius)).map(|(i, _)| *i).unwrap_or(0);
    let end = chars
        .get(pos + radius * 2)
        .map(|(i, _)| *i)
        .unwrap_or(content.len());
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    out.push_str(&content[start..end]);
    if end < content.len() {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::messages;

    #[test]
    fn create_update_and_search() {
        let db = Db::memory().unwrap();
        let s = create(&db, "prof_1", "weft-7b").unwrap();
        assert_eq!(s.permission_mode, PermissionMode::Ask);

        let updated = update(
            &db,
            &s.id,
            &SessionPatch {
                title: Some("Fix the KV bug".into()),
                permission_mode: Some("auto_edit".into()),
                workspace_root: Some("/tmp/ws".into()),
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(updated.permission_mode, PermissionMode::AutoEdit);
        let thought = update(
            &db,
            &s.id,
            &SessionPatch { thinking_mode: Some("on".into()), ..Default::default() },
        )
        .unwrap()
        .unwrap();
        assert_eq!(thought.thinking_mode, "on");
        let ignored = update(
            &db,
            &s.id,
            &SessionPatch { thinking_mode: Some("bogus".into()), ..Default::default() },
        )
        .unwrap()
        .unwrap();
        assert_eq!(ignored.thinking_mode, "on");

        messages::insert(&db, &s.id, "turn_1", "user", "the kernel leaks a block", "", &[], "", "{}")
            .unwrap();
        let hits = search(&db, "kernel").unwrap();
        assert!(hits.iter().any(|h| h.snippet.contains("kernel")));
        let by_title = list(&db, Some("kv bug")).unwrap();
        assert_eq!(by_title.len(), 1);
        assert_eq!(by_title[0].message_count, 1);
        let by_body = list(&db, Some("leaks")).unwrap();
        assert_eq!(by_body.len(), 1);
    }

    #[test]
    fn deleting_a_session_cascades() {
        let db = Db::memory().unwrap();
        let s = create(&db, "", "").unwrap();
        messages::insert(&db, &s.id, "t", "user", "hi", "", &[], "", "{}").unwrap();
        delete(&db, &s.id).unwrap();
        let count: i64 = db
            .with(|c| c.query_row("SELECT COUNT(*) FROM messages", [], |r| r.get(0)))
            .unwrap();
        assert_eq!(count, 0);
    }
}
