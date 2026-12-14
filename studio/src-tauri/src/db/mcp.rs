// MCP server configuration. Secrets (env / headers) never leave Rust: the view exposes the
// key names and a single `has_secrets` marker instead.

use std::collections::BTreeMap;

use rusqlite::{params, OptionalExtension};

use super::{bool_of, Db};
use crate::models::{McpServerInput, McpServerView};
use crate::util::{new_id, now_ms};

/// Internal row: includes the secret material the client needs.
#[derive(Clone, Debug)]
pub struct McpServer {
    pub id: String,
    pub name: String,
    pub transport: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub url: String,
    pub headers: BTreeMap<String, String>,
    pub enabled: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

fn parse_map(raw: &str) -> BTreeMap<String, String> {
    serde_json::from_str(raw).unwrap_or_default()
}

fn parse_args(raw: &str) -> Vec<String> {
    serde_json::from_str(raw).unwrap_or_default()
}

fn map(row: &rusqlite::Row<'_>) -> rusqlite::Result<McpServer> {
    Ok(McpServer {
        id: row.get(0)?,
        name: row.get(1)?,
        transport: row.get(2)?,
        command: row.get(3)?,
        args: parse_args(&row.get::<_, String>(4)?),
        env: parse_map(&row.get::<_, String>(5)?),
        url: row.get(6)?,
        headers: parse_map(&row.get::<_, String>(7)?),
        enabled: bool_of(row.get::<_, i64>(8)?),
        created_at: row.get(9)?,
        updated_at: row.get(10)?,
    })
}

const COLUMNS: &str = "id,name,transport,command,args_json,env_json,url,headers_json,enabled,created_at,updated_at";

impl From<McpServer> for McpServerView {
    fn from(server: McpServer) -> Self {
        let env_keys: Vec<String> = server.env.keys().cloned().collect();
        let header_keys: Vec<String> = server.headers.keys().cloned().collect();
        Self {
            id: server.id,
            name: server.name,
            transport: server.transport,
            command: server.command,
            args: server.args,
            url: server.url,
            has_secrets: !env_keys.is_empty() || !header_keys.is_empty(),
            env_keys,
            header_keys,
            enabled: server.enabled,
            created_at: server.created_at,
            updated_at: server.updated_at,
        }
    }
}

pub fn list(db: &Db) -> rusqlite::Result<Vec<McpServer>> {
    db.with(|conn| {
        let mut stmt =
            conn.prepare(&format!("SELECT {COLUMNS} FROM mcp_servers ORDER BY name COLLATE NOCASE"))?;
        let rows = stmt.query_map([], map)?;
        rows.collect()
    })
}

pub fn enabled(db: &Db) -> rusqlite::Result<Vec<McpServer>> {
    Ok(list(db)?.into_iter().filter(|server| server.enabled).collect())
}

pub fn get(db: &Db, id: &str) -> rusqlite::Result<Option<McpServer>> {
    db.with(|conn| {
        conn.query_row(
            &format!("SELECT {COLUMNS} FROM mcp_servers WHERE id = ?1"),
            params![id],
            map,
        )
        .optional()
    })
}

pub fn upsert(db: &Db, input: &McpServerInput) -> rusqlite::Result<McpServer> {
    let now = now_ms();
    let id = input.id.clone().unwrap_or_else(|| new_id("mcp"));
    let transport = match input.transport.trim() {
        "http" => "http",
        _ => "stdio",
    };
    db.with(|conn| {
        let existing = input
            .id
            .as_deref()
            .map(|value| {
                conn.query_row(
                    "SELECT env_json, headers_json, enabled FROM mcp_servers WHERE id = ?1",
                    params![value],
                    |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, i64>(2)?,
                        ))
                    },
                )
                .optional()
            })
            .transpose()?
            .flatten();
        // "Keep the stored secret" is the default: the dialog never echoes a value back.
        let env = match &input.env {
            Some(map) => serde_json::to_string(map).unwrap_or_else(|_| "{}".into()),
            None => existing
                .as_ref()
                .map(|(env, _, _)| env.clone())
                .unwrap_or_else(|| "{}".into()),
        };
        let headers = match &input.headers {
            Some(map) => serde_json::to_string(map).unwrap_or_else(|_| "{}".into()),
            None => existing
                .as_ref()
                .map(|(_, headers, _)| headers.clone())
                .unwrap_or_else(|| "{}".into()),
        };
        let enabled = input
            .enabled
            .map(|value| if value { 1 } else { 0 })
            .unwrap_or_else(|| existing.as_ref().map(|(_, _, on)| *on).unwrap_or(1));
        conn.execute(
            "INSERT INTO mcp_servers
               (id,name,transport,command,args_json,env_json,url,headers_json,enabled,created_at,updated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?10)
             ON CONFLICT(id) DO UPDATE SET
                name = excluded.name, transport = excluded.transport,
                command = excluded.command, args_json = excluded.args_json,
                env_json = excluded.env_json, url = excluded.url,
                headers_json = excluded.headers_json, enabled = excluded.enabled,
                updated_at = excluded.updated_at",
            params![
                id,
                input.name.trim(),
                transport,
                input.command.trim(),
                serde_json::to_string(&input.args).unwrap_or_else(|_| "[]".into()),
                env,
                input.url.trim(),
                headers,
                enabled,
                now
            ],
        )?;
        conn.query_row(
            &format!("SELECT {COLUMNS} FROM mcp_servers WHERE id = ?1"),
            params![id],
            map,
        )
    })
}

pub fn delete(db: &Db, id: &str) -> rusqlite::Result<()> {
    db.with(|conn| {
        conn.execute("DELETE FROM mcp_servers WHERE id = ?1", params![id])?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(name: &str) -> McpServerInput {
        McpServerInput {
            id: None,
            name: name.into(),
            transport: "stdio".into(),
            command: "python3".into(),
            args: vec!["server.py".into()],
            url: String::new(),
            env: Some(BTreeMap::from([("TOKEN".to_string(), "s3cret".to_string())])),
            headers: None,
            enabled: Some(true),
        }
    }

    #[test]
    fn secrets_are_stored_but_never_exposed_by_the_view() {
        let db = Db::memory().unwrap();
        let saved = upsert(&db, &input("local")).unwrap();
        assert_eq!(saved.env.get("TOKEN").map(String::as_str), Some("s3cret"));
        let view = McpServerView::from(saved.clone());
        assert!(view.has_secrets);
        assert_eq!(view.env_keys, vec!["TOKEN".to_string()]);
        let json = serde_json::to_string(&view).unwrap();
        assert!(!json.contains("s3cret"), "the view leaked a secret: {json}");

        // A blank secret field keeps the stored value, exactly like profile keys.
        let kept = upsert(
            &db,
            &McpServerInput { id: Some(saved.id.clone()), ..input("local") },
        )
        .unwrap();
        assert_eq!(kept.env.get("TOKEN").map(String::as_str), Some("s3cret"));
        let cleared = upsert(
            &db,
            &McpServerInput {
                id: Some(saved.id.clone()),
                env: Some(BTreeMap::new()),
                ..input("local")
            },
        )
        .unwrap();
        assert!(cleared.env.is_empty(), "an explicit empty map clears the secret");
    }

    #[test]
    fn enabled_filter_and_delete() {
        let db = Db::memory().unwrap();
        let a = upsert(&db, &input("a")).unwrap();
        let b = upsert(&db, &McpServerInput { enabled: Some(false), ..input("b") }).unwrap();
        assert_eq!(list(&db).unwrap().len(), 2);
        assert_eq!(enabled(&db).unwrap().len(), 1);
        delete(&db, &a.id).unwrap();
        assert!(get(&db, &a.id).unwrap().is_none());
        assert_eq!(enabled(&db).unwrap().len(), 0);
        assert!(get(&db, &b.id).unwrap().is_some());
    }
}
