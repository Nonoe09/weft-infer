// Service profiles: a 102 workstation, a laptop loopback server, anything speaking the
// OpenAI-compatible surface. Exactly one profile is active at a time.

use rusqlite::{params, OptionalExtension};

use super::{bool_of, Db};
use crate::models::{Profile, ProfileInput, ProfileKind};
use crate::util::{new_id, now_ms};

const COLUMNS: &str = "id,name,base_url,api_key,is_active,kind,default_model,created_at,updated_at";

fn map(row: &rusqlite::Row<'_>) -> rusqlite::Result<Profile> {
    Ok(Profile {
        id: row.get(0)?,
        name: row.get(1)?,
        base_url: row.get(2)?,
        api_key: row.get(3)?,
        is_active: bool_of(row.get::<_, i64>(4)?),
        kind: ProfileKind::parse(&row.get::<_, String>(5)?),
        default_model: row.get(6)?,
        created_at: row.get(7)?,
        updated_at: row.get(8)?,
    })
}

pub fn list(db: &Db) -> rusqlite::Result<Vec<Profile>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(
            &format!("SELECT {COLUMNS} FROM profiles ORDER BY is_active DESC, updated_at DESC"),
        )?;
        let rows = stmt.query_map([], map)?;
        rows.collect()
    })
}

pub fn get(db: &Db, id: &str) -> rusqlite::Result<Option<Profile>> {
    db.with(|conn| {
        conn.query_row(
            &format!("SELECT {COLUMNS} FROM profiles WHERE id = ?1"),
            params![id],
            map,
        )
        .optional()
    })
}

pub fn active(db: &Db) -> rusqlite::Result<Option<Profile>> {
    db.with(|conn| {
        conn.query_row(
            &format!("SELECT {COLUMNS} FROM profiles WHERE is_active = 1 LIMIT 1"),
            [],
            map,
        )
        .optional()
    })
}

pub fn upsert(db: &Db, input: &ProfileInput) -> rusqlite::Result<Profile> {
    let now = now_ms();
    let base = normalize_base(&input.base_url);
    db.with(|conn| {
        let existing = match &input.id {
            Some(id) => conn
                .query_row(
                    "SELECT api_key, base_url FROM profiles WHERE id = ?1",
                    params![id],
                    |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
                )
                .optional()?,
            None => None,
        };
        let (old_key, old_base) = existing.unwrap_or_default();
        // A key is scoped to a host. Rewriting base_url without supplying a new key must
        // clear the old one instead of sending it to the new server.
        let host_changed = !old_base.is_empty() && old_base != base;
        let provided = input.api_key.as_deref().map(str::trim).unwrap_or("");
        let key = if !provided.is_empty() {
            provided.to_string()
        } else if host_changed {
            String::new()
        } else {
            old_key
        };
        let id = input.id.clone().unwrap_or_else(|| new_id("prof"));
        let kind = input.kind.unwrap_or_default();
        let default_model = input.default_model.as_deref().unwrap_or("").trim().to_string();
        conn.execute(
            "INSERT INTO profiles (id,name,base_url,api_key,is_active,kind,default_model,created_at,updated_at)
             VALUES (?1,?2,?3,?4,0,?5,?6,?7,?7)
             ON CONFLICT(id) DO UPDATE SET
                name = excluded.name, base_url = excluded.base_url,
                api_key = excluded.api_key, kind = excluded.kind,
                default_model = excluded.default_model, updated_at = excluded.updated_at",
            params![id, input.name.trim(), base, key.trim(), kind.as_str(), default_model, now],
        )?;
        // The first profile becomes active so the console has something to talk to.
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM profiles WHERE is_active = 1", [], |r| r.get(0))?;
        if count == 0 {
            conn.execute("UPDATE profiles SET is_active = 1 WHERE id = ?1", params![id])?;
        }
        conn.query_row(
            &format!("SELECT {COLUMNS} FROM profiles WHERE id = ?1"),
            params![id],
            map,
        )
    })
}

pub fn activate(db: &Db, id: &str) -> rusqlite::Result<Profile> {
    db.with(|conn| {
        let tx = conn.unchecked_transaction()?;
        tx.execute("UPDATE profiles SET is_active = 0 WHERE is_active = 1", [])?;
        tx.execute(
            "UPDATE profiles SET is_active = 1, updated_at = ?2 WHERE id = ?1",
            params![id, now_ms()],
        )?;
        tx.commit()?;
        conn.query_row(
            &format!("SELECT {COLUMNS} FROM profiles WHERE id = ?1"),
            params![id],
            map,
        )
    })
}

pub fn delete(db: &Db, id: &str) -> rusqlite::Result<()> {
    db.with(|conn| {
        let was_active: i64 = conn
            .query_row("SELECT is_active FROM profiles WHERE id = ?1", params![id], |r| r.get(0))
            .unwrap_or(0);
        conn.execute("DELETE FROM profiles WHERE id = ?1", params![id])?;
        if was_active != 0 {
            // Never leave the app without an active target.
            conn.execute(
                "UPDATE profiles SET is_active = 1 WHERE id = (SELECT id FROM profiles ORDER BY updated_at DESC LIMIT 1)",
                [],
            )?;
        }
        Ok(())
    })
}

pub fn seed_default(db: &Db) -> rusqlite::Result<()> {
    let count: i64 = db.with(|c| c.query_row("SELECT COUNT(*) FROM profiles", [], |r| r.get(0)))?;
    if count > 0 {
        return Ok(());
    }
    upsert(
        db,
        &ProfileInput {
            id: None,
            name: "Local weft".to_string(),
            base_url: "http://127.0.0.1:8080".to_string(),
            api_key: None,
            kind: None,
            default_model: None,
        },
    )?;
    Ok(())
}

pub fn normalize_base(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        "http://127.0.0.1:8080".to_string()
    } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(name: &str, url: &str) -> ProfileInput {
        ProfileInput {
            id: None,
            name: name.into(),
            base_url: url.into(),
            api_key: Some("sk-test".into()),
            kind: None,
            default_model: None,
        }
    }

    #[test]
    fn seeds_and_switches_profiles() {
        let db = Db::memory().unwrap();
        db.seed_default_profile().unwrap();
        db.seed_default_profile().unwrap();
        let all = list(&db).unwrap();
        assert_eq!(all.len(), 1, "seed must be idempotent");
        assert!(all[0].is_active);

        let second = upsert(&db, &input("remote", "http://server.example:8080/")).unwrap();
        assert_eq!(second.base_url, "http://server.example:8080");
        assert!(!second.is_active);

        let now = activate(&db, &second.id).unwrap();
        assert!(now.is_active);
        assert_eq!(list(&db).unwrap().iter().filter(|p| p.is_active).count(), 1);
    }

    #[test]
    fn blank_key_keeps_the_stored_secret_for_the_same_host() {
        let db = Db::memory().unwrap();
        let created = upsert(&db, &input("a", "http://x")).unwrap();
        let updated = upsert(
            &db,
            &ProfileInput {
                id: Some(created.id.clone()),
                name: "a2".into(),
                base_url: "http://x".into(),
                api_key: None,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(updated.api_key, "sk-test");
        assert_eq!(updated.name, "a2");
    }

    #[test]
    fn changing_the_host_drops_the_old_key() {
        let db = Db::memory().unwrap();
        let created = upsert(&db, &input("a", "http://x")).unwrap();
        let moved = upsert(
            &db,
            &ProfileInput {
                id: Some(created.id.clone()),
                name: "a".into(),
                base_url: "http://y".into(),
                api_key: None,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(moved.base_url, "http://y");
        assert_eq!(moved.api_key, "", "a key must never follow a host change");

        let with_new = upsert(
            &db,
            &ProfileInput {
                id: Some(created.id.clone()),
                name: "a".into(),
                base_url: "http://y".into(),
                api_key: Some("sk-new".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(with_new.api_key, "sk-new");
    }

    #[test]
    fn deleting_the_active_profile_promotes_another() {
        let db = Db::memory().unwrap();
        let a = upsert(&db, &input("a", "http://a")).unwrap();
        let b = upsert(&db, &input("b", "http://b")).unwrap();
        activate(&db, &b.id).unwrap();
        delete(&db, &b.id).unwrap();
        let active = active(&db).unwrap().expect("an active profile remains");
        assert_eq!(active.id, a.id);
    }
}
