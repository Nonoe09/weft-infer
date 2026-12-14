// `media_providers` storage. A provider is a standalone generation endpoint: it is not a
// chat profile, so a Weft engine without vision support can still drive FLUX on another
// machine. The API key is stored once, kept on edit, and never handed to the webview.

use rusqlite::{params, OptionalExtension};

use super::Db;
use crate::media::models::{Adapter, Capability, MediaKind, MediaProvider, MediaProviderInput};
use crate::util::{new_id, now_ms};

const COLUMNS: &str = "id,name,capability,adapter,base_url,api_key,model,workflow_json,binary_path,\
extra_json,enabled,is_default_image,is_default_video,created_at,updated_at";

fn map(row: &rusqlite::Row<'_>) -> rusqlite::Result<MediaProvider> {
    Ok(MediaProvider {
        id: row.get(0)?,
        name: row.get(1)?,
        capability: Capability::parse(&row.get::<_, String>(2)?),
        adapter: Adapter::parse(&row.get::<_, String>(3)?).unwrap_or(Adapter::OpenAiImages),
        base_url: row.get(4)?,
        api_key: row.get(5)?,
        model: row.get(6)?,
        workflow_json: row.get(7)?,
        binary_path: row.get(8)?,
        extra_json: row.get(9)?,
        enabled: row.get::<_, i64>(10)? != 0,
        is_default_image: row.get::<_, i64>(11)? != 0,
        is_default_video: row.get::<_, i64>(12)? != 0,
        created_at: row.get(13)?,
        updated_at: row.get(14)?,
    })
}

pub fn list(db: &Db) -> rusqlite::Result<Vec<MediaProvider>> {
    db.with(|conn| {
        let mut stmt =
            conn.prepare(&format!("SELECT {COLUMNS} FROM media_providers ORDER BY created_at ASC"))?;
        let rows = stmt.query_map([], map)?;
        rows.collect()
    })
}

pub fn get(db: &Db, id: &str) -> rusqlite::Result<Option<MediaProvider>> {
    db.with(|conn| {
        conn.query_row(
            &format!("SELECT {COLUMNS} FROM media_providers WHERE id = ?1"),
            params![id],
            map,
        )
        .optional()
    })
}

/// The enabled default for one kind, or `None`. Drives whether a media tool is advertised.
pub fn default_for(db: &Db, kind: MediaKind) -> rusqlite::Result<Option<MediaProvider>> {
    let column = match kind {
        MediaKind::Image => "is_default_image",
        MediaKind::Video => "is_default_video",
    };
    let found = db.with(|conn| {
        conn.query_row(
            &format!(
                "SELECT {COLUMNS} FROM media_providers WHERE enabled = 1 AND {column} = 1 \
                 ORDER BY updated_at DESC LIMIT 1"
            ),
            [],
            map,
        )
        .optional()
    })?;
    Ok(found.filter(|provider| {
        provider.enabled
            && provider.capability.serves(kind)
            && provider.adapter.default_capability().serves(kind)
    }))
}

pub fn upsert(db: &Db, input: &MediaProviderInput) -> Result<MediaProvider, String> {
    let name = input.name.trim();
    if name.is_empty() {
        return Err("provider name must not be empty".into());
    }
    let adapter =
        Adapter::parse(&input.adapter).ok_or_else(|| format!("unknown adapter `{}`", input.adapter))?;
    let capability = input
        .capability
        .as_deref()
        .map(Capability::parse)
        .unwrap_or_else(|| adapter.default_capability());

    let existing = match input.id.as_deref() {
        Some(id) => get(db, id).map_err(|e| e.to_string())?,
        None => None,
    };
    let now = now_ms();
    let provider = MediaProvider {
        id: existing
            .as_ref()
            .map(|p| p.id.clone())
            .unwrap_or_else(|| new_id("mp")),
        name: name.to_string(),
        capability,
        adapter,
        base_url: input
            .base_url
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .trim_end_matches('/')
            .to_string(),
        api_key: match input.api_key.as_deref() {
            Some(key) => key.trim().to_string(),
            None => existing.as_ref().map(|p| p.api_key.clone()).unwrap_or_default(),
        },
        model: input.model.clone().unwrap_or_else(|| default_model(adapter)),
        workflow_json: input
            .workflow_json
            .clone()
            .unwrap_or_else(|| existing.as_ref().map(|p| p.workflow_json.clone()).unwrap_or_default()),
        binary_path: input.binary_path.as_deref().map(str::trim).unwrap_or("").to_string(),
        extra_json: input.extra_json.clone().unwrap_or_else(|| "{}".to_string()),
        enabled: input.enabled.unwrap_or(true),
        is_default_image: input
            .is_default_image
            .unwrap_or_else(|| existing.as_ref().map(|p| p.is_default_image).unwrap_or(false)),
        is_default_video: input
            .is_default_video
            .unwrap_or_else(|| existing.as_ref().map(|p| p.is_default_video).unwrap_or(false)),
        created_at: existing.as_ref().map(|p| p.created_at).unwrap_or(now),
        updated_at: now,
    };

    db.with(|conn| {
        // A default is exclusive per capability: two defaults would make tool injection
        // depend on row order.
        if provider.is_default_image {
            conn.execute("UPDATE media_providers SET is_default_image = 0", [])?;
        }
        if provider.is_default_video {
            conn.execute("UPDATE media_providers SET is_default_video = 0", [])?;
        }
        conn.execute(
            "INSERT INTO media_providers
             (id,name,capability,adapter,base_url,api_key,model,workflow_json,binary_path,
              extra_json,enabled,is_default_image,is_default_video,created_at,updated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)
             ON CONFLICT(id) DO UPDATE SET
              name=?2, capability=?3, adapter=?4, base_url=?5, api_key=?6, model=?7,
              workflow_json=?8, binary_path=?9, extra_json=?10, enabled=?11,
              is_default_image=?12, is_default_video=?13, updated_at=?15",
            params![
                provider.id,
                provider.name,
                capability.as_str(),
                adapter.as_str(),
                provider.base_url,
                provider.api_key,
                provider.model,
                provider.workflow_json,
                provider.binary_path,
                provider.extra_json,
                provider.enabled as i64,
                provider.is_default_image as i64,
                provider.is_default_video as i64,
                provider.created_at,
                provider.updated_at,
            ],
        )?;
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    Ok(provider)
}

pub fn delete(db: &Db, id: &str) -> rusqlite::Result<()> {
    db.with(|conn| {
        conn.execute("DELETE FROM media_providers WHERE id = ?1", params![id])?;
        Ok(())
    })
}

fn default_model(adapter: Adapter) -> String {
    match adapter {
        Adapter::OpenAiImages => "gpt-image-1".to_string(),
        Adapter::ComfyUi => String::new(),
        Adapter::AsyncVideoHttp => String::new(),
        Adapter::LocalSdCli => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(name: &str) -> MediaProviderInput {
        MediaProviderInput {
            name: name.into(),
            adapter: "openai_images".into(),
            is_default_image: Some(true),
            ..Default::default()
        }
    }

    #[test]
    fn a_second_default_replaces_the_first() {
        let db = Db::memory().unwrap();
        upsert(&db, &input("one")).unwrap();
        upsert(&db, &input("two")).unwrap();
        let provider = default_for(&db, MediaKind::Image).unwrap().unwrap();
        assert_eq!(provider.name, "two");
        let defaults = list(&db).unwrap().into_iter().filter(|p| p.is_default_image).count();
        assert_eq!(defaults, 1);
    }

    #[test]
    fn an_empty_key_on_edit_keeps_the_stored_secret() {
        let db = Db::memory().unwrap();
        let mut create = input("flux");
        create.api_key = Some("sk-secret".into());
        let saved = upsert(&db, &create).unwrap();
        let mut edit = input("flux renamed");
        edit.id = Some(saved.id.clone());
        edit.api_key = None;
        let updated = upsert(&db, &edit).unwrap();
        assert_eq!(updated.api_key, "sk-secret");
        assert_eq!(updated.created_at, saved.created_at);
        assert_eq!(get(&db, &saved.id).unwrap().unwrap().name, "flux renamed");
    }

    #[test]
    fn a_video_default_is_not_returned_for_an_image_adapter() {
        let db = Db::memory().unwrap();
        let mut provider = input("images only");
        provider.adapter = "openai_images".into();
        provider.is_default_image = Some(false);
        provider.is_default_video = Some(true);
        upsert(&db, &provider).unwrap();
        assert!(default_for(&db, MediaKind::Video).unwrap().is_none());
        assert!(default_for(&db, MediaKind::Image).unwrap().is_none());
    }
}
