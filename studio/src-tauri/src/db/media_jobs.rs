// `media_jobs` storage. The row is the single source of truth for a generation: the
// adapter updates it, the UI reads it, and a restart can still show what ran and where the
// bytes landed.

use rusqlite::{params, OptionalExtension};

use super::Db;
use crate::media::models::{JobStatus, MediaJob, MediaKind};

const COLUMNS: &str = "id,session_id,turn_id,provider_id,kind,prompt,params_json,status,progress,\
output_rel_path,output_mime,error,created_at,updated_at";

fn map(row: &rusqlite::Row<'_>) -> rusqlite::Result<MediaJob> {
    Ok(MediaJob {
        id: row.get(0)?,
        session_id: row.get(1)?,
        turn_id: row.get(2)?,
        provider_id: row.get(3)?,
        kind: MediaKind::parse(&row.get::<_, String>(4)?).unwrap_or(MediaKind::Image),
        prompt: row.get(5)?,
        params_json: row.get(6)?,
        status: JobStatus::parse(&row.get::<_, String>(7)?),
        progress: row.get::<_, i64>(8)?.clamp(0, 100) as u8,
        output_rel_path: row.get(9)?,
        output_mime: row.get(10)?,
        error: row.get(11)?,
        created_at: row.get(12)?,
        updated_at: row.get(13)?,
    })
}

pub fn insert(db: &Db, job: &MediaJob) -> rusqlite::Result<()> {
    db.with(|conn| {
        conn.execute(
            "INSERT INTO media_jobs
             (id,session_id,turn_id,provider_id,kind,prompt,params_json,status,progress,
              output_rel_path,output_mime,error,created_at,updated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
            params![
                job.id,
                job.session_id,
                job.turn_id,
                job.provider_id,
                job.kind.as_str(),
                job.prompt,
                job.params_json,
                job.status.as_str(),
                job.progress as i64,
                job.output_rel_path,
                job.output_mime,
                job.error,
                job.created_at,
                job.updated_at,
            ],
        )?;
        Ok(())
    })
}

/// Persist the mutable half of a job. Called on every state change and on throttled
/// progress ticks, so a killed app still leaves a truthful row behind.
pub fn update(db: &Db, job: &MediaJob) -> rusqlite::Result<()> {
    db.with(|conn| {
        conn.execute(
            "UPDATE media_jobs SET status=?2, progress=?3, output_rel_path=?4, output_mime=?5,
             error=?6, updated_at=?7 WHERE id=?1",
            params![
                job.id,
                job.status.as_str(),
                job.progress as i64,
                job.output_rel_path,
                job.output_mime,
                job.error,
                job.updated_at,
            ],
        )?;
        Ok(())
    })
}

pub fn get(db: &Db, id: &str) -> rusqlite::Result<Option<MediaJob>> {
    db.with(|conn| {
        conn.query_row(
            &format!("SELECT {COLUMNS} FROM media_jobs WHERE id = ?1"),
            params![id],
            map,
        )
        .optional()
    })
}

pub fn list(db: &Db, session_id: &str, limit: i64) -> rusqlite::Result<Vec<MediaJob>> {
    db.with(|conn| {
        let mut stmt = conn.prepare(&format!(
            "SELECT {COLUMNS} FROM media_jobs WHERE session_id = ?1
             ORDER BY created_at DESC LIMIT ?2"
        ))?;
        let rows = stmt.query_map(params![session_id, limit], map)?;
        rows.collect()
    })
}

/// An interrupted run (the app died mid-generation) can never finish, so a restart marks
/// it failed instead of leaving a spinner that will never resolve.
pub fn fail_interrupted(db: &Db) -> rusqlite::Result<usize> {
    let now = crate::util::now_ms();
    db.with(|conn| {
        conn.execute(
            "UPDATE media_jobs SET status = 'failed', error = 'interrupted by app exit',
             updated_at = ?1 WHERE status IN ('queued','running')",
            params![now],
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(db: &Db, status: JobStatus) -> MediaJob {
        let session = crate::db::sessions::create(db, "", "").unwrap();
        MediaJob {
            id: crate::util::new_id("mj"),
            session_id: session.id,
            turn_id: "t1".into(),
            provider_id: "mp_1".into(),
            kind: MediaKind::Image,
            prompt: "a lighthouse".into(),
            params_json: "{}".into(),
            status,
            progress: 0,
            output_rel_path: String::new(),
            output_mime: String::new(),
            error: String::new(),
            created_at: crate::util::now_ms(),
            updated_at: crate::util::now_ms(),
        }
    }

    #[test]
    fn a_job_survives_a_round_trip_and_reports_terminal_states() {
        let db = Db::memory().unwrap();
        let mut created = job(&db, JobStatus::Queued);
        insert(&db, &created).unwrap();
        created.status = JobStatus::Done;
        created.progress = 100;
        created.output_rel_path = "weft_media/1_x.png".into();
        created.output_mime = "image/png".into();
        update(&db, &created).unwrap();
        let loaded = get(&db, &created.id).unwrap().unwrap();
        assert_eq!(loaded.status, JobStatus::Done);
        assert_eq!(loaded.progress, 100);
        assert_eq!(loaded.output_rel_path, "weft_media/1_x.png");
        assert!(loaded.status.terminal());
    }

    #[test]
    fn interrupted_jobs_are_failed_on_the_next_boot() {
        let db = Db::memory().unwrap();
        let running = job(&db, JobStatus::Running);
        insert(&db, &running).unwrap();
        assert_eq!(fail_interrupted(&db).unwrap(), 1);
        assert_eq!(get(&db, &running.id).unwrap().unwrap().status, JobStatus::Failed);
    }

    #[test]
    fn list_is_scoped_to_its_session() {
        let db = Db::memory().unwrap();
        let one = job(&db, JobStatus::Done);
        insert(&db, &one).unwrap();
        assert_eq!(list(&db, &one.session_id, 20).unwrap().len(), 1);
        assert!(list(&db, "other", 20).unwrap().is_empty());
    }
}
