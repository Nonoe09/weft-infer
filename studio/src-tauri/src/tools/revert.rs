// Turn reversion with two safety gates: the snapshot must belong to the workspace the
// session is bound to *now*, and the on-disk content must still match the hash recorded
// after the write. Only an explicit `force` overrides the hash gate; a workspace mismatch
// is never overridable.

use std::collections::BTreeMap;
use std::fs;

use crate::db::{snapshots, Db};
use crate::models::RevertReport;
use crate::sandbox::Workspace;
use crate::util::{atomic_write, sha256_hex};

pub fn revert_turn(
    db: &Db,
    workspace: &Workspace,
    session_id: &str,
    turn_id: &str,
    force: bool,
) -> Result<RevertReport, String> {
    let rows = snapshots::for_turn(db, session_id, turn_id)
        .map_err(|e| format!("snapshot lookup failed: {e}"))?;
    let mut report = RevertReport::default();
    if rows.is_empty() {
        return Ok(report);
    }
    if rows.iter().all(|row| row.reverted_at.is_some()) {
        report.already_reverted = true;
        return Ok(report);
    }

    let root = workspace.root().to_string_lossy().to_string();
    let mut mismatch = false;
    for row in &rows {
        if row.workspace_root.is_empty() || !same_root(&row.workspace_root, &root) {
            report
                .conflicts
                .push(format!("{}: recorded in a different workspace", row.rel_path));
            mismatch = true;
        }
    }
    if mismatch {
        // Safety first: never write a snapshot into a workspace it did not come from.
        return Ok(report);
    }

    // Preflight the *final* snapshot of each path: its post_hash is the state a revert
    // is allowed to consume.
    let mut last: BTreeMap<&str, &snapshots::Snapshot> = BTreeMap::new();
    for row in &rows {
        last.insert(row.rel_path.as_str(), row);
    }
    for (rel, snap) in &last {
        let path = match workspace.resolve(rel) {
            Ok(path) => path,
            Err(e) => {
                report.failed.push(format!("{rel}: {e}"));
                continue;
            }
        };
        let current = if path.exists() {
            match fs::read(&path) {
                Ok(bytes) => bytes,
                Err(e) => {
                    report.failed.push(format!("{rel}: {e}"));
                    continue;
                }
            }
        } else {
            Vec::new()
        };
        if snap.post_hash.is_empty() || sha256_hex(&current) != snap.post_hash {
            report.conflicts.push(format!("{rel}: modified since this turn"));
        }
    }
    if !report.failed.is_empty() {
        return Ok(report);
    }
    if !report.conflicts.is_empty() && !force {
        return Ok(report);
    }

    for snap in rows.iter().rev() {
        let path = match workspace.resolve(&snap.rel_path) {
            Ok(path) => path,
            Err(e) => {
                report.failed.push(format!("{}: {e}", snap.rel_path));
                continue;
            }
        };
        if snap.existed {
            let content = snap.prev_content.clone().unwrap_or_default();
            match atomic_write(&path, content.as_bytes()) {
                Ok(()) => {
                    if !report.restored.contains(&snap.rel_path) {
                        report.restored.push(snap.rel_path.clone());
                    }
                }
                Err(e) => report.failed.push(format!("{}: {e}", snap.rel_path)),
            }
        } else if path.exists() {
            match fs::remove_file(&path) {
                Ok(()) => {
                    if !report.deleted.contains(&snap.rel_path) {
                        report.deleted.push(snap.rel_path.clone());
                    }
                }
                Err(e) => report.failed.push(format!("{}: {e}", snap.rel_path)),
            }
        }
    }
    if report.failed.is_empty() {
        snapshots::mark_reverted(db, session_id, turn_id)
            .map_err(|e| format!("could not mark the turn reverted: {e}"))?;
    }
    Ok(report)
}

#[cfg(windows)]
fn same_root(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

#[cfg(not(windows))]
fn same_root(a: &str, b: &str) -> bool {
    a == b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::sessions;
    use crate::models::PermissionMode;
    use crate::sandbox::Workspace;
    use crate::tools::ToolCtx;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    fn workspace(tag: &str) -> (std::path::PathBuf, Workspace) {
        let dir = std::env::temp_dir().join(format!("weft-revert-{tag}-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&dir).unwrap();
        let ws = Workspace::open(&dir).unwrap();
        (dir, ws)
    }

    fn record(db: &Db, session: &str, rel: &str, root: &str, existed: bool, prev: Option<&str>, current: &str) {
        snapshots::record(
            db,
            session,
            "t1",
            rel,
            root,
            existed,
            prev,
            &sha256_hex(current.as_bytes()),
        )
        .unwrap();
    }

    #[test]
    fn restores_files_and_marks_the_turn() {
        let (dir, ws) = workspace("restore");
        let db = Db::memory().unwrap();
        let session = sessions::create(&db, "", "").unwrap();
        fs::write(dir.join("a.txt"), "new\n").unwrap();
        record(&db, &session.id, "a.txt", &ws.root().to_string_lossy(), true, Some("old\n"), "new\n");
        let report = revert_turn(&db, &ws, &session.id, "t1", false).unwrap();
        assert!(report.conflicts.is_empty());
        assert_eq!(report.restored, vec!["a.txt"]);
        assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "old\n");
        let states = snapshots::turn_states(&db, &session.id).unwrap();
        assert!(states[0].reverted);

        let again = revert_turn(&db, &ws, &session.id, "t1", false).unwrap();
        assert!(again.already_reverted);
        assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "old\n");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn deletes_files_created_during_the_turn() {
        let (dir, ws) = workspace("created");
        let db = Db::memory().unwrap();
        let session = sessions::create(&db, "", "").unwrap();
        fs::write(dir.join("new.txt"), "fresh\n").unwrap();
        record(&db, &session.id, "new.txt", &ws.root().to_string_lossy(), false, None, "fresh\n");
        let report = revert_turn(&db, &ws, &session.id, "t1", false).unwrap();
        assert_eq!(report.deleted, vec!["new.txt"]);
        assert!(!dir.join("new.txt").exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn refuses_a_snapshot_from_another_workspace_even_with_force() {
        let (dir, ws) = workspace("mismatch");
        let db = Db::memory().unwrap();
        let session = sessions::create(&db, "", "").unwrap();
        fs::write(dir.join("a.txt"), "new\n").unwrap();
        record(&db, &session.id, "a.txt", "/some/other/workspace", true, Some("old\n"), "new\n");
        let report = revert_turn(&db, &ws, &session.id, "t1", true).unwrap();
        assert!(!report.conflicts.is_empty());
        assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "new\n");
        assert!(report.restored.is_empty());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn hash_drift_requires_force() {
        let (dir, ws) = workspace("drift");
        let db = Db::memory().unwrap();
        let session = sessions::create(&db, "", "").unwrap();
        fs::write(dir.join("a.txt"), "edited-externally\n").unwrap();
        record(&db, &session.id, "a.txt", &ws.root().to_string_lossy(), true, Some("old\n"), "agent-wrote\n");

        let blocked = revert_turn(&db, &ws, &session.id, "t1", false).unwrap();
        assert_eq!(blocked.conflicts.len(), 1);
        assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "edited-externally\n");

        let forced = revert_turn(&db, &ws, &session.id, "t1", true).unwrap();
        assert_eq!(forced.restored, vec!["a.txt"]);
        assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "old\n");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn reverts_multiple_files() {
        let (dir, ws) = workspace("multi");
        let db = Db::memory().unwrap();
        let session = sessions::create(&db, "", "").unwrap();
        fs::write(dir.join("a.txt"), "a2\n").unwrap();
        fs::write(dir.join("b.txt"), "b2\n").unwrap();
        let root = ws.root().to_string_lossy().to_string();
        record(&db, &session.id, "a.txt", &root, true, Some("a1\n"), "a2\n");
        record(&db, &session.id, "b.txt", &root, true, Some("b1\n"), "b2\n");
        let report = revert_turn(&db, &ws, &session.id, "t1", false).unwrap();
        assert_eq!(report.restored.len(), 2);
        assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "a1\n");
        assert_eq!(fs::read_to_string(dir.join("b.txt")).unwrap(), "b1\n");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn edit_file_records_workspace_and_post_hash() {
        let (dir, ws) = workspace("hash");
        let db = Arc::new(Db::memory().unwrap());
        let session = sessions::create(&db, "", "").unwrap();
        fs::write(dir.join("code.txt"), "alpha\nbeta\n").unwrap();
        let ctx = ToolCtx {
            workspace: ws.clone(),
            mode: PermissionMode::AutoEdit,
            session_id: session.id.clone(),
            turn_id: "t1".into(),
            todos: Arc::new(Mutex::new(Vec::new())),
            db: db.clone(),
            abort: Arc::new(AtomicBool::new(false)),
        };
        crate::tools::edit::edit_file(
            &ctx,
            &serde_json::json!({"path":"code.txt","old_string":"beta","new_string":"gamma"}),
        )
        .unwrap();
        let rows = snapshots::for_turn(&db, &session.id, "t1").unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].workspace_root, ws.root().to_string_lossy());
        assert_eq!(rows[0].post_hash, sha256_hex(b"alpha\ngamma\n"));
        fs::remove_dir_all(&dir).ok();
    }
}
