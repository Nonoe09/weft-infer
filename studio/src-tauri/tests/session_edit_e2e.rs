// History editing primitives: truncate from a message (edit and resend) and delete one.

use weft_studio_lib::db::{messages, sessions, Db};

fn seeded() -> (Db, String, Vec<String>) {
    let db = Db::memory().unwrap();
    let session = sessions::create(&db, "", "s").unwrap();
    let mut ids = Vec::new();
    for (index, role) in ["user", "assistant", "user", "assistant"].iter().enumerate() {
        let row = messages::insert(
            &db,
            &session.id,
            &format!("t{index}"),
            role,
            &format!("message {index}"),
            "",
            &[],
            "",
            "{}",
        )
        .unwrap();
        ids.push(row.id);
    }
    (db, session.id, ids)
}

#[test]
fn truncate_from_removes_target_and_everything_after() {
    let (db, session_id, ids) = seeded();
    let removed = messages::truncate_from(&db, &session_id, &ids[1]).unwrap();
    assert_eq!(removed, 3);
    let left = messages::list(&db, &session_id).unwrap();
    assert_eq!(left.len(), 1);
    assert_eq!(left[0].id, ids[0]);
    assert_eq!(messages::truncate_from(&db, &session_id, "missing").unwrap(), 0);
}

#[test]
fn delete_one_removes_only_the_target_message() {
    let (db, session_id, ids) = seeded();
    assert_eq!(messages::delete_one(&db, &session_id, &ids[1]).unwrap(), 1);
    let left = messages::list(&db, &session_id).unwrap();
    assert_eq!(left.len(), 3);
    assert!(left.iter().all(|row| row.id != ids[1]));
    assert_eq!(messages::delete_one(&db, &session_id, &ids[1]).unwrap(), 0);
}

#[test]
fn compaction_split_never_drops_the_latest_user_turn() {
    use weft_studio_lib::context;
    use weft_studio_lib::models::Message;
    let mk = |role: &str, content: &str, seq: i64| Message {
        id: format!("m{seq}"), session_id: "s".into(), turn_id: "t".into(), seq,
        role: role.into(), content: content.into(), reasoning_content: String::new(),
        tool_calls: Vec::new(), tool_call_id: String::new(), stats_json: "{}".into(),
        attachments: Vec::new(), created_at: 0,
    };
    let mut messages = Vec::new();
    for index in 0..8 {
        messages.push(mk("user", &"old detail ".repeat(120), index * 2 + 1));
        messages.push(mk("assistant", &"old answer ".repeat(120), index * 2 + 2));
    }
    let latest_user = messages.len();
    messages.push(mk("user", &"current attached document ".repeat(400), 100));
    messages.push(mk("tool", "current tool result", 101));
    let split = context::compaction_split_budgeted(&messages, 1024);
    assert!(split <= latest_user, "split {split} must not compact the latest user turn at {latest_user}");
}
