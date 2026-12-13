// End-to-end ReAct tests against a mock OpenAI-compatible SSE engine. These exercise the
// real permission gates, real files on disk, real snapshots and real revert.

mod common;

use std::time::Duration;

use common::{hang_script, reasoning_tool_script, text_script, tool_script, Auto, Harness};
use serde_json::json;
use weft_studio_lib::db::{audit, messages};
use weft_studio_lib::models::PermissionMode;
use weft_studio_lib::sandbox::Workspace;
use weft_studio_lib::tools::edit::revert_turn;

const BUGGY: &str = "fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n";
const FIXED: &str = "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n";

fn edit_args() -> serde_json::Value {
    json!({"path": "src/main.rs", "old_string": "    a - b", "new_string": "    a + b"})
}

#[tokio::test]
async fn plan_mode_refuses_mutations_and_hides_their_schemas() {
    let mut h = Harness::new(PermissionMode::Plan, &[("src/main.rs", BUGGY)], 8192).await;
    h.engine.push(tool_script("c1", "edit_file", edit_args()));
    h.engine.push(text_script("Plan mode is read-only; here is the patch I would apply."));

    let events = h.run("fix the sign bug", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    assert_eq!(h.read("src/main.rs"), BUGGY, "plan mode must never write");

    let tools = Harness::tools(&events);
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["status"], "rejected");
    assert_eq!(tools[0]["decision"], "plan");

    let request = h.engine.last_request().expect("model was called");
    let names: Vec<&str> = request["tools"]
        .as_array()
        .map(|list| list.iter().filter_map(|t| t["function"]["name"].as_str()).collect())
        .unwrap_or_default();
    assert!(names.contains(&"read_file"));
    assert!(!names.contains(&"edit_file"));
    assert!(!names.contains(&"write_file"));
    assert!(!names.contains(&"run_shell"));
}

#[tokio::test]
async fn ask_mode_approves_an_edit_and_audits_it() {
    let mut h = Harness::new(PermissionMode::Ask, &[("src/main.rs", BUGGY)], 8192).await;
    h.engine.push(tool_script("c1", "edit_file", edit_args()));
    h.engine.push(text_script("Fixed the operator, build is next."));

    let events = h.run("fix the sign bug", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    assert_eq!(Harness::count_type(&events, "approval", "agent:event"), 1);
    assert_eq!(h.read("src/main.rs"), FIXED);

    let tools = Harness::tools(&events);
    assert_eq!(tools[0]["decision"], "approved");
    assert_eq!(tools[0]["status"], "ok");
    assert!(tools[0]["diff"]["diff"].as_str().unwrap_or("").contains("+    a + b"));

    let audits = audit::list(&h.db, &h.session_id, 10).unwrap();
    assert!(audits
        .iter()
        .any(|a| a.tool_name == "edit_file" && a.decision == "approved"));
}

#[tokio::test]
async fn ask_mode_rejection_leaves_the_file_untouched() {
    let mut h = Harness::new(PermissionMode::Ask, &[("src/main.rs", BUGGY)], 8192).await;
    h.engine.push(tool_script("c1", "edit_file", edit_args()));
    h.engine.push(text_script("Understood, I will not change it."));

    let events = h.run("fix the sign bug", Auto::Reject).await;
    assert_eq!(Harness::status(&events), "done");
    assert_eq!(h.read("src/main.rs"), BUGGY);

    let tools = Harness::tools(&events);
    assert_eq!(tools[0]["decision"], "rejected");
    assert_eq!(tools[0]["status"], "rejected");

    let audits = audit::list(&h.db, &h.session_id, 10).unwrap();
    assert!(audits
        .iter()
        .any(|a| a.tool_name == "edit_file" && a.decision == "rejected"));
}

#[tokio::test]
async fn auto_edit_applies_without_asking_and_revert_restores_the_file() {
    let mut h = Harness::new(PermissionMode::AutoEdit, &[("src/main.rs", BUGGY)], 8192).await;
    h.engine.push(reasoning_tool_script("the sign is wrong", "c1", "edit_file", edit_args()));
    h.engine.push(text_script("Operator corrected."));

    let events = h.run("fix the sign bug", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    assert_eq!(Harness::count_type(&events, "approval", "agent:event"), 0);
    assert_eq!(h.read("src/main.rs"), FIXED);

    let turn = Harness::turn_id(&events);
    let workspace = Workspace::open(&h.dir).unwrap();
    let report = revert_turn(&h.db, &workspace, &h.session_id, &turn).unwrap();
    assert_eq!(report.restored, vec!["src/main.rs"]);
    assert!(report.failed.is_empty());
    assert_eq!(h.read("src/main.rs"), BUGGY, "revert restores the pre-turn content");
}

#[tokio::test]
async fn write_file_is_snapshotted_and_revert_deletes_a_new_file() {
    let mut h = Harness::new(PermissionMode::AutoEdit, &[("README.md", "seed\n")], 8192).await;
    h.engine.push(tool_script(
        "c1",
        "write_file",
        json!({"path": "docs/notes.md", "content": "# Notes\n"}),
    ));
    h.engine.push(text_script("Added notes."));

    let events = h.run("add notes", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    assert!(h.read("docs/notes.md").contains("# Notes"));

    let turn = Harness::turn_id(&events);
    let workspace = Workspace::open(&h.dir).unwrap();
    let report = revert_turn(&h.db, &workspace, &h.session_id, &turn).unwrap();
    assert_eq!(report.deleted, vec!["docs/notes.md"]);
    assert!(!h.dir.join("docs/notes.md").exists());
}

#[tokio::test]
async fn abort_stops_the_turn_cleanly() {
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "x\n")], 8192).await;
    h.engine.push(hang_script("working on it"));

    let events = h.run_and_abort("do a long task", Duration::from_millis(500)).await;
    assert_eq!(Harness::status(&events), "aborted");
    assert_eq!(Harness::count_type(&events, "turn_end", "agent:event"), 1);
    assert!(Harness::tools(&events).is_empty());
}

#[tokio::test]
async fn context_is_compacted_before_it_overflows() {
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "x\n")], 600).await;
    for index in 0..8 {
        h.insert_message("user", &format!("constraint {index}: {}", "must ".repeat(80)));
        h.insert_message("assistant", &"y".repeat(400));
    }
    h.engine.push(text_script("compacted and answered"));

    let events = h.run("continue the task", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    assert_eq!(Harness::count_type(&events, "compacted", "agent:event"), 1);

    let live = messages::live(&h.db, &h.session_id).unwrap();
    assert_eq!(live[0].role, "summary");
    assert!(live[0].content.contains("Compacted history"));
    assert!(live.len() < 17, "older turns collapse into the summary");
}

#[tokio::test]
async fn unknown_tools_are_refused_without_touching_disk() {
    let mut h = Harness::new(PermissionMode::AutoEdit, &[("src/main.rs", BUGGY)], 8192).await;
    h.engine.push(tool_script("c1", "delete_everything", json!({"path": "src/main.rs"})));
    h.engine.push(text_script("That tool does not exist."));

    let events = h.run("clean up", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    assert_eq!(h.read("src/main.rs"), BUGGY);
    let tools = Harness::tools(&events);
    assert_eq!(tools[0]["status"], "error");
    assert!(tools[0]["output"].as_str().unwrap_or("").contains("unknown tool"));
}
