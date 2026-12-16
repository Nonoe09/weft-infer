// End-to-end ReAct tests against a mock OpenAI-compatible SSE engine. These exercise the
// real permission gates, real files on disk, real snapshots and real revert.

mod common;

use std::time::{Duration, Instant};

use common::{
    hang_script, reasoning_tool_script, text_script, tool_script, wait_until, Auto, Harness,
    CANCEL_BOUND,
};
use serde_json::json;
use weft_studio_lib::db::{audit, messages, sessions};
use weft_studio_lib::models::PermissionMode;
use weft_studio_lib::sandbox::Workspace;
use weft_studio_lib::tools::revert::revert_turn;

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
    let report = revert_turn(&h.db, &workspace, &h.session_id, &turn, false).unwrap();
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
    let report = revert_turn(&h.db, &workspace, &h.session_id, &turn, false).unwrap();
    assert_eq!(report.deleted, vec!["docs/notes.md"]);
    assert!(!h.dir.join("docs/notes.md").exists());
}

#[tokio::test]
async fn abort_stops_the_turn_cleanly() {
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "x\n")], 8192).await;
    h.engine.push(hang_script("working on it"));

    let events = h.run_and_abort_on_delta("do a long task", "working on it").await;
    assert_eq!(Harness::status(&events), "cancelled");
    assert_eq!(Harness::count_type(&events, "turn_end", "agent:event"), 1);
    assert!(Harness::tools(&events).is_empty());
    // The visible fragment already streamed must be persisted on cancel.
    let rows = messages::list(&h.db, &h.session_id).unwrap();
    assert!(rows.iter().any(|m| m.role == "assistant" && m.content.contains("working on it")));
}

#[tokio::test]
async fn length_truncation_appends_a_visible_bilingual_notice() {
    let mut h = Harness::chat("mock-7b").await;
    let script = common::Script {
        frames: vec![json!({"choices": [{"delta": {"content": "partial answer"}, "finish_reason": "length"}]}).to_string()],
        hang: false,
        hang_headers: false,
    };
    h.engine.push(script);
    let events = h.run("write a very long answer", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    let rows = messages::list(&h.db, &h.session_id).unwrap();
    let reply = rows.iter().rev().find(|m| m.role == "assistant").unwrap();
    assert!(reply.content.contains("partial answer"));
    assert!(reply.content.contains("Output truncated at max_tokens"));
    assert!(reply.content.contains("继续生成"));
    assert!(reply.stats_json.contains("\"finish_reason\":\"length\""));
}

#[tokio::test]
async fn cancel_interrupts_a_hung_prefill_within_500ms_and_next_turn_works() {
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "x\n")], 8192).await;
    h.engine.push(common::hang_headers_script());
    h.engine.push(text_script("pong"));
    // Cancel only after the mock engine has actually received the prefill request, and time
    // from the instant the abort signal is sent (not from request establishment).
    let engine = h.engine.clone();
    let runtime = h.runtime.clone();
    let session_id = h.session_id.clone();
    let abort_task = tokio::spawn(async move {
        if !wait_until(Duration::from_secs(15), || engine.request_count() > 0).await {
            return None;
        }
        let at = Instant::now();
        runtime.abort(&session_id);
        Some(at)
    });
    let events = h.run("slow prefill", Auto::Manual).await;
    let finished = Instant::now();
    let abort_at = abort_task.await.ok().flatten();
    assert!(abort_at.is_some(), "mock never received the prefill request");
    let elapsed = abort_at.map(|at| finished.saturating_duration_since(at)).unwrap_or_default();
    assert_eq!(Harness::status(&events), "cancelled");
    assert!(elapsed <= CANCEL_BOUND, "cancel took {elapsed:?}");
    let next = h.run("next question", Auto::Approve).await;
    assert_eq!(Harness::status(&next), "done");
}

#[tokio::test]
async fn context_is_compacted_before_it_overflows() {
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "x\n")], 600).await;
    for index in 0..8 {
        h.insert_message("user", &format!("constraint {index}: {}", "must ".repeat(80)));
        h.insert_message("assistant", &"y".repeat(400));
    }
    h.engine.push(text_script("Compacted history of this session.\n- constraint 0 kept"));
    h.engine.push(text_script("compacted and answered"));

    let events = h.run("continue the task", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    assert_eq!(Harness::count_type(&events, "compacted", "agent:event"), 1);
    // The internal summary request must be a non-thinking call and must not leak its
    // stream content into the user-visible turn deltas.
    let requests = h.engine.requests.lock().unwrap().clone();
    assert!(requests.len() >= 2, "expected compaction request + answer request");
    assert_eq!(requests[0]["enable_thinking"], json!(false));
    assert_eq!(requests[0]["chat_template_kwargs"]["enable_thinking"], json!(false));
    let leaked = events.iter().any(|(_, payload)| {
        payload["type"] == "delta"
            && payload["text"].as_str().unwrap_or("").contains("Compacted history")
    });
    assert!(!leaked, "internal summary delta leaked into the live turn");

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

#[tokio::test]
async fn session_params_are_passed_to_the_model() {
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "x\n")], 8192).await;
    h.update_session(sessions::SessionPatch {
        system_prompt: Some("SYSTEM-MARKER-PARAMS".into()),
        params_json: Some(r#"{"temperature":1.25,"max_tokens":321,"max_steps":4}"#.into()),
        ..Default::default()
    });
    h.engine.push(text_script("done"));

    let events = h.run("hello", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    let request = h.engine.last_request().expect("a model request was made");
    assert_eq!(request["temperature"], 1.25);
    assert_eq!(request["max_tokens"], 321);
    assert_eq!(request["model"], "mock-7b");
    let system = request["messages"][0]["content"].as_str().unwrap_or("");
    assert!(system.contains("SYSTEM-MARKER-PARAMS"), "system prompt leaked away: {system}");
    assert!(system.contains("context window: 8192"));
}

#[tokio::test]
async fn output_budget_shrinks_with_the_context_window() {
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "x\n")], 1024).await;
    h.update_session(sessions::SessionPatch {
        params_json: Some(r#"{"max_tokens":4096}"#.into()),
        ..Default::default()
    });
    h.engine.push(text_script("ok"));

    let long_prompt = "word ".repeat(700);
    let events = h.run(&long_prompt, Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    let request = h.engine.last_request().expect("a model request was made");
    let max_tokens = request["max_tokens"].as_u64().unwrap_or(0);
    assert!(max_tokens >= 64, "must keep a usable floor");
    assert!(
        max_tokens < 600,
        "a 1024-token window cannot afford a 4096-token reply (got {max_tokens})"
    );
}

// ---------------------------------------------------------------- pure chat (no folder)

#[tokio::test]
async fn pure_chat_sends_no_tools_and_persists_the_reply() {
    let mut h = Harness::chat("mock-7b").await;
    h.engine.push(text_script("pong"));

    let events = h.run("Reply with the single word: pong", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");

    // The transcript is the source of truth the UI reloads after `turn_end`.
    let msgs = messages::list(&h.db, &h.session_id).unwrap();
    let roles: Vec<&str> = msgs.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, vec!["user", "assistant"]);
    assert_eq!(msgs[1].content, "pong");

    // Pure chat must not advertise file or shell tools; only the read-only skill loader.
    let request = h.engine.last_request().expect("the model was called");
    let tools = request["tools"].as_array().cloned().unwrap_or_default();
    assert_eq!(tools.len(), 1, "pure chat offered extra tools: {tools:?}");
    assert_eq!(tools[0]["function"]["name"], "load_skill");
    let system = request["messages"][0]["content"].as_str().unwrap_or("");
    assert!(system.contains("pure chat"), "missing pure-chat system note: {system}");
}

#[tokio::test]
async fn empty_model_falls_back_to_the_loaded_model() {
    let mut h = Harness::chat("").await;
    h.engine.push(text_script("pong"));

    let events = h.run("hi", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");

    let stored = sessions::get(&h.db, &h.session_id).unwrap().unwrap();
    assert_eq!(stored.model, "mock-7b", "the resolved model must be persisted");
    let request = h.engine.last_request().expect("the model was called");
    assert_eq!(request["model"], "mock-7b");
}

#[tokio::test]
async fn a_tool_call_without_a_workspace_is_refused_not_executed() {
    let mut h = Harness::chat("mock-7b").await;
    h.engine.push(tool_script("c1", "read_file", json!({"path": "secret.txt"})));
    h.engine.push(text_script("I cannot read files without a workspace."));

    let events = h.run("read secret.txt", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");

    let tools = Harness::tools(&events);
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["status"], "error");
    assert_eq!(tools[0]["decision"], "no-workspace");

    // The refusal is a real tool message, so the model can recover instead of retrying.
    let msgs = messages::list(&h.db, &h.session_id).unwrap();
    assert!(msgs.iter().any(|m| m.role == "tool" && m.content.contains("no folder is bound")));
    assert!(!msgs.iter().any(|m| m.content.contains("secret.txt") && m.role == "assistant" && m.content.contains("contents")));
}
