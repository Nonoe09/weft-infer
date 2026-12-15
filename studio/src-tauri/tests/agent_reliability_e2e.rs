// Reliability regressions: cancellation during prep/compaction, tool loop breaker, clean
// auto-title and moving the workspace listing into the internal system reference.

mod common;

use std::time::{Duration, Instant};

use common::*;
use serde_json::json;
use weft_studio_lib::db::{messages, sessions};
use weft_studio_lib::models::PermissionMode;

#[tokio::test]
async fn cancel_during_hung_tokenize_exits_fast_and_emits_turn_end() {
    let _net = net_slot().await;
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "seed\n")], 8192).await;
    h.engine.hang_tokenize_once();
    h.engine.push(text_script("pong"));
    let started = Instant::now();
    let events = h.run_and_abort("slow prep", Duration::from_millis(150)).await;
    let elapsed = started.elapsed();
    assert_eq!(Harness::status(&events), "cancelled");
    assert_eq!(Harness::count_type(&events, "turn_end", "agent:event"), 1);
    assert!(elapsed < Duration::from_millis(500), "cancel during prep took {elapsed:?}");
    let next = h.run("after prep cancel", Auto::Approve).await;
    assert_eq!(Harness::status(&next), "done");
}

#[tokio::test]
async fn cancel_during_hung_compaction_exits_fast_and_emits_turn_end() {
    let _net = net_slot().await;
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "seed\n")], 1024).await;
    let line = format!("historical detail {}", "word ".repeat(180));
    for index in 0..8 {
        h.insert_message("user", &format!("old q{index}: {line}"));
        h.insert_message("assistant", &format!("old a{index}: {line}"));
    }
    h.engine.push(hang_headers_script());
    h.engine.push(text_script("summary"));
    let started = Instant::now();
    let events = h.run_and_abort("new task", Duration::from_millis(150)).await;
    let elapsed = started.elapsed();
    assert_eq!(Harness::status(&events), "cancelled");
    assert_eq!(Harness::count_type(&events, "turn_end", "agent:event"), 1);
    assert!(elapsed < Duration::from_millis(500), "cancel during compaction took {elapsed:?}");
    assert!(h.engine.request_count() >= 1, "compaction request was not reached");
}

#[tokio::test]
async fn repeated_identical_tool_calls_trip_the_breaker() {
    let _net = net_slot().await;
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "seed\n")], 8192).await;
    let args = json!({"path": "README.md"});
    for id in ["c1", "c2", "c3"] {
        h.engine.push(tool_script(id, "read_file", args.clone()));
    }
    h.engine.push(text_script("Loop breaker summary."));
    let events = h.run("read it repeatedly", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    let tools = Harness::tools(&events);
    assert_eq!(tools.len(), 3, "{tools:?}");
    assert_eq!(tools[2]["decision"], "breaker");
    assert_eq!(tools[2]["status"], "error");
    let last = h.engine.last_request().unwrap();
    let system = last["messages"][0]["content"].as_str().unwrap_or("");
    assert!(system.contains("Tool loop breaker tripped"), "{system}");
    let tools_field = last["tools"].as_array().cloned().unwrap_or_default();
    assert!(tools_field.is_empty(), "breaker must stop offering tools: {tools_field:?}");
}

#[tokio::test]
async fn three_consecutive_tool_errors_trip_the_breaker() {
    let _net = net_slot().await;
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "seed\n")], 8192).await;
    for (index, id) in ["e1", "e2", "e3"].iter().enumerate() {
        h.engine.push(tool_script(
            id,
            "read_file",
            json!({"path": format!("missing-{index}.txt")}),
        ));
    }
    h.engine.push(text_script("Error breaker summary."));
    let events = h.run("hit errors", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    let tools = Harness::tools(&events);
    assert_eq!(tools.len(), 3, "{tools:?}");
    assert!(tools.iter().all(|tool| tool["status"] == "error"), "{tools:?}");
    let last = h.engine.last_request().unwrap();
    let system = last["messages"][0]["content"].as_str().unwrap_or("");
    assert!(system.contains("Tool loop breaker tripped"), "{system}");
}

#[tokio::test]
async fn first_turn_titles_the_session_and_listing_is_internal_only() {
    let _net = net_slot().await;
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "seed\n")], 8192).await;
    h.engine.push(text_script("ok"));
    let events = h.run("# **Hello**\nworld", Auto::Approve).await;
    assert_eq!(Harness::status(&events), "done");
    let session = sessions::get(&h.db, &h.session_id).unwrap().unwrap();
    assert_eq!(session.title, "Hello world");
    let request = h.engine.last_request().unwrap();
    let messages = request["messages"].as_array().cloned().unwrap_or_default();
    let system = messages[0]["content"].as_str().unwrap_or("");
    assert!(system.contains("Internal workspace reference"));
    assert!(system.contains("README.md"));
    let last_user = messages
        .iter()
        .rev()
        .find(|m| m["role"] == "user")
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    assert!(!last_user.contains("Internal workspace reference"), "{last_user}");
    assert!(!last_user.contains("README.md"), "listing leaked into user turn: {last_user}");
    let rows = messages::list(&h.db, &h.session_id).unwrap();
    assert!(rows.iter().any(|m| m.role == "user" && m.content == "# **Hello**\nworld"));
}
