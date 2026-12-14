// Skills contract tests: two-level discovery/override, path safety, CRUD/toggle,
// workspace conventions, minimal index, explicit slash injection and load_skill tool.

mod common;

use std::fs;
use std::path::PathBuf;

use common::*;
use serde_json::json;
use weft_studio_lib::db::{audit, messages, settings, Db};
use weft_studio_lib::models::PermissionMode;
use weft_studio_lib::skills;

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("weft-skills-{name}-{}", uuid::Uuid::new_v4().simple()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_skill(root: &std::path::Path, name: &str, desc: &str, body: &str) {
    let dir = root.join(name);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("SKILL.md"),
        format!("---\nname: {name}\ndescription: {desc}\n---\n\n{body}\n"),
    )
    .unwrap();
}

#[test]
fn discovery_override_path_safety_and_crud_toggle() {
    let app = tmp("app");
    let ws = tmp("ws");
    let db = Db::memory().unwrap();
    let global = skills::global_root(&app);
    let wroot = ws.join(".weft").join("skills");
    write_skill(&global, "paper-brief", "Global brief", "GLOBAL_BODY_MARKER");
    write_skill(&wroot, "paper-brief", "Workspace brief", "WORKSPACE_BODY_MARKER");
    fs::write(global.join("solo.md"), "# Solo\nSingle file description\nSOLO_BODY").unwrap();
    let big = wroot.join("too-big");
    fs::create_dir_all(&big).unwrap();
    fs::write(big.join("SKILL.md"), format!("---\nname: too-big\ndescription: huge\n---\n{}", "x".repeat(70 * 1024))).unwrap();

    #[cfg(unix)]
    {
        let outside = tmp("outside");
        fs::write(outside.join("SKILL.md"), "---\nname: escape\ndescription: bad\n---\nEVIL").unwrap();
        fs::create_dir_all(wroot.join("escape")).unwrap();
        std::os::unix::fs::symlink(outside.join("SKILL.md"), wroot.join("escape/SKILL.md")).unwrap();
    }

    let ws_str = ws.to_string_lossy().to_string();
    let list = skills::list(&db, &app, &ws_str);
    let paper = list.iter().find(|s| s.name == "paper-brief").unwrap();
    assert_eq!(paper.scope, "workspace");
    assert_eq!(paper.description, "Workspace brief");
    assert!(list.iter().any(|s| s.name == "solo" && s.scope == "global"));
    assert!(!list.iter().any(|s| s.name == "too-big"));
    assert!(!list.iter().any(|s| s.name == "escape"));
    assert_eq!(skills::read(&db, &app, &ws_str, "paper-brief").unwrap().body.trim(), "WORKSPACE_BODY_MARKER");
    assert!(skills::read(&db, &app, &ws_str, "../evil").is_err());
    assert!(skills::read(&db, &app, &ws_str, "escape").is_err());

    skills::toggle(&db, &app, &ws_str, "paper-brief", false).unwrap();
    assert!(!skills::list(&db, &app, &ws_str).iter().find(|s| s.name == "paper-brief").unwrap().enabled);
    assert!(settings::get(&db, settings::DISABLED_SKILLS).contains("paper-brief"));
    assert!(skills::load_enabled(&db, &app, &ws_str, "paper-brief").is_err());
    skills::toggle(&db, &app, &ws_str, "paper-brief", true).unwrap();
    assert!(skills::load_enabled(&db, &app, &ws_str, "paper-brief").is_ok());

    assert!(skills::save(&db, &app, &ws_str, "workspace", "../bad", "x", "body", None).is_err());
    let saved = skills::save(&db, &app, &ws_str, "workspace", "new-skill", "New", "NEW_BODY", Some(true)).unwrap();
    assert_eq!(saved.scope, "workspace");
    assert!(skills::read(&db, &app, &ws_str, "new-skill").unwrap().body.contains("NEW_BODY"));
    skills::delete(&db, &app, &ws_str, "workspace", "new-skill").unwrap();
    assert!(skills::read(&db, &app, &ws_str, "new-skill").is_err());

    let _ = fs::remove_dir_all(&app);
    let _ = fs::remove_dir_all(&ws);
}

#[test]
fn prompt_index_is_minimal_capped_and_conventions_prefer_weft() {
    let app = tmp("app");
    let ws = tmp("ws");
    let db = Db::memory().unwrap();
    let global = skills::global_root(&app);
    for i in 1..=30 {
        let name = format!("s{i:02}");
        write_skill(&global, &name, &format!("Desc {i:02}"), &format!("BODY_MARKER_{i:02}"));
    }
    let long_weft = format!("WEFT_MARKER\n{}", "rule line\n".repeat(1500));
    fs::write(ws.join("WEFT.md"), long_weft).unwrap();
    fs::write(ws.join("AGENTS.md"), "AGENTS_MARKER").unwrap();
    let ws_str = ws.to_string_lossy().to_string();
    let prompt = skills::prompt_sections(&db, &app, &ws_str);
    assert!(prompt.contains("- s01: Desc 01"), "{prompt}");
    assert!(prompt.contains("- s24: Desc 24"));
    assert!(!prompt.contains("- s25: Desc 25"), "index caps at 24");
    assert!(!prompt.contains("BODY_MARKER_01"), "index never carries bodies");
    assert!(prompt.contains("workspace conventions (WEFT.md)"));
    assert!(prompt.contains("WEFT_MARKER"));
    assert!(!prompt.contains("AGENTS_MARKER"));
    assert!(prompt.contains("truncated to 8 KB"));

    let explicit = skills::explicit_skill_text(&db, &app, &ws_str, Some("s01"), &[]);
    assert!(explicit.contains("Active skill: s01"));
    assert!(explicit.contains("BODY_MARKER_01"));

    fs::remove_file(ws.join("WEFT.md")).unwrap();
    let fallback = skills::prompt_sections(&db, &app, &ws_str);
    assert!(fallback.contains("workspace conventions (AGENTS.md)"));
    assert!(fallback.contains("AGENTS_MARKER"));
    let _ = fs::remove_dir_all(&app);
    let _ = fs::remove_dir_all(&ws);
}

#[tokio::test]
async fn load_skill_works_in_pure_chat_plan_and_reports_missing_list() {
    let _net = net_slot().await;
    let mut harness = Harness::chat("mock-7b").await;
    let global = skills::global_root(harness.store.app_data());
    write_skill(&global, "brief", "Brief skill", "Always include [BRIEF-OK] in the reply.");
    harness.engine.push(tool_script("c1", "load_skill", json!({"name": "brief"})));
    harness.engine.push(text_script("Done."));
    let events = harness.run("load the brief skill", Auto::Manual).await;
    assert_eq!(Harness::status(&events), "done", "{events:?}");
    let tool = Harness::tools(&events).into_iter().find(|t| t["name"] == "load_skill").unwrap();
    assert_eq!(tool["status"], "ok");
    assert!(tool["output"].as_str().unwrap().contains("[BRIEF-OK]"));
    assert!(tool["output"].as_str().unwrap().contains("[source: global]"));
    let sys = harness.engine.requests.lock().unwrap()[0]["messages"][0]["content"].as_str().unwrap().to_string();
    assert!(sys.contains("brief: Brief skill"), "{sys}");
    assert!(!sys.contains("[BRIEF-OK]"), "system index must not include the body");
    let logs = audit::list(&harness.db, &harness.session_id, 20).unwrap();
    assert!(logs.iter().any(|row| row.tool_name == "load_skill"));

    harness.engine.push(tool_script("c2", "load_skill", json!({"name": "missing"})));
    harness.engine.push(text_script("Done."));
    let miss = harness.run("load missing", Auto::Manual).await;
    let miss_tool = Harness::tools(&miss).into_iter().find(|t| t["name"] == "load_skill").unwrap();
    let out = miss_tool["output"].as_str().unwrap();
    assert!(out.contains("[skill error]") && out.contains("brief"), "{out}");
    let _ = fs::remove_dir_all(&harness.dir);

    let _net2 = net_slot().await;
    let mut plan = Harness::new(PermissionMode::Plan, &[("README.md", "hi")], 8192).await;
    let skill_dir = plan.dir.join(".weft/skills/plan-skill");
    fs::create_dir_all(&skill_dir).unwrap();
    fs::write(skill_dir.join("SKILL.md"), "---\nname: plan-skill\ndescription: Plan helper\n---\nPLAN_BODY").unwrap();
    plan.engine.push(tool_script("c3", "load_skill", json!({"name": "plan-skill"})));
    plan.engine.push(text_script("Planned."));
    let plan_events = plan.run("load plan skill", Auto::Manual).await;
    assert_eq!(Harness::status(&plan_events), "done", "{plan_events:?}");
    let plan_tool = Harness::tools(&plan_events).into_iter().find(|t| t["name"] == "load_skill").unwrap();
    assert_eq!(plan_tool["status"], "ok");
    assert!(plan_tool["output"].as_str().unwrap().contains("PLAN_BODY"));
    let _ = fs::remove_dir_all(&plan.dir);
}

#[tokio::test]
async fn slash_and_skill_names_inject_body_and_keep_clean_transcript() {
    let _net = net_slot().await;
    let mut harness = Harness::chat("mock-7b").await;
    let global = skills::global_root(harness.store.app_data());
    write_skill(&global, "paper-brief", "Brief papers", "Always include [BRIEF-OK].");
    harness.engine.push(text_script("[BRIEF-OK] summed"));
    let events = harness.run("/paper-brief summarize this paper", Auto::Manual).await;
    assert_eq!(Harness::status(&events), "done", "{events:?}");
    let request = harness.engine.last_request().unwrap();
    let sys = request["messages"][0]["content"].as_str().unwrap();
    assert!(!sys.contains("[BRIEF-OK]"), "system prompt must stay index-only: {sys}");
    assert!(sys.contains("paper-brief: Brief papers"), "{sys}");
    let messages_arr = request["messages"].as_array().unwrap();
    let last_user = messages_arr.iter().rev().find(|m| m["role"] == "user").unwrap();
    let wire_text = last_user["content"].as_str().unwrap();
    assert!(wire_text.contains("Active skill: paper-brief"), "{wire_text}");
    assert!(wire_text.contains("[BRIEF-OK]"), "{wire_text}");
    assert!(wire_text.contains("summarize this paper"), "{wire_text}");
    let rows = messages::list(&harness.db, &harness.session_id).unwrap();
    let stored = rows.iter().rev().find(|m| m.role == "user").unwrap();
    assert_eq!(stored.content, "summarize this paper");

    harness.engine.push(text_script("[BRIEF-OK] explicit"));
    let explicit = harness
        .run_with_skills("use via command", Auto::Manual, Vec::new(), vec!["paper-brief".into()])
        .await;
    assert_eq!(Harness::status(&explicit), "done", "{explicit:?}");
    let req2 = harness.engine.last_request().unwrap();
    let msgs2 = req2["messages"].as_array().unwrap();
    let user2 = msgs2.iter().rev().find(|m| m["role"] == "user").unwrap();
    assert!(user2["content"].as_str().unwrap().contains("[BRIEF-OK]"));
    assert!(!req2["messages"][0]["content"].as_str().unwrap().contains("[BRIEF-OK]"));
    let _ = fs::remove_dir_all(&harness.dir);
}
