// The media tools inside the real ReAct loop: when they are advertised, what the approval
// dialog shows, where the bytes land and what the audit ledger records.

mod common;

use std::sync::Arc;

use serde_json::{json, Value};

use common::*;
use weft_studio_lib::db::{audit, media_providers, messages};
use weft_studio_lib::media::MediaProviderInput;
use weft_studio_lib::models::PermissionMode;

fn provider_input(name: &str, adapter: &str, base_url: &str, extra: &str) -> MediaProviderInput {
    MediaProviderInput {
        name: name.into(),
        adapter: adapter.into(),
        base_url: Some(base_url.into()),
        extra_json: Some(if extra.is_empty() { "{}".into() } else { extra.into() }),
        is_default_image: Some(true),
        ..Default::default()
    }
}

// ------------------------------------------------------------------ ReAct tools

async fn media_harness(mode: PermissionMode, base_url: &str, kind: &str) -> Harness {
    let harness = Harness::new(mode, &[("README.md", "# demo\n")], 8192).await;
    let mut input = provider_input("local-flux", "comfyui", base_url, "{}");
    input.capability = Some(if kind == "video" { "video" } else { "image" }.into());
    input.is_default_image = Some(kind != "video");
    input.is_default_video = Some(kind == "video");
    media_providers::upsert(&harness.db, &input).unwrap();
    harness
}

async fn comfy_mock(png: Vec<u8>) -> MediaMock {
    let state = counter();
    let state_for_route = state.clone();
    MediaMock::start(Arc::new(move |path, _body| {
        if path.starts_with("/prompt") {
            Reply::json(json!({"prompt_id": "r_1"}))
        } else if path.starts_with("/queue") {
            Reply::json(json!({"queue_running": [], "queue_pending": []}))
        } else if path.starts_with("/history/r_1") {
            if bump(&state_for_route, "history") < 2 {
                Reply::json(json!({}))
            } else {
                Reply::json(json!({"r_1": {"outputs": {"9": {"images": [
                    {"filename": "weft_0002.png", "subfolder": "", "type": "output"}
                ]}}}}))
            }
        } else if path.starts_with("/view") {
            Reply::bytes("image/png", png.clone())
        } else {
            Reply::json_status(404, json!({"error": "not found"}))
        }
    }))
    .await
}

#[tokio::test]
async fn plan_mode_never_advertises_a_media_tool() {
    let _net = net_slot().await;
    let mock = comfy_mock(png_bytes(8, 8)).await;
    let mut harness = media_harness(PermissionMode::Plan, &mock.base_url, "image").await;
    harness.engine.push(text_script("planning only"));
    let events = harness.run("draw me a lighthouse", Auto::Reject).await;

    let request = harness.engine.last_request().expect("a chat request");
    let tools = request["tools"].as_array().cloned().unwrap_or_default();
    let names: Vec<String> = tools
        .iter()
        .filter_map(|t| t["function"]["name"].as_str().map(str::to_string))
        .collect();
    assert!(!names.iter().any(|n| n == "generate_image"), "{names:?}");
    assert!(names.iter().any(|n| n == "read_file"), "read-only tools stay: {names:?}");
    assert_eq!(Harness::count_type(&events, "approval", "agent:event"), 0);
    assert_eq!(mock.count("/prompt"), 0, "nothing was submitted");
    assert!(!harness.dir.join("weft_media").exists());
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn ask_mode_approves_then_writes_the_artifact() {
    let _net = net_slot().await;
    let png = png_bytes(24, 16);
    let mock = comfy_mock(png.clone()).await;
    let mut harness = media_harness(PermissionMode::Ask, &mock.base_url, "image").await;
    harness.engine.push(tool_script(
        "call_img",
        "generate_image",
        json!({"prompt": "a paper boat on a pond", "width": 768, "height": 512}),
    ));
    harness.engine.push(text_script("Here is the picture."));
    let events = harness.run("draw a paper boat", Auto::Approve).await;

    assert_eq!(Harness::count_type(&events, "approval", "agent:event"), 1, "ask mode confirms");
    let tool = events
        .iter()
        .find(|(name, payload)| name == "agent:event" && payload["type"] == "tool")
        .map(|(_, payload)| payload["tool"].clone())
        .expect("a tool event");
    assert_eq!(tool["name"], "generate_image");
    assert_eq!(tool["status"], "ok", "{tool}");
    assert_eq!(tool["decision"], "approved");
    assert_eq!(tool["media"]["kind"], "image");
    assert_eq!(tool["media"]["mime"], "image/png");
    assert!(tool["output"].as_str().unwrap().contains("weft_media/"));

    let rel = tool["media"]["rel_path"].as_str().unwrap().to_string();
    let path = harness.dir.join(&rel);
    assert!(path.exists(), "{}", path.display());
    assert_eq!(std::fs::read(&path).unwrap(), png);

    // The artefact is attached to the assistant row, so a reload still renders it.
    let rows = messages::list(&harness.db, &harness.session_id).unwrap();
    let assistant = rows.iter().find(|m| m.role == "assistant" && !m.attachments.is_empty());
    let assistant = assistant.expect("the assistant message carries the attachment");
    assert_eq!(assistant.attachments[0].rel_path, rel);
    // The approval card named the provider, the size and the prompt.
    let approval = events
        .iter()
        .find(|(_, payload)| payload["type"] == "approval")
        .map(|(_, payload)| payload["request"].clone())
        .unwrap();
    assert!(approval["command"].as_str().unwrap().contains("comfyui"));
    assert!(approval["args_summary"].as_str().unwrap().contains("768x512"));
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn ask_mode_rejection_writes_nothing() {
    let _net = net_slot().await;
    let mock = comfy_mock(png_bytes(8, 8)).await;
    let mut harness = media_harness(PermissionMode::Ask, &mock.base_url, "image").await;
    harness.engine.push(tool_script(
        "call_img",
        "generate_image",
        json!({"prompt": "a paper boat"}),
    ));
    harness.engine.push(text_script("Understood."));
    let events = harness.run("draw a paper boat", Auto::Reject).await;

    let tool = events
        .iter()
        .find(|(_, payload)| payload["type"] == "tool")
        .map(|(_, payload)| payload["tool"].clone())
        .expect("a tool event");
    assert_eq!(tool["status"], "rejected");
    assert_eq!(tool["decision"], "rejected");
    assert_eq!(mock.count("/prompt"), 0);
    assert!(!harness.dir.join("weft_media").exists());
    let entries = audit::list(&harness.db, &harness.session_id, 20).unwrap();
    assert!(entries.iter().any(|e| e.tool_name == "generate_image" && e.decision == "rejected"));
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn auto_edit_generates_a_video_and_audits_it() {
    let _net = net_slot().await;
    let mp4 = mp4_bytes();
    let state = counter();
    let state_for_route = state.clone();
    let mp4_for_view = mp4.clone();
    let mock = MediaMock::start(Arc::new(move |path, _body| {
        if path.starts_with("/prompt") {
            Reply::json(json!({"prompt_id": "vid_1"}))
        } else if path.starts_with("/queue") {
            Reply::json(json!({"queue_running": [], "queue_pending": []}))
        } else if path.starts_with("/history/vid_1") {
            if bump(&state_for_route, "history") < 2 {
                Reply::json(json!({}))
            } else {
                Reply::json(json!({"vid_1": {"outputs": {"12": {"videos": [
                    {"filename": "weft_clip.mp4", "subfolder": "", "type": "output"}
                ]}}}}))
            }
        } else if path.starts_with("/view") {
            Reply::bytes("video/mp4", mp4_for_view.clone())
        } else {
            Reply::json_status(404, json!({"error": "not found"}))
        }
    }))
    .await;

    let mut input = provider_input("wan", "comfyui", &mock.base_url, "{}");
    input.capability = Some("both".into());
    input.workflow_json = Some(
        json!({"10": {"class_type": "WanVideoSampler", "inputs": {"prompt": "{{prompt}}"}}})
            .to_string(),
    );
    input.is_default_image = Some(false);
    input.is_default_video = Some(true);

    let mut harness = Harness::new(PermissionMode::AutoEdit, &[("README.md", "# demo\n")], 8192).await;
    media_providers::upsert(&harness.db, &input).unwrap();
    harness.engine.push(tool_script(
        "call_vid",
        "generate_video",
        json!({"prompt": "waves rolling in", "duration_sec": 3}),
    ));
    harness.engine.push(text_script("Rendered the clip."));
    let events = harness.run("make a 3 second clip of waves", Auto::Manual).await;

    assert_eq!(Harness::count_type(&events, "approval", "agent:event"), 0, "auto-edit does not ask");
    let tool = events
        .iter()
        .find(|(_, payload)| payload["type"] == "tool")
        .map(|(_, payload)| payload["tool"].clone())
        .expect("a tool event");
    assert_eq!(tool["status"], "ok", "{tool}");
    assert_eq!(tool["decision"], "auto");
    assert_eq!(tool["media"]["kind"], "video");
    assert_eq!(tool["media"]["mime"], "video/mp4");
    let rel = tool["media"]["rel_path"].as_str().unwrap();
    assert!(rel.starts_with("weft_media/"), "{rel}");
    assert!(harness.dir.join(rel).exists());

    let entries = audit::list(&harness.db, &harness.session_id, 20).unwrap();
    let audited = entries
        .iter()
        .find(|e| e.tool_name == "generate_video")
        .expect("auto-edit records the call");
    assert_eq!(audited.decision, "auto");
    assert!(audited.args_json.contains("waves rolling in"));

    let progress: Vec<Value> = events
        .iter()
        .filter(|(name, _)| name == "media:job_update")
        .map(|(_, payload)| payload.clone())
        .collect();
    assert!(!progress.is_empty(), "progress events reach the UI");
    assert!(progress.iter().any(|p| p["status"] == "running"));
    assert!(progress.iter().any(|p| p["status"] == "done"));
    let _ = std::fs::remove_dir_all(&harness.dir);
}
