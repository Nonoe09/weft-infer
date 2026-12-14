// Multimodal wire contract: what actually goes over the socket when a chat has images.
//
// The mock engine records the real JSON body, so these assertions pin the protocol rather
// than an internal struct: a text-only message must keep a plain string `content`, and an
// image message must become the standard `[{type:text}, {type:image_url}]` array.

mod common;

use std::sync::Arc;

use serde_json::json;

use common::*;
use weft_studio_lib::attachments::Store;
use weft_studio_lib::llm::{self, ChatRequest};

fn tiny_png() -> Vec<u8> {
    png_bytes(6, 6)
}

#[tokio::test]
async fn a_text_only_turn_keeps_the_plain_string_content() {
    let _net = net_slot().await;
    let mut harness = Harness::chat("mock-7b").await;
    harness.engine.push(text_script("hello"));
    harness.run("just text, no pictures", Auto::Manual).await;

    let request = harness.engine.last_request().expect("a chat request");
    let user = request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "user")
        .expect("a user message");
    assert!(user["content"].is_string(), "plain text must stay a string: {user}");
    assert_eq!(user["content"], "just text, no pictures");
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn an_image_turn_becomes_the_openai_multimodal_array() {
    let _net = net_slot().await;
    let mut harness = Harness::chat("mock-7b").await;
    let store: Arc<Store> = harness.store.clone();
    let saved = store
        .save_bytes(&harness.session_id, "screenshot.png", &tiny_png())
        .expect("store the upload");
    assert_eq!(saved.mime, "image/png");

    harness.engine.push(text_script("I can see it."));
    harness.run_with("what is in this picture?", Auto::Manual, vec![saved.clone()]).await;

    let request = harness.engine.last_request().expect("a chat request");
    let user = request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "user" && m["content"].is_array())
        .expect("a multimodal user message");
    let parts = user["content"].as_array().unwrap();
    assert_eq!(parts.len(), 2, "{user}");
    assert_eq!(parts[0]["type"], "text");
    assert_eq!(parts[0]["text"], "what is in this picture?");
    assert_eq!(parts[1]["type"], "image_url");
    let url = parts[1]["image_url"]["url"].as_str().unwrap();
    assert!(url.starts_with("data:image/png;base64,"), "{url}");
    assert!(url.len() > 40, "the payload carries the bytes");

    // The persisted row keeps the metadata, not the base64.
    let rows = weft_studio_lib::db::messages::list(&harness.db, &harness.session_id).unwrap();
    let user_row = rows.iter().find(|m| m.role == "user").unwrap();
    assert_eq!(user_row.attachments.len(), 1);
    assert_eq!(user_row.attachments[0].rel_path, saved.rel_path);
    assert!(!user_row.attachments[0].rel_path.contains("base64"));
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn a_text_only_backend_gets_a_readable_explanation() {
    let _net = net_slot().await;
    // A gateway that serves a text-only template: it rejects the image part with 400.
    let mock = MediaMock::start(Arc::new(|_path, _body| {
        Reply::json_status(400, json!({"error": {"message": "content must be a string"}}))
    }))
    .await;
    let request = ChatRequest {
        base_url: &mock.base_url,
        api_key: "sk-mock",
        model: "qwen2.5-7b-instruct",
        messages: &[json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}}
            ]
        })],
        tools: &[],
        temperature: 0.2,
        max_tokens: 256,
        abort: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        has_images: true,
    };
    let error = match llm::stream_chat(request, |_, _| {}).await {
        Ok(_) => panic!("a 400 must be an error"),
        Err(error) => error,
    };
    assert!(error.contains("text-only model"), "{error}");
    assert!(error.contains("Qwen2.5-VL"), "{error}");
    assert!(!error.contains("engine returned"), "the raw status is not the whole story");
}
