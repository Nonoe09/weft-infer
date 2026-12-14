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
        thinking_mode: "auto",
    };
    let error = match llm::stream_chat(request, |_, _| {}).await {
        Ok(_) => panic!("a 400 must be an error"),
        Err(error) => error,
    };
    assert!(error.contains("text-only model"), "{error}");
    assert!(error.contains("Qwen2.5-VL"), "{error}");
    assert!(!error.contains("engine returned"), "the raw status is not the whole story");
}

fn text_pdf(line: &str) -> Vec<u8> {
    let content = format!("BT /F1 16 Tf 72 720 Td ({line}) Tj ET\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_string(),
    ];
    let mut out = String::from("%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (index, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", index + 1));
    }
    let xref = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    for offset in &offsets {
        out.push_str(&format!("{offset:010} 00000 n \n"));
    }
    out.push_str(&format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
    ));
    out.into_bytes()
}

fn multipage_pdf(pages: &[String]) -> Vec<u8> {
    let n = pages.len();
    let mut objects = Vec::new();
    objects.push("<< /Type /Catalog /Pages 2 0 R >>".to_string());
    let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", 3 + i * 2)).collect();
    objects.push(format!(
        "<< /Type /Pages /Kids [{}] /Count {n} >>",
        kids.join(" ")
    ));
    let font_id = 3 + n * 2;
    for (i, text) in pages.iter().enumerate() {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {} 0 R >>",
            4 + i * 2
        ));
        let content = format!("BT /F1 12 Tf 72 720 Td ({text}) Tj ET\n");
        objects.push(format!(
            "<< /Length {} >>\nstream\n{content}endstream",
            content.len()
        ));
    }
    objects.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_string(),
    );
    let mut out = String::from("%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (index, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", index + 1));
    }
    let xref = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    for offset in &offsets {
        out.push_str(&format!("{offset:010} 00000 n \n"));
    }
    out.push_str(&format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
    ));
    out.into_bytes()
}

fn user_text(request: &serde_json::Value) -> String {
    let user = request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|m| m["role"] == "user")
        .unwrap();
    if let Some(text) = user["content"].as_str() {
        text.to_string()
    } else {
        user["content"][0]["text"].as_str().unwrap_or("").to_string()
    }
}

#[tokio::test]
async fn a_pdf_attachment_is_readable_in_pure_chat_without_a_workspace() {
    let _net = net_slot().await;
    let mut harness = Harness::chat("mock-7b").await;
    let session = weft_studio_lib::db::sessions::get(&harness.db, &harness.session_id)
        .unwrap()
        .unwrap();
    assert!(session.workspace_root.is_empty());
    let saved = harness
        .store
        .save_file(&harness.session_id, "paper.pdf", &text_pdf("core latency 12 ms"))
        .expect("store PDF");
    assert_eq!(saved.kind, "document");
    harness.engine.push(text_script("Latency is 12 ms."));
    harness.run_with("总结这篇文档的核心数据", Auto::Manual, vec![saved]).await;
    let request = harness.engine.last_request().expect("chat request");
    let text = user_text(&request);
    assert!(text.contains("[Attached document: paper.pdf"), "{text}");
    assert!(text.contains("core latency 12 ms"), "{text}");
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn image_and_pdf_can_be_sent_together() {
    let _net = net_slot().await;
    let mut harness = Harness::chat("mock-7b").await;
    let image = harness
        .store
        .save_bytes(&harness.session_id, "chart.png", &tiny_png())
        .unwrap();
    let pdf = harness
        .store
        .save_file(&harness.session_id, "notes.pdf", &text_pdf("chart note 77"))
        .unwrap();
    harness.engine.push(text_script("Both received."));
    harness.run_with("read both", Auto::Manual, vec![image, pdf]).await;
    let request = harness.engine.last_request().expect("chat request");
    let user = request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|m| m["role"] == "user")
        .unwrap();
    let parts = user["content"].as_array().expect("mixed content array");
    assert_eq!(parts[0]["type"], "text");
    assert!(parts[0]["text"].as_str().unwrap().contains("chart note 77"));
    assert_eq!(parts[1]["type"], "image_url");
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn long_history_with_17_page_pdf_keeps_document_and_followup_context() {
    let _net = net_slot().await;
    let mut harness = Harness::chat("mock-7b").await;
    for i in 0..20 {
        let long = "历史内容".repeat(80);
        harness.insert_message("user", &format!("历史消息 {i}：请提供文件路径。{long}"));
        harness.insert_message("assistant", "请提供文件路径和内容，我才能阅读。");
    }
    let pages: Vec<String> = (1..=17)
        .map(|i| format!("PAGE_{i:02} UNIQUE_PDF_MARKER_{i:02} {}", "detail ".repeat(12)))
        .collect();
    let saved = harness
        .store
        .save_file(&harness.session_id, "long-paper.pdf", &multipage_pdf(&pages))
        .expect("store multipage PDF");
    assert_eq!(saved.pages, Some(17));
    harness.engine.push(text_script("PDF summary."));
    let events = harness
        .run_with("阅读总结这篇文章", Auto::Manual, vec![saved])
        .await;
    assert_eq!(Harness::status(&events), "done", "{events:?}");
    let request = harness.engine.last_request().expect("chat request");
    let text = user_text(&request);
    assert!(text.contains("PAGE_01 UNIQUE_PDF_MARKER_01"), "{text}");
    assert!(text.contains("PAGE_17 UNIQUE_PDF_MARKER_17"), "{text}");
    assert!(text.contains("DO NOT ask the user for a file path"), "{text}");
    assert!(text.contains("阅读总结这篇文章"), "{text}");

    harness.engine.push(text_script("Follow-up answer."));
    let follow = harness.run("请继续总结核心方法", Auto::Manual).await;
    assert_eq!(Harness::status(&follow), "done", "{follow:?}");
    let request2 = harness.engine.last_request().expect("follow-up request");
    let text2 = user_text(&request2);
    assert!(text2.contains("请继续总结核心方法"), "{text2}");
    assert!(!text2.contains("UNIQUE_PDF_MARKER"), "follow-up should stay small");
    let wire2 = serde_json::to_string(&request2["messages"]).unwrap();
    assert!(wire2.contains("UNIQUE_PDF_MARKER_01"), "document context was lost");
    assert!(wire2.contains("UNIQUE_PDF_MARKER_17"), "document context was lost");
    // The whole prefix up to the first follow-up must stay byte-identical so the radix
    // cache can reuse the long document instead of recomputing it on every turn.
    let first_msgs = request["messages"].as_array().unwrap();
    let second_msgs = request2["messages"].as_array().unwrap();
    assert!(second_msgs.len() > first_msgs.len());
    for (i, msg) in first_msgs.iter().enumerate() {
        assert_eq!(
            serde_json::to_string(msg).unwrap(),
            serde_json::to_string(&second_msgs[i]).unwrap(),
            "message {i} changed between the PDF turn and the follow-up"
        );
    }
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn failed_turn_reports_error_and_persists_notice() {
    let _net = net_slot().await;
    let mut harness = Harness::chat("mock-7b").await;
    let session = weft_studio_lib::db::sessions::get(&harness.db, &harness.session_id)
        .unwrap()
        .unwrap();
    weft_studio_lib::db::profiles::delete(&harness.db, &session.profile_id).unwrap();
    let events = harness.run("hello", Auto::Manual).await;
    assert_eq!(Harness::status(&events), "error", "{events:?}");
    let end = events
        .iter()
        .rev()
        .find(|(_, payload)| payload["type"] == "turn_end")
        .unwrap();
    assert!(end.1["error"].as_str().unwrap_or("").contains("no active profile"));
    let rows = weft_studio_lib::db::messages::list(&harness.db, &harness.session_id).unwrap();
    let last = rows.last().expect("an assistant notice row");
    assert_eq!(last.role, "assistant");
    assert!(last.content.contains("[agent stopped]"), "{}", last.content);
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn model_context_prefers_effective_context_length_over_ceiling() {
    let _net = net_slot().await;
    let mock = MediaMock::start(Arc::new(|_path, _body| {
        Reply::json(json!({
            "object": "list",
            "data": [{
                "id": "qwen-vl",
                "context_length": 32768,
                "max_model_len": 128000,
                "max_seq_len": 32768
            }]
        }))
    }))
    .await;
    let (ids, ctx) = llm::models(&mock.base_url, "sk-mock").await.unwrap();
    assert_eq!(ids, vec!["qwen-vl".to_string()]);
    assert_eq!(ctx, 32768);
}

#[tokio::test]
async fn thinking_mode_is_forwarded_to_the_engine() {
    let _net = net_slot().await;
    let mut harness = Harness::chat("mock-7b").await;
    weft_studio_lib::db::sessions::update(
        &harness.db,
        &harness.session_id,
        &weft_studio_lib::db::sessions::SessionPatch {
            thinking_mode: Some("on".into()),
            ..Default::default()
        },
    )
    .unwrap();
    harness.engine.push(text_script("ok"));
    harness.run("think", Auto::Manual).await;
    let request = harness.engine.last_request().expect("chat request");
    assert_eq!(request["enable_thinking"], json!(true));
    assert_eq!(request["chat_template_kwargs"]["enable_thinking"], json!(true));
    let _ = std::fs::remove_dir_all(&harness.dir);
}
