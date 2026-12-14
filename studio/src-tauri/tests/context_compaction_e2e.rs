// Regression: Qwen3-style thinking model with a 16K window, sized history and a 17-page
// PDF must auto-compact via a non-thinking internal request without leaking reasoning or
// cutting the current turn's answer. Also verifies reasoning-only replies become errors.

mod common;

use serde_json::{json, Value};
use common::*;
use weft_studio_lib::context;
use weft_studio_lib::context_wire;
use weft_studio_lib::db::messages;
use weft_studio_lib::models::PermissionMode;

fn multipage_pdf(pages: &[String]) -> Vec<u8> {
    let n = pages.len();
    let mut objects = Vec::new();
    objects.push("<< /Type /Catalog /Pages 2 0 R >>".to_string());
    let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", 3 + i * 2)).collect();
    objects.push(format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" ")));
    let font_id = 3 + n * 2;
    for (i, text) in pages.iter().enumerate() {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {} 0 R >>",
            4 + i * 2
        ));
        let content = format!("BT /F1 10 Tf 72 720 Td ({text}) Tj ET\n");
        objects.push(format!(
            "<< /Length {} >>\nstream\n{content}endstream",
            content.len()
        ));
    }
    objects.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_string());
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

fn serialized(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

#[tokio::test]
async fn qwen3_thinking_auto_compaction_keeps_turn_and_window_intact() {
    let _net = net_slot().await;
    let context_len = 16_384usize;
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "seed\n")], context_len).await;
    h.update_session(weft_studio_lib::db::sessions::SessionPatch {
        thinking_mode: Some("on".into()),
        ..Default::default()
    });
    let old_line = "historical analysis detail ".repeat(120);
    for i in 0..9 {
        h.insert_message("user", &format!("earlier question {i}: {old_line}"));
        h.insert_message("assistant", &format!("earlier answer {i}: {old_line}"));
    }
    let pages: Vec<String> = (1..=17)
        .map(|i| {
            format!(
                "PAGE_{i:02} UNIQUE_PDF_MARKER_{i:02} CORE_FACT_42 {}",
                "detailed analysis paragraph ".repeat(140)
            )
        })
        .collect();
    let saved = h
        .store
        .save_file(&h.session_id, "paper17.pdf", &multipage_pdf(&pages))
        .expect("store 17 page PDF");
    assert_eq!(saved.pages, Some(17));
    // 1: internal compaction summary; 2: main thinking answer.
    h.engine.push(reasoning_script(
        "COMPACT_REASONING_SHOULD_NOT_LEAK",
        "COMPACTED_SUMMARY_MARKER preserved constraints and earlier findings.",
    ));
    h.engine.push(reasoning_script(
        "thinking about the 17 page paper",
        "FINAL ANSWER: 文档核心数据是 CORE_FACT_42，共 17 页，结论完整。",
    ));

    let events = h
        .run_with("分析总结这篇文档 CORE_FACT_42", Auto::Manual, vec![saved])
        .await;
    assert_eq!(Harness::status(&events), "done", "{events:?}");
    assert_eq!(Harness::count_type(&events, "compacted", "agent:event"), 1);

    let requests = h.engine.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 2, "expected compaction request + main request");
    let compact_req = &requests[0];
    assert_eq!(compact_req["enable_thinking"], json!(false));
    assert_eq!(compact_req["chat_template_kwargs"]["enable_thinking"], json!(false));
    assert!(
        !serialized(compact_req).contains("CORE_FACT_42"),
        "the current turn's PDF must not be compacted away"
    );
    assert!(
        !events.iter().any(|(_, payload)| {
            payload["type"] == "delta"
                && payload["text"].as_str().unwrap_or("").contains("COMPACT_REASONING_SHOULD_NOT_LEAK")
        }),
        "internal compaction reasoning leaked into the live turn"
    );
    assert!(
        !events.iter().any(|(_, payload)| {
            payload["type"] == "delta"
                && payload["text"].as_str().unwrap_or("").contains("COMPACTED_SUMMARY_MARKER")
        }),
        "internal compaction summary leaked as a delta"
    );

    let main_req = requests.last().unwrap();
    let main_text = serialized(main_req);
    assert!(main_text.contains("COMPACTED_SUMMARY_MARKER"), "summary missing from main wire");
    assert!(main_text.contains("PAGE_01 UNIQUE_PDF_MARKER_01"));
    assert!(main_text.contains("PAGE_17 UNIQUE_PDF_MARKER_17"));
    assert!(!main_text.contains("COMPACT_REASONING_SHOULD_NOT_LEAK"));
    let wire = main_req["messages"].as_array().cloned().unwrap_or_default();
    let tools = main_req["tools"].as_array().cloned().unwrap_or_default();
    let prompt_tokens = context_wire::wire_tokens(&wire) + context_wire::tools_tokens(&tools);
    let max_tokens = main_req["max_tokens"].as_u64().unwrap_or(0) as usize;
    assert!(
        prompt_tokens <= context::input_budget(context_len),
        "prompt {prompt_tokens} exceeds fitted input budget"
    );
    assert!(
        prompt_tokens + max_tokens <= context_len,
        "prompt {prompt_tokens} + max_tokens {max_tokens} exceeds {context_len}"
    );
    let docs = main_req["messages"]
        .as_array()
        .map(|list| list.iter().any(|m| {
            m["content"].as_str().is_some_and(|s| s.contains("document truncated"))
        }))
        .unwrap_or(false);
    assert!(docs, "a huge 17-page PDF should be proportionally trimmed after compaction");

    let rows = messages::list(&h.db, &h.session_id).unwrap();
    let last = rows.iter().rev().find(|m| m.role == "assistant").expect("assistant answer");
    assert!(last.content.contains("FINAL ANSWER"), "{}", last.content);
    assert!(last.content.contains("CORE_FACT_42"));
    assert!(last.reasoning_content.contains("thinking about the 17 page paper"));
    assert!(!last.content.trim().is_empty());
}

#[tokio::test]
async fn reasoning_only_reply_is_an_explicit_error_not_an_empty_bubble() {
    let _net = net_slot().await;
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "x\n")], 8192).await;
    let mut script = Script { frames: Vec::new(), hang: false, hang_headers: false };
    script.frames.push(
        json!({"choices":[{"delta":{"reasoning_content":"long thinking"},"finish_reason":null}]})
            .to_string(),
    );
    script.frames.push(
        json!({"choices":[{"delta":{},"finish_reason":"length"}]}).to_string(),
    );
    h.engine.push(script);
    let events = h.run("answer this", Auto::Manual).await;
    let end = events
        .iter()
        .rev()
        .find(|(_, p)| p["type"] == "turn_end")
        .map(|(_, p)| p.clone())
        .unwrap();
    assert_eq!(end["status"], "error", "{end}");
    assert!(end["error"].as_str().unwrap_or("").contains("output budget"), "{end}");
    assert!(Harness::tools(&events).is_empty());
    let rows = messages::list(&h.db, &h.session_id).unwrap();
    let assistant = rows.iter().rev().find(|m| m.role == "assistant").unwrap();
    assert!(assistant.content.starts_with("[agent stopped]"));
    assert!(!assistant.content.trim().is_empty());
}
