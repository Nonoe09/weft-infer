// Regression tests for the 6E hotfix: 99%-full window with a 17-page PDF and a trail
// of orphan user messages must never panic or hit the TurnEmitGuard fallback.

mod common;

use common::{text_script, Auto, Harness};
use weft_studio_lib::db::{messages, sessions};
use weft_studio_lib::models::{PermissionMode, ToolCall};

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
        let content = format!("BT /F1 9 Tf 10 780 Td ({text}) Tj ET\n");
        objects.push(format!(
            "<< /Length {} >>\nstream\n{content}endstream",
            content.len()
        ));
    }
    objects.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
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

#[tokio::test]
async fn full_window_pdf_and_orphan_users_never_panic_or_hit_guard_fallback() {
    let _net = common::net_slot().await;
    let context_len = 16_384usize;
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "x\n")], context_len).await;
    h.update_session(sessions::SessionPatch {
        workspace_root: Some(String::new()),
        ..Default::default()
    });
    // Older normal turns, including a persisted tool call whose long UTF-8 arguments used
    // to make render_transcript -> truncate_middle slice past the string end.
    for i in 0..3 {
        h.insert_message("user", &format!("历史问题 {i}：请分析推理引擎的显存占用。"));
        h.insert_message("assistant", "历史回答：主要是权重、KV 缓存和临时缓冲区。");
    }
    let long_args = format!(
        "{{\"path\":\"notes.md\",\"content\":\"{}\"}}",
        "历史工具写入的中文内容".repeat(40)
    );
    messages::insert(
        &h.db,
        &h.session_id,
        "seed_tool",
        "assistant",
        "",
        "",
        &[ToolCall { id: "c_seed".into(), name: "write_file".into(), arguments: long_args }],
        "",
        "{}",
    )
    .unwrap();
    // A 17-page PDF (its full text alone is >=99% of the 16K window) attached to the
    // first of five consecutive orphan user messages with no assistant in between.
    let pages: Vec<String> = (1..=17)
        .map(|i| {
            format!(
                "PAGE_{i:02} UNIQUE_PDF_MARKER_{i:02} {}",
                "EXPERIMENT_RESULT_TABLE_LATENCY_THROUGHPUT_".repeat(90)
            )
        })
        .collect();
    let saved = h
        .store
        .save_file(&h.session_id, "long-paper.pdf", &multipage_pdf(&pages))
        .expect("store 17-page PDF");
    assert_eq!(saved.pages, Some(17));
    assert!(
        saved.chars.unwrap_or(0) / 4 >= (context_len * 99 / 100) as u64,
        "PDF must fill at least 99% of the 16K window"
    );
    messages::insert_with(
        &h.db,
        &h.session_id,
        "seed_pdf",
        "user",
        "请阅读这篇17页论文",
        "",
        &[],
        "",
        "{}",
        &[saved],
    )
    .unwrap();
    for i in 0..4 {
        h.insert_message("user", &format!("孤立追问 {i}：请继续解释第 {} 页。", i + 3));
    }
    let before = messages::list(&h.db, &h.session_id).unwrap();
    let tail_users: Vec<_> = before.iter().rev().take(5).collect();
    assert!(
        tail_users.iter().all(|m| m.role == "user"),
        "tail must be five consecutive orphan user messages"
    );
    h.engine.push(text_script("COMPACTED_SUMMARY preserved constraints."));
    h.engine.push(text_script("完整回复：已安全裁剪并总结论文。"));
    let events = h
        .run_with("请结合整篇论文继续总结核心结论", Auto::Manual, Vec::new())
        .await;
    let ends: Vec<_> = events
        .iter()
        .filter(|(_, p)| p["type"] == "turn_end")
        .map(|(_, p)| p.clone())
        .collect();
    assert_eq!(ends.len(), 1, "exactly one turn_end expected: {events:?}");
    let end = &ends[0];
    assert_eq!(end["status"], "done", "turn failed: {end}");
    let error = end["error"].as_str().unwrap_or("");
    assert!(
        error.is_empty()
            && !error.contains("turn aborted unexpectedly")
            && !error.contains("意外中断"),
        "TurnEmitGuard fallback triggered: {end}"
    );
    let main_req = h.engine.last_request().expect("main chat request");
    let max_tokens = main_req["max_tokens"].as_u64().unwrap_or(0) as usize;
    assert!(max_tokens >= 2_048, "max_tokens {max_tokens} below reserve");
    let wire_text = serde_json::to_string(&main_req["messages"]).unwrap();
    assert!(
        wire_text.contains("document truncated"),
        "the huge PDF must be trimmed to the safe budget"
    );
    let rows = messages::list(&h.db, &h.session_id).unwrap();
    let last = rows
        .iter()
        .rev()
        .find(|m| m.role == "assistant" && m.content.contains("完整回复"))
        .expect("complete reply persisted");
    let stats: serde_json::Value = serde_json::from_str(&last.stats_json).unwrap();
    let exact = stats["prompt_tokens_exact"].as_u64().unwrap_or(0) as usize;
    assert!(exact > 0, "exact prompt count missing: {stats}");
    assert!(
        exact * 100 <= context_len * 85,
        "exact prompt {exact} exceeds 85% of {context_len}"
    );
    let _ = std::fs::remove_dir_all(&h.dir);
}

#[tokio::test]
async fn retry_reuses_tail_orphan_user_without_inserting_another_bubble() {
    let _net = common::net_slot().await;
    let mut h = Harness::new(PermissionMode::Ask, &[], 8192).await;
    h.update_session(sessions::SessionPatch {
        workspace_root: Some(String::new()),
        ..Default::default()
    });
    h.insert_message("user", "第一问");
    h.insert_message("assistant", "第一答");
    h.insert_message("user", "请只回复：重试成功");
    let before = messages::list(&h.db, &h.session_id).unwrap();
    let users_before = before.iter().filter(|m| m.role == "user").count();
    assert_eq!(before.last().unwrap().role, "user");
    h.engine.push(text_script("重试成功"));
    let events = h.run_reuse_last().await;
    assert_eq!(Harness::status(&events), "done", "{events:?}");
    let after = messages::list(&h.db, &h.session_id).unwrap();
    assert_eq!(after.iter().filter(|m| m.role == "user").count(), users_before);
    assert_eq!(after.last().unwrap().role, "assistant");
    assert_eq!(after.last().unwrap().content, "重试成功");
    // A second retry replaces the previous assistant tail but still keeps one user row.
    h.engine.push(text_script("重试成功2"));
    let events2 = h.run_reuse_last().await;
    assert_eq!(Harness::status(&events2), "done", "{events2:?}");
    let rows = messages::list(&h.db, &h.session_id).unwrap();
    assert_eq!(rows.iter().filter(|m| m.role == "user").count(), users_before);
    assert_eq!(rows.len(), after.len());
    assert_eq!(rows.last().unwrap().content, "重试成功2");
    let _ = std::fs::remove_dir_all(&h.dir);
}
