// Context inspector contract: real bucket accounting, attachment truncation metadata and
// manual compaction token reduction with a non-thinking internal summary request.

mod common;

use std::sync::Arc;

use common::*;
use weft_studio_lib::agent::{Agent, AgentSink};
use weft_studio_lib::context_inspect;
use weft_studio_lib::db::{messages, profiles, sessions};
use weft_studio_lib::models::PermissionMode;

struct NullSink;
impl AgentSink for NullSink {
    fn emit(&self, _event: &str, _payload: serde_json::Value) {}
}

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
        objects.push(format!("<< /Length {} >>\nstream\n{content}endstream", content.len()));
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

#[tokio::test]
async fn context_inspect_reports_buckets_attachments_and_manual_compact() {
    let _net = net_slot().await;
    let h = Harness::new(PermissionMode::Ask, &[("README.md", "seed\n")], 8192).await;
    let session = sessions::get(&h.db, &h.session_id).unwrap().unwrap();
    let profile = profiles::get(&h.db, &session.profile_id).unwrap().unwrap();
    for i in 0..8 {
        h.insert_message("user", &format!("question {i}: {}", "detail ".repeat(120)));
        h.insert_message("assistant", &format!("answer {i}: {}", "detail ".repeat(120)));
    }
    let pages: Vec<String> = (1..=17)
        .map(|i| format!("ABSTRACT page {i} marker_{i:02} {} CONCLUSION end_{i:02}", "analysis ".repeat(120)))
        .collect();
    let saved = h
        .store
        .save_file(&h.session_id, "paper17.pdf", &multipage_pdf(&pages))
        .expect("store PDF");
    assert_eq!(saved.pages, Some(17));
    messages::insert_with(
        &h.db,
        &h.session_id,
        "turn_0",
        "user",
        "分析总结这篇论文",
        "",
        &[],
        "",
        "{}",
        &[saved],
    )
    .unwrap();
    let agent = Agent {
        db: h.db.clone(),
        runtime: h.runtime.clone(),
        approvals: h.approvals.clone(),
        sink: Arc::new(NullSink),
        mcp: h.mcp.clone(),
        store: h.store.clone(),
        media: h.jobs.clone(),
    };
    let before = context_inspect::inspect_with_agent(&agent, &session, &profile, h.context_length)
        .await
        .expect("inspect");
    assert_eq!(before.context_limit, 8192);
    assert_eq!(before.reserve_output_tokens, 2048);
    assert_eq!(before.auto_compact_threshold_pct, 75.0);
    assert!(before.exact, "Weft profile with a loaded engine must report exact counts");
    assert!(before.system_tokens > 0);
    assert!(before.tools_tokens > 0);
    assert!(before.attachments_tokens > 0);
    assert!(before.history_tokens > 0);
    assert_eq!(
        before.total_tokens,
        before.system_tokens + before.tools_tokens + before.attachments_tokens + before.history_tokens
    );
    assert_eq!(before.attachments.len(), 1);
    let pdf = &before.attachments[0];
    assert_eq!(pdf.name, "paper17.pdf");
    assert_eq!(pdf.kind, "document");
    assert!(pdf.truncated, "large PDF should be trimmed to fit the wire");
    assert!(pdf.included_chars < pdf.total_chars);
    assert!(pdf.tokens > 0);
    assert!(pdf.total_tokens >= pdf.tokens, "full document token count is tracked");
    assert_eq!(before.compacted_count, 0);

    h.engine.push(text_script("SUMMARY_MARKER: earlier questions summarized."));
    let compacted =
        context_inspect::compact_for_session(&agent, &session, &profile, h.context_length)
            .await
            .expect("manual compact");
    assert!(compacted);
    let req = h.engine.last_request().expect("compaction request");
    assert_eq!(req["enable_thinking"], serde_json::json!(false));
    assert_eq!(req["chat_template_kwargs"]["enable_thinking"], serde_json::json!(false));
    let after = context_inspect::inspect_with_agent(&agent, &session, &profile, h.context_length)
        .await
        .expect("inspect after compact");
    assert_eq!(after.compacted_count, 1);
    assert!(
        after.history_tokens < before.history_tokens,
        "history {} >= {}",
        after.history_tokens,
        before.history_tokens
    );
    assert!(
        after.total_tokens <= weft_studio_lib::context::input_budget(h.context_length),
        "compacted prompt {} exceeds safe input budget",
        after.total_tokens
    );
    assert!(after.attachments.iter().any(|a| a.name == "paper17.pdf"));
    let live = messages::live(&h.db, &h.session_id).unwrap();
    assert_eq!(live[0].role, "summary");
    assert!(live[0].content.contains("SUMMARY_MARKER"));
}
