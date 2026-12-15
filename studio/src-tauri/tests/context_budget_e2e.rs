// Hard output-budget regression: a 16K window with a >20K token 17-page PDF plus long
// history must stay below context_limit - min_output_reserve and keep max_tokens >= 2048.

mod common;

use common::*;
use weft_studio_lib::context;
use weft_studio_lib::context_wire;
use weft_studio_lib::db::{messages, sessions};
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
async fn twenty_k_pdf_in_16k_window_keeps_output_reserve() {
    let _net = net_slot().await;
    let context_len = 16_384usize;
    let reserve = context::min_output_reserve(context_len);
    assert_eq!(reserve, 2048);
    let mut h = Harness::new(PermissionMode::Ask, &[("README.md", "seed\n")], context_len).await;
    h.update_session(sessions::SessionPatch {
        thinking_mode: Some("off".into()),
        ..Default::default()
    });
    let old_line = "historical analysis detail ".repeat(120);
    for i in 0..8 {
        h.insert_message("user", &format!("earlier question {i}: {old_line}"));
        h.insert_message("assistant", &format!("earlier answer {i}: {old_line}"));
    }
    let pages: Vec<String> = (1..=17)
        .map(|i| {
            format!(
                "PAGE_{i:02} ABSTRACT CORE_FACT_42 {} CONCLUSION end_{i:02}",
                "detailed analysis paragraph ".repeat(160)
            )
        })
        .collect();
    let saved = h
        .store
        .save_file(&h.session_id, "paper17.pdf", &multipage_pdf(&pages))
        .expect("store 17 page PDF");
    assert_eq!(saved.pages, Some(17));
    h.engine.push(text_script("COMPACTED_SUMMARY preserved constraints."));
    h.engine.push(text_script(
        "FINAL ANSWER: 文档核心数据是 CORE_FACT_42，共 17 页，结论完整。",
    ));

    let events = h.run_with("分析总结这篇文档 CORE_FACT_42", Auto::Manual, vec![saved]).await;
    assert_eq!(Harness::status(&events), "done", "{events:?}");
    let requests = h.engine.requests.lock().unwrap().clone();
    let main_req = requests.last().expect("main request");
    let max_tokens = main_req["max_tokens"].as_u64().unwrap_or(0) as usize;
    assert!(max_tokens >= reserve, "max_tokens {max_tokens} below reserve {reserve}");
    let wire = main_req["messages"].as_array().cloned().unwrap_or_default();
    let tools = main_req["tools"].as_array().cloned().unwrap_or_default();
    let estimated = context_wire::wire_tokens(&wire) + context_wire::tools_tokens(&tools);
    assert!(
        estimated <= context_len - reserve,
        "estimated prompt {estimated} exceeds safe input budget"
    );
    let rows = messages::list(&h.db, &h.session_id).unwrap();
    let last = rows.iter().rev().find(|m| m.role == "assistant").expect("assistant row");
    let stats: serde_json::Value = serde_json::from_str(&last.stats_json).unwrap();
    let exact = stats
        .get("prompt_tokens_exact")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    assert!(
        exact > 0 && exact <= context_len - reserve,
        "exact prompt {exact} must stay below {}",
        context_len - reserve
    );
    assert!(last.content.contains("CORE_FACT_42"));
    assert!(
        serde_json::to_string(main_req).unwrap().contains("document truncated"),
        "the huge PDF must be proportionally trimmed"
    );
}
