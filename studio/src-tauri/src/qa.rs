// Env-gated diagnostics for the real-webview end-to-end run.
//
// Inert unless `WEFT_QA_SCRIPT` and `WEFT_QA_REPORT` are set when the app starts, so a
// normal launch behaves exactly like a shipping build. Profile keys are seeded here in
// Rust: the script never sees them, which is the same guarantee the product makes to users.

use std::path::PathBuf;
use std::time::Duration;

use serde_json::json;
use tauri::{AppHandle, Manager};

use crate::commands::AppState;
use crate::db::profiles;
use crate::media::MediaProviderInput;
use crate::models::ProfileInput;
use crate::util::new_id;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.trim().is_empty())
}

/// Seeds the QA profiles and the media providers, then injects the script into the live
/// webview once it has booted. The script drives the real UI and the real IPC bridge.
pub fn maybe_start(app: AppHandle) {
    let (Some(script_path), Some(_report)) = (env("WEFT_QA_SCRIPT"), env("WEFT_QA_REPORT")) else {
        return;
    };
    let state = app.state::<AppState>();
    if let (Some(base), Some(key)) = (env("WEFT_QA_BASE"), env("WEFT_QA_KEY")) {
        let id = seed_profile(&state, "102 视觉工作站", &base, &key);
        // The first turn must go to the mock, so the seeded profile is the active one.
        if !id.is_empty() {
            if let Err(e) = profiles::activate(&state.db, &id) {
                eprintln!("[qa] profile activation failed: {e}");
            }
        }
    }
    let text_profile = match (env("WEFT_QA_TEXT_BASE"), env("WEFT_QA_TEXT_KEY")) {
        (Some(base), Some(key)) => seed_profile(&state, "QA weft 102", &base, &key),
        _ => String::new(),
    };
    seed_media(&state);

    let delay = env("WEFT_QA_DELAY_MS")
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(3_000);
    let config = json!({
        "workspace": env("WEFT_QA_WORKSPACE").unwrap_or_default(),
        "png_b64": env("WEFT_QA_PNG_B64").unwrap_or_default(),
        "png2_b64": env("WEFT_QA_PNG2_B64").unwrap_or_default(),
        "pdf_b64": env("WEFT_QA_PDF_B64").unwrap_or_default(),
        "text_profile_id": text_profile,
        "mock_base": env("WEFT_QA_BASE").unwrap_or_default(),
    });
    let config = serde_json::to_string(&config).unwrap_or_else(|_| "{}".into());

    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_millis(delay)).await;
        // An explicit file wins (handy when iterating on the harness); otherwise the
        // embedded scenario runs.
        let script = std::fs::read_to_string(&script_path)
            .unwrap_or_else(|_| include_str!("qa_script.js").to_string());
        let script = script.replace("__CONFIG__", &config);
        let Some(window) = app.get_webview_window("main") else {
            eprintln!("[qa] no main window");
            return;
        };
        if let Err(e) = window.eval(&script) {
            eprintln!("[qa] eval failed: {e}");
        }
    });
}

fn seed_profile(state: &AppState, name: &str, base: &str, key: &str) -> String {
    let input = ProfileInput {
        id: None,
        name: format!("{name} {}", new_id("t").rsplit('_').next().unwrap_or("")),
        base_url: base.to_string(),
        api_key: Some(key.to_string()),
        kind: None,
        default_model: None,
    };
    match profiles::upsert(&state.db, &input) {
        Ok(profile) => profile.id,
        Err(e) => {
            eprintln!("[qa] profile seed failed: {e}");
            String::new()
        }
    }
}

/// Two providers, both pointing at the mock: an OpenAI Images endpoint for stills and a
/// ComfyUI graph for the MP4. Written through the shipped storage layer.
fn seed_media(state: &AppState) {
    if let Some(base) = env("WEFT_QA_IMAGE_BASE") {
        let input = MediaProviderInput {
            name: "QA openai images".into(),
            adapter: "openai_images".into(),
            base_url: Some(base),
            api_key: Some("sk-qa".into()),
            model: Some("gpt-image-1".into()),
            is_default_image: Some(true),
            enabled: Some(true),
            ..Default::default()
        };
        if let Err(e) = crate::db::media_providers::upsert(&state.db, &input) {
            eprintln!("[qa] image provider seed failed: {e}");
        }
    }
    if let Some(base) = env("WEFT_QA_VIDEO_BASE") {
        let input = MediaProviderInput {
            name: "QA comfy video".into(),
            adapter: "comfyui".into(),
            base_url: Some(base),
            capability: Some("both".into()),
            model: Some("sd_xl_base_1.0.safetensors".into()),
            workflow_json: Some(
                json!({
                    "10": {"class_type": "WanVideoSampler",
                           "inputs": {"prompt": "{{prompt}}", "width": "{{width}}",
                                      "height": "{{height}}", "frames": "{{frames}}"}},
                    "12": {"class_type": "VHS_VideoCombine",
                           "inputs": {"images": ["10", 0], "frame_rate": 16}}
                })
                .to_string(),
            ),
            is_default_video: Some(true),
            enabled: Some(true),
            ..Default::default()
        };
        if let Err(e) = crate::db::media_providers::upsert(&state.db, &input) {
            eprintln!("[qa] video provider seed failed: {e}");
        }
    }
}

/// Writes the QA report. The destination comes from the process environment, never from
/// the webview, and the command is a no-op when QA mode is off.
#[tauri::command]
pub fn qa_log(payload: serde_json::Value) -> Result<(), String> {
    let path = env("WEFT_QA_REPORT").ok_or_else(|| "QA logging is disabled".to_string())?;
    let body = serde_json::to_vec_pretty(&payload).map_err(|e| e.to_string())?;
    std::fs::write(PathBuf::from(&path), body).map_err(|e| format!("{path}: {e}"))
}

/// Seed a long transcript of older turns for the 5E long-session PDF scenario.
#[tauri::command]
pub fn qa_seed_history(
    state: tauri::State<'_, AppState>,
    session_id: String,
    turns: usize,
    prompt: Option<String>,
) -> Result<usize, String> {
    let text = prompt.unwrap_or_else(|| "历史消息：请提供文件路径。".into());
    let mut inserted = 0usize;
    for i in 0..turns.min(80) {
        crate::db::messages::insert(
            &state.db,
            &session_id,
            "qa_seed",
            "user",
            &format!("{text} (#{})", i + 1),
            "",
            &[],
            "",
            "{}",
        )
        .map_err(|e| e.to_string())?;
        crate::db::messages::insert(
            &state.db,
            &session_id,
            "qa_seed",
            "assistant",
            "请提供文件路径和内容，我才能阅读。",
            "",
            &[],
            "",
            "{}",
        )
        .map_err(|e| e.to_string())?;
        inserted += 2;
    }
    Ok(inserted)
}

/// Compares the inspector's exact total with a fresh direct `/v1/tokenize` call using
/// the exact same batch texts. Used by the real-webview checkpoint 6D acceptance run.
#[tauri::command]
pub async fn qa_tokenize_probe(
    app: AppHandle,
    state: tauri::State<'_, AppState>,
    session_id: String,
) -> Result<serde_json::Value, String> {
    let agent = crate::commands_agent::build_agent(&app, &state);
    let session = crate::db::sessions::get(&agent.db, &session_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("session {session_id} not found"))?;
    let profile = agent.profile_for(&session)?;
    let context_len = agent.context_window(&profile, &session.model).await;
    let (inspected, direct) =
        crate::context_inspect::probe_exact_totals(&agent, &session, &profile, context_len)
            .await?;
    Ok(json!({ "inspected_total": inspected, "direct_total": direct, "delta": (inspected as i64 - direct as i64).abs() }))
}

/// Reads a file inside the QA workspace so the harness can assert on real disk state.
/// Disabled unless QA mode is on, and confined to `WEFT_QA_WORKSPACE`.
#[tauri::command]
pub fn qa_read_file(path: String) -> Result<String, String> {
    let root = env("WEFT_QA_WORKSPACE").ok_or_else(|| "QA file reads are disabled".to_string())?;
    let root = crate::sandbox::strip_verbatim(
        &std::fs::canonicalize(&root).map_err(|e| format!("{root}: {e}"))?,
    );
    let target = crate::sandbox::strip_verbatim(
        &std::fs::canonicalize(root.join(&path)).map_err(|e| format!("{path}: {e}"))?,
    );
    if !target.starts_with(&root) {
        return Err(format!("{path} escapes the QA workspace"));
    }
    std::fs::read_to_string(&target).map_err(|e| format!("{path}: {e}"))
}

/// Creates a fresh file in the QA workspace and records a real turn snapshot so the
/// workspace popover's modified list and one-click revert can be exercised end to end.
#[tauri::command]
pub fn qa_seed_snapshot(
    state: tauri::State<'_, AppState>,
    session_id: String,
) -> Result<String, String> {
    let root = env("WEFT_QA_WORKSPACE").ok_or_else(|| "QA workspace is disabled".to_string())?;
    let workspace = crate::sandbox::Workspace::open(&root).map_err(|e| format!("workspace: {e}"))?;
    let rel = "qa_modified.md";
    let target = workspace.root().join(rel);
    let content = "# QA modification\n\nSeeded for the workspace popover revert check.\n";
    std::fs::write(&target, content).map_err(|e| e.to_string())?;
    let hash = crate::util::sha256_hex(content.as_bytes());
    let root_text = workspace.root().to_string_lossy().to_string();
    crate::db::snapshots::record(
        &state.db,
        &session_id,
        "qa_snap_turn",
        rel,
        &root_text,
        false,
        None,
        &hash,
    )
    .map_err(|e| e.to_string())?;
    Ok(rel.to_string())
}
