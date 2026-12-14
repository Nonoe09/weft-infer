// Commands for attachments and media providers/jobs.
//
// The webview can upload an image, read it back as a data URL, and manage providers. It
// can never read an arbitrary path, and it never receives a provider API key: the view
// type reduces the secret to `has_key`.

use std::sync::Arc;
use std::time::Instant;

use tauri::State;

use crate::attachments::Attachment;
use crate::db::media_providers;
use crate::media::models::{
    MediaJob, MediaKind, MediaProviderInput, MediaProviderView, MediaRequest, MediaTestReport,
};
use super::commands::{err, AppState};
// ---------------------------------------------------------------- attachments

/// Save a pasted or picked image. `data_base64` wins when present; `path` is the fallback
/// for a native file dialog. The magic number decides, not the extension.
#[tauri::command]
pub fn attachment_save_image(
    state: State<'_, AppState>,
    session_id: String,
    data_base64: Option<String>,
    path: Option<String>,
    name: Option<String>,
) -> Result<Attachment, String> {
    let label = name.unwrap_or_else(|| "image".to_string());
    if let Some(data) = data_base64.filter(|value| !value.trim().is_empty()) {
        return state.store.save_base64(&session_id, &label, &data);
    }
    match path.filter(|value| !value.trim().is_empty()) {
        Some(path) => state.store.save_path(&session_id, &path),
        None => Err("no image data was provided".into()),
    }
}

/// Read an attachment (or a generated file inside the bound workspace) as a data URL.
/// Both roots are checked by the store; this command is not an fs API.
#[tauri::command]
pub fn attachment_save_file(
    state: State<'_, AppState>,
    session_id: String,
    data_base64: Option<String>,
    path: Option<String>,
    name: Option<String>,
) -> Result<Attachment, String> {
    let label = name.unwrap_or_else(|| "document".to_string());
    if let Some(data) = data_base64.filter(|value| !value.trim().is_empty()) {
        return state.store.save_file_base64(&session_id, &label, &data);
    }
    match path.filter(|value| !value.trim().is_empty()) {
        Some(path) => state.store.save_file_path(&session_id, &path),
        None => Err("no file data was provided".into()),
    }
}

/// Extract/read a document attachment's cached text, confined to the same sandbox.
#[tauri::command]
pub fn attachment_read_text(
    state: State<'_, AppState>,
    path: String,
    workspace_root: Option<String>,
) -> Result<String, String> {
    state.store.read_text(&path, workspace_root.as_deref().unwrap_or(""))
}

/// Read an attachment (or a generated file inside the bound workspace) as a data URL.
/// Both roots are checked by the store; this command is not an fs API.
#[tauri::command]
pub fn attachment_read_data_url(
    state: State<'_, AppState>,
    path: String,
    workspace_root: Option<String>,
) -> Result<String, String> {
    state.store.data_url(&path, workspace_root.as_deref().unwrap_or(""))
}

/// Same reader under a media-flavoured name, so the video player does not import an
/// "attachment" helper for a generated clip.
#[tauri::command]
pub fn media_read_data_url(
    state: State<'_, AppState>,
    path: String,
    workspace_root: Option<String>,
) -> Result<String, String> {
    state.store.data_url(&path, workspace_root.as_deref().unwrap_or(""))
}

/// Loopback HTTP URL with Range support for <video> playback. The server enforces the
/// same two sandbox roots and requires its one-time token.
#[tauri::command]
pub fn media_stream_url(
    server: State<'_, Arc<crate::media_server::MediaServer>>,
    path: String,
    workspace_root: Option<String>,
) -> Result<String, String> {
    server.url_for(&path, workspace_root.as_deref().unwrap_or(""))
}

// ---------------------------------------------------------------- providers

#[tauri::command]
pub fn media_provider_list(state: State<'_, AppState>) -> Result<Vec<MediaProviderView>, String> {
    let list = media_providers::list(&state.db).map_err(err)?;
    Ok(list.into_iter().map(MediaProviderView::from).collect())
}

#[tauri::command]
pub fn media_provider_save(
    state: State<'_, AppState>,
    input: MediaProviderInput,
) -> Result<MediaProviderView, String> {
    let saved = media_providers::upsert(&state.db, &input)?;
    Ok(saved.into())
}

#[tauri::command]
pub fn media_provider_delete(state: State<'_, AppState>, id: String) -> Result<(), String> {
    media_providers::delete(&state.db, &id).map_err(err)
}

/// Cheap reachability check: no generation, no prompt, no cost.
#[tauri::command]
pub async fn media_provider_test(
    state: State<'_, AppState>,
    id: String,
) -> Result<MediaTestReport, String> {
    let provider = media_providers::get(&state.db, &id)
        .map_err(err)?
        .ok_or_else(|| format!("provider {id} not found"))?;
    let started = Instant::now();
    let mut report = MediaTestReport {
        ok: false,
        adapter: provider.adapter.as_str().to_string(),
        detail: String::new(),
        latency_ms: 0,
        error: String::new(),
    };
    match provider.adapter {
        crate::media::Adapter::OpenAiImages => {
            match crate::media::with_auth(
                crate::llm::http().get(format!("{}/v1/models", crate::media::base(&provider.base_url))),
                &provider.api_key,
            )
            .send()
            .await
            {
                Ok(response) => {
                    report.ok = response.status().is_success();
                    report.detail = format!("v1/models · {}", response.status());
                    if !report.ok {
                        report.error = format!("returned {}", response.status());
                    }
                }
                Err(e) => report.error = e.to_string(),
            }
        }
        crate::media::Adapter::ComfyUi => {
            match crate::llm::http()
                .get(format!("{}/queue", crate::media::base(&provider.base_url)))
                .send()
                .await
            {
                Ok(response) => {
                    report.ok = response.status().is_success();
                    report.detail = format!("queue · {}", response.status());
                    if !report.ok {
                        report.error = format!("returned {}", response.status());
                    }
                }
                Err(e) => report.error = format!("cannot reach ComfyUI: {e}"),
            }
        }
        crate::media::Adapter::AsyncVideoHttp => {
            let url = if provider.base_url.trim().is_empty() {
                String::new()
            } else {
                provider.base_url.clone()
            };
            if url.is_empty() {
                report.error = "set submit_url in the extra JSON (or a base URL)".into();
            } else {
                match crate::llm::http().get(&url).send().await {
                    Ok(response) => {
                        // Any HTTP answer proves the gateway is up; 404 is a route detail.
                        report.ok = response.status().as_u16() < 500;
                        report.detail = format!("gateway · {}", response.status());
                    }
                    Err(e) => report.error = e.to_string(),
                }
            }
        }
        crate::media::Adapter::LocalSdCli => {
            let binary = if provider.binary_path.trim().is_empty() {
                "sd".to_string()
            } else {
                provider.binary_path.trim().to_string()
            };
            // No endpoint to probe: the adapter runs a local process, so check the binary.
            let found = std::path::Path::new(&binary).is_file()
                || std::env::var_os("PATH").is_some_and(|paths| {
                    std::env::split_paths(&paths).any(|dir| dir.join(&binary).is_file())
                });
            report.ok = found;
            report.detail = if found { format!("found `{binary}`") } else { String::new() };
            if !found {
                report.error = format!("`{binary}` is not on PATH and not an absolute file");
            }
        }
    }
    report.latency_ms = started.elapsed().as_millis() as u64;
    Ok(report)
}

// ---------------------------------------------------------------- jobs

#[tauri::command]
pub fn media_job_list(
    state: State<'_, AppState>,
    session_id: String,
) -> Result<Vec<MediaJob>, String> {
    Ok(state.jobs.list(&session_id, 50))
}

#[tauri::command]
pub fn media_job_cancel(state: State<'_, AppState>, job_id: String) -> Result<bool, String> {
    Ok(state.jobs.cancel(&job_id))
}

/// Manual generation from the Media dialog. Bytes are written like an agent-driven job, so
/// the chat can render either one the same way.
#[tauri::command]
pub fn media_generate(
    state: State<'_, AppState>,
    session_id: String,
    kind: String,
    prompt: String,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<MediaJob, String> {
    let kind = MediaKind::parse(&kind).ok_or_else(|| format!("unknown media kind `{kind}`"))?;
    if prompt.trim().is_empty() {
        return Err("prompt is empty".into());
    }
    let provider = media_providers::default_for(&state.db, kind)
        .map_err(err)?
        .ok_or_else(|| "no default provider is configured for this kind".to_string())?;
    let mut request = MediaRequest::defaults(kind, prompt);
    if let Some(value) = width {
        request.width = value;
    }
    if let Some(value) = height {
        request.height = value;
    }
    let request = request.sanitized();
    let job = state.jobs.create(&session_id, "", &provider, &request)?;
    state.jobs.spawn(job.clone(), provider);
    Ok(job)
}
