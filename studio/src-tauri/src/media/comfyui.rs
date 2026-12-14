// ComfyUI adapter: submit a prompt graph, poll its history, download the artefact.
//
// The built-in template is a plain SD/SDXL text-to-image graph, which every ComfyUI
// install understands. Anything else (FLUX, SD3.5, Wan2.1 video) is a user graph with
// `{{placeholders}}`; those are rendered into the parsed JSON, so a prompt containing
// quotes or backslashes can never break the graph.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::comfy_graph::graph;
use super::models::{MediaOutput, MediaProvider, MediaRequest};
use super::{base, brief, sleep_or_cancel, with_auth};
use crate::attachments;

type Progress<'a> = &'a (dyn Fn(u8, &str) + Send + Sync);

const POLL_MS: u64 = 1_200;
const TIMEOUT: Duration = Duration::from_secs(1_200);

pub async fn generate(
    provider: &MediaProvider,
    request: &MediaRequest,
    _out_dir: &std::path::Path,
    abort: &AtomicBool,
    progress: Progress<'_>,
) -> Result<MediaOutput, String> {
    if provider.base_url.trim().is_empty() {
        return Err("ComfyUI provider has no base URL (for example http://127.0.0.1:8188)".into());
    }
    let workflow = graph(provider, request)?;
    let client = crate::llm::http();
    progress(5, "submitting graph");

    let submitted = with_auth(
        client
            .post(format!("{}/prompt", base(&provider.base_url)))
            .json(&json!({ "prompt": workflow, "client_id": provider.id })),
        &provider.api_key,
    )
    .send()
    .await
    .map_err(|e| format!("comfyui submit failed: {e}"))?;
    let status = submitted.status();
    let text = submitted.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(format!("comfyui /prompt returned {status}: {}", brief(&text)));
    }
    let body: Value = serde_json::from_str(&text)
        .map_err(|e| format!("comfyui /prompt returned invalid JSON: {e}"))?;
    let prompt_id = body
        .get("prompt_id")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("comfyui /prompt returned no prompt_id: {}", brief(&text)))?
        .to_string();

    let started = Instant::now();
    let mut tick = 0u32;
    loop {
        if abort.load(Ordering::SeqCst) {
            interrupt(&client, provider).await;
            return Err("canceled".into());
        }
        if started.elapsed() > TIMEOUT {
            interrupt(&client, provider).await;
            return Err("comfyui generation timed out after 20 minutes".into());
        }
        if !sleep_or_cancel(abort, POLL_MS).await {
            interrupt(&client, provider).await;
            return Err("canceled".into());
        }
        tick += 1;
        match history(&client, provider, &prompt_id).await {
            Ok(Some(entry)) => {
                progress(90, "downloading result");
                return download(&client, provider, &entry, abort).await;
            }
            Ok(None) => {}
            Err(e) if e.starts_with("http 404") => {}
            Err(e) => return Err(e),
        }
        // Queue depth is the only honest progress signal ComfyUI offers.
        let depth = queue_depth(&client, provider, &prompt_id).await;
        let percent = 10 + ((tick * 3).min(70)) as u8;
        let note = match depth {
            Some(position) if position > 0 => format!("queued · {} ahead", position),
            _ => "running".to_string(),
        };
        progress(percent, &note);
    }
}

async fn interrupt(client: &reqwest::Client, provider: &MediaProvider) {
    let _ = with_auth(
        client.post(format!("{}/interrupt", base(&provider.base_url))),
        &provider.api_key,
    )
    .send()
    .await;
}

/// The history entry for one prompt, or `None` while it is still running.
async fn history(
    client: &reqwest::Client,
    provider: &MediaProvider,
    prompt_id: &str,
) -> Result<Option<Value>, String> {
    let response = with_auth(
        client.get(format!("{}/history/{}", base(&provider.base_url), prompt_id)),
        &provider.api_key,
    )
    .send()
    .await
    .map_err(|e| format!("comfyui /history failed: {e}"))?;
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(format!("http {}: {}", status.as_u16(), brief(&text)));
    }
    let value: Value =
        serde_json::from_str(&text).map_err(|e| format!("comfyui /history invalid JSON: {e}"))?;
    Ok(value
        .get(prompt_id)
        .filter(|entry| entry.get("outputs").is_some())
        .cloned())
}

async fn queue_depth(
    client: &reqwest::Client,
    provider: &MediaProvider,
    prompt_id: &str,
) -> Option<usize> {
    let response = with_auth(
        client.get(format!("{}/queue", base(&provider.base_url))),
        &provider.api_key,
    )
    .send()
    .await
    .ok()?;
    let value: Value = response.json().await.ok()?;
    let pending = value.get("queue_pending").and_then(Value::as_array)?;
    pending
        .iter()
        .position(|entry| entry.get(1).and_then(Value::as_str) == Some(prompt_id))
}

/// First downloadable artefact in the graph's outputs: image, gif or video.
fn output_file(entry: &Value) -> Option<Value> {
    let outputs = entry.get("outputs")?.as_object()?;
    for node in outputs.values() {
        let Some(map) = node.as_object() else { continue };
        for key in ["videos", "gifs", "images"] {
            if let Some(list) = map.get(key).and_then(Value::as_array) {
                if let Some(first) = list.iter().find(|item| item.get("filename").is_some()) {
                    return Some(first.clone());
                }
            }
        }
    }
    None
}

async fn download(
    client: &reqwest::Client,
    provider: &MediaProvider,
    entry: &Value,
    abort: &AtomicBool,
) -> Result<MediaOutput, String> {
    let file = output_file(entry)
        .ok_or_else(|| "comfyui finished but produced no image or video output".to_string())?;
    let filename = file.get("filename").and_then(Value::as_str).unwrap_or("");
    if filename.is_empty() {
        return Err("comfyui output has no filename".into());
    }
    let subfolder = file.get("subfolder").and_then(Value::as_str).unwrap_or("");
    let kind = file.get("type").and_then(Value::as_str).unwrap_or("output");
    let response = with_auth(
        client
            .get(format!("{}/view", base(&provider.base_url)))
            .query(&[
                ("filename", filename.to_string()),
                ("subfolder", subfolder.to_string()),
                ("type", kind.to_string()),
            ]),
        &provider.api_key,
    )
    .send()
    .await
    .map_err(|e| format!("comfyui /view failed: {e}"))?;
    if !response.status().is_success() {
        return Err(format!("comfyui /view returned {}", response.status()));
    }
    let bytes = response
        .bytes()
        .await
        .map_err(|e| format!("comfyui download failed: {e}"))?
        .to_vec();
    if abort.load(Ordering::SeqCst) {
        return Err("canceled".into());
    }
    let mime = match attachments::sniff(&bytes) {
        Some((mime, _)) => mime.to_string(),
        None => mime_from_name(filename),
    };
    Ok(MediaOutput { bytes, mime })
}

fn mime_from_name(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".mp4") {
        "video/mp4"
    } else if lower.ends_with(".webm") {
        "video/webm"
    } else if lower.ends_with(".gif") {
        "image/gif"
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg"
    } else if lower.ends_with(".webp") {
        "image/webp"
    } else {
        "image/png"
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::models::MediaKind;

    fn provider(workflow: &str) -> MediaProvider {
        MediaProvider {
            id: "mp".into(),
            name: "comfy".into(),
            capability: super::super::models::Capability::Both,
            adapter: super::super::models::Adapter::ComfyUi,
            base_url: "http://127.0.0.1:8188".into(),
            api_key: String::new(),
            model: "sd_xl_base_1.0.safetensors".into(),
            workflow_json: workflow.into(),
            binary_path: String::new(),
            extra_json: "{}".into(),
            enabled: true,
            is_default_image: true,
            is_default_video: false,
            created_at: 0,
            updated_at: 0,
        }
    }

    #[test]
    fn the_builtin_graph_gets_typed_numbers_and_escaped_prompts() {
        let mut request = MediaRequest::defaults(MediaKind::Image, "a \"quoted\" lighthouse");
        request.width = 768;
        request.height = 512;
        request.seed = 42;
        let graph = graph(&provider(""), &request).unwrap();
        assert_eq!(graph["5"]["inputs"]["width"], 768);
        assert_eq!(graph["3"]["inputs"]["seed"], 42);
        assert_eq!(graph["6"]["inputs"]["text"], "a \"quoted\" lighthouse");
        assert_eq!(graph["4"]["inputs"]["ckpt_name"], "sd_xl_base_1.0.safetensors");
    }

    #[test]
    fn a_video_graph_is_required_for_video() {
        let request = MediaRequest::defaults(MediaKind::Video, "waves");
        let error = graph(&provider(""), &request).unwrap_err();
        assert!(error.contains("video workflow"), "{error}");
    }

    #[test]
    fn custom_placeholders_inside_strings_are_substituted() {
        let request = MediaRequest::defaults(MediaKind::Image, "cat");
        let custom = r#"{"1":{"class_type":"X","inputs":{"text":"style: {{prompt}} / {{width}}px"}}}"#;
        let graph = graph(&provider(custom), &request).unwrap();
        assert_eq!(graph["1"]["inputs"]["text"], "style: cat / 1024px");
    }

    #[test]
    fn unquoted_numeric_placeholders_still_parse() {
        let request = MediaRequest::defaults(MediaKind::Image, "dog");
        let custom = r#"{"2":{"class_type":"Y","inputs":{"width":{{width}},"h":{{height}}}}}"#;
        let graph = graph(&provider(custom), &request).unwrap();
        assert_eq!(graph["2"]["inputs"]["width"], 1024);
    }

    #[test]
    fn the_first_media_output_wins() {
        let entry = json!({"outputs": {"9": {"images": [{"filename": "weft_0001.png", "subfolder": "", "type": "output"}]}}});
        let file = output_file(&entry).unwrap();
        assert_eq!(file["filename"], "weft_0001.png");
        let video = json!({"outputs": {"12": {"gifs": [{"filename": "clip.mp4"}]}}});
        assert_eq!(output_file(&video).unwrap()["filename"], "clip.mp4");
        assert!(output_file(&json!({"outputs": {}})).is_none());
        assert_eq!(mime_from_name("a.mp4"), "video/mp4");
    }
}
