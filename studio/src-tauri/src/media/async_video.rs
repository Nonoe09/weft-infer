// Generic asynchronous video API adapter.
//
// Cloud video APIs all follow the same shape: submit a job, poll it, download the result
// from a URL. Only the field names differ, so they live in `extra_json` instead of in code:
//
//   submit_url       default: <base>/v1/videos
//   submit_body      optional JSON template rendered like a ComfyUI graph
//   id_path          default: id
//   status_url       default: <base>/v1/videos/{{id}}
//   status_path      default: status
//   done_values      default: [succeeded, completed, done, success]
//   fail_values      default: [failed, error, canceled, cancelled]
//   video_url_path   default: video_url (also tries output.url, url, data.url)
//   poll_interval_ms default: 2000
//   timeout_secs     default: 900

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::models::{MediaOutput, MediaProvider, MediaRequest};
use super::{base, brief, b64, sleep_or_cancel, with_auth};
use crate::attachments;

type Progress<'a> = &'a (dyn Fn(u8, &str) + Send + Sync);

pub async fn generate(
    provider: &MediaProvider,
    request: &MediaRequest,
    _out_dir: &std::path::Path,
    abort: &AtomicBool,
    progress: Progress<'_>,
) -> Result<MediaOutput, String> {
    let config: Value = serde_json::from_str(if provider.extra_json.trim().is_empty() {
        "{}"
    } else {
        &provider.extra_json
    })
    .unwrap_or_else(|_| json!({}));

    let base_url = base(&provider.base_url);
    let submit_url = text(&config, "submit_url")
        .map(str::to_string)
        .unwrap_or_else(|| {
            if base_url.is_empty() {
                String::new()
            } else {
                format!("{base_url}/v1/videos")
            }
        });
    if submit_url.is_empty() {
        return Err("async video provider needs a submit_url or a base URL".into());
    }
    let method = text(&config, "submit_method").unwrap_or("POST").to_ascii_uppercase();
    let body = submit_body(&config, provider, request);
    let client = crate::llm::http();
    progress(5, "submitting video job");

    let builder = match method.as_str() {
        "GET" => client.get(&submit_url).query(&flatten(&body)),
        _ => client.post(&submit_url).json(&body),
    };
    let response = with_auth(builder, &provider.api_key)
        .send()
        .await
        .map_err(|e| format!("video submit failed: {e}"))?;
    let status = response.status();
    let text_body = response.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(format!("video submit returned {status}: {}", brief(&text_body)));
    }
    let submitted: Value = serde_json::from_str(&text_body)
        .map_err(|e| format!("video submit returned invalid JSON: {e}"))?;
    let id_field = text(&config, "id_path").unwrap_or("id");
    let job_id = pick(&submitted, id_field)
        .map(|value| match value {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        })
        .ok_or_else(|| format!("video submit returned no `{id_field}`: {}", brief(&text_body)))?;

    let status_template = text(&config, "status_url")
        .map(str::to_string)
        .unwrap_or_else(|| format!("{base_url}/v1/videos/{{{{id}}}}"));
    let status_url = status_template.replace("{{id}}", &job_id);
    let status_field = text(&config, "status_path").unwrap_or("status");
    let done = list(&config, "done_values", &["succeeded", "completed", "done", "success"]);
    let failed = list(&config, "fail_values", &["failed", "error", "canceled", "cancelled"]);
    let interval = number(&config, "poll_interval_ms").unwrap_or(2_000).clamp(250, 30_000);
    let timeout = Duration::from_secs(number(&config, "timeout_secs").unwrap_or(900).clamp(20, 7_200));

    let started = Instant::now();
    let mut tick = 0u32;
    loop {
        if abort.load(Ordering::SeqCst) {
            return Err("canceled".into());
        }
        if started.elapsed() > timeout {
            return Err(format!("video job {job_id} timed out"));
        }
        if !sleep_or_cancel(abort, interval).await {
            return Err("canceled".into());
        }
        tick += 1;
        let polled = with_auth(client.get(&status_url), &provider.api_key)
            .send()
            .await
            .map_err(|e| format!("video status failed: {e}"))?;
        let code = polled.status();
        let polled_body = polled.text().await.unwrap_or_default();
        if !code.is_success() {
            return Err(format!("video status returned {code}: {}", brief(&polled_body)));
        }
        let state: Value = serde_json::from_str(&polled_body)
            .map_err(|e| format!("video status returned invalid JSON: {e}"))?;
        let state_text = pick(&state, status_field)
            .map(|value| match value {
                Value::String(text) => text.to_ascii_lowercase(),
                other => other.to_string().to_ascii_lowercase(),
            })
            .unwrap_or_default();
        if failed.iter().any(|value| value == &state_text) {
            return Err(format!("video job {job_id} failed with state `{state_text}`"));
        }
        if done.iter().any(|value| value == &state_text) {
            progress(85, "downloading video");
            let url_field = text(&config, "video_url_path").unwrap_or("video_url");
            let url = ["video_url", "output.url", "url", "data.url"]
                .iter()
                .find_map(|path| pick(&state, path).and_then(|v| v.as_str()).map(str::to_string))
                .or_else(|| pick(&state, url_field).and_then(|v| v.as_str()).map(str::to_string))
                .ok_or_else(|| format!("video job finished but no output URL: {}", brief(&polled_body)))?;
            return download(&client, &url, abort).await;
        }
        // A provider that reports 0..1 or 0..100 progress gets a real bar; otherwise the
        // bar advances slowly so a long job still looks alive.
        let percent = pick(&state, "progress")
            .and_then(Value::as_f64)
            .map(|value| if value <= 1.0 { value * 100.0 } else { value })
            .map(|value| (10.0 + value * 0.7).min(80.0) as u8)
            .unwrap_or(10 + (tick * 2).min(70) as u8);
        progress(percent, &format!("{} · {}", state_text, job_id));
    }
}

fn submit_body(config: &Value, provider: &MediaProvider, request: &MediaRequest) -> Value {
    if let Some(template) = text(config, "submit_body") {
        let graph = serde_json::from_str::<Value>(template)
            .unwrap_or_else(|_| json!({ "prompt": template }));
        return render(&graph, provider, request);
    }
    json!({
        "model": provider.model,
        "prompt": request.prompt,
        "negative_prompt": request.negative_prompt,
        "width": request.width,
        "height": request.height,
        "duration": request.duration_sec,
        "frames": request.frames,
        "seed": request.seed,
    })
}

fn render(template: &Value, provider: &MediaProvider, request: &MediaRequest) -> Value {
    match template {
        Value::String(text) => {
            let mut out = text.clone();
            for (key, value) in values(provider, request) {
                out = out.replace(&format!("{{{{{key}}}}}"), &value);
            }
            json!(out)
        }
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| render(item, provider, request)).collect())
        }
        Value::Object(map) => Value::Object(
            map.iter().map(|(k, v)| (k.clone(), render(v, provider, request))).collect(),
        ),
        other => other.clone(),
    }
}

fn values(provider: &MediaProvider, request: &MediaRequest) -> Vec<(&'static str, String)> {
    vec![
        ("prompt", request.prompt.clone()),
        ("negative_prompt", request.negative_prompt.clone()),
        ("width", request.width.to_string()),
        ("height", request.height.to_string()),
        ("duration_sec", request.duration_sec.to_string()),
        ("frames", request.frames.to_string()),
        ("seed", request.seed.to_string()),
        ("model", provider.model.clone()),
    ]
}

async fn download(
    client: &reqwest::Client,
    url: &str,
    abort: &AtomicBool,
) -> Result<MediaOutput, String> {
    let bytes = if let Some(rest) = url.strip_prefix("data:") {
        let data = match rest.find(";base64,") {
            Some(index) => &rest[index + ";base64,".len()..],
            None => return Err("video data URL is not base64".into()),
        };
        b64::decode(data).map_err(|e| format!("decode video data URL: {e}"))?
    } else {
        let response = client
            .get(url)
            .send()
            .await
            .map_err(|e| format!("video download failed: {e}"))?;
        if !response.status().is_success() {
            return Err(format!("video download returned {}", response.status()));
        }
        response
            .bytes()
            .await
            .map_err(|e| format!("read video failed: {e}"))?
            .to_vec()
    };
    if abort.load(Ordering::SeqCst) {
        return Err("canceled".into());
    }
    let mime = match attachments::sniff(&bytes) {
        Some((mime, _)) => mime.to_string(),
        None => "video/mp4".to_string(),
    };
    Ok(MediaOutput { bytes, mime })
}

fn flatten(body: &Value) -> Vec<(String, String)> {
    body.as_object()
        .map(|map| {
            map.iter()
                .filter(|(_, value)| !value.is_object() && !value.is_array())
                .map(|(key, value)| {
                    let text = match value {
                        Value::String(text) => text.clone(),
                        other => other.to_string(),
                    };
                    (key.clone(), text)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// `a.b.0` style access; a missing step yields `None` rather than an error.
pub fn pick<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    let mut cursor = value;
    for step in path.split('.').filter(|step| !step.is_empty()) {
        cursor = match cursor {
            Value::Object(map) => map.get(step)?,
            Value::Array(items) => items.get(step.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(cursor)
}

fn text<'a>(config: &'a Value, key: &str) -> Option<&'a str> {
    config.get(key).and_then(Value::as_str).filter(|value| !value.trim().is_empty())
}

fn number(config: &Value, key: &str) -> Option<u64> {
    config.get(key).and_then(Value::as_u64)
}

fn list(config: &Value, key: &str, fallback: &[&str]) -> Vec<String> {
    match config.get(key).and_then(Value::as_array) {
        Some(items) => items
            .iter()
            .filter_map(Value::as_str)
            .map(|value| value.to_ascii_lowercase())
            .collect(),
        None => fallback.iter().map(|value| value.to_string()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::models::{Adapter, Capability, MediaKind};

    fn provider(extra: &str) -> MediaProvider {
        MediaProvider {
            id: "mp".into(),
            name: "video".into(),
            capability: Capability::Video,
            adapter: Adapter::AsyncVideoHttp,
            base_url: "https://api.example.com".into(),
            api_key: "sk".into(),
            model: "v1".into(),
            workflow_json: String::new(),
            binary_path: String::new(),
            extra_json: extra.into(),
            enabled: true,
            is_default_image: false,
            is_default_video: true,
            created_at: 0,
            updated_at: 0,
        }
    }

    #[test]
    fn dotted_paths_walk_objects_and_arrays() {
        let value = json!({"output": {"items": [{"url": "https://x/y.mp4"}]}, "id": "job_1"});
        assert_eq!(pick(&value, "id").unwrap(), "job_1");
        assert_eq!(pick(&value, "output.items.0.url").unwrap(), "https://x/y.mp4");
        assert!(pick(&value, "output.missing").is_none());
        assert!(pick(&value, "id.deeper").is_none());
    }

    #[test]
    fn the_default_body_carries_the_request() {
        let request = MediaRequest::defaults(MediaKind::Video, "a river");
        let body = submit_body(&json!({}), &provider("{}"), &request);
        assert_eq!(body["prompt"], "a river");
        assert_eq!(body["width"], 832);
        assert_eq!(body["duration"], 4);
    }

    #[test]
    fn a_custom_body_template_renders_its_placeholders() {
        let request = MediaRequest::defaults(MediaKind::Video, "a \"river\"");
        let body = submit_body(
            &json!({"submit_body": "{\"text\":\"{{prompt}}\",\"w\":\"{{width}}\"}"}),
            &provider("{}"),
            &request,
        );
        assert_eq!(body["text"], "a \"river\"");
        assert_eq!(body["w"], "832");
    }

    #[test]
    fn terminal_state_lists_can_be_configured() {
        let config = json!({"done_values": ["FINISHED"], "fail_values": ["BROKE"]});
        assert_eq!(list(&config, "done_values", &["done"]), vec!["finished"]);
        assert_eq!(list(&config, "fail_values", &["failed"]), vec!["broke"]);
        assert_eq!(list(&json!({}), "done_values", &["done"]), vec!["done"]);
    }
}
