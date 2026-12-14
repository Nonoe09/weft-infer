// OpenAI-compatible Images API adapter.
//
// One POST to `<base>/v1/images/generations`, then either a base64 payload or a URL to
// download. Both shapes are common in the wild (OpenAI returns URLs by default, most
// self-hosted gateways return b64), so both are handled without a second round of config.

use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{json, Value};

use super::models::{MediaKind, MediaOutput, MediaProvider, MediaRequest};
use super::{base, b64, brief, with_auth};
use crate::attachments;

type Progress<'a> = &'a (dyn Fn(u8, &str) + Send + Sync);

pub async fn generate(
    provider: &MediaProvider,
    request: &MediaRequest,
    _out_dir: &std::path::Path,
    abort: &AtomicBool,
    progress: Progress<'_>,
) -> Result<MediaOutput, String> {
    if request.kind != MediaKind::Image {
        return Err("openai_images produces images only; use a video provider".into());
    }
    if provider.base_url.trim().is_empty() {
        return Err("provider has no base URL".into());
    }
    if provider.model.trim().is_empty() {
        return Err("provider has no model (for example `gpt-image-1` or `flux-schnell`)".into());
    }
    let url = format!("{}/v1/images/generations", base(&provider.base_url));
    let mut body = json!({
        "model": provider.model,
        "prompt": request.prompt,
        "n": 1,
        "size": format!("{}x{}", request.width, request.height),
    });
    // `response_format` is optional in the spec and rejected by some gateways; the first
    // attempt asks for base64 so a CUDA box needs no signed URL, and the retry drops it.
    body["response_format"] = json!("b64_json");
    progress(10, "requesting image");

    let client = crate::llm::http();
    let value = match post(&client, &url, provider, &body, abort).await? {
        Attempt::Done(value) => value,
        Attempt::Rejected(status, text) => {
            if !matches!(status, 400 | 422) {
                return Err(format!("images API returned {status}: {}", brief(&text)));
            }
            if let Some(map) = body.as_object_mut() {
                map.remove("response_format");
            }
            progress(15, "retrying without response_format");
            match post(&client, &url, provider, &body, abort).await? {
                Attempt::Done(value) => value,
                Attempt::Rejected(status, text) => {
                    return Err(format!("images API returned {status}: {}", brief(&text)))
                }
            }
        }
    };
    progress(70, "downloading result");

    let bytes = match payload(&value)? {
        Payload::Base64(data) => b64::decode(&data).map_err(|e| format!("decode b64_json: {e}"))?,
        Payload::Url(url) => download(&client, &url, abort).await?,
    };
    if bytes.is_empty() {
        return Err("images API returned an empty payload".into());
    }
    let (mime, _) = attachments::sniff(&bytes).ok_or_else(|| {
        format!("generated file is not a recognised image ({} bytes)", bytes.len())
    })?;
    progress(100, "done");
    Ok(MediaOutput { bytes, mime: mime.to_string() })
}

enum Attempt {
    Done(Value),
    Rejected(u16, String),
}

async fn post(
    client: &reqwest::Client,
    url: &str,
    provider: &MediaProvider,
    body: &Value,
    abort: &AtomicBool,
) -> Result<Attempt, String> {
    let request = with_auth(client.post(url).json(body), &provider.api_key);
    let response = send_watching(request, abort).await?;
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    if !status.is_success() {
        return Ok(Attempt::Rejected(status.as_u16(), text));
    }
    let value: Value =
        serde_json::from_str(&text).map_err(|e| format!("images API returned invalid JSON: {e}"))?;
    Ok(Attempt::Done(value))
}

/// Await a request while polling the cancel flag. Dropping the future drops the
/// connection, which is the only way to abort an in-flight generation.
async fn send_watching(
    request: reqwest::RequestBuilder,
    abort: &AtomicBool,
) -> Result<reqwest::Response, String> {
    let future = request.send();
    tokio::pin!(future);
    loop {
        tokio::select! {
            result = &mut future => {
                return result.map_err(|e| format!("images request failed: {e}"));
            }
            _ = tokio::time::sleep(std::time::Duration::from_millis(200)) => {
                if abort.load(Ordering::SeqCst) {
                    return Err("canceled".into());
                }
            }
        }
    }
}

enum Payload {
    Base64(String),
    Url(String),
}

fn payload(value: &Value) -> Result<Payload, String> {
    let entry = value
        .get("data")
        .and_then(Value::as_array)
        .and_then(|list| list.first())
        .ok_or_else(|| format!("images API returned no data: {}", brief(&value.to_string())))?;
    if let Some(data) = entry.get("b64_json").and_then(Value::as_str) {
        if !data.trim().is_empty() {
            return Ok(Payload::Base64(data.to_string()));
        }
    }
    if let Some(url) = entry.get("url").and_then(Value::as_str) {
        if !url.trim().is_empty() {
            return Ok(Payload::Url(url.to_string()));
        }
    }
    Err("images API returned neither b64_json nor url".into())
}

async fn download(
    client: &reqwest::Client,
    url: &str,
    abort: &AtomicBool,
) -> Result<Vec<u8>, String> {
    // Some gateways inline a data URL in `url` instead of hosting the bytes.
    if let Some(rest) = url.strip_prefix("data:") {
        let data = match rest.find(";base64,") {
            Some(index) => &rest[index + ";base64,".len()..],
            None => return Err("data URL is not base64".into()),
        };
        return b64::decode(data).map_err(|e| format!("decode image data URL: {e}"));
    }
    let response = send_watching(client.get(url), abort).await?;
    if !response.status().is_success() {
        return Err(format!("generated image URL returned {}", response.status()));
    }
    let bytes = send_body(response).await?;
    Ok(bytes)
}

async fn send_body(response: reqwest::Response) -> Result<Vec<u8>, String> {
    let bytes = response
        .bytes()
        .await
        .map_err(|e| format!("read generated bytes failed: {e}"))?;
    Ok(bytes.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_payload_shapes_are_accepted() {
        let base64 = json!({"data": [{"b64_json": "YWJj"}]});
        assert!(matches!(payload(&base64).unwrap(), Payload::Base64(v) if v == "YWJj"));
        let url = json!({"data": [{"url": "https://example.com/a.png"}]});
        assert!(matches!(payload(&url).unwrap(), Payload::Url(v) if v.ends_with("a.png")));
        assert!(payload(&json!({"data": []})).is_err());
        assert!(payload(&json!({"error": "nope"})).is_err());
    }
}
