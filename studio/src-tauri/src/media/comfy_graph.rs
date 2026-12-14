// Graph construction and placeholder substitution for the ComfyUI adapter.
//
// Two paths exist because users arrive with two kinds of file: a graph exported from
// ComfyUI (valid JSON with `{{placeholders}}`) and a hand-written snippet with unquoted
// numeric placeholders. Both end up as a parsed `Value`, so a prompt containing a quote or
// a backslash can never break the graph.

use serde_json::{json, Value};

use super::models::{MediaKind, MediaProvider, MediaRequest};

/// User graph when present, built-in text-to-image graph otherwise.
pub fn graph(provider: &MediaProvider, request: &MediaRequest) -> Result<Value, String> {
    let custom = provider.workflow_json.trim();
    if custom.is_empty() {
        if request.kind == MediaKind::Video {
            return Err(
                "this ComfyUI provider has no video workflow. Paste a Wan2.1 / VideoHelperSuite \
                 graph with {{prompt}}, {{width}}, {{height}} and {{frames}} placeholders."
                    .into(),
            );
        }
        return Ok(render(&builtin_image(), request, provider));
    }
    match serde_json::from_str::<Value>(custom) {
        Ok(value) => Ok(render(&value, request, provider)),
        // A graph with unquoted numeric placeholders is not valid JSON yet; substitute the
        // numbers textually (they are digits) and the strings JSON-escaped.
        Err(_) => Ok(render_text(custom, request, provider)),
    }
}

fn builtin_image() -> Value {
    json!({
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": "{{seed}}",
                "steps": 24,
                "cfg": 7.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0]
            }
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": { "ckpt_name": "{{model}}" }
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": { "width": "{{width}}", "height": "{{height}}", "batch_size": 1 }
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": { "text": "{{prompt}}", "clip": ["4", 1] }
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": { "text": "{{negative_prompt}}", "clip": ["4", 1] }
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": { "samples": ["3", 0], "vae": ["4", 2] }
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": { "filename_prefix": "weft", "images": ["8", 0] }
        }
    })
}

fn value_of(key: &str, request: &MediaRequest, provider: &MediaProvider) -> String {
    match key {
        "prompt" => request.prompt.clone(),
        "negative_prompt" => request.negative_prompt.clone(),
        "width" => request.width.to_string(),
        "height" => request.height.to_string(),
        "seed" => request.seed.to_string(),
        "frames" => request.frames.to_string(),
        "duration_sec" => request.duration_sec.to_string(),
        "model" => {
            if provider.model.trim().is_empty() {
                "sd_xl_base_1.0.safetensors".to_string()
            } else {
                provider.model.clone()
            }
        }
        other => format!("{{{{{other}}}}}"),
    }
}

fn is_numeric(key: &str) -> bool {
    matches!(key, "width" | "height" | "seed" | "frames" | "duration_sec")
}

/// Walk the parsed graph and substitute every `{{key}}` inside string values. A string
/// that is exactly one placeholder becomes a JSON number when the key is numeric.
pub fn render(template: &Value, request: &MediaRequest, provider: &MediaProvider) -> Value {
    match template {
        Value::String(text) => {
            if let Some(key) = exact_placeholder(text) {
                let value = value_of(key, request, provider);
                if is_numeric(key) {
                    if let Ok(number) = value.parse::<i64>() {
                        return json!(number);
                    }
                }
                return json!(value);
            }
            let mut out = text.clone();
            for key in ["prompt", "negative_prompt", "width", "height", "seed", "frames", "duration_sec", "model"] {
                let token = format!("{{{{{key}}}}}");
                if out.contains(&token) {
                    out = out.replace(&token, &value_of(key, request, provider));
                }
            }
            json!(out)
        }
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| render(item, request, provider)).collect())
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| (key.clone(), render(value, request, provider)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Fallback for graphs that were not valid JSON before substitution.
fn render_text(template: &str, request: &MediaRequest, provider: &MediaProvider) -> Value {
    let mut text = template.to_string();
    for key in ["prompt", "negative_prompt", "width", "height", "seed", "frames", "duration_sec", "model"] {
        let token = format!("{{{{{key}}}}}");
        let value = value_of(key, request, provider);
        let replacement = if is_numeric(key) {
            value
        } else {
            // Escaped, but without the surrounding quotes the template already has.
            let quoted = serde_json::to_string(&value).unwrap_or_else(|_| "\"\"".into());
            quoted.trim_matches('"').to_string()
        };
        text = text.replace(&token, &replacement);
    }
    serde_json::from_str(&text).unwrap_or_else(|_| {
        json!({ "weft_error": "the workflow JSON could not be parsed even after substitution" })
    })
}

fn exact_placeholder(text: &str) -> Option<&str> {
    let inner = text.strip_prefix("{{")?.strip_suffix("}}")?;
    if inner.is_empty() || inner.contains("{{") || inner.contains('}') {
        return None;
    }
    Some(inner)
}
