// Media generation: providers, adapters and the async job engine.
//
// This module is deliberately separate from the chat engine. A media provider is an HTTP
// endpoint or a local process, never the LLM that is planning the turn, so a Weft engine
// loaded with a text-only model can still drive FLUX on the GPU box next door.

pub mod async_video;
pub mod b64;
pub mod comfy_graph;
pub mod comfyui;
pub mod jobs;
pub mod local_sd;
pub mod models;
pub mod openai_images;

pub use models::{
    Adapter, Capability, JobStatus, MediaJob, MediaKind, MediaOutput, MediaProvider,
    MediaProviderInput, MediaProviderView, MediaRequest, MediaTestReport,
};

pub const TOOL_IMAGE: &str = "generate_image";
pub const TOOL_VIDEO: &str = "generate_video";

/// Tool names that route to this module instead of the workspace toolbelt.
pub fn is_tool(name: &str) -> bool {
    name == TOOL_IMAGE || name == TOOL_VIDEO
}

pub fn tool_kind(name: &str) -> Option<MediaKind> {
    match name {
        TOOL_IMAGE => Some(MediaKind::Image),
        TOOL_VIDEO => Some(MediaKind::Video),
        _ => None,
    }
}

pub fn ext_for_mime(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "video/mp4" => "mp4",
        "video/webm" => "webm",
        _ => "bin",
    }
}

/// Sleep in slices so an abort is honoured within a tenth of a second even in the middle
/// of a two-second poll interval.
pub async fn sleep_or_cancel(abort: &std::sync::atomic::AtomicBool, ms: u64) -> bool {
    use std::sync::atomic::Ordering;
    let mut left = ms;
    while left > 0 {
        if abort.load(Ordering::SeqCst) {
            return false;
        }
        let slice = left.min(100);
        tokio::time::sleep(std::time::Duration::from_millis(slice)).await;
        left -= slice;
    }
    !abort.load(Ordering::SeqCst)
}

/// Trim a stored base URL so `format!("{base}/v1/...")` never doubles a slash.
pub fn base(value: &str) -> &str {
    value.trim().trim_end_matches('/')
}

/// Authorization only when a key exists: a local ComfyUI must not receive an empty bearer.
pub fn with_auth(builder: reqwest::RequestBuilder, key: &str) -> reqwest::RequestBuilder {
    if key.trim().is_empty() {
        builder
    } else {
        builder.header("Authorization", format!("Bearer {}", key.trim()))
    }
}

pub fn brief(body: &str) -> String {
    body.chars().take(400).collect()
}
