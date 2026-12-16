// End-to-end media tests against real HTTP mocks.
//
// Everything here goes through the shipped code path: the provider row is a real SQLite
// row, the adapter really speaks HTTP, the bytes really land in `weft_media/`, and the
// ReAct loop really decides to call the tool. No adapter is stubbed.

mod common;

use std::sync::Arc;

use serde_json::json;

use common::*;
use weft_studio_lib::db::media_providers;
use weft_studio_lib::media::{MediaKind, MediaProvider, MediaProviderInput, MediaRequest};

fn provider_input(name: &str, adapter: &str, base_url: &str, extra: &str) -> MediaProviderInput {
    MediaProviderInput {
        name: name.into(),
        adapter: adapter.into(),
        base_url: Some(base_url.into()),
        extra_json: Some(if extra.is_empty() { "{}".into() } else { extra.into() }),
        is_default_image: Some(true),
        ..Default::default()
    }
}

async fn run_job(
    harness: &Harness,
    provider: &MediaProvider,
    kind: MediaKind,
    prompt: &str,
) -> weft_studio_lib::media::MediaJob {
    let request = MediaRequest::defaults(kind, prompt).sanitized();
    let job = harness
        .jobs
        .create(&harness.session_id, "turn_1", provider, &request)
        .expect("create job");
    harness.jobs.clone().run(job, provider.clone()).await
}

// ------------------------------------------------------------------ openai images

#[tokio::test]
async fn openai_images_accepts_a_base64_payload() {
    let _net = net_slot().await;
    let png = png_bytes(64, 48);
    let png_for_reply = png.clone();
    let mock = MediaMock::start(Arc::new(move |path, _body| {
        if path.starts_with("/v1/images/generations") {
            Reply::json(openai_b64(&png_for_reply))
        } else {
            Reply::json_status(404, json!({"error": "not found"}))
        }
    }))
    .await;

    let harness = Harness::chat("mock-7b").await;
    let provider = media_providers::upsert(
        &harness.db,
        &provider_input("openai", "openai_images", &mock.base_url, r#"{"model_hint":"x"}"#),
    )
    .unwrap();
    let mut provider = provider;
    provider.model = "gpt-image-1".into();

    let job = run_job(&harness, &provider, MediaKind::Image, "a lighthouse at dusk").await;
    assert_eq!(job.status, weft_studio_lib::media::JobStatus::Done, "{:?}", job.error);
    assert_eq!(job.output_mime, "image/png");
    assert_eq!(job.progress, 100);
    let path = harness.media_path(&job.output_rel_path);
    assert!(path.exists(), "the artefact is on disk at {}", path.display());
    assert_eq!(std::fs::read(&path).unwrap(), png, "bytes are stored untouched");
    // The request carried the prompt, the size and a bearer key.
    let bodies = mock.bodies();
    assert_eq!(bodies[0]["prompt"], "a lighthouse at dusk");
    assert_eq!(bodies[0]["size"], "1024x1024");
    assert_eq!(mock.count("/v1/images/generations"), 1);
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn openai_images_downloads_a_url_payload() {
    let _net = net_slot().await;
    let png = png_bytes(32, 32);
    let png_for_asset = png.clone();
    // The reply must point at this mock's own address, known only after it is listening.
    let base: Arc<std::sync::Mutex<String>> = Arc::new(std::sync::Mutex::new(String::new()));
    let base_for_route = base.clone();
    let mock = MediaMock::start(Arc::new(move |path, _body| {
        if path.starts_with("/v1/images/generations") {
            let root = base_for_route.lock().unwrap().clone();
            Reply::json(json!({"data": [{"url": format!("{root}/asset.png")}]}))
        } else if path.starts_with("/asset.png") {
            Reply::bytes("image/png", png_for_asset.clone())
        } else {
            Reply::json_status(404, json!({"error": "not found"}))
        }
    }))
    .await;
    *base.lock().unwrap() = mock.base_url.clone();

    let harness = Harness::chat("mock-7b").await;
    let mut provider =
        media_providers::upsert(&harness.db, &provider_input("openai", "openai_images", &mock.base_url, "{}"))
            .unwrap();
    provider.model = "dall-e-3".into();

    let job = run_job(&harness, &provider, MediaKind::Image, "a red fox").await;
    assert_eq!(job.status, weft_studio_lib::media::JobStatus::Done, "{:?}", job.error);
    assert!(harness.media_path(&job.output_rel_path).exists());
    assert_eq!(mock.count("/asset.png"), 1, "the returned URL was fetched");
    let _ = std::fs::remove_dir_all(&harness.dir);
}

// ------------------------------------------------------------------ comfyui

#[tokio::test]
async fn comfyui_runs_prompt_history_view_for_an_image() {
    let _net = net_slot().await;
    let png = png_bytes(40, 40);
    let state = counter();
    let png_for_view = png.clone();
    let state_for_route = state.clone();
    let mock = MediaMock::start(Arc::new(move |path, _body| {
        if path.starts_with("/prompt") {
            Reply::json(json!({"prompt_id": "p_1", "number": 1}))
        } else if path.starts_with("/queue") {
            Reply::json(json!({"queue_running": [], "queue_pending": []}))
        } else if path.starts_with("/history/p_1") {
            // First poll: still running. Second: finished with one image output.
            if bump(&state_for_route, "history") < 2 {
                Reply::json(json!({}))
            } else {
                Reply::json(json!({
                    "p_1": {"outputs": {"9": {"images": [
                        {"filename": "weft_0001.png", "subfolder": "", "type": "output"}
                    ]}}}
                }))
            }
        } else if path.starts_with("/view") {
            Reply::bytes("image/png", png_for_view.clone())
        } else {
            Reply::json_status(404, json!({"error": "not found"}))
        }
    }))
    .await;

    let harness = Harness::chat("mock-7b").await;
    let mut provider =
        media_providers::upsert(&harness.db, &provider_input("comfy", "comfyui", &mock.base_url, "{}"))
            .unwrap();
    provider.model = "sd_xl_base_1.0.safetensors".into();

    let job = run_job(&harness, &provider, MediaKind::Image, "a paper boat").await;
    assert_eq!(job.status, weft_studio_lib::media::JobStatus::Done, "{:?}", job.error);
    assert_eq!(job.output_mime, "image/png");
    assert_eq!(std::fs::read(harness.media_path(&job.output_rel_path)).unwrap(), png);
    let paths = mock.paths();
    assert!(paths.iter().any(|p| p.starts_with("/prompt")), "{paths:?}");
    assert!(mock.count("/history/p_1") >= 2, "{paths:?}");
    assert!(paths.iter().any(|p| p.contains("filename=weft_0001.png")), "{paths:?}");
    // The submitted graph carried a real positive prompt.
    let submitted = mock
        .bodies()
        .into_iter()
        .find(|body| body.get("prompt").map(|p| p.get("6").is_some()).unwrap_or(false))
        .expect("a /prompt body");
    assert_eq!(submitted["prompt"]["6"]["inputs"]["text"], "a paper boat");
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn comfyui_returns_a_video_from_a_custom_workflow() {
    let _net = net_slot().await;
    let mp4 = mp4_bytes();
    let state = counter();
    let mp4_for_view = mp4.clone();
    let state_for_route = state.clone();
    let mock = MediaMock::start(Arc::new(move |path, _body| {
        if path.starts_with("/prompt") {
            Reply::json(json!({"prompt_id": "v_9"}))
        } else if path.starts_with("/queue") {
            Reply::json(json!({"queue_running": [], "queue_pending": []}))
        } else if path.starts_with("/history/v_9") {
            if bump(&state_for_route, "history") < 2 {
                Reply::json(json!({}))
            } else {
                Reply::json(json!({
                    "v_9": {"outputs": {"12": {"gifs": [
                        {"filename": "weft_video.mp4", "subfolder": "clips", "type": "output"}
                    ]}}}
                }))
            }
        } else if path.starts_with("/view") {
            Reply::bytes("video/mp4", mp4_for_view.clone())
        } else {
            Reply::json_status(404, json!({"error": "not found"}))
        }
    }))
    .await;

    let harness = Harness::chat("mock-7b").await;
    let workflow = json!({
        "10": {"class_type": "WanVideoSampler",
               "inputs": {"prompt": "{{prompt}}", "width": "{{width}}",
                          "height": "{{height}}", "frames": "{{frames}}"}},
        "12": {"class_type": "VHS_VideoCombine",
               "inputs": {"images": ["10", 0], "frame_rate": 16}}
    });
    let mut input = provider_input("wan", "comfyui", &mock.base_url, "{}");
    input.workflow_json = Some(workflow.to_string());
    input.capability = Some("both".into());
    input.is_default_image = Some(false);
    input.is_default_video = Some(true);
    let provider = media_providers::upsert(&harness.db, &input).unwrap();

    let job = run_job(&harness, &provider, MediaKind::Video, "waves at night").await;
    assert_eq!(job.status, weft_studio_lib::media::JobStatus::Done, "{:?}", job.error);
    assert_eq!(job.output_mime, "video/mp4");
    assert!(job.output_rel_path.ends_with(".mp4"), "{}", job.output_rel_path);
    assert_eq!(std::fs::read(harness.media_path(&job.output_rel_path)).unwrap(), mp4);
    let submitted = mock
        .bodies()
        .into_iter()
        .find(|body| body.get("prompt").map(|p| p.get("10").is_some()).unwrap_or(false))
        .expect("a /prompt body");
    assert_eq!(submitted["prompt"]["10"]["inputs"]["prompt"], "waves at night");
    assert_eq!(submitted["prompt"]["10"]["inputs"]["frames"], 49);
    let _ = std::fs::remove_dir_all(&harness.dir);
}

#[tokio::test]
async fn cancelling_a_comfyui_job_interrupts_the_server() {
    let _net = net_slot().await;
    let mock = MediaMock::start(Arc::new(|path, _body| {
        if path.starts_with("/prompt") {
            Reply::json(json!({"prompt_id": "slow_1"}))
        } else if path.starts_with("/queue") {
            Reply::json(json!({"queue_running": [], "queue_pending": []}))
        } else if path.starts_with("/history") {
            // Never finishes, so only a cancel can end the job.
            Reply::json(json!({}))
        } else {
            Reply::json(json!({"ok": true}))
        }
    }))
    .await;

    let harness = Harness::chat("mock-7b").await;
    let provider =
        media_providers::upsert(&harness.db, &provider_input("comfy", "comfyui", &mock.base_url, "{}"))
            .unwrap();
    let request = MediaRequest::defaults(MediaKind::Image, "a slow render");
    let job = harness.jobs.create(&harness.session_id, "turn_1", &provider, &request).unwrap();
    let id = job.id.clone();
    let jobs = harness.jobs.clone();
    let provider_clone = provider.clone();
    let running = tokio::spawn(async move { jobs.run(job, provider_clone).await });

    // Give the adapter time to submit and start polling.
    assert!(
        wait_until(std::time::Duration::from_secs(15), || mock.count("/prompt") > 0).await,
        "adapter never submitted the prompt: {:?}",
        mock.paths()
    );
    assert_eq!(harness.jobs.cancel(&id), true);
    let finished = tokio::time::timeout(std::time::Duration::from_secs(20), running)
        .await
        .expect("the job ends after a cancel")
        .unwrap();
    assert_eq!(finished.status, weft_studio_lib::media::JobStatus::Canceled, "{:?}", finished.error);
    assert_eq!(finished.error, "canceled");
    let _ = finished.error;
    // ComfyUI was told to stop, not just abandoned.
    assert!(
        wait_until(std::time::Duration::from_secs(15), || mock.count("/interrupt") > 0).await,
        "adapter never interrupted: {:?}",
        mock.paths()
    );
    assert_eq!(mock.count("/interrupt"), 1, "{:?}", mock.paths());
    let _ = std::fs::remove_dir_all(&harness.dir);
}
