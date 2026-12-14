// Optional local `sd` (stable-diffusion.cpp) CLI adapter.
//
// The model runs as a child process in its own process group, with the output path
// confined to the job's sandboxed directory. A timeout or a cancel kills the whole tree,
// so a wedged CUDA context cannot outlive the job.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::models::{MediaKind, MediaOutput, MediaProvider, MediaRequest};
use super::sleep_or_cancel;
use crate::attachments;

type Progress<'a> = &'a (dyn Fn(u8, &str) + Send + Sync);

pub async fn generate(
    provider: &MediaProvider,
    request: &MediaRequest,
    out_dir: &Path,
    abort: &AtomicBool,
    progress: Progress<'_>,
) -> Result<MediaOutput, String> {
    if request.kind != MediaKind::Image {
        return Err("local sd.cpp produces images only; use a video provider for video".into());
    }
    let config: serde_json::Value =
        serde_json::from_str(if provider.extra_json.trim().is_empty() { "{}" } else { &provider.extra_json })
            .unwrap_or_else(|_| serde_json::json!({}));
    let binary = if provider.binary_path.trim().is_empty() {
        "sd".to_string()
    } else {
        provider.binary_path.trim().to_string()
    };
    let model = config
        .get("model_path")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            "this sd.cpp provider needs extra_json {\"model_path\": \"/path/to/model.gguf\"}".to_string()
        })?;
    if !Path::new(model).is_file() {
        return Err(format!("sd.cpp model not found: {model}"));
    }
    let timeout = Duration::from_secs(
        config
            .get("timeout_secs")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(600)
            .clamp(10, 3_600),
    );

    std::fs::create_dir_all(out_dir).map_err(|e| format!("output dir: {e}"))?;
    let target = out_dir.join(format!(".sd-{}.png", uuid::Uuid::new_v4().simple()));

    let mut command = tokio::process::Command::new(&binary);
    command
        .arg("-m")
        .arg(model)
        .arg("-p")
        .arg(&request.prompt)
        .arg("-W")
        .arg(request.width.to_string())
        .arg("-H")
        .arg(request.height.to_string())
        .arg("--seed")
        .arg(request.seed.to_string())
        .arg("-o")
        .arg(&target)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    if !request.negative_prompt.trim().is_empty() {
        command.arg("-n").arg(&request.negative_prompt);
    }
    if let Some(extra) = config.get("extra_args").and_then(serde_json::Value::as_str) {
        for arg in extra.split_whitespace() {
            command.arg(arg);
        }
    }
    #[cfg(unix)]
    {
        command.process_group(0);
    }
    progress(5, "starting sd.cpp");
    let mut child = command
        .spawn()
        .map_err(|e| format!("could not start `{binary}`: {e}"))?;
    let pid = child.id().unwrap_or(0);
    let started = Instant::now();
    let mut timer = 0u64;
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            break status;
        }
        if abort.load(Ordering::SeqCst) {
            kill_tree(pid);
            let _ = child.wait().await;
            let _ = std::fs::remove_file(&target);
            return Err("canceled".into());
        }
        if started.elapsed() > timeout {
            kill_tree(pid);
            let _ = child.wait().await;
            let _ = std::fs::remove_file(&target);
            return Err(format!("sd.cpp timed out after {} seconds", timeout.as_secs()));
        }
        if !sleep_or_cancel(abort, 200).await {
            kill_tree(pid);
            let _ = child.wait().await;
            let _ = std::fs::remove_file(&target);
            return Err("canceled".into());
        }
        timer += 200;
        // sd.cpp prints progress on stderr but has no machine-readable channel; the bar
        // moves with elapsed time, capped below completion.
        progress((10 + (timer / 2_000).min(75)) as u8, "sd.cpp sampling");
    };
    if !status.success() {
        let _ = std::fs::remove_file(&target);
        return Err(format!("sd.cpp exited with {status}"));
    }
    progress(92, "reading result");
    let bytes = std::fs::read(&target).map_err(|e| format!("sd.cpp produced no image: {e}"))?;
    let _ = std::fs::remove_file(&target);
    let (mime, _) = attachments::sniff(&bytes)
        .ok_or_else(|| "sd.cpp produced a file that is not an image".to_string())?;
    progress(100, "done");
    Ok(MediaOutput { bytes, mime: mime.to_string() })
}

#[cfg(unix)]
fn kill_tree(pid: u32) {
    if pid == 0 {
        return;
    }
    // The child leads its own group, so the negative pid reaches its descendants.
    unsafe {
        libc::kill(-(pid as i32), libc::SIGKILL);
        libc::kill(pid as i32, libc::SIGKILL);
    }
}

#[cfg(not(unix))]
fn kill_tree(pid: u32) {
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

/// The output path the job engine hands this adapter; kept public for the tests.
pub fn scratch_path(dir: &Path) -> PathBuf {
    dir.to_path_buf()
}
