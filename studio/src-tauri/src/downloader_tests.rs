// Resume, checksum and refusal tests for the downloader. A real loopback HTTP server hands
// out a byte range, so the client code under test is exactly the shipped one.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::*;

/// Deterministic payload with a non-trivial size and repeating structure.
fn payload(size: usize) -> Vec<u8> {
    (0..size).map(|i| (i % 251) as u8).collect()
}

struct Server {
    port: u16,
    stop: Arc<AtomicBool>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(("127.0.0.1", self.port));
    }
}

/// One-request-at-a-time HTTP/1.1 server that honours `Range: bytes=N-`.
fn range_server(body: Vec<u8>, honour_range: bool) -> Server {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let port = listener.local_addr().unwrap().port();
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            if flag.load(Ordering::SeqCst) {
                return;
            }
            let Ok(mut stream) = stream else { continue };
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let head = String::from_utf8_lossy(&buf[..n]).to_string();
            let start = head
                .lines()
                .find_map(|line| line.strip_prefix("Range: bytes="))
                .and_then(|rest| rest.split('-').next())
                .and_then(|value| value.trim().parse::<usize>().ok())
                .unwrap_or(0);
            let (code, slice, extra) = if honour_range && head.contains("Range: bytes=") && start < body.len() {
                (206, &body[start..], format!("Content-Range: bytes {}-{}/{}\r\n", start, body.len() - 1, body.len()))
            } else {
                (200, &body[..], String::new())
            };
            let header = format!(
                "HTTP/1.1 {code} OK\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n",
                slice.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(slice);
            let _ = stream.flush();
        }
    });
    Server { port, stop }
}

fn entry(filename: &str, sha: &str) -> CatalogEntry {
    CatalogEntry {
        id: "test-entry".into(),
        name: "Test".into(),
        family: "Test".into(),
        params_b: 1.0,
        quant: "Q4_K_M".into(),
        size_gb: 0.1,
        kv_bytes_per_token: 1024,
        kv_bytes_per_token_q8: 544,
        min_ctx: 2048,
        recommended_ctx: 4096,
        tags: Vec::new(),
        hf_repo: "test/model".into(),
        filename: filename.into(),
        sha256: sha.into(),
                vision: false,
        mmproj_filename: String::new(),
        mmproj_size_gb: 0.0,
        capabilities: Vec::new(),
        moe: false,
        active_size_gb: 0.0,
        active_params_b: 0.0,
        moe_experts_total: 0,
        default_sampling: crate::catalog::Sampling { temperature: 0.7, top_p: 0.9 },
    }
}

fn job(path: &Path) -> Job {
    Job {
        progress: Mutex::new(Progress {
            id: "test-entry".into(),
            filename: path.file_name().unwrap().to_string_lossy().to_string(),
            status: "downloading".into(),
            done_bytes: 0,
            total_bytes: 0,
            speed_bps: 0,
            error: String::new(),
            path: path.display().to_string(),
        }),
        cancel: AtomicBool::new(false),
        pause: AtomicBool::new(false),
        last_emit: Mutex::new(Instant::now()),
    }
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("weft-dl-{tag}-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test]
async fn a_half_downloaded_part_file_resumes_and_verifies() {
    let body = payload(200_000);
    let server = range_server(body.clone(), true);
    let dir = temp_dir("resume");
    let final_path = dir.join("model.gguf");
    let part = part_path(&final_path);
    std::fs::write(&part, &body[..80_000]).unwrap();

    let job = job(&final_path);
    let url = format!("http://127.0.0.1:{}/model.gguf", server.port);
    let sha = sha256_hex(&body);
    run(&job, &url, &part, &final_path, &sha, None).await.expect("resume");

    assert!(!part.exists(), "the .part file is renamed away");
    assert_eq!(std::fs::read(&final_path).unwrap(), body, "no duplicated prefix");
    // run() stops at "verifying" on success; the spawned wrapper flips it to "done".
    assert_eq!(job.snapshot().status, "verifying");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_checksum_mismatch_is_refused_and_keeps_nothing() {
    let body = payload(50_000);
    let server = range_server(body.clone(), true);
    let dir = temp_dir("sha");
    let final_path = dir.join("model.gguf");
    let part = part_path(&final_path);
    let job = job(&final_path);
    let url = format!("http://127.0.0.1:{}/model.gguf", server.port);
    let wrong = "0".repeat(64);
    let error = run(&job, &url, &part, &final_path, &wrong, None).await.unwrap_err();
    assert!(error.contains("sha256 mismatch"), "{error}");
    assert!(part.exists(), "the caller removes the part file, not run()");
    assert!(!final_path.exists(), "a corrupt file must never look downloaded");
    let _ = std::fs::remove_file(&part);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_server_without_range_support_restarts_cleanly() {
    let body = payload(60_000);
    let server = range_server(body.clone(), false);
    let dir = temp_dir("norange");
    let final_path = dir.join("model.gguf");
    let part = part_path(&final_path);
    std::fs::write(&part, &body[..20_000]).unwrap();
    let job = job(&final_path);
    let url = format!("http://127.0.0.1:{}/model.gguf", server.port);
    run(&job, &url, &part, &final_path, "", None).await.expect("no range");
    assert_eq!(std::fs::read(&final_path).unwrap(), body);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn start_refuses_traversal_and_foreign_hosts_before_any_network_io() {
    let dl = Downloader::new();
    let dir = temp_dir("guard");
    let bad_name = entry("../evil.gguf", "");
    assert!(dl.start(&bad_name, "https://huggingface.co/x".into(), &dir, String::new(), None).is_err());

    let ok_name = entry("fine.gguf", "");
    let err = dl
        .start(&ok_name, "https://evil.example/x.gguf".into(), &dir, String::new(), None)
        .unwrap_err();
    assert!(err.contains("huggingface.co"), "{err}");
    assert!(dl.list().is_empty(), "a refused start leaves no job");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_existing_download_is_not_started_again() {
    let dl = Downloader::new();
    let dir = temp_dir("exists");
    let target = dir.join("fine.gguf");
    std::fs::write(&target, b"done").unwrap();
    let err = dl
        .start(&entry("fine.gguf", ""), "https://huggingface.co/x".into(), &dir, String::new(), None)
        .unwrap_err();
    assert!(err.contains("already downloaded"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hex_digest_matches_the_known_value() {
    // SHA-256("abc")
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}
