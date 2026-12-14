use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;

use crate::attachments::Store;
use crate::media_server::MediaServer;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("weft-media-{tag}-{}", uuid::Uuid::new_v4().simple()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn raw_request(port: u16, target: &str, extra: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let req = format!("GET {target} HTTP/1.1\r\nHost: 127.0.0.1\r\n{extra}\r\n");
    stream.write_all(req.as_bytes()).unwrap();
    let mut out = Vec::new();
    stream.read_to_end(&mut out).unwrap();
    String::from_utf8_lossy(&out).to_string()
}

#[test]
fn range_stream_206_and_whitelist_auth() {
    let base = temp_dir("range");
    let store = Arc::new(Store::new(&base));
    let workspace = base.join("workspace");
    let media_dir = workspace.join("weft_media");
    fs::create_dir_all(&media_dir).unwrap();
    let payload: Vec<u8> = (0..2048u32).map(|i| (i % 251) as u8).collect();
    let video = media_dir.join("clip.mp4");
    fs::write(&video, &payload).unwrap();
    let secret = workspace.join("secret.txt");
    fs::write(&secret, b"do not serve").unwrap();

    let server = MediaServer::start(store.clone()).unwrap();
    let url = server.url_for("weft_media/clip.mp4", &workspace.to_string_lossy()).unwrap();
    let target = url.split("127.0.0.1:").nth(1).unwrap();
    let target = format!("/{}", target.split_once('/').unwrap().1);

    let full = raw_request(server.port(), &target, "");
    assert!(full.starts_with("HTTP/1.1 200 OK"), "{full}");
    assert!(full.contains("Accept-Ranges: bytes"));
    assert!(full.contains("Content-Type: video/mp4"));
    assert!(full.contains("Content-Length: 2048"));

    let range = raw_request(server.port(), &target, "Range: bytes=10-19\r\n");
    assert!(range.starts_with("HTTP/1.1 206 Partial Content"), "{range}");
    assert!(range.contains("Content-Range: bytes 10-19/2048"));
    assert!(range.contains("Content-Length: 10"));
    let body = range.split("\r\n\r\n").nth(1).unwrap();
    assert_eq!(body.as_bytes(), &payload[10..=19]);

    let suffix = raw_request(server.port(), &target, "Range: bytes=-8\r\n");
    assert!(suffix.starts_with("HTTP/1.1 206 Partial Content"));
    assert!(suffix.contains("Content-Range: bytes 2040-2047/2048"));

    let bad = raw_request(server.port(), &target, "Range: bytes=9999-\r\n");
    assert!(bad.starts_with("HTTP/1.1 416"), "{bad}");

    let bad_token = target.replace(server.token(), "nope");
    let denied = raw_request(server.port(), &bad_token, "");
    assert!(denied.starts_with("HTTP/1.1 403"), "{denied}");

    assert!(server.url_for("secret.txt", &workspace.to_string_lossy()).is_err());
    assert!(server.url_for("weft_media/../../etc/passwd", &workspace.to_string_lossy()).is_err());
    let outside = format!("/media?token={}&path=secret.txt&root={}", server.token(), workspace.to_string_lossy());
    let outside_resp = raw_request(server.port(), &outside, "");
    assert!(outside_resp.starts_with("HTTP/1.1 403"), "{outside_resp}");
    let traversal = format!("/media?token={}&path=../secret.txt&root={}", server.token(), workspace.to_string_lossy());
    let traversal_resp = raw_request(server.port(), &traversal, "");
    assert!(traversal_resp.starts_with("HTTP/1.1 403"), "{traversal_resp}");

    let _ = fs::remove_dir_all(&base);
}
