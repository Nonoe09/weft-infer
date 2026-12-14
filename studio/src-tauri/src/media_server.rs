// Local loopback media server for Range-capable <video> playback.
//
// Binds 127.0.0.1:<random port>, requires a one-time random token, and refuses every
// path outside the two sandbox roots: AppData `attachments/` and the bound workspace's
// `weft_media/` directory. Supports GET/HEAD with single-range HTTP 206 responses.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::attachments::{mime_for_ext, sniff, Store};

const MAX_HEADER_BYTES: usize = 16 * 1024;

pub struct MediaServer {
    port: u16,
    token: String,
    store: Arc<Store>,
}

impl MediaServer {
    pub fn start(store: Arc<Store>) -> Result<Arc<Self>, String> {
        let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|e| format!("media bind: {e}"))?;
        let port = listener.local_addr().map_err(|e| format!("media addr: {e}"))?.port();
        let token = format!(
            "{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        );
        let server = Arc::new(Self { port, token, store });
        let worker = server.clone();
        std::thread::Builder::new()
            .name("weft-media-http".into())
            .spawn(move || {
                for stream in listener.incoming().flatten() {
                    let srv = worker.clone();
                    let _ = std::thread::Builder::new()
                        .name("weft-media-req".into())
                        .spawn(move || {
                            let _ = srv.handle(stream);
                        });
                }
            })
            .map_err(|e| format!("media thread: {e}"))?;
        Ok(server)
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    /// Builds an authenticated loopback URL for `path` after checking the whitelist.
    pub fn url_for(&self, path: &str, workspace_root: &str) -> Result<String, String> {
        let real = self.store.resolve(path, workspace_root)?;
        if !self.allowed_path(&real, workspace_root)? {
            return Err("path is outside the media whitelist".into());
        }
        Ok(format!(
            "http://127.0.0.1:{}/media?token={}&path={}&root={}",
            self.port,
            self.token,
            pct_encode(path),
            pct_encode(workspace_root)
        ))
    }

    fn allowed_path(&self, real: &Path, workspace_root: &str) -> Result<bool, String> {
        let root = canonical_lenient(self.store.root());
        if real == root || real.starts_with(&root) {
            return Ok(true);
        }
        if !workspace_root.trim().is_empty() {
            let wr = canonical_lenient(Path::new(workspace_root));
            let media = canonical_lenient(&wr.join("weft_media"));
            if real == media || real.starts_with(&media) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn handle(&self, mut stream: TcpStream) -> std::io::Result<()> {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        let request = match read_request(&mut stream) {
            Some(req) => req,
            None => return write_status(&mut stream, 400, "Bad Request", "bad request"),
        };
        let (method, target, headers) = request;
        if method == "OPTIONS" {
            let head = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, HEAD, OPTIONS\r\nAccess-Control-Allow-Headers: Range\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            stream.write_all(head.as_bytes())?;
            return Ok(());
        }
        if method != "GET" && method != "HEAD" {
            return write_status(&mut stream, 405, "Method Not Allowed", "method not allowed");
        }
        let (path_only, query) = match target.split_once('?') {
            Some((p, q)) => (p, q),
            None => (target.as_str(), ""),
        };
        if path_only != "/media" {
            return write_status(&mut stream, 404, "Not Found", "not found");
        }
        let mut token = String::new();
        let mut path = String::new();
        let mut root = String::new();
        for pair in query.split('&') {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            match k {
                "token" => token = pct_decode(v),
                "path" => path = pct_decode(v),
                "root" => root = pct_decode(v),
                _ => {}
            }
        }
        if !constant_time_eq(token.as_bytes(), self.token.as_bytes()) {
            return write_status(&mut stream, 403, "Forbidden", "invalid token");
        }
        let real = match self.store.resolve(&path, &root) {
            Ok(p) => p,
            Err(_) => return write_status(&mut stream, 403, "Forbidden", "path denied"),
        };
        match self.allowed_path(&real, &root) {
            Ok(true) => {}
            _ => return write_status(&mut stream, 403, "Forbidden", "path denied"),
        }
        if !real.is_file() {
            return write_status(&mut stream, 404, "Not Found", "not found");
        }
        let len = match fs::metadata(&real) {
            Ok(m) => m.len(),
            Err(_) => return write_status(&mut stream, 404, "Not Found", "not found"),
        };
        let mime = detect_mime(&real);
        let range = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("range"))
            .map(|(_, v)| v.trim().to_string());
        let mut file = match File::open(&real) {
            Ok(f) => f,
            Err(_) => return write_status(&mut stream, 404, "Not Found", "not found"),
        };
        if let Some(spec) = range {
            match parse_range(&spec, len) {
                Some((start, end)) => {
                    let part_len = end - start + 1;
                    let head = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Type: {mime}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Expose-Headers: Content-Range, Accept-Ranges\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end}/{len}\r\nContent-Length: {part_len}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
                    );
                    stream.write_all(head.as_bytes())?;
                    if method != "HEAD" {
                        file.seek(SeekFrom::Start(start))?;
                        stream_range(&mut stream, &mut file, part_len)?;
                    }
                    return Ok(());
                }
                None => {
                    let head = format!(
                        "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{len}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    stream.write_all(head.as_bytes())?;
                    return Ok(());
                }
            }
        }
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Expose-Headers: Content-Range, Accept-Ranges\r\nAccept-Ranges: bytes\r\nContent-Length: {len}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(head.as_bytes())?;
        if method != "HEAD" {
            stream_range(&mut stream, &mut file, len)?;
        }
        Ok(())
    }
}

fn read_request(stream: &mut TcpStream) -> Option<(String, String, Vec<(String, String)>)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return None;
        }
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines = text.split("\r\n");
    let first = lines.next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_string();
    let target = parts.next()?.to_string();
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    Some((method, target, headers))
}

fn parse_range(spec: &str, len: u64) -> Option<(u64, u64)> {
    let rest = spec.strip_prefix("bytes=")?;
    if rest.contains(',') || len == 0 {
        return None;
    }
    let (a, b) = rest.split_once('-')?;
    if a.is_empty() {
        let suffix: u64 = b.parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = len.saturating_sub(suffix);
        return Some((start, len - 1));
    }
    let start: u64 = a.parse().ok()?;
    if start >= len {
        return None;
    }
    let end = if b.is_empty() { len - 1 } else { b.parse::<u64>().ok()?.min(len - 1) };
    if start > end {
        return None;
    }
    Some((start, end))
}

fn stream_range(stream: &mut TcpStream, file: &mut File, mut remaining: u64) -> std::io::Result<()> {
    let mut buf = [0u8; 64 * 1024];
    while remaining > 0 {
        let want = remaining.min(buf.len() as u64) as usize;
        let n = file.read(&mut buf[..want])?;
        if n == 0 {
            break;
        }
        stream.write_all(&buf[..n])?;
        remaining -= n as u64;
    }
    Ok(())
}

fn write_status(stream: &mut TcpStream, code: u16, status: &str, body: &str) -> std::io::Result<()> {
    let response = format!(
        "HTTP/1.1 {code} {status}\r\nContent-Type: text/plain\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes())
}

fn detect_mime(path: &Path) -> String {
    let mut head = [0u8; 16];
    let read = File::open(path)
        .and_then(|mut f| f.read(&mut head))
        .unwrap_or(0);
    match sniff(&head[..read]) {
        Some((mime, _)) => mime.to_string(),
        None => mime_for_ext(path).to_string(),
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn canonical_lenient(path: &Path) -> PathBuf {
    let cleaned = path
        .canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_string();
    PathBuf::from(cleaned)
}

fn pct_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for b in input.bytes() {
        let keep = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if keep {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn pct_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}
