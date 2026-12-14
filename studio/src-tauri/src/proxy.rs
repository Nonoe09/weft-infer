// Desktop HTTP proxy. The console talks to this instead of `fetch`, so the API key lives
// only in Rust and is attached to requests for the *active* profile. The caller can only
// choose a path on that profile's base_url, never a different host.

use std::collections::HashMap;
use std::time::Duration;

use serde_json::Value;

use crate::models::{Profile, ProxyResponse};

const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

pub async fn forward(
    client: &reqwest::Client,
    profile: &Profile,
    method: &str,
    path: &str,
    headers: Option<HashMap<String, String>>,
    body: Option<Value>,
) -> Result<ProxyResponse, String> {
    validate_path(path)?;
    let method = method.to_ascii_uppercase();
    if !matches!(method.as_str(), "GET" | "POST" | "PUT" | "PATCH" | "DELETE") {
        return Err(format!("method {method} is not allowed"));
    }
    let url = format!("{}{}", profile.base_url.trim_end_matches('/'), path);
    let mut request = client
        .request(
            reqwest::Method::from_bytes(method.as_bytes()).map_err(|e| e.to_string())?,
            &url,
        )
        .timeout(Duration::from_secs(120));

    if !profile.api_key.is_empty() {
        request = request.header(reqwest::header::AUTHORIZATION, format!("Bearer {}", profile.api_key));
    }
    for (name, value) in headers.unwrap_or_default() {
        let lower = name.to_ascii_lowercase();
        // Never let JavaScript override the credential or transport-level headers.
        if matches!(
            lower.as_str(),
            "authorization" | "host" | "content-length" | "connection" | "cookie" | "origin" | "referer"
        ) {
            continue;
        }
        let Ok(header) = reqwest::header::HeaderName::from_bytes(name.as_bytes()) else { continue };
        let Ok(header_value) = reqwest::header::HeaderValue::from_str(&value) else { continue };
        request = request.header(header, header_value);
    }
    if let Some(body) = body {
        if method != "GET" && method != "DELETE" {
            request = request.json(&body);
        }
    }

    let response = request.send().await.map_err(|e| format!("profile request failed: {e}"))?;
    let status = response.status().as_u16();
    let mut out_headers = HashMap::new();
    for (name, value) in response.headers() {
        if let Ok(text) = value.to_str() {
            out_headers.insert(name.as_str().to_string(), text.to_string());
        }
    }
    let bytes = response.bytes().await.map_err(|e| format!("profile response failed: {e}"))?;
    if bytes.len() > MAX_RESPONSE_BYTES {
        return Err("profile response is larger than 4 MB".into());
    }
    Ok(ProxyResponse {
        status,
        headers: out_headers,
        body: String::from_utf8_lossy(&bytes).to_string(),
    })
}

fn validate_path(path: &str) -> Result<(), String> {
    if !path.starts_with('/') {
        return Err("proxy path must start with /".into());
    }
    if path.starts_with("//") || path.contains("://") || path.contains('\\') {
        return Err("proxy path must stay on the profile host".into());
    }
    if path.contains('\n') || path.contains('\r') || path.contains('\0') {
        return Err("proxy path contains control characters".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Profile;
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    async fn echo_server() -> (String, Arc<tokio::sync::Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let log = seen.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else { break };
                let log = log.clone();
                tokio::spawn(async move {
                    let request = read_request(&mut socket).await;
                    log.lock().await.push(request.head.clone());
                    let auth = request
                        .head
                        .lines()
                        .find_map(|line| {
                            line.to_lowercase()
                                .starts_with("authorization:")
                                .then(|| line.splitn(2, ':').nth(1).unwrap_or("").trim().to_string())
                        })
                        .unwrap_or_default();
                    let payload = serde_json::json!({
                        "auth": auth,
                        "method": request.method,
                        "path": request.path,
                        "body": request.body,
                    })
                    .to_string();
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        payload.len(),
                        payload
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        (format!("http://{addr}"), seen)
    }

    struct Request {
        head: String,
        method: String,
        path: String,
        body: String,
    }

    async fn read_request(socket: &mut TcpStream) -> Request {
        let mut data = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            let n = socket.read(&mut buf).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            data.extend_from_slice(&buf[..n]);
            if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&data[..pos]).to_string();
                let length = head
                    .lines()
                    .find_map(|line| {
                        line.to_lowercase()
                            .strip_prefix("content-length:")
                            .and_then(|value| value.trim().parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                while data.len() < pos + 4 + length {
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    data.extend_from_slice(&buf[..n]);
                }
                let first = head.lines().next().unwrap_or("").to_string();
                let mut parts = first.split_whitespace();
                let method = parts.next().unwrap_or("").to_string();
                let path = parts.next().unwrap_or("").to_string();
                return Request {
                    head,
                    method,
                    path,
                    body: String::from_utf8_lossy(&data[pos + 4..]).to_string(),
                };
            }
        }
        Request { head: String::new(), method: String::new(), path: String::new(), body: String::new() }
    }

    fn profile(base_url: &str) -> Profile {
        Profile {
            id: "p".into(),
            name: "qa".into(),
            base_url: base_url.to_string(),
            api_key: "sk-test".into(),
            is_active: true,
            kind: crate::models::ProfileKind::Weft,
            default_model: String::new(),
            created_at: 0,
            updated_at: 0,
        }
    }

    #[tokio::test]
    async fn attaches_the_key_and_forwards_the_body() {
        let (base, seen) = echo_server().await;
        let client = reqwest::Client::new();
        let response = forward(
            &client,
            &profile(&base),
            "POST",
            "/v1/chat/completions",
            Some(HashMap::from([("X-Weft-Test".to_string(), "1".to_string())])),
            Some(serde_json::json!({"model": "m"})),
        )
        .await
        .unwrap();
        assert_eq!(response.status, 200);
        let body: Value = serde_json::from_str(&response.body).unwrap();
        assert_eq!(body["auth"], "Bearer sk-test");
        assert_eq!(body["method"], "POST");
        assert_eq!(body["path"], "/v1/chat/completions");
        assert!(body["body"].as_str().unwrap().contains("\"model\":\"m\""));
        assert!(seen.lock().await[0].contains("x-weft-test: 1"));
    }

    #[tokio::test]
    async fn rejects_host_switching_and_unknown_methods() {
        let (base, _) = echo_server().await;
        let client = reqwest::Client::new();
        let p = profile(&base);
        assert!(forward(&client, &p, "GET", "http://evil.test/", None, None).await.is_err());
        assert!(forward(&client, &p, "GET", "//evil.test/", None, None).await.is_err());
        assert!(forward(&client, &p, "GET", "/v1\\..\\x", None, None).await.is_err());
        assert!(forward(&client, &p, "TRACE", "/v1/models", None, None).await.is_err());
    }

    #[tokio::test]
    async fn does_not_forward_a_caller_authorization_header() {
        let (base, _) = echo_server().await;
        let client = reqwest::Client::new();
        let response = forward(
            &client,
            &profile(&base),
            "GET",
            "/health",
            Some(HashMap::from([("Authorization".to_string(), "Bearer wrong".to_string())])),
            None,
        )
        .await
        .unwrap();
        let body: Value = serde_json::from_str(&response.body).unwrap();
        assert_eq!(body["auth"], "Bearer sk-test");
    }
}
