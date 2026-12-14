// Live-engine checks for the desktop HTTP proxy. Ignored by default because they need a
// reachable Weft server and its key:
//
//   WEFT_REAL_BASE=http://192.168.1.102:8080 WEFT_REAL_KEY=$(cat /tmp/key) \
//     cargo test --test real_engine -- --ignored --nocapture

use std::collections::HashMap;

use weft_studio_lib::models::Profile;
use weft_studio_lib::proxy::forward;

fn live_profile(key: &str) -> Profile {
    let base = std::env::var("WEFT_REAL_BASE").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
    Profile {
        id: "live".into(),
        name: "live".into(),
        base_url: base,
        api_key: key.to_string(),
        is_active: true,
        kind: weft_studio_lib::models::ProfileKind::Weft,
        default_model: String::new(),
        created_at: 0,
        updated_at: 0,
    }
}

#[tokio::test]
#[ignore = "needs WEFT_REAL_BASE / WEFT_REAL_KEY"]
async fn proxy_attaches_the_profile_key_to_every_view() {
    let key = std::env::var("WEFT_REAL_KEY").expect("set WEFT_REAL_KEY");
    let client = reqwest::Client::new();
    let profile = live_profile(&key);

    let health = forward(&client, &profile, "GET", "/health", None, None).await.unwrap();
    assert_eq!(health.status, 200, "GET /health: {}", health.body);
    assert!(health.body.contains("\"status\""));

    for path in ["/v1/models", "/v1/system/telemetry", "/v1/models/local", "/v1/system/cluster"] {
        let response = forward(&client, &profile, "GET", path, None, None).await.unwrap();
        assert_eq!(response.status, 200, "GET {path}: {}", response.body);
        assert!(!response.body.is_empty(), "GET {path} returned an empty body");
    }

    // A wrong host (different profile) must not inherit the key.
    let no_key = Profile { api_key: String::new(), ..live_profile(&key) };
    let unauthorized = forward(&client, &no_key, "GET", "/v1/system/telemetry", None, None)
        .await
        .unwrap();
    assert_eq!(unauthorized.status, 401, "an empty key must be rejected by the engine");
}

#[tokio::test]
#[ignore = "needs WEFT_REAL_BASE / WEFT_REAL_KEY"]
async fn proxy_forwards_json_bodies() {
    let key = std::env::var("WEFT_REAL_KEY").expect("set WEFT_REAL_KEY");
    let client = reqwest::Client::new();
    let profile = live_profile(&key);
    let body = serde_json::json!({
        "model": "whatever",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "stream": false
    });
    let response = forward(
        &client,
        &profile,
        "POST",
        "/v1/chat/completions",
        Some(HashMap::new()),
        Some(body),
    )
    .await
    .unwrap();
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(response.body.contains("chat.completion"));
}
