// Remote catalog refresh with mirror fallbacks and sanitized status messages. Network
// errors and URLs never reach the UI: offline downloads keep the built-in catalog.

use std::time::Duration;

pub const DEFAULT_CATALOG_URLS: [&str; 2] = [
    "https://raw.githubusercontent.com/Nonoe09/weft-infer/main/studio/src-tauri/resources/model_catalog.json",
    "https://cdn.jsdelivr.net/gh/Nonoe09/weft-infer@main/studio/src-tauri/resources/model_catalog.json",
];

/// Ordered candidate URLs. A user override replaces the built-in mirrors.
pub fn candidate_urls() -> Vec<String> {
    if let Ok(value) = std::env::var("WEFT_CATALOG_URL") {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            return vec![trimmed.to_string()];
        }
    }
    DEFAULT_CATALOG_URLS.iter().map(|url| (*url).to_string()).collect()
}

pub fn success_message(models: usize) -> String {
    format!("updated {models} models")
}

pub fn failure_message() -> String {
    "catalog offline; using built-in catalog".to_string()
}

/// Try each candidate mirror in order. Returns the first valid catalog body; any failure
/// (timeout, DNS, HTTP error, malformed JSON) is collapsed into `None`.
pub async fn fetch_valid(client: &reqwest::Client, urls: &[String]) -> Option<String> {
    for url in urls {
        let response = match client
            .get(url)
            .timeout(Duration::from_secs(4))
            .send()
            .await
        {
            Ok(resp) => resp,
            Err(_) => continue,
        };
        if !response.status().is_success() {
            continue;
        }
        let body = match response.text().await {
            Ok(text) => text,
            Err(_) => continue,
        };
        match crate::catalog::parse(&body) {
            Ok(models) if !models.is_empty() => return Some(body),
            _ => continue,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sources_include_a_mirror_and_prefer_no_credentials() {
        assert!(DEFAULT_CATALOG_URLS.len() >= 2);
        assert!(candidate_urls().iter().all(|url| url.starts_with("https://")));
        assert!(DEFAULT_CATALOG_URLS.iter().all(|url| !url.contains("token=") && !url.contains("ghp_")));
    }

    #[test]
    fn catalog_update_messages_are_short_and_never_leak_reqwest_or_urls() {
        let failed = failure_message();
        assert!(failed.contains("built-in"));
        assert!(!failed.contains("http"));
        assert!(!failed.contains("reqwest"));
        assert!(!failed.contains("error:"));
        assert_eq!(success_message(17), "updated 17 models");
        assert!(failure_message().len() < 80);
    }
}
