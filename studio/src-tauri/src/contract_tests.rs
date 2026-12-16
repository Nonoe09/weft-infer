// Frozen copies of the JSON `web/src/api/desktop.ts` sends through `invoke`.
//
// Tauri renames *top-level* command arguments to camelCase by default (`sessionId`,
// `approvalId`, ...), which the real-webview E2E run covers. Nested structs are plain
// serde and stay snake_case, so those are pinned here: `deny_unknown_fields` turns a
// `workspaceRoot`-style mismatch into a visible error instead of a silent no-op that
// leaves the UI thinking a folder is bound.

use serde_json::json;

use crate::db::sessions::SessionPatch;
use crate::models::{PermissionMode, ProfileInput};

#[test]
fn session_patch_accepts_every_key_the_ui_sends() {
    let full: SessionPatch = serde_json::from_value(json!({
        "title": "Fix the parser",
        "profile_id": "prof_1",
        "model": "",
        "system_prompt": "be terse",
        "params_json": "{\"temperature\":0.3}",
        "workspace_root": "",
        "permission_mode": "auto_edit",
    }))
    .expect("the full patch the session dialogs send must deserialize");
    assert_eq!(full.workspace_root.as_deref(), Some(""));
    assert_eq!(full.permission_mode.as_deref(), Some("auto_edit"));
    assert_eq!(full.model.as_deref(), Some(""));

    // Every call site sends a partial object.
    let partial: SessionPatch = serde_json::from_value(json!({ "title": "New session" })).unwrap();
    assert_eq!(partial.title.as_deref(), Some("New session"));
    assert!(partial.workspace_root.is_none());

    let unbind: SessionPatch = serde_json::from_value(json!({ "workspace_root": "" })).unwrap();
    assert_eq!(unbind.workspace_root.as_deref(), Some(""));
}

#[test]
fn camel_case_patch_keys_are_rejected_loudly() {
    // The exact class of bug that made "bind a folder" silently do nothing.
    let err = serde_json::from_value::<SessionPatch>(json!({ "workspaceRoot": "/tmp/ws" }))
        .expect_err("a camelCase nested key must not be ignored");
    assert!(err.to_string().contains("workspaceRoot"), "unexpected error: {err}");
}

#[test]
fn profile_input_matches_the_dialog_payload() {
    // `api_key: undefined` is dropped by JSON.stringify; the key is kept on edit.
    let create: ProfileInput = serde_json::from_value(json!({
        "name": "2090",
        "base_url": "http://server.example:8080",
        "api_key": "sk-test",
    }))
    .unwrap();
    assert_eq!(create.api_key.as_deref(), Some("sk-test"));

    let edit: ProfileInput = serde_json::from_value(json!({
        "id": "prof_1",
        "name": "Local",
        "base_url": "http://127.0.0.1:8080",
    }))
    .unwrap();
    assert!(edit.api_key.is_none(), "omitting the key must keep the stored one");
}

#[test]
fn profile_input_accepts_the_dual_mode_fields() {
    use crate::models::{ProfileInput, ProfileKind};

    let compat: ProfileInput = serde_json::from_value(json!({
        "name": "Ollama",
        "base_url": "http://127.0.0.1:11434",
        "kind": "openai_compat",
        "default_model": "qwen2.5:7b",
    }))
    .unwrap();
    assert!(matches!(compat.kind, Some(ProfileKind::OpenAiCompat)));
    assert_eq!(compat.default_model.as_deref(), Some("qwen2.5:7b"));

    // Omitted -> keeps the old behaviour (weft, no pinned model).
    let plain: ProfileInput =
        serde_json::from_value(json!({"name": "w", "base_url": "http://x"})).unwrap();
    assert!(plain.kind.is_none() && plain.default_model.is_none());

    // The dialog sends snake_case; a camelCase nested key must fail loudly.
    let err = serde_json::from_value::<ProfileInput>(json!({
        "name": "w", "base_url": "http://x", "defaultModel": "m"
    }))
    .expect_err("defaultModel must not be silently ignored");
    assert!(err.to_string().contains("defaultModel"), "{err}");
}

#[test]
fn mcp_input_matches_the_dialog_payload() {
    use crate::models::McpServerInput;

    let stdio: McpServerInput = serde_json::from_value(json!({
        "name": "files",
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
        "env": {"TOKEN": "secret"},
        "enabled": true,
    }))
    .unwrap();
    assert_eq!(stdio.transport, "stdio");
    assert_eq!(stdio.args.len(), 3);
    assert_eq!(stdio.env.unwrap().get("TOKEN").map(String::as_str), Some("secret"));

    // `undefined` fields disappear from JSON.stringify; the Input must tolerate that.
    let http: McpServerInput = serde_json::from_value(json!({
        "name": "remote", "transport": "http", "url": "https://example.com/mcp"
    }))
    .unwrap();
    assert!(http.args.is_empty() && http.env.is_none() && http.headers.is_none());

    let err = serde_json::from_value::<McpServerInput>(json!({
        "name": "x", "transport": "stdio", "command": "c", "argsJson": "[]"
    }))
    .expect_err("argsJson is not part of the contract");
    assert!(err.to_string().contains("argsJson"), "{err}");
}

#[test]
fn permission_modes_round_trip() {
    for (wire, expected) in [
        ("plan", PermissionMode::Plan),
        ("ask", PermissionMode::Ask),
        ("auto_edit", PermissionMode::AutoEdit),
    ] {
        assert_eq!(PermissionMode::parse(wire), expected);
        assert_eq!(expected.as_str(), wire);
    }
}

#[cfg(not(feature = "qa-harness"))]
#[test]
fn the_release_build_has_no_qa_injector() {
    // `qa.rs` is behind `#[cfg(feature = "qa-harness")]`, so this test itself only proves
    // the wiring: a default `cargo test` / `cargo tauri build` never compiles the injector.
    assert!(!cfg!(feature = "qa-harness"));
}
