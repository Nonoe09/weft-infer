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
        "base_url": "http://192.168.1.102:8080",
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
