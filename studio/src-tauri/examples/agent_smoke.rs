// Real-engine smoke: drives the full ReAct loop against a live Weft server.
//
//   WEFT_SMOKE_BASE=http://192.168.1.102:8080 \
//   WEFT_SMOKE_KEY=$(cat /tmp/weft_dev_key.txt) \
//   cargo run --example agent_smoke
//
// It creates a throwaway git project in /tmp, asks the agent to fix a failing test,
// verifies with a real process, then reverts the turn and verifies the rollback.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};

use weft_studio_lib::agent::{Agent, AgentSink};
use weft_studio_lib::approval::{Approvals, Decision};
use weft_studio_lib::db::{messages, profiles, sessions, snapshots, Db};
use weft_studio_lib::models::{PermissionMode, ProfileInput};
use weft_studio_lib::runtime::SessionRuntime;
use weft_studio_lib::sandbox::Workspace;
use weft_studio_lib::tools::revert::revert_turn;

struct ConsoleSink;

impl AgentSink for ConsoleSink {
    fn emit(&self, event: &str, payload: Value) {
        if event != "agent:event" {
            return;
        }
        match payload["type"].as_str() {
            Some("delta") => {
                let text = payload["text"].as_str().unwrap_or("");
                if payload["kind"] == "content" {
                    print!("{text}");
                    use std::io::Write;
                    let _ = std::io::stdout().flush();
                }
            }
            Some("tool") => {
                let tool = &payload["tool"];
                println!(
                    "\n  [tool] {} {} · {} · {}ms",
                    tool["name"].as_str().unwrap_or("?"),
                    tool["args_summary"].as_str().unwrap_or(""),
                    tool["status"].as_str().unwrap_or(""),
                    tool["duration_ms"].as_u64().unwrap_or(0)
                );
                if let Some(diff) = tool["diff"]["diff"].as_str() {
                    for line in diff.lines().take(40) {
                        println!("    {line}");
                    }
                }
                if tool["status"] != "ok" {
                    for line in tool["output"].as_str().unwrap_or("").lines().take(3) {
                        println!("    ! {line}");
                    }
                }
            }
            Some("todos") => {
                let list = payload["todos"].as_array().cloned().unwrap_or_default();
                let done = list.iter().filter(|t| t["status"] == "completed").count();
                println!("\n  [todos] {done}/{}", list.len());
            }
            Some("approval") => {
                println!(
                    "\n  [approval] {} {}",
                    payload["request"]["tool_name"].as_str().unwrap_or("?"),
                    payload["request"]["command"].as_str().unwrap_or("")
                );
            }
            Some("compacted") => println!("\n  [context] compacted"),
            Some("turn_end") => {
                println!(
                    "\n  [turn] {} steps={} error={}",
                    payload["status"].as_str().unwrap_or("?"),
                    payload["steps"].as_u64().unwrap_or(0),
                    payload["error"].as_str().unwrap_or("")
                );
            }
            _ => {}
        }
    }
}

fn temp_project() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "weft_agent_smoke_{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("calc.py"),
        "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a * b\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("test_calc.py"),
        "from calc import add, mul\n\nassert add(2, 3) == 5, 'add is broken'\nassert mul(4, 5) == 20\nprint('all tests passed')\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("README.md"),
        "# Smoke project\n\nA tiny Python module with a deliberately broken `add`.\n",
    )
    .unwrap();
    for args in [
        vec!["init", "-q"],
        vec!["add", "-A"],
        vec!["-c", "user.email=smoke@weft.dev", "-c", "user.name=weft", "commit", "-qm", "seed"],
    ] {
        let _ = Command::new("git").args(args).current_dir(&dir).output();
    }
    dir
}

fn test_passes(dir: &PathBuf) -> bool {
    Command::new("python3")
        .arg("test_calc.py")
        .current_dir(dir)
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

fn git_dirty(dir: &PathBuf) -> String {
    Command::new("git")
        .args(["status", "--short"])
        .current_dir(dir)
        .output()
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .unwrap_or_default()
}

#[tokio::main]
async fn main() {
    let base = std::env::var("WEFT_SMOKE_BASE").unwrap_or_else(|_| "http://192.168.1.102:8080".into());
    let key = std::env::var("WEFT_SMOKE_KEY").expect("WEFT_SMOKE_KEY must be exported");
    assert!(!key.trim().is_empty(), "empty key");
    let dir = temp_project();
    println!("smoke project: {}", dir.display());
    println!("endpoint: {base}");

    let db = Arc::new(Db::memory().unwrap());
    let profile = profiles::upsert(
        &db,
        &ProfileInput {
            id: None,
            name: "smoke".into(),
            base_url: base.clone(),
            api_key: Some(key.clone()),
            kind: None,
            default_model: None,
        },
    )
    .unwrap();
    let session = sessions::create(&db, &profile.id, "").unwrap();
    sessions::update(
        &db,
        &session.id,
        &sessions::SessionPatch {
            workspace_root: Some(dir.to_string_lossy().to_string()),
            permission_mode: Some(PermissionMode::AutoEdit.as_str().to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    let runtime = Arc::new(SessionRuntime::default());
    let approvals = Arc::new(Approvals::new());
    let stop = Arc::new(AtomicBool::new(false));
    // Media is configured separately; the smoke run never generates any.
    let store = Arc::new(weft_studio_lib::attachments::Store::new(&dir.join("appdata")));
    let jobs = Arc::new(weft_studio_lib::media::jobs::MediaJobs::new(
        db.clone(),
        store.clone(),
        Arc::new(ConsoleSink),
    ));

    // The interactive UI would click Approve; the harness does it for shell commands only.
    let gate = {
        let approvals = approvals.clone();
        let stop = stop.clone();
        tokio::spawn(async move {
            while !stop.load(Ordering::SeqCst) {
                for id in approvals.pending_ids() {
                    approvals.resolve(&id, Decision::Approved { trust_prefix: None });
                }
                tokio::time::sleep(Duration::from_millis(80)).await;
            }
        })
    };

    let mut turn_ids: Vec<String> = Vec::new();
    let mut passed = test_passes(&dir);
    let prompts = [
        "Orient yourself: call project_context, then call read_file for calc.py and show me its exact content. Do not edit anything in this turn.",
        "Now fix the bug. Call edit_file on calc.py using the exact old_string you just read (the line `    return a - b`) and new_string `    return a + b`. Then call run_shell with command `python3 test_calc.py` and report the real exit code.",
        "The test still fails. Call read_file on calc.py again, fix the remaining difference with edit_file, then run `python3 test_calc.py` with run_shell.",
    ];

    for (index, prompt) in prompts.iter().enumerate() {
        if passed {
            break;
        }
        let turn = format!("turn_{}", index + 1);
        turn_ids.push(turn.clone());
        println!("\n=== user turn {} ===", index + 1);
        let agent = Agent {
            db: db.clone(),
            runtime: runtime.clone(),
            approvals: approvals.clone(),
            sink: Arc::new(ConsoleSink),
            mcp: Arc::new(weft_studio_lib::mcp::McpManager::new()),
            store: store.clone(),
            media: jobs.clone(),
        };
        let handle = tokio::spawn(agent.run(
            session.id.clone(),
            (*prompt).to_string(),
            turn,
            Vec::new(),
        ));
        let waited = tokio::time::timeout(Duration::from_secs(240), handle).await;
        if waited.is_err() {
            println!("\n[smoke] turn timed out");
            break;
        }
        passed = test_passes(&dir);
        println!("\n[smoke] test passes: {passed}");
    }

    stop.store(true, Ordering::SeqCst);
    let _ = gate.await;

    let turn_list = messages::list(&db, &session.id).unwrap();
    let tool_calls: Vec<String> = turn_list
        .iter()
        .flat_map(|m| m.tool_calls.iter().map(|c| format!("{} {}", c.name, c.arguments)))
        .collect();
    let snapshots_total: usize = turn_ids
        .iter()
        .map(|t| snapshots::count_for_turn(&db, &session.id, t).unwrap_or(0) as usize)
        .sum();

    let mut revert_reports = Vec::new();
    for turn in &turn_ids {
        let workspace = Workspace::open(&dir).unwrap();
        match revert_turn(&db, &workspace, &session.id, turn, false) {
            Ok(report) => revert_reports.push(report),
            Err(e) => println!("[smoke] revert {turn}: {e}"),
        }
    }
    let restored = std::fs::read_to_string(dir.join("calc.py")).unwrap_or_default();
    let reverted_test = !test_passes(&dir);

    println!("\n=== report ===");
    println!(
        "{}",
        json!({
            "endpoint": base,
            "turns": turn_ids.len(),
            "tool_calls": tool_calls.len(),
            "snapshots": snapshots_total,
            "fixed_before_revert": passed,
            "revert_restored_bug": reverted_test,
            "reverted_files": revert_reports.iter().map(|r| r.restored.clone()).collect::<Vec<_>>(),
            "restored_calc": restored,
            "git_dirty_after_revert": git_dirty(&dir),
        })
    );

    let _ = std::fs::remove_dir_all(&dir);
    println!("cleaned up {}", dir.display());
    if !passed {
        std::process::exit(2);
    }
}
