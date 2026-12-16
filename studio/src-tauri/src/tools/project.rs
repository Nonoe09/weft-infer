// Project orientation: build markers, git state, docs and a compact stack summary.

use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use super::fs_tools::is_noise;
use super::{ToolCtx, ToolOutcome, ToolResult};
use crate::models::WorkspaceSummary;
use crate::sandbox::run_shell;
use crate::util::truncate_middle;

pub fn stack_markers(root: &Path) -> Vec<String> {
    let markers = [
        ("Cargo.toml", "Rust / Cargo"),
        ("package.json", "Node / TypeScript"),
        ("CMakeLists.txt", "CMake / C++"),
        ("pyproject.toml", "Python"),
        ("requirements.txt", "Python"),
        ("go.mod", "Go"),
        ("pom.xml", "Java / Maven"),
        ("Makefile", "make"),
        ("Dockerfile", "Docker"),
        ("build.gradle", "Gradle"),
    ];
    markers
        .iter()
        .filter(|(file, _)| root.join(file).exists())
        .map(|(file, label)| format!("{label} ({file})"))
        .collect()
}

pub async fn git_snapshot(ctx: &ToolCtx) -> (String, Vec<String>) {
    let abort = Arc::new(AtomicBool::new(false));
    let branch = match run_shell(
        &ctx.workspace,
        "git rev-parse --abbrev-ref HEAD",
        Duration::from_secs(5),
        abort.clone(),
    )
    .await
    {
        Ok(out) if out.exit_code == 0 => out.stdout.trim().to_string(),
        _ => String::new(),
    };
    let status = match run_shell(&ctx.workspace, "git status --short", Duration::from_secs(5), abort).await {
        Ok(out) if out.exit_code == 0 => out
            .stdout
            .lines()
            .take(40)
            .map(|line| line.trim_end().to_string())
            .filter(|line| !line.is_empty())
            .collect(),
        _ => Vec::new(),
    };
    (branch, status)
}

/// Compact workspace header for the UI: stack, git state and docs, no file contents.
pub async fn workspace_summary(ctx: &ToolCtx) -> WorkspaceSummary {
    let root = ctx.workspace.root();
    let stack = stack_markers(root);
    let (git_branch, git_status) = git_snapshot(ctx).await;
    let docs = ["AGENTS.md", "CLAUDE.md", "README.md"]
        .iter()
        .filter(|name| root.join(name).is_file())
        .map(|name| name.to_string())
        .collect();
    let entries = fs::read_dir(root)
        .map(|iter| {
            iter.flatten()
                .filter(|e| !is_noise(&e.file_name().to_string_lossy()))
                .count()
        })
        .unwrap_or(0);
    WorkspaceSummary {
        root: crate::sandbox::normalize_path_for_display(root),
        stack,
        git_branch,
        git_status,
        docs,
        entries,
    }
}

fn read_head(root: &Path, rel: &str, limit: usize) -> Option<String> {
    let text = fs::read_to_string(root.join(rel)).ok()?;
    let mut out = String::new();
    for line in text.lines().take(limit) {
        out.push_str(line);
        out.push('\n');
    }
    Some(out)
}

pub async fn project_context(ctx: &ToolCtx) -> ToolResult {
    let root = ctx.workspace.root();
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!(
        "workspace: {}",
        crate::sandbox::normalize_path_for_display(root)
    ));

    let stack = stack_markers(root);
    if stack.is_empty() {
        lines.push("stack: no build marker at the repository root".to_string());
    } else {
        lines.push(format!("stack: {}", stack.join(", ")));
    }

    let (branch, status) = git_snapshot(ctx).await;
    if !branch.is_empty() {
        lines.push(format!("git branch: {branch}"));
    }
    if status.is_empty() {
        lines.push("git status: clean or not a repository".to_string());
    } else {
        lines.push(format!("git status ({} changed):", status.len()));
        for entry in &status {
            lines.push(format!("  {entry}"));
        }
    }

    let mut top: Vec<String> = Vec::new();
    if let Ok(entries) = fs::read_dir(root) {
        let mut names: Vec<String> = entries
            .flatten()
            .map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                if e.path().is_dir() { format!("{name}/") } else { name }
            })
            .filter(|name| !is_noise(name.trim_end_matches('/')))
            .collect();
        names.sort();
        top = names.into_iter().take(40).collect();
    }
    lines.push(format!("top level: {}", top.join("  ")));

    for doc in ["AGENTS.md", "CLAUDE.md", "README.md"] {
        if let Some(head) = read_head(root, doc, 40) {
            lines.push(format!("--- {doc} (first 40 lines) ---\n{head}"));
        }
    }
    let text = lines.join("\n");
    let (text, _) = truncate_middle(&text, 14 * 1024);
    Ok(ToolOutcome {
        output: text,
        diff: None,
        media: None,
        summary: format!("project context: {}", stack.join(", ")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Db;
    use crate::models::PermissionMode;
    use crate::sandbox::Workspace;
    use std::sync::Mutex;

    fn ctx(root: &Path) -> ToolCtx {
        ToolCtx {
            workspace: Workspace::open(root).unwrap(),
            mode: PermissionMode::Ask,
            session_id: "s".into(),
            turn_id: "t".into(),
            todos: Arc::new(Mutex::new(Vec::new())),
            db: Arc::new(Db::memory().unwrap()),
            abort: Arc::new(AtomicBool::new(false)),
        }
    }

    #[tokio::test]
    async fn project_context_reports_stack_and_docs() {
        let dir = std::env::temp_dir().join(format!("weft-ctx-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("Cargo.toml"), "[package]\nname = \"x\"\n").unwrap();
        fs::write(dir.join("README.md"), "# Demo\n\nHello.\n").unwrap();
        fs::write(dir.join("src/lib.rs"), "pub fn x() {}\n").unwrap();
        let c = ctx(&dir);
        let out = project_context(&c).await.unwrap();
        assert!(out.output.contains("Rust / Cargo"));
        assert!(out.output.contains("README.md"));
        assert!(out.output.contains("# Demo"));

        let summary = workspace_summary(&c).await;
        let canonical = dir.canonicalize().unwrap();
        assert_eq!(
            summary.root,
            crate::sandbox::normalize_path_for_display(&canonical)
        );
        assert!(summary.stack.iter().any(|s| s.contains("Cargo")));
        assert!(summary.docs.contains(&"README.md".to_string()));
        assert!(summary.entries >= 2);
        fs::remove_dir_all(&dir).ok();
    }
}
