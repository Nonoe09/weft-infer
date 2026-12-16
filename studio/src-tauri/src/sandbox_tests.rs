// Kept next to the module so `sandbox.rs` stays readable.
mod tests {
    use crate::sandbox::*;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn temp_workspace(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "weft-sandbox-{tag}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn rejects_traversal_and_outside_absolute_paths() {
        let dir = temp_workspace("escape");
        let ws = Workspace::open(&dir).unwrap();
        assert!(matches!(ws.resolve("../secret"), Err(SandboxError::Escape(_))));
        assert!(matches!(ws.resolve("a/../../b"), Err(SandboxError::Escape(_))));
        assert!(matches!(ws.resolve("/etc/passwd"), Err(SandboxError::Escape(_))));
        assert!(matches!(ws.resolve("C:\\Windows"), Err(SandboxError::Escape(_))));
        assert!(ws.resolve("src/main.rs").unwrap().ends_with("src/main.rs"));
        let err = ws.resolve("/etc/passwd").unwrap_err().to_string();
        assert!(err.contains("outside the bound workspace"), "{err}");
        assert!(err.contains("Use a relative path inside the workspace"), "{err}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn accepts_absolute_paths_that_land_inside_the_workspace() {
        // The desktop bug: the model echoed the folder it had been given.
        let dir = temp_workspace("absolute-inside");
        let ws = Workspace::open(&dir).unwrap();
        let inside = dir.join("example.txt");
        let resolved = ws.resolve(&inside.to_string_lossy()).unwrap();
        // The root itself was canonicalised at open() (`/var` -> `/private/var`), so the
        // normalised result must be compared against the same real path.
        assert_eq!(resolved, ws.root().join("example.txt"), "in-workspace path is normalised");
        assert_eq!(ws.rel(&resolved), "example.txt");

        // A sibling directory with a shared prefix must still be refused.
        let sibling = dir.with_file_name(format!(
            "{}-sibling",
            dir.file_name().unwrap().to_string_lossy()
        ));
        fs::create_dir_all(&sibling).unwrap();
        assert!(matches!(
            ws.resolve(&sibling.join("x.txt").to_string_lossy()),
            Err(SandboxError::Escape(_))
        ));
        // `..` spelled inside an absolute path is normalised before the verdict.
        assert!(matches!(
            ws.resolve(&format!("{}/../x.txt", dir.display())),
            Err(SandboxError::Escape(_))
        ));
        fs::remove_dir_all(&dir).ok();
        fs::remove_dir_all(&sibling).ok();
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_escape() {
        let dir = temp_workspace("link");
        let outside = temp_workspace("outside");
        fs::write(outside.join("secret.txt"), "top secret").unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("link")).unwrap();
        let ws = Workspace::open(&dir).unwrap();
        assert!(matches!(ws.resolve("link/secret.txt"), Err(SandboxError::Escape(_))));
        assert!(matches!(ws.resolve("link/new-file.txt"), Err(SandboxError::Escape(_))));
        fs::remove_dir_all(&dir).ok();
        fs::remove_dir_all(&outside).ok();
    }

    #[test]
    fn strips_windows_verbatim_prefixes() {
        assert_eq!(strip_verbatim_string(r"\\?\C:\ws\a.txt"), r"C:\ws\a.txt");
        assert_eq!(strip_verbatim_string(r"\\?\UNC\host\share\a"), r"\\host\share\a");
        assert_eq!(strip_verbatim_string("/tmp/a"), "/tmp/a");
        assert_eq!(normalize_path_for_display(Path::new(r"\\?\C:\ws\a.txt")), r"C:\ws\a.txt");
        assert!(path_text_eq(r"\\?\C:\ws\a.txt", r"C:\ws\a.txt"));
        assert!(path_text_eq("/tmp/ws", "/tmp/ws"));
        assert!(!path_text_eq("/tmp/ws", "/tmp/other"));
    }

    #[tokio::test]
    async fn captures_exit_code_and_output() {
        let dir = temp_workspace("shell");
        let ws = Workspace::open(&dir).unwrap();
        let abort = Arc::new(AtomicBool::new(false));
        let ok = run_shell(&ws, "echo hello", Duration::from_secs(10), abort.clone())
            .await
            .unwrap();
        assert_eq!(ok.exit_code, 0);
        assert!(ok.stdout.contains("hello"));

        let bad = run_shell(&ws, "exit 3", Duration::from_secs(10), abort)
            .await
            .unwrap();
        assert_eq!(bad.exit_code, 3);
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn enforces_the_timeout() {
        let dir = temp_workspace("timeout");
        let ws = Workspace::open(&dir).unwrap();
        let abort = Arc::new(AtomicBool::new(false));
        let out = run_shell(&ws, "sleep 5", Duration::from_millis(300), abort)
            .await
            .unwrap();
        assert!(out.timed_out);
        assert!(out.duration_ms < 3_000);
        fs::remove_dir_all(&dir).ok();
    }
}
