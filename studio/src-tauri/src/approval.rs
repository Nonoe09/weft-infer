// Human-in-the-loop gate. A mutating tool parks on a oneshot channel until the webview
// approves or rejects it. Abort cancels the wait immediately.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::oneshot;

use crate::models::ApprovalRequest;

const APPROVAL_TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Debug, Clone)]
pub enum Decision {
    Approved { trust_prefix: Option<String> },
    Rejected,
}

#[derive(Default)]
pub struct Approvals {
    pending: Mutex<HashMap<String, oneshot::Sender<Decision>>>,
}

impl Approvals {
    pub fn new() -> Self {
        Self::default()
    }

    /// Called by the IPC command when the user clicks Approve/Reject.
    pub fn resolve(&self, id: &str, decision: Decision) -> bool {
        let sender = {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(id)
        };
        match sender {
            Some(tx) => tx.send(decision).is_ok(),
            None => false,
        }
    }

    pub fn pending_ids(&self) -> Vec<String> {
        let guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        guard.keys().cloned().collect()
    }

    fn cancel(&self, id: &str) {
        let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(id);
    }

    pub async fn ask<F>(
        &self,
        request: ApprovalRequest,
        abort: Arc<AtomicBool>,
        announce: F,
    ) -> Decision
    where
        F: FnOnce(&ApprovalRequest),
    {
        let (tx, mut rx) = oneshot::channel();
        {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            guard.insert(request.id.clone(), tx);
        }
        announce(&request);
        let started = Instant::now();
        loop {
            tokio::select! {
                decided = &mut rx => {
                    return decided.unwrap_or(Decision::Rejected);
                }
                _ = tokio::time::sleep(Duration::from_millis(150)) => {
                    if abort.load(Ordering::SeqCst) || started.elapsed() > APPROVAL_TIMEOUT {
                        self.cancel(&request.id);
                        return Decision::Rejected;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ApprovalRequest;

    fn request(id: &str) -> ApprovalRequest {
        ApprovalRequest {
            id: id.into(),
            session_id: "s".into(),
            turn_id: "t".into(),
            tool_name: "run_shell".into(),
            path: String::new(),
            command: "cargo test".into(),
            args_summary: "cargo test".into(),
            diff: String::new(),
            added: 0,
            removed: 0,
            trustable: true,
        }
    }

    #[test]
    fn resolve_delivers_and_clears_the_slot() {
        let approvals = Approvals::new();
        let (tx, mut rx) = oneshot::channel();
        approvals
            .pending
            .lock()
            .unwrap()
            .insert("a".to_string(), tx);
        assert!(approvals.resolve("a", Decision::Rejected));
        assert!(matches!(rx.try_recv().unwrap(), Decision::Rejected));
        assert!(approvals.pending_ids().is_empty());
        assert!(!approvals.resolve("a", Decision::Rejected));
    }

    #[tokio::test]
    async fn ask_returns_when_resolved() {
        let approvals = Arc::new(Approvals::new());
        let view = approvals.clone();
        let handle = tokio::spawn(async move {
            view.ask(request("x"), Arc::new(AtomicBool::new(false)), |_| {}).await
        });
        for _ in 0..50 {
            if approvals.pending_ids().contains(&"x".to_string()) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(approvals.resolve("x", Decision::Approved { trust_prefix: None }));
        assert!(matches!(handle.await.unwrap(), Decision::Approved { .. }));
    }

    #[tokio::test]
    async fn abort_rejects_without_a_human() {
        let approvals = Approvals::new();
        let abort = Arc::new(AtomicBool::new(true));
        let decision = approvals.ask(request("y"), abort, |_| {}).await;
        assert!(matches!(decision, Decision::Rejected));
        assert!(approvals.pending_ids().is_empty());
    }
}
