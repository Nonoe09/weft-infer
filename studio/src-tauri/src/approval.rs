// Human-in-the-loop gate. A mutating tool parks on a oneshot channel until the webview
// approves or rejects it. Abort cancels the wait; deleting a session rejects everything
// still pending for that session.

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

struct Pending {
    session_id: String,
    sender: oneshot::Sender<Decision>,
}

#[derive(Default)]
pub struct Approvals {
    pending: Mutex<HashMap<String, Pending>>,
}

impl Approvals {
    pub fn new() -> Self {
        Self::default()
    }

    /// Called by the IPC command when the user clicks Approve/Reject.
    pub fn resolve(&self, id: &str, decision: Decision) -> bool {
        let pending = {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(id)
        };
        match pending {
            Some(pending) => pending.sender.send(decision).is_ok(),
            None => false,
        }
    }

    /// Reject every approval still waiting for a session that is being deleted.
    pub fn cancel_session(&self, session_id: &str) -> usize {
        let drained: Vec<Pending> = {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let ids: Vec<String> = guard
                .iter()
                .filter(|(_, pending)| pending.session_id == session_id)
                .map(|(id, _)| id.clone())
                .collect();
            ids.into_iter().filter_map(|id| guard.remove(&id)).collect()
        };
        let count = drained.len();
        for pending in drained {
            let _ = pending.sender.send(Decision::Rejected);
        }
        count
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
            guard.insert(
                request.id.clone(),
                Pending {
                    session_id: request.session_id.clone(),
                    sender: tx,
                },
            );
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

    fn request(id: &str, session: &str) -> ApprovalRequest {
        ApprovalRequest {
            id: id.into(),
            session_id: session.into(),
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
        approvals.pending.lock().unwrap().insert(
            "a".to_string(),
            Pending { session_id: "s".into(), sender: tx },
        );
        assert!(approvals.resolve("a", Decision::Rejected));
        assert!(matches!(rx.try_recv().unwrap(), Decision::Rejected));
        assert!(approvals.pending_ids().is_empty());
        assert!(!approvals.resolve("a", Decision::Rejected));
    }

    #[test]
    fn cancel_session_only_rejects_its_own_approvals() {
        let approvals = Approvals::new();
        let (tx_a, mut rx_a) = oneshot::channel();
        let (tx_b, mut rx_b) = oneshot::channel();
        {
            let mut guard = approvals.pending.lock().unwrap();
            guard.insert("a".into(), Pending { session_id: "s1".into(), sender: tx_a });
            guard.insert("b".into(), Pending { session_id: "s2".into(), sender: tx_b });
        }
        assert_eq!(approvals.cancel_session("s1"), 1);
        assert!(matches!(rx_a.try_recv().unwrap(), Decision::Rejected));
        assert!(rx_b.try_recv().is_err(), "other session must stay pending");
        assert_eq!(approvals.pending_ids(), vec!["b".to_string()]);
    }

    #[tokio::test]
    async fn ask_returns_when_resolved() {
        let approvals = Arc::new(Approvals::new());
        let view = approvals.clone();
        let handle = tokio::spawn(async move {
            view.ask(request("x", "s"), Arc::new(AtomicBool::new(false)), |_| {}).await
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
        let decision = approvals.ask(request("y", "s"), abort, |_| {}).await;
        assert!(matches!(decision, Decision::Rejected));
        assert!(approvals.pending_ids().is_empty());
    }
}
