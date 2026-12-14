// Per-session cooperative cancellation. The atomic flag stays compatible with tools
// that poll it, while a tokio::sync::watch channel wakes every pending async I/O
// (connect, first byte, stream chunk, compaction, tool/approval waits) immediately.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tokio::sync::watch;

#[derive(Clone)]
pub struct CancelSignal {
    flag: Arc<AtomicBool>,
    tx: watch::Sender<bool>,
}

impl CancelSignal {
    pub fn new() -> Self {
        let (tx, _rx) = watch::channel(false);
        Self { flag: Arc::new(AtomicBool::new(false)), tx }
    }

    /// The polled atomic flag used by synchronous/half-sync tool helpers and approvals.
    pub fn flag(&self) -> Arc<AtomicBool> {
        self.flag.clone()
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        let _ = self.tx.send_replace(true);
    }

    pub fn reset(&self) {
        self.flag.store(false, Ordering::SeqCst);
        let _ = self.tx.send_replace(false);
    }

    /// Resolves as soon as this signal is cancelled; wakes without polling.
    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let mut rx = self.tx.subscribe();
        loop {
            if *rx.borrow() || self.is_cancelled() {
                return;
            }
            if rx.changed().await.is_err() {
                if self.is_cancelled() {
                    return;
                }
                std::future::pending::<()>().await;
            }
        }
    }
}

impl Default for CancelSignal {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn cancel_wakes_a_pending_waiter_immediately() {
        let signal = CancelSignal::new();
        let waiter = tokio::spawn({
            let signal = signal.clone();
            async move { signal.cancelled().await }
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        signal.cancel();
        let waited = tokio::time::timeout(Duration::from_millis(200), waiter)
            .await
            .expect("cancel must wake waiter");
        assert!(waited.is_ok());
        assert!(signal.is_cancelled());
    }

    #[tokio::test]
    async fn reset_arms_the_next_turn() {
        let signal = CancelSignal::new();
        signal.cancel();
        assert!(signal.is_cancelled());
        signal.reset();
        assert!(!signal.is_cancelled());
        let triggered =
            tokio::time::timeout(Duration::from_millis(30), signal.cancelled()).await.is_err();
        assert!(triggered, "reset signal must not report cancelled");
    }
}
