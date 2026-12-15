// RAII turn emitter: whatever path leaves a turn (normal result, error, cancel or panic),
// exactly one `turn_end` is emitted and the runtime's active-turn slot is released.
// This is the last line of defence against a permanently locked Stop button.

use std::sync::Arc;

use serde_json::json;

use crate::agent_sink::AgentSink;
use crate::cancel::CancelSignal;
use crate::runtime::SessionRuntime;

fn emit_turn_end(
    sink: &Arc<dyn AgentSink>,
    session_id: &str,
    turn_id: &str,
    status: &str,
    steps: usize,
    compressed: bool,
    error: &str,
) {
    sink.emit(
        "agent:event",
        json!({
            "type": "turn_end",
            "session_id": session_id,
            "turn_id": turn_id,
            "status": status,
            "steps": steps,
            "compressed": compressed,
            "error": error,
        }),
    );
}

pub struct TurnEmitGuard {
    sink: Arc<dyn AgentSink>,
    runtime: Arc<SessionRuntime>,
    session_id: String,
    turn_id: String,
    cancel: CancelSignal,
    emitted: bool,
}

impl TurnEmitGuard {
    pub fn new(
        sink: Arc<dyn AgentSink>,
        runtime: Arc<SessionRuntime>,
        session_id: String,
        turn_id: String,
        cancel: CancelSignal,
    ) -> Self {
        Self {
            sink,
            runtime,
            session_id,
            turn_id,
            cancel,
            emitted: false,
        }
    }

    /// Emit the real outcome exactly once and release the session slot first, so a client
    /// that immediately sends the next turn from the `turn_end` handler is never refused.
    pub fn finish(mut self, status: &str, steps: usize, compressed: bool, error: String) {
        self.emitted = true;
        self.runtime.release_turn(&self.session_id);
        emit_turn_end(
            &self.sink,
            &self.session_id,
            &self.turn_id,
            status,
            steps,
            compressed,
            &error,
        );
    }
}

impl Drop for TurnEmitGuard {
    fn drop(&mut self) {
        if self.emitted {
            return;
        }
        self.runtime.release_turn(&self.session_id);
        let cancelled = self.cancel.is_cancelled();
        let (status, error) = if cancelled {
            ("cancelled", String::new())
        } else {
            ("error", "turn aborted unexpectedly before turn_end".to_string())
        };
        emit_turn_end(
            &self.sink,
            &self.session_id,
            &self.turn_id,
            status,
            0,
            false,
            &error,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::TodoItem;
    use serde_json::Value;
    use tokio::sync::mpsc;

    struct Chan(mpsc::UnboundedSender<(String, Value)>);
    impl AgentSink for Chan {
        fn emit(&self, event: &str, payload: Value) {
            let _ = self.0.send((event.to_string(), payload));
        }
    }

    fn fixture() -> (Arc<SessionRuntime>, Arc<Chan>, mpsc::UnboundedReceiver<(String, Value)>, CancelSignal) {
        let runtime = Arc::new(SessionRuntime::default());
        let cancel = runtime.signal("s");
        let (tx, rx) = mpsc::unbounded_channel();
        (runtime, Arc::new(Chan(tx)), rx, cancel)
    }

    #[test]
    fn drop_without_finish_emits_fallback_and_releases_slot() {
        let (runtime, sink, mut rx, cancel) = fixture();
        let _turn = runtime.start_turn("s").unwrap();
        let _ = runtime.set_todos("s", vec![TodoItem { content: "x".into(), status: "pending".into() }]);
        cancel.cancel();
        {
            let _guard = TurnEmitGuard::new(
                sink,
                runtime.clone(),
                "s".into(),
                "t1".into(),
                cancel.clone(),
            );
            assert!(runtime.is_running("s"));
        }
        assert!(!runtime.is_running("s"));
        let (_, payload) = rx.try_recv().expect("fallback turn_end");
        assert_eq!(payload["type"], "turn_end");
        assert_eq!(payload["status"], "cancelled");
    }

    #[test]
    fn finish_emits_once_and_frees_the_next_turn() {
        let (runtime, sink, mut rx, cancel) = fixture();
        let _turn = runtime.start_turn("s").unwrap();
        let guard = TurnEmitGuard::new(sink, runtime.clone(), "s".into(), "t2".into(), cancel);
        guard.finish("done", 2, false, String::new());
        assert!(rx.try_recv().is_ok());
        assert!(rx.try_recv().is_err());
        assert!(runtime.start_turn("s").is_some());
    }
}
