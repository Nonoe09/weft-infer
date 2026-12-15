// RAII turn emitter: whatever path leaves a turn (normal result, error, cancel or panic),
// exactly one `turn_end` is emitted and the runtime's active-turn slot is released.
// This is the last line of defence against a permanently locked Stop button.

use std::any::Any;
use std::cell::RefCell;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Once};

use futures_util::FutureExt;
use serde_json::json;

use crate::agent_sink::AgentSink;
use crate::cancel::CancelSignal;
use crate::runtime::SessionRuntime;

pub const INTERRUPTED_NOTICE: &str =
    "回答生成意外中断，请点击「重试」重新生成。 / The response stopped unexpectedly; please retry.";

thread_local! {
    static LAST_PANIC: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(text) = payload.downcast_ref::<&str>() {
        (*text).to_string()
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

pub fn panic_payload_text(payload: &(dyn Any + Send)) -> String {
    panic_message(payload)
}

/// Install a process-wide hook once: every panic prints and remembers its exact message and
/// source location so the turn error event/log never hides the real cause.
pub fn install_panic_hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let message = panic_message(info.payload());
            let detail = match info.location() {
                Some(location) => format!(
                    "{message} at {}:{}:{}",
                    location.file(),
                    location.line(),
                    location.column()
                ),
                None => message,
            };
            LAST_PANIC.with(|slot| *slot.borrow_mut() = Some(detail.clone()));
            eprintln!("[weft] panic: {detail}");
            previous(info);
        }));
    });
}

pub fn clear_panic_detail() {
    LAST_PANIC.with(|slot| *slot.borrow_mut() = None);
}

pub fn peek_panic_detail() -> Option<String> {
    LAST_PANIC.with(|slot| slot.borrow().clone())
}

pub async fn catch_panic<F: Future>(future: F) -> Result<F::Output, String> {
    install_panic_hook();
    match AssertUnwindSafe(future).catch_unwind().await {
        Ok(value) => Ok(value),
        Err(payload) => {
            let detail = peek_panic_detail().unwrap_or_else(|| panic_message(payload.as_ref()));
            eprintln!("[weft] turn panic caught: {detail}");
            Err(detail)
        }
    }
}

/// Last-resort cleanup if a spawned task panicked outside the guarded drive loop.
pub fn emit_panic_fallback(
    sink: &Arc<dyn AgentSink>,
    runtime: &SessionRuntime,
    session_id: &str,
    turn_id: &str,
    detail: &str,
) {
    if !runtime.is_running(session_id) {
        return;
    }
    runtime.release_turn(session_id);
    let error = format!("{INTERRUPTED_NOTICE} ({detail})");
    emit_turn_end(sink, session_id, turn_id, "error", 0, false, &error);
}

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
            let error = match peek_panic_detail() {
                Some(detail) => format!("{INTERRUPTED_NOTICE} ({detail})"),
                None => INTERRUPTED_NOTICE.to_string(),
            };
            ("error", error)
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
        assert!(!payload["error"].as_str().unwrap_or("").contains("unsupported"));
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
