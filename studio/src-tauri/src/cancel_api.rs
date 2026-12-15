// Session cancellation shared by the Tauri command and tests. Calling it when nothing is
// running is idempotent and still emits a self-healing `turn_end(cancelled)` so a client
// stuck in "stopping" always unlocks.

use serde_json::json;

use crate::agent_sink::AgentSink;
use crate::approval::Approvals;
use crate::media::jobs::MediaJobs;
use crate::runtime::SessionRuntime;

pub fn cancel_with_sink(
    runtime: &SessionRuntime,
    approvals: &Approvals,
    jobs: Option<&MediaJobs>,
    sink: &dyn AgentSink,
    session_id: &str,
) -> bool {
    let active = runtime.is_running(session_id) || runtime.is_prepared(session_id);
    approvals.cancel_session(session_id);
    runtime.abort(session_id);
    if let Some(jobs) = jobs {
        for job in jobs.list(session_id, 20) {
            if !job.status.terminal() {
                jobs.cancel(&job.id);
            }
        }
    }
    if !active {
        sink.emit(
            "agent:event",
            json!({
                "type": "turn_end",
                "session_id": session_id,
                "turn_id": "",
                "status": "cancelled",
                "steps": 0,
                "compressed": false,
                "error": "",
            }),
        );
    }
    active
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::sync::Mutex;

    struct Recording(Mutex<Vec<Value>>);
    impl AgentSink for Recording {
        fn emit(&self, _event: &str, payload: Value) {
            self.0.lock().unwrap().push(payload);
        }
    }

    #[test]
    fn idle_cancel_emits_turn_end_cancelled_once_per_call() {
        let runtime = SessionRuntime::default();
        let approvals = Approvals::new();
        let sink = Recording(Mutex::new(Vec::new()));
        assert!(!cancel_with_sink(&runtime, &approvals, None, &sink, "s"));
        let events = sink.0.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["type"], "turn_end");
        assert_eq!(events[0]["status"], "cancelled");
        assert_eq!(events[0]["session_id"], "s");
    }

    #[test]
    fn active_cancel_sets_flag_and_does_not_double_emit() {
        let runtime = std::sync::Arc::new(SessionRuntime::default());
        let _guard = runtime.start_turn("s").unwrap();
        let approvals = Approvals::new();
        let sink = Recording(Mutex::new(Vec::new()));
        assert!(cancel_with_sink(&runtime, &approvals, None, &sink, "s"));
        assert!(runtime.signal("s").is_cancelled());
        assert!(sink.0.lock().unwrap().is_empty());
    }
}
