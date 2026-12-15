// Circuit breaker for tool loops: three identical consecutive calls, or three
// consecutive failed tool results, trip the breaker and force a tool-free wrap-up turn.

use crate::models::ToolCall;

pub const BREAKER_NOTICE: &str = "Tool loop breaker tripped: the same tool call repeated 3 times in a row, or 3 consecutive tool calls failed. Do not call any more tools. Summarize the current state, what was tried, and the next action for the user.";

pub fn call_signature(call: &ToolCall) -> String {
    format!("{}\u{1f}{}", call.name.trim(), call.arguments.trim())
}

#[derive(Default)]
pub struct ToolLoopBreaker {
    last_signature: String,
    same_calls: usize,
    errors: usize,
    tripped: bool,
}

impl ToolLoopBreaker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Observe a call about to execute. Returns true when the breaker must refuse it.
    pub fn on_call(&mut self, signature: &str) -> bool {
        if signature == self.last_signature {
            self.same_calls += 1;
        } else {
            self.last_signature.clear();
            self.last_signature.push_str(signature);
            self.same_calls = 1;
        }
        if self.same_calls >= 3 {
            self.tripped = true;
        }
        self.tripped
    }

    /// Observe a completed tool result. Returns true when the breaker has tripped.
    pub fn on_result(&mut self, ok: bool) -> bool {
        if ok {
            self.errors = 0;
        } else {
            self.errors += 1;
        }
        if self.errors >= 3 {
            self.tripped = true;
        }
        self.tripped
    }

    pub fn is_tripped(&self) -> bool {
        self.tripped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str, args: &str) -> ToolCall {
        ToolCall { id: "c".into(), name: name.into(), arguments: args.into() }
    }

    #[test]
    fn third_identical_call_trips() {
        let mut b = ToolLoopBreaker::new();
        let sig = call_signature(&call("read_file", r#"{"path":"a"}"#));
        assert!(!b.on_call(&sig));
        assert!(!b.on_call(&sig));
        assert!(b.on_call(&sig));
        assert!(b.is_tripped());
    }

    #[test]
    fn different_args_do_not_count_as_identical() {
        let mut b = ToolLoopBreaker::new();
        assert!(!b.on_call(&call_signature(&call("read_file", r#"{"path":"a"}"#))));
        assert!(!b.on_call(&call_signature(&call("read_file", r#"{"path":"b"}"#))));
        assert!(!b.on_call(&call_signature(&call("read_file", r#"{"path":"c"}"#))));
        assert!(!b.is_tripped());
    }

    #[test]
    fn three_consecutive_errors_trip_and_success_resets() {
        let mut b = ToolLoopBreaker::new();
        assert!(!b.on_result(false));
        assert!(!b.on_result(false));
        assert!(!b.on_result(true));
        assert!(!b.on_result(false));
        assert!(!b.on_result(false));
        assert!(b.on_result(false));
        assert!(b.is_tripped());
    }
}
