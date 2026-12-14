// The event seam between the agent loop and whatever is listening.
//
// Tauri wraps the app handle; tests use a channel. Keeping the trait here (rather than in
// `agent.rs`) means the media job engine can emit progress without importing the loop.

use serde_json::Value;
use tauri::{AppHandle, Emitter};

#[derive(Debug)]
pub struct TurnReport {
    pub status: &'static str,
    pub steps: usize,
    pub compressed: bool,
    pub error: String,
}

/// Anything that can deliver an event to the UI.
pub trait AgentSink: Send + Sync {
    fn emit(&self, event: &str, payload: Value);
}

pub struct TauriSink(pub AppHandle);

impl AgentSink for TauriSink {
    fn emit(&self, event: &str, payload: Value) {
        let _ = self.0.emit(event, payload);
    }
}
