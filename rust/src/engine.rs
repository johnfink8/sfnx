//! The resident engine process (`bin/sfnx --serve`): its line protocol, its batch slots, its death and restart.
use crate::contract::Engine;
use crate::error::Result;
use std::path::PathBuf;
use std::sync::Arc;

pub struct Spawn {
    pub exe: String,
    pub args: Vec<String>,
    pub cwd: PathBuf,
    pub log: Option<PathBuf>,
    /// The whole environment, not additions to this process's.
    pub env: Vec<(String, String)>,
    /// The format's stop tokens.
    pub eos: Vec<u32>,
    /// Seconds a request's engine may print nothing before it is ended; 0: for ever.
    pub silence_s: f64,
    /// Whether the cards are at work (the telemetry's reading): such an engine is not frozen.
    pub gpu_busy: Box<dyn Fn() -> bool + Send + Sync>,
}

/// Starts the engine and waits for READY.
pub fn start(_spawn: Spawn) -> Result<Arc<dyn Engine>> {
    todo!()
}
