//! Pictures: read, turned upright, converted where the encoder cannot read them, and encoded by `bin/sfnx-vision`.
use crate::contract::Vision;
use crate::error::Result;
use std::path::PathBuf;
use std::sync::Arc;

pub struct Spawn {
    pub args: Vec<String>,
    /// The CPU reader to start instead when the GPU one does not.
    pub fallback: Option<Vec<String>>,
    pub env: Vec<(String, String)>,
    pub log: Option<PathBuf>,
}

pub fn start(_spawn: Spawn) -> Result<Arc<dyn Vision>> {
    todo!()
}

/// An http(s) picture, at most 32 MiB of it; Error::Invalid when it cannot be read.
pub fn download(_url: &str) -> Result<Vec<u8>> {
    todo!()
}
