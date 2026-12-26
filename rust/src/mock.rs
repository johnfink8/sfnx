//! A scripted engine: every API path without a GPU.
use crate::contract::Engine;
use crate::tokenizer::Tokenizer;
use std::sync::Arc;

pub struct Script {
    pub texts: Vec<String>,
    /// Ends every reply (the profile's last stop token).
    pub end: String,
    /// Repeat the texts by position instead of staying on the last one.
    pub cycle: bool,
    pub delay_s: f64,
    pub max_context: usize,
}

pub fn start(_tok: Arc<Tokenizer>, _script: Script) -> Arc<dyn Engine> {
    todo!()
}
