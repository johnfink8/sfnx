//! What the server remembers for its monitor: each request's bounded input and output, the finished ones' figures, the
//! totals, the live rates and the engine's conversation cache as its log tells it.
use crate::value::J;

/// Text kept to its first 16384 and last 49152 characters.
#[derive(Clone, Default)]
pub struct Bounded {}

impl Bounded {
    pub fn push(&mut self, _s: &str) {
        todo!()
    }
    pub fn text(&self) -> String {
        todo!()
    }
    /// Every character pushed.
    pub fn chars(&self) -> usize {
        todo!()
    }
    pub fn truncated(&self) -> bool {
        todo!()
    }
}

/// The engine's conversation cache, read on from its log.
#[derive(Default)]
pub struct CacheLog {}

impl CacheLog {
    /// The state after the log's new lines, a J::Map.
    pub fn poll(&mut self, _log: Option<(std::path::PathBuf, u64)>) -> J {
        todo!()
    }
}
