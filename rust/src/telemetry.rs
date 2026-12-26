//! The hardware readings behind /metrics: the cards through NVML, the CPUs, RAM and disk from /proc and /sys.
use crate::value::J;
use std::sync::Arc;

pub struct Telemetry {}

impl Telemetry {
    /// Samples on a thread of its own until dropped; `extra` adds the server's own rates to each sample (a J::Map).
    pub fn start(_gpus: Vec<u32>, _extra: Box<dyn Fn() -> J + Send + Sync>) -> Arc<Telemetry> {
        todo!()
    }
    /// {"now", "history", "static"}
    pub fn snapshot(&self) -> J {
        todo!()
    }
    pub fn gpu_busy(&self) -> bool {
        todo!()
    }
}
