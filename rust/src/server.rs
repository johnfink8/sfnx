//! The endpoints: who may call them, which part answers, and how each failure is told.
use crate::service::Service;
use std::net::TcpListener;
use std::sync::Arc;

pub struct Access {
    /// Empty: no key is asked for.
    pub keys: Vec<String>,
    /// The config's allowed_hosts ("*": any).
    pub allowed_hosts: Vec<String>,
    /// Every name this server answers to.
    pub names: Vec<String>,
    /// /api-monitor and /api/requests.
    pub monitor: bool,
}

/// Every name a server listening on `bind` answers to besides an IP address.
pub fn host_names(_bind: &str, _allowed: &[String]) -> Vec<String> {
    todo!()
}

/// Serves connections, each on a thread of its own, until the process ends.
pub fn serve(_listener: TcpListener, _svc: Arc<Service>, _access: Access) -> ! {
    todo!()
}
