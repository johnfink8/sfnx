//! Child processes that end with this one, and the signals that ask this one to stop.
use std::io;
use std::process::{Child, Command};

/// Starts `cmd` in a process group of its own; the kernel ends it if this process dies.
pub fn spawn(_cmd: &mut Command) -> io::Result<Child> {
    todo!()
}

/// SIGTERM, SIGHUP and SIGINT: `stop` runs on a thread of its own, once per signal received.
pub fn on_stop(_stop: impl Fn() + Send + 'static) {
    todo!()
}

/// "killed by signal 9 (SIGKILL, Killed)" or "exit code N".
pub fn exit_words(_code: i32) -> String {
    todo!()
}
