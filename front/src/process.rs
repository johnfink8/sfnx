//! Child processes that end with this one, and the signals that ask this one to stop.
use std::io;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError, mpsc};

type Job = (Command, mpsc::Sender<(Command, io::Result<Child>)>);

/// Starts `cmd` in a process group of its own; the kernel ends it if this process dies.
///
/// The group keeps a terminal's Ctrl+C and hang-up from the child, which the server ends the clean way. The kernel ties a
/// child's PDEATHSIG to the thread that started it, not to the process, so one thread that lives as long as the process
/// starts them all.
pub fn spawn(cmd: &mut Command) -> io::Result<Child> {
    static ANCHOR: Mutex<Option<mpsc::Sender<Job>>> = Mutex::new(None);
    let (tx, rx) = mpsc::channel();
    let gone = || io::Error::other("the thread that starts processes has ended");
    {
        let mut anchor = ANCHOR.lock().unwrap_or_else(PoisonError::into_inner);
        if anchor.is_none() {
            let (jobs, todo) = mpsc::channel::<Job>();
            std::thread::Builder::new().name("lifeline-anchor".into()).spawn(move || {
                for (mut cmd, back) in todo {
                    let child = prepare(&mut cmd).spawn();
                    let _ = back.send((cmd, child)); // the caller waits for it
                }
            })?;
            *anchor = Some(jobs);
        }
        let job = (std::mem::replace(cmd, Command::new("")), tx);
        anchor.as_ref().ok_or_else(gone)?.send(job).map_err(|_| gone())?;
    }
    let (back, child) = rx.recv().map_err(|_| gone())?;
    *cmd = back;
    child
}

fn prepare(cmd: &mut Command) -> &mut Command {
    use std::os::unix::process::CommandExt;
    #[cfg(target_os = "linux")]
    {
        let parent = std::process::id() as libc::pid_t;
        // SAFETY: only async-signal-safe calls between fork and exec
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong, 0, 0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() != parent {
                    libc::_exit(1); // this process died between the fork and the prctl
                }
                Ok(())
            });
        }
    }
    cmd.process_group(0)
}

/// The pipe the signal handler writes to.
static WAKE: AtomicI32 = AtomicI32::new(-1);

extern "C" fn on_signal(_sig: libc::c_int) {
    // SAFETY: write is async-signal-safe; errno is put back for whatever was interrupted
    unsafe {
        let errno = std::io::Error::last_os_error().raw_os_error();
        libc::write(WAKE.load(Ordering::SeqCst), b"x".as_ptr().cast(), 1);
        if let Some(e) = errno {
            set_errno(e);
        }
    }
}

unsafe fn set_errno(e: i32) {
    #[cfg(target_os = "linux")]
    unsafe {
        *libc::__errno_location() = e;
    }
    #[cfg(target_os = "macos")]
    unsafe {
        *libc::__error() = e;
    }
}

/// SIGTERM, SIGHUP and SIGINT: `stop` runs on a thread of its own, once per signal received. One after the other, so it
/// must not wait for the end itself: a second Ctrl+C would not get through. SIGHUP (nohup) and SIGINT (a background job)
/// stay ignored where they were at the start.
pub fn on_stop(stop: impl Fn() + Send + 'static) {
    static ONCE: OnceLock<()> = OnceLock::new();
    assert!(ONCE.set(()).is_ok(), "on_stop is called once");
    let mut fds = [0; 2];
    // SAFETY: a valid array of two; the flags are set on descriptors just made
    unsafe {
        assert!(libc::pipe(fds.as_mut_ptr()) == 0, "no pipe for the signals: {}", io::Error::last_os_error());
        for fd in fds {
            libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
        }
        libc::fcntl(fds[1], libc::F_SETFL, libc::O_NONBLOCK);
    }
    WAKE.store(fds[1], Ordering::SeqCst);
    let listener = std::thread::Builder::new().name("stop-signals".into()).spawn(move || {
        let mut byte = 0u8;
        loop {
            // SAFETY: one byte into one byte
            match unsafe { libc::read(fds[0], (&raw mut byte).cast(), 1) } {
                1 => stop(),
                _ if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted => {}
                _ => return,
            }
        }
    });
    listener.expect("a thread for the stop signals at the start");
    for sig in [libc::SIGTERM, libc::SIGHUP, libc::SIGINT] {
        // SAFETY: a handler that only writes to the pipe above
        unsafe {
            let mut old: libc::sigaction = std::mem::zeroed();
            libc::sigaction(sig, std::ptr::null(), &mut old);
            if sig != libc::SIGTERM && old.sa_sigaction == libc::SIG_IGN {
                continue;
            }
            let mut new: libc::sigaction = std::mem::zeroed();
            new.sa_sigaction = on_signal as extern "C" fn(libc::c_int) as usize;
            new.sa_flags = libc::SA_RESTART;
            libc::sigaction(sig, &new, std::ptr::null_mut());
        }
    }
}

/// "killed by signal 9 (SIGKILL, Killed)" or "exit code N".
pub fn exit_words(code: i32) -> String {
    if code >= 0 {
        return format!("exit code {code}");
    }
    let sig = -(code as i64);
    let names = [
        (libc::SIGHUP, "SIGHUP"),
        (libc::SIGINT, "SIGINT"),
        (libc::SIGQUIT, "SIGQUIT"),
        (libc::SIGILL, "SIGILL"),
        (libc::SIGTRAP, "SIGTRAP"),
        (libc::SIGABRT, "SIGABRT"),
        (libc::SIGBUS, "SIGBUS"),
        (libc::SIGFPE, "SIGFPE"),
        (libc::SIGKILL, "SIGKILL"),
        (libc::SIGUSR1, "SIGUSR1"),
        (libc::SIGSEGV, "SIGSEGV"),
        (libc::SIGUSR2, "SIGUSR2"),
        (libc::SIGPIPE, "SIGPIPE"),
        (libc::SIGALRM, "SIGALRM"),
        (libc::SIGTERM, "SIGTERM"),
        (libc::SIGXCPU, "SIGXCPU"),
        (libc::SIGXFSZ, "SIGXFSZ"),
        (libc::SIGVTALRM, "SIGVTALRM"),
        (libc::SIGPROF, "SIGPROF"),
        (libc::SIGIO, "SIGIO"),
        (libc::SIGSYS, "SIGSYS"),
    ];
    match names.iter().find(|(n, _)| *n as i64 == sig) {
        Some((n, name)) => format!("killed by signal {sig} ({name}, {})", signal_text(*n)),
        None => format!("killed by signal {sig}"),
    }
}

fn signal_text(sig: libc::c_int) -> String {
    // SAFETY: strsignal of a valid signal number returns a string of the C library's
    let text = unsafe { std::ffi::CStr::from_ptr(libc::strsignal(sig)) };
    text.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn how_a_process_ended() {
        assert_eq!(exit_words(2), "exit code 2");
        assert!(exit_words(-libc::SIGSEGV).starts_with("killed by signal 11 (SIGSEGV, Segmentation fault"));
        assert!(exit_words(-9).starts_with("killed by signal 9 (SIGKILL, Killed"));
        assert_eq!(exit_words(-250), "killed by signal 250");
        assert!(exit_words(i32::MIN).starts_with("killed by signal 2147483648"));
    }

    #[test]
    fn a_child_has_its_own_group_and_a_program_that_is_not_there_is_an_error() {
        let mut child = spawn(Command::new("sleep").arg("30")).unwrap();
        let pid = child.id() as libc::pid_t;
        // SAFETY: getpgid of a child that is not reaped
        assert_eq!(unsafe { libc::getpgid(pid) }, pid);
        child.kill().unwrap();
        child.wait().unwrap();
        let mut cmd = Command::new("/no/such/program");
        assert_eq!(spawn(&mut cmd).unwrap_err().kind(), io::ErrorKind::NotFound);
        assert_eq!(cmd.get_program(), "/no/such/program"); // the caller's command is given back
    }
}
