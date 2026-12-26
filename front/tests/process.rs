//! The stop signals, in a process of their own: the handlers are the whole process's.
use sfnx_front::process::on_stop;
use std::sync::mpsc::channel;
use std::time::Duration;

/// The kernel ends a server's children with it, also when a request's thread, long gone, started them.
#[cfg(target_os = "linux")]
#[test]
fn a_child_ends_with_its_server() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    const ROLE: &str = "SFNX_TEST_LIFELINE_SERVER";
    if std::env::var_os(ROLE).is_some() {
        let started = std::thread::spawn(|| sfnx_front::process::spawn(Command::new("sleep").arg("60")).unwrap().id());
        println!("child {}", started.join().unwrap());
        std::thread::sleep(Duration::from_secs(60));
        return;
    }
    let me = std::env::current_exe().unwrap();
    let mut server = Command::new(me);
    server.args(["--exact", "a_child_ends_with_its_server", "--nocapture"]).env(ROLE, "1").stdout(Stdio::piped());
    let mut server = server.spawn().unwrap();
    let lines = BufReader::new(server.stdout.take().unwrap()).lines().map_while(Result::ok);
    let pid = lines.filter_map(|l| l.split_once("child ").map(|(_, p)| p.trim().to_owned())).next().unwrap();
    let running = || std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| !s.contains(") Z "));
    std::thread::sleep(Duration::from_millis(300));
    assert!(running(), "it ended with the thread that asked for it");
    server.kill().unwrap();
    server.wait().unwrap();
    let end = std::time::Instant::now() + Duration::from_secs(5);
    while running() {
        assert!(std::time::Instant::now() < end, "the child outlived its server");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn each_stop_signal_calls_stop_once() {
    // SAFETY: SIGHUP ignored from the start, as under nohup
    unsafe { libc::signal(libc::SIGHUP, libc::SIG_IGN) };
    let (tx, rx) = channel();
    on_stop(move || tx.send(std::thread::current().name().map(str::to_owned)).unwrap());
    let get = || rx.recv_timeout(Duration::from_millis(500));
    for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGTERM] {
        // SAFETY: a signal to this process, whose handler is set
        unsafe { libc::kill(libc::getpid(), sig) };
        assert_eq!(get().unwrap().as_deref(), Some("stop-signals"));
    }
    // SAFETY: as above; this one is ignored
    unsafe { libc::kill(libc::getpid(), libc::SIGHUP) };
    assert!(get().is_err());
}
