//! The engine process: started, read, written to, watched, ended and started again.
use super::protocol::{parse_bdone, parse_done};
use super::state::{Mail, ReadMeter, Run, Slot, State, Use, fed};
use super::watch::{Verdict, Watch};
use super::{Limits, Spawn, say, trace};
use crate::error::{Error, Result};
use crate::process;
use crate::value::J;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::fd::AsRawFd;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// The lock, also after a panic on a thread that held it: every change under these locks is whole at each step.
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub struct Proc {
    pub generation: u64,
    pub pid: u32,
    child: Mutex<Child>,
    /// Written whole messages at a time. Its end is non-blocking, so a writer can give up on an engine that stopped
    /// reading.
    stdin: Mutex<Option<ChildStdin>>,
    /// Being closed or ended: nothing new is sent to it.
    pub doomed: AtomicBool,
    /// Why the server ended it: what every request on it is told.
    ended_for: OnceLock<String>,
}

impl Proc {
    pub fn poll(&self) -> Option<ExitStatus> {
        lock(&self.child).try_wait().ok().flatten()
    }
    fn wait(&self, most: Duration) -> Option<ExitStatus> {
        let end = Instant::now() + most;
        loop {
            match self.poll() {
                None if Instant::now() < end => std::thread::sleep(Duration::from_millis(10)),
                s => return s,
            }
        }
    }
    /// SIGTERM or SIGKILL, unless it has ended (its number may be another process's then).
    fn signal(&self, sig: libc::c_int) {
        let mut child = lock(&self.child);
        if matches!(child.try_wait(), Ok(None)) {
            // SAFETY: the child is not reaped, so the pid is its own
            unsafe { libc::kill(self.pid as libc::pid_t, sig) };
        }
    }
    pub fn kill(&self) {
        self.doomed.store(true, Ordering::SeqCst);
        self.signal(libc::SIGKILL);
    }
    pub fn exit_code(&self, most: Duration) -> Option<i32> {
        self.wait(most).map(|s| s.code().unwrap_or_else(|| -s.signal().unwrap_or(0)))
    }
    fn doomed(&self) -> bool {
        self.doomed.load(Ordering::SeqCst)
    }
}

/// Waits until the pipe takes more, or a moment.
fn writable(pipe: &ChildStdin) {
    let mut p = libc::pollfd { fd: pipe.as_raw_fd(), events: libc::POLLOUT, revents: 0 };
    // SAFETY: one valid pollfd
    unsafe { libc::poll(&mut p, 1, 100) };
}

fn non_blocking(pipe: &ChildStdin) -> io::Result<()> {
    let fd = pipe.as_raw_fd();
    // SAFETY: fcntl on a descriptor we own
    let ok = unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        flags >= 0 && libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) >= 0
    };
    if ok { Ok(()) } else { Err(io::Error::last_os_error()) }
}

/// What READY and the INFO line before it said.
struct Ready {
    context: usize,
    info: Vec<(String, J)>,
}

pub struct Core {
    pub spawn: Spawn,
    pub limits: Limits,
    pub st: Mutex<State>,
    /// Told of every change someone may wait for.
    pub cv: Condvar,
    restarting: Mutex<()>,
}

/// The value after `flag` in the engine's arguments.
pub fn arg<'a>(args: &'a [String], flag: &str) -> Option<&'a String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1))
}

impl Core {
    pub fn new(spawn: Spawn, limits: Limits) -> Arc<Core> {
        Arc::new(Core { spawn, limits, st: Mutex::default(), cv: Condvar::new(), restarting: Mutex::new(()) })
    }

    pub fn lock(&self) -> MutexGuard<'_, State> {
        lock(&self.st)
    }

    pub fn alive(&self) -> bool {
        self.alive_in(&self.lock())
    }
    pub fn alive_in(&self, st: &State) -> bool {
        let running = |p: &Arc<Proc>| !p.doomed() && p.poll().is_none();
        st.run.as_ref().is_some_and(|r| !r.over && st.proc.as_ref().is_some_and(|p| p.generation == r.generation && running(p)))
    }

    /// The process a request died with, in words. Waits a moment for its status.
    pub fn died(&self, proc: &Proc) -> Error {
        let code = proc.exit_code(Duration::from_secs(5)).map_or("None".to_owned(), |c| c.to_string());
        let words = proc.ended_for.get().cloned();
        Error::EngineDied(words.unwrap_or_else(|| format!("the engine stopped unexpectedly (exit code {code})")))
    }

    // ---------------------------------------------------------------------------------------------- starting

    /// Starts the process and waits for its READY.
    /// `stops`: gives up once close() or kill() was called since that count.
    pub fn launch(self: &Arc<Self>, stops: u64) -> Result<()> {
        let Spawn { exe, args, cwd, log, env, .. } = &self.spawn;
        let not_started = |e: io::Error| Error::EngineDied(format!("the engine could not be started: {}", os_words(&e, exe)));
        let mut log_file = None;
        let mut log_start = 0;
        if let Some(path) = log {
            let mut f = File::options().create(true).append(true).open(path).map_err(|e| {
                Error::EngineDied(format!("the engine could not be started: {}", os_words(&e, &path.to_string_lossy())))
            })?;
            log_start = f.metadata().map_err(not_started)?.len();
            // a line the log cannot take (a full disk) is no reason not to serve
            let _ = writeln!(f, "[sfnx] {} engine started: {exe} --serve {}", local_time(), args.join(" "));
            log_file = Some(f);
        }
        let stderr = match log_file {
            Some(f) => Stdio::from(f),
            None => Stdio::null(),
        };
        let mut cmd = Command::new(exe);
        cmd.arg("--serve").args(args).current_dir(cwd).env_clear().envs(env.iter().map(|(k, v)| (k, v)));
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(stderr);

        let generation = {
            let mut st = self.lock();
            if let Some(old) = &mut st.run {
                old.bury();
            }
            st.max_context = 0; // before the new process is seen: never the last one's
            st.silenced = false;
            st.last_err = None;
            st.log_start = log_start;
            st.generations += 1;
            st.generations
        };
        self.cv.notify_all();
        // dropped however this returns, which ends the narrator
        let _loading = log.is_some().then(narrate);
        let mut child = process::spawn(&mut cmd).map_err(not_started)?;
        drop(cmd); // its copy of the log
        let (stdin, stdout) = (child.stdin.take(), child.stdout.take());
        let pid = child.id();
        let proc = Arc::new(Proc { generation, pid, child: Mutex::new(child), stdin: Mutex::new(stdin), doomed: AtomicBool::new(false), ended_for: OnceLock::new() });
        let stopped = {
            let mut st = self.lock();
            st.proc = Some(proc.clone());
            st.stops != stops
        };
        let end = |why: String| {
            proc.kill();
            proc.wait(Duration::from_secs(5));
            lock(&proc.stdin).take();
            Error::EngineDied(why)
        };
        if stopped {
            return Err(end("the engine was stopped while it started".into()));
        }
        let Some(stdout) = stdout else { return Err(end("the engine's output could not be read".into())) };
        if let Some(Err(e)) = lock(&proc.stdin).as_ref().map(non_blocking) {
            return Err(end(format!("the engine's input could not be set up: {e}")));
        }

        let (ready_tx, ready_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel();
        let (me, p) = (self.clone(), proc.clone());
        let reader = std::thread::Builder::new().name("engine-reader".into()).spawn(move || {
            let mut out = BufReader::with_capacity(1 << 16, stdout);
            let ready = read_ready(&mut out);
            // both ends leave together when the start has given up on this process
            if ready_tx.send(ready).is_ok() && go_rx.recv().is_ok() {
                me.pump(&p, out);
            }
        });
        if let Err(e) = reader {
            return Err(end(format!("the engine's reader could not be started: {e}")));
        }
        let got = match self.limits.ready {
            Some(most) => ready_rx.recv_timeout(most),
            None => ready_rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
        };
        let ready = match got {
            Ok(Ok(r)) => r,
            other => {
                let late = matches!(other, Err(RecvTimeoutError::Timeout));
                let mut why = match other {
                    Ok(Err(Some(line))) => format!("the engine's READY line names no context: {line:?}"),
                    Err(RecvTimeoutError::Timeout) => {
                        format!("the engine did not report READY within {:.0} s", self.limits.ready.map_or(0.0, |d| d.as_secs_f64()))
                    }
                    _ => "the engine exited before it was ready".to_owned(),
                };
                if let Some(p) = log {
                    why.push_str(&format!(" (see {})", p.display()));
                }
                if !late && let Some(code) = proc.exit_code(Duration::from_secs(5)) {
                    why.push_str(&format!("\nthe engine process ended: {}", process::exit_words(code)));
                }
                let tail = log.as_ref().map_or(String::new(), |p| log_tail(p, log_start, 20));
                why.push_str(&tail);
                let mut said = tail.split('\n').skip(2).filter(|l| !l.trim().is_empty()).peekable();
                if said.peek().is_some() && said.all(|l| l.trim().starts_with("[sfnx]")) {
                    why.push_str("\n  (those are the launcher's own lines: the engine itself wrote nothing)");
                }
                return Err(end(why));
            }
        };

        let fact = |k: &str| match ready.info.iter().find(|(n, _)| n == k) {
            Some((_, J::Int(i))) => u32::try_from(*i).ok(),
            _ => None,
        };
        let batch = fact("batch_slots").unwrap_or(0) as usize;
        let facts = Facts { batch, raw_ids: fact("raw_ids") == Some(1), slot_cache: fact("slot_cache").is_some_and(|n| n != 0) };
        if let Some(asked) = arg(args, "--batch").and_then(|n| n.trim().parse::<usize>().ok()).filter(|n| *n != 0 && *n != batch) {
            let runs = if batch == 0 { "one at a time".to_owned() } else { batch.to_string() };
            say(&format!("[sfnx] parallel requests: {asked} asked, the engine runs {runs} (its log says why)"));
        }
        let mut st = self.lock();
        st.max_context = ready.context;
        st.known_context = ready.context;
        for (k, v) in ready.info {
            match st.info.iter_mut().find(|(n, _)| *n == k) {
                Some(old) => old.1 = v,
                None => st.info.push((k, v)),
            }
        }
        st.run = Some(Run {
            generation,
            facts,
            over: false,
            taken: false,
            asked: VecDeque::new(),
            slots: (0..batch).map(|_| Slot::new()).collect(),
            turn: st.info.iter().find(|(k, _)| k == "turn").and_then(|(_, v)| if let J::Int(i) = v { u32::try_from(*i).ok() } else { None }),
            // with slots a quiet engine is judged by its work alone
            watch: Watch::new(if batch == 0 { self.spawn.silence_s } else { 0.0 }),
            progress: None,
            meter: ReadMeter::default(),
            reported_rate: None,
        });
        drop(st);
        let _ = go_tx.send(()); // the reader waits for it: it said READY
        self.cv.notify_all();
        let (me, p) = (self.clone(), proc.clone());
        let watcher = std::thread::Builder::new().name("engine-watch".into()).spawn(move || me.watch(&p));
        watcher.map(drop).map_err(|e| end(format!("the engine's watch could not be started: {e}")))
    }

    /// Ends the process and starts it again, up to three times: a dead engine's memory on the cards may take a while to
    /// come back.
    pub fn restart(self: &Arc<Self>) -> Result<()> {
        const TRIES: usize = 3;
        let _one = lock(&self.restarting);
        let stops = {
            let mut st = self.lock();
            st.starting = true;
            st.stops
        };
        let stopped = || self.lock().stops != stops;
        let attempt = || {
            self.end_process()?;
            for i in 1..=TRIES {
                let Err(e) = self.launch(stops) else { return Ok(()) };
                let ran = {
                    let st = self.lock();
                    st.proc.clone().filter(|p| p.generation == st.generations)
                };
                // nothing ran: the program itself cannot be started, now or later
                let Some(p) = ran else { return Err(e) };
                p.wait(Duration::from_secs(60));
                if i == TRIES || stopped() {
                    return Err(e);
                }
                say(&format!("[sfnx] the engine did not start (try {i} of {TRIES}); again in {} s", self.limits.retry.as_secs_f64()));
                let again = Instant::now() + self.limits.retry;
                while Instant::now() < again && !stopped() {
                    std::thread::sleep(Duration::from_millis(20));
                }
                if stopped() {
                    return Err(e);
                }
            }
            unreachable!("the last try returns")
        };
        let done = attempt();
        self.lock().starting = false;
        self.cv.notify_all(); // the requests that waited through it go on with the new engine, or end
        done
    }

    // ----------------------------------------------------------------------------------------------- reading

    /// Every line the engine says after READY, to the one it is for. It never writes to the engine and never waits for
    /// a request, so the engine's output always drains.
    fn pump(&self, proc: &Arc<Proc>, mut out: BufReader<ChildStdout>) {
        let (mut buf, mut last) = (Vec::new(), String::new());
        loop {
            buf.clear();
            match out.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            last = String::from_utf8_lossy(&buf).into_owned();
            if let Err(what) = self.heard(proc.generation, &last) {
                // out of step: it is ended now, and the next request starts it again
                proc.kill();
                say(&format!("[sfnx] {what}; the server ended the engine"));
            }
        }
        let mut st = self.lock();
        if st.run_of(proc.generation).is_some() && last.starts_with("ERR") {
            st.last_err = Some(last[3..].trim().to_owned());
        }
        if let Some(run) = st.run_of(proc.generation) {
            run.bury();
        }
        drop(st);
        self.cv.notify_all();
    }

    /// One line. `Err`: the protocol does not allow it, and nobody was there to be told.
    fn heard(&self, generation: u64, line: &str) -> std::result::Result<(), String> {
        let mut st = self.lock();
        let Some(run) = st.run_of(generation).filter(|r| !r.over) else { return Ok(()) };
        run.watch.touch();
        let mut words = line.split_whitespace();
        let kind = words.next().unwrap_or("");
        if !matches!(kind, "PP" | "INFO") {
            trace(&["ctl<", line.trim()]);
        }
        let mut number = || words.next().and_then(|w| w.parse::<u64>().ok());
        let bad = |what: &str| format!("the engine's {kind} line {what}: {:?}", line.trim().chars().take(200).collect::<String>());
        // whom a broken line is reported to, and whether it was the end of a request on the control lines
        let mut reader = run.asked.front().map(|a| a.tx.clone());
        let front_slot = run.asked.front().map(|a| a.slot);
        let to = |tx: &Option<mpsc::Sender<Mail>>, m: Mail| {
            if let Some(tx) = tx {
                let _ = tx.send(m); // a request that has left does not listen
            }
        };
        let result = match kind {
            "T" => match number().and_then(|t| u32::try_from(t).ok()) {
                Some(t) => {
                    run.watch.read_ends();
                    to(&reader, Mail::Token(t));
                    Ok(())
                }
                None => Err(bad("has no token")),
            },
            "PP" => {
                if let (Some(done), Some(total)) = (number(), number()) {
                    let rate = line.split_whitespace().nth(4).and_then(|w| w.parse::<f64>().ok()).filter(|r| r.is_finite());
                    run.progress = Some((done, total));
                    run.meter.note(done, Instant::now());
                    run.reported_rate = rate;
                    run.watch.read(done, rate.unwrap_or(0.0));
                    let read_tok_s = run.meter.rate();
                    if let Some(live) = front_slot.flatten().and_then(|b| run.slots.get_mut(b)).and_then(|s| s.live.as_mut()) {
                        live.prompt_read = done;
                        live.read_tok_s = read_tok_s;
                    }
                }
                to(&reader, Mail::Read);
                Ok(())
            }
            "RESUME" => {
                if let Some(n) = number() {
                    run.watch.resumed(n);
                }
                Ok(())
            }
            "YIELDED" => {
                if let (Some(slot), Some(read)) = (number(), number()) {
                    to(&reader, Mail::Yielded(slot as usize, read as usize));
                }
                Ok(())
            }
            "DONE" => {
                run.watch.read_ends();
                parse_done(line).map(|f| {
                    to(&reader, Mail::Done(f));
                    if front_slot == Some(None) {
                        run.asked.pop_front();
                    }
                })
            }
            "BADM" => match (number(), line.split_whitespace().nth(2)) {
                (Some(b), Some(goes_on @ ("0" | "1"))) if (b as usize) < run.slots.len() => {
                    let (b, goes_on) = (b as usize, goes_on == "1");
                    let slot = &mut run.slots[b];
                    if front_slot == Some(Some(b)) {
                        run.asked.pop_front();
                        slot.decoding = goes_on;
                        match &mut slot.usage {
                            Use::Owned => slot.reader = if goes_on { reader.clone() } else { None },
                            // its request left during the read, and has stopped the slot
                            Use::Ending { .. } if !goes_on => slot.free(Vec::new()),
                            _ => {}
                        }
                        to(&reader, Mail::Admitted(goes_on));
                    } else if goes_on && let Some(old) = slot.reader.take() {
                        // the lines after this one are a request's that nobody sent
                        to(&Some(old), Mail::SlotGone);
                    }
                    Ok(())
                }
                _ => Err(bad("names no slot")),
            },
            "ERR" => {
                run.watch.read_ends();
                if let Some(a) = run.asked.pop_front() {
                    if let Some(slot) = a.slot.and_then(|b| run.slots.get_mut(b)).filter(|s| matches!(s.usage, Use::Ending { .. })) {
                        slot.free(Vec::new());
                    }
                    to(&Some(a.tx), Mail::Refused(line[3..].trim().to_owned()));
                }
                Ok(())
            }
            "BT" | "BDONE" if !run.slots.is_empty() => match number().map(|b| b as usize).filter(|b| *b < run.slots.len()) {
                None => Err(bad("names no slot")),
                Some(b) => {
                    let slot = &mut run.slots[b];
                    reader = slot.reader.clone();
                    if kind == "BT" {
                        match number().and_then(|t| u32::try_from(t).ok()) {
                            None => Err(bad("has no token")),
                            Some(t) => {
                                if let Use::Ending { stream: Some(s), .. } = &mut slot.usage {
                                    s.push(t);
                                }
                                to(&reader, Mail::Token(t));
                                Ok(())
                            }
                        }
                    } else {
                        parse_bdone(line).map(|d| {
                            if slot.decoding {
                                slot.decoding = false;
                                slot.reader = None;
                                to(&reader, Mail::SlotDone(d));
                            }
                            if let Use::Ending { stream, .. } = &mut slot.usage {
                                let held = stream.take().map_or(Vec::new(), fed);
                                slot.free(held);
                            }
                        })
                    }
                }
            },
            _ => Ok(()),
        };
        let result = match (result, reader) {
            (Err(what), Some(tx)) if tx.send(Mail::Broken(format!("{what}; the server ended the engine"))).is_ok() => {
                if let Some(p) = &st.proc {
                    p.kill();
                }
                Ok(())
            }
            (r, _) => r,
        };
        drop(st);
        if !matches!(kind, "T" | "BT" | "PP") {
            self.cv.notify_all();
        }
        result
    }

    // ----------------------------------------------------------------------------------------------- writing

    /// One message to the engine, whole and with nothing between its bytes.
    pub fn send(&self, proc: &Arc<Proc>, message: &[u8]) -> Result<()> {
        trace(&["send>", &String::from_utf8_lossy(&message[..message.len().min(60)])]);
        let mut stdin = lock(&proc.stdin);
        let mut rest = message;
        while !rest.is_empty() {
            let Some(pipe) = stdin.as_mut().filter(|_| !proc.doomed()) else {
                return Err(self.died(proc));
            };
            match pipe.write(rest) {
                Ok(n) if n > 0 => rest = &rest[n..],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    writable(pipe);
                }
                // the pipe is gone, perhaps with part of a message in it: the engine is of no use any more
                _ => {
                    proc.kill();
                    return Err(self.died(proc));
                }
            }
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------------- watching

    /// Looks at the engine until it has ended, on a thread of its own: also while every request on it has left, writes or
    /// waits for its client.
    fn watch(&self, proc: &Arc<Proc>) {
        let mut st = self.lock();
        while st.run_of(proc.generation).is_some_and(|r| !r.over) {
            // woken by every line that is not a token, so the time is kept here
            let next = Instant::now() + self.limits.poll;
            while let Some(left) = next.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) {
                if st.run_of(proc.generation).is_none_or(|r| r.over) {
                    return;
                }
                st = self.cv.wait_timeout(st, left).unwrap_or_else(PoisonError::into_inner).0;
            }
            drop(st);
            self.check(proc);
            st = self.lock();
        }
    }

    /// Ends an engine that owes a line and has been quiet for too long; one that owes nothing may be quiet for ever.
    fn check(&self, proc: &Arc<Proc>) {
        if proc.doomed() {
            return; // whoever is ending it tells everyone
        }
        let generation = proc.generation;
        let (heard, age, look) = {
            let mut st = self.lock();
            let Some(run) = st.run_of(generation).filter(|r| r.owes()) else { return };
            let w = &run.watch;
            let age = w.heard.elapsed().as_secs_f64();
            if age > 5.0 && proc.poll().is_some() {
                run.bury(); // it has ended, and something else holds its output open
                drop(st);
                self.cv.notify_all();
                return;
            }
            if w.expired() {
                drop(st);
                return self.silent(proc, &format!("the engine said nothing for {age:.0} s during the request"));
            }
            (w.heard, age, self.limits.stall.filter(|s| w.look_due(*s)))
        };
        if look.is_none() {
            return;
        }
        // both ask outside the lock: the telemetry may be asking the engine for its own figures
        let activity = (self.limits.activity)(proc.pid);
        let gpu = activity.is_some() && (self.spawn.gpu_busy)();
        let verdict = {
            let mut st = self.lock();
            match st.run_of(generation).filter(|r| r.owes() && r.watch.heard == heard) {
                Some(run) => run.watch.look(activity, gpu),
                None => Verdict::Fine,
            }
        };
        match verdict {
            Verdict::Fine => {}
            Verdict::Working if self.lock().run_of(generation).is_some_and(|r| !r.slots.is_empty()) => say(&format!(
                "[sfnx] the engine has said nothing for {age:.0} s but is still working; it is not ended (with slots there is \
                 no limit on that). If it is stuck, restart the server."
            )),
            Verdict::Working => say(&format!(
                "[sfnx] the engine has said nothing for {age:.0} s but is still working; it is not ended (the limit is \
                 engine_silence_s). If it is stuck, \"engine_silence_s\" can be set lower."
            )),
            Verdict::Frozen => {
                let what = format!(
                    "the engine said nothing for {age:.0} s and used no CPU or disk in that time (frozen; \
                     STRATA_ENGINE_STALL_S sets this, 0 = off)"
                );
                self.silent(proc, &what);
            }
        }
    }

    /// Ends an engine that lost step with the server, so its memory comes back and the next request starts it again.
    /// Every request on it learns of it by the end of its lines.
    pub fn silent(&self, proc: &Arc<Proc>, what: &str) {
        if proc.doomed.swap(true, Ordering::SeqCst) {
            return; // ended already, for another reason
        }
        let _ = proc.ended_for.set(format!("{what}; the server ended the engine")); // set once: doomed was not
        self.lock().silenced = true;
        proc.kill();
        proc.wait(Duration::from_secs(20));
        if let Some(run) = self.lock().run_of(proc.generation) {
            run.bury();
        }
        self.cv.notify_all();
    }

    // ------------------------------------------------------------------------------------------------ ending

    /// close(), asked for from outside: a restart under way gives up.
    pub fn close(&self) -> Result<()> {
        self.lock().stops += 1;
        self.end_process()
    }

    pub fn kill(&self) {
        let proc = {
            let mut st = self.lock();
            st.stops += 1;
            st.proc.clone()
        };
        if let Some(p) = proc {
            p.kill();
        }
    }

    /// STOP and QUIT (the engine unpins tens of GB itself, which takes a while), then terminate, then kill.
    fn end_process(&self) -> Result<()> {
        let Some(proc) = self.lock().proc.clone() else { return Ok(()) };
        let l = &self.limits;
        proc.doomed.store(true, Ordering::SeqCst);
        self.cv.notify_all(); // nothing waiting is sent to it any more
        if proc.poll().is_none() {
            // STOP first: a request still running ends at its next step instead of being waited for
            let end = Instant::now() + l.quit;
            {
                let mut stdin = lock(&proc.stdin); // a writer gives it up once the process is doomed
                if let Some(pipe) = stdin.as_mut() {
                    let mut rest = &b"STOP\nQUIT\n"[..];
                    while !rest.is_empty() && Instant::now() < end && proc.poll().is_none() {
                        match pipe.write(rest) {
                            Ok(n) => rest = &rest[n..],
                            Err(e) if e.kind() == io::ErrorKind::WouldBlock => writable(pipe),
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                            Err(_) => break, // it has closed its input: it is ending
                        }
                    }
                }
                stdin.take();
            }
            let steps = [(None, end.saturating_duration_since(Instant::now())), (Some(libc::SIGTERM), l.term), (Some(libc::SIGKILL), l.kill)];
            let ended = steps.into_iter().any(|(sig, most)| {
                if let Some(sig) = sig {
                    proc.signal(sig);
                }
                proc.wait(most).is_some()
            });
            if !ended {
                if let Some(run) = self.lock().run_of(proc.generation) {
                    run.bury(); // whoever still waits for it is told
                }
                return Err(Error::EngineStuck(
                    "the engine is still releasing its GPU memory and RAM; it did not exit after STOP, QUIT, terminate and kill".into(),
                ));
            }
        }
        lock(&proc.stdin).take();
        // the reader passes on the engine's last lines before the requests are told it is gone
        let end = Instant::now() + Duration::from_secs(2);
        let mut st = self.lock();
        while st.run_of(proc.generation).is_some_and(|r| !r.over) && Instant::now() < end {
            st = self.cv.wait_timeout(st, Duration::from_millis(50)).unwrap_or_else(PoisonError::into_inner).0;
        }
        if let Some(run) = st.run_of(proc.generation) {
            run.bury();
        }
        if st.proc.as_ref().is_some_and(|p| p.generation == proc.generation) {
            st.proc = None;
        }
        drop(st);
        self.cv.notify_all();
        Ok(())
    }

    /// Why the engine most likely ended, from what it said and the end of its log.
    pub fn death_note(&self) -> String {
        let (silenced, last_err, proc) = {
            let st = self.lock();
            (st.silenced, st.last_err.clone(), st.proc.clone())
        };
        if silenced {
            return "The engine and the server lost step (issue #481; a very slow PC can raise \"engine_silence_s\" in the \
                    config, 0 = wait forever). If it happens again, keep the end of the engine log for the report."
                .into();
        }
        let wide = self.spawn.log.as_ref().and_then(|p| read_from_end(p, 262144, 0).ok()).unwrap_or_default().1;
        if let Some(line) = wide.lines().rev().find(|l| l.contains("issue #29")) {
            return format!(
                "The engine stopped itself because it had stopped making progress - a hang it caught. Its log line: {} - keep the \
                 engine log for the report.",
                line.trim()
            );
        }
        let code = proc.and_then(|p| p.exit_code(Duration::ZERO)).filter(|c| *c >= 0);
        if let Some(code) = code {
            if let Some(err) = last_err.filter(|e| !e.is_empty()) {
                return format!("The engine exited (code {code}) after it reported: {err} - keep the engine log for the report.");
            }
            let from = wide.char_indices().rev().nth(4095).map_or(0, |(i, _)| i);
            let own = |l: &&str| ["sfnx", "fnx", "ERR"].iter().any(|p| l.starts_with(p));
            if let Some(last) = wide[from..].lines().rev().map(str::trim).find(own) {
                return format!(
                    "The engine exited (code {code}). Its last log line: {last} - if that does not explain it, keep the engine log \
                     for the report."
                );
            }
        }
        "The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | grep -i -E 'killed \
         process|out of memory'). Keep the end of the engine log for the report."
            .into()
    }
}

/// The lines up to READY; `Err(Some(line))` for a READY without a context, `Err(None)` when the output closed first.
fn read_ready(out: &mut impl BufRead) -> std::result::Result<Ready, Option<String>> {
    let (mut buf, mut info) = (Vec::new(), Vec::<(String, J)>::new());
    loop {
        buf.clear();
        if out.read_until(b'\n', &mut buf).map_err(|_| None)? == 0 {
            return Err(None);
        }
        let line = String::from_utf8_lossy(&buf);
        if line.starts_with("INFO ") {
            for kv in line.split_whitespace().skip(1) {
                let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
                let whole = v.parse().ok().filter(|_| !v.starts_with('+'));
                info.push((k.to_owned(), whole.map_or_else(|| J::from(v), J::Int)));
            }
        }
        if line.starts_with("READY") {
            let context = line.split_whitespace().nth(1).and_then(|w| w.parse().ok()).filter(|n| *n > 0);
            return context.map(|context| Ready { context, info }).ok_or_else(|| Some(line.trim().to_owned()));
        }
    }
}

/// While the engine starts (minutes from a cold disk) the journal says so now and then, so a quiet start does not read as
/// a hang. It ends when what this returns is dropped.
fn narrate() -> mpsc::Sender<()> {
    let (tx, rx) = mpsc::channel::<()>();
    let t0 = Instant::now();
    say("[sfnx] starting the engine: reading the model's weights ...");
    let told = std::thread::Builder::new().name("engine-narrator".into()).spawn(move || {
        while rx.recv_timeout(Duration::from_secs(20)) == Err(RecvTimeoutError::Timeout) {
            say(&format!("[sfnx] still starting ({:.0} s) ...", t0.elapsed().as_secs_f64()));
        }
    });
    if let Err(e) = told {
        say(&format!("[sfnx] no news of the start will follow: {e}"));
    }
    tx
}

/// Python's str(OSError) for a file.
fn os_words(e: &io::Error, name: &str) -> String {
    let Some(code) = e.raw_os_error() else { return e.to_string() };
    let words = e.to_string();
    let words = words.strip_suffix(&format!(" (os error {code})")).unwrap_or(&words);
    format!("[Errno {code}] {words}: '{name}'")
}

fn local_time() -> String {
    // SAFETY: localtime_r and strftime write into the buffers given, whose sizes they are told
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        let mut buf = [0u8; 32];
        if libc::localtime_r(&now, &mut tm).is_null() {
            return now.to_string();
        }
        let n = libc::strftime(buf.as_mut_ptr().cast(), buf.len(), c"%Y-%m-%d %H:%M:%S".as_ptr(), &tm);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}

/// The file's text from `most` bytes before its end, never from before `offset`; whether that cut into it.
fn read_from_end(path: &Path, most: u64, offset: u64) -> io::Result<(bool, String)> {
    let mut f = File::open(path)?;
    let start = offset.max(f.seek(SeekFrom::End(0))?.saturating_sub(most));
    f.seek(SeekFrom::Start(start))?;
    let mut bytes = Vec::new();
    f.take(most).read_to_end(&mut bytes)?;
    Ok((start > offset, String::from_utf8_lossy(&bytes).into_owned()))
}

/// The last `n` lines the log got since `offset` (this start's), for the error of a start that failed; "" without any.
pub fn log_tail(path: &Path, offset: u64, n: usize) -> String {
    let Ok((cut, text)) = read_from_end(path, 64 * 1024, offset) else { return String::new() };
    let lines: Vec<&str> = text.lines().skip(usize::from(cut)).map(str::trim_end).filter(|l| !l.is_empty()).collect();
    if lines.is_empty() {
        return String::new();
    }
    let last = &lines[lines.len().saturating_sub(n)..];
    format!("\nthe engine log's last lines:\n{}", last.iter().map(|l| format!("  {l}")).collect::<Vec<_>>().join("\n"))
}

/// What a request needs to know of the run it is on.
#[derive(Clone, Copy, Debug)]
pub struct Facts {
    pub batch: usize,
    /// The ids go as bytes behind the request line.
    pub raw_ids: bool,
    /// A slot's conversation can go on in the solo path.
    pub slot_cache: bool,
}
