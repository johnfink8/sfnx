//! When an engine that owes a line has been quiet for too long. Two limits: `silence_s` with nothing printed, generous, as
//! a slow machine reads a prompt chunk for minutes without a line; and a much shorter one for an engine that in that time
//! also used no CPU, moved no bytes and left the cards idle: that one is frozen, not slow.
use std::time::Instant;

/// The largest chunk a prompt is read in, and the slowest reading: what the first line may take beyond the silence.
const CHUNK_MAX: usize = 32768;
const FLOOR_TOK_S: f64 = 50.0;
/// A chunk may take this many times what the last one did.
const SLACK: f64 = 3.0;
/// Work below this in a whole stall window is none.
const CPU_EPS_S: f64 = 0.5;
const IO_EPS_B: u64 = 1 << 20;

/// CPU seconds and I/O bytes a process has used so far.
pub type Activity = (f64, u64);

pub struct Watch {
    silence_s: f64,
    /// The last line, or the last thing asked of the engine.
    pub heard: Instant,
    /// Seconds it may be quiet from then; 0: for ever.
    pub allow: f64,
    /// The request was told to stop: its end has a time of its own (`Pass::overdue`).
    stopped: bool,
    read_to: u64,
    /// Its activity when this silence was first looked at, and when that was.
    base: Option<(Activity, Instant)>,
    warned: bool,
}

pub enum Verdict {
    Fine,
    /// Work goes on, said for the first time in this silence.
    Working,
    Frozen,
}

impl Watch {
    pub fn new(silence_s: f64) -> Watch {
        Watch { silence_s, heard: Instant::now(), allow: silence_s, stopped: false, read_to: 0, base: None, warned: false }
    }
    /// The engine was asked something, or said something.
    pub fn touch(&mut self) {
        self.heard = Instant::now();
        self.base = None;
        self.warned = false;
    }
    /// Returns the seconds the engine has to end the request.
    pub fn stops(&mut self) -> f64 {
        self.touch();
        self.stopped = true;
        self.allow
    }
    pub fn read_starts(&mut self, prompt: usize) {
        self.stopped = false;
        self.read_to = 0;
        self.allow = if self.silence_s > 0.0 { self.silence_s + prompt.min(CHUNK_MAX) as f64 / FLOOR_TOK_S } else { 0.0 };
    }
    pub fn resumed(&mut self, at: u64) {
        self.read_to = at;
    }
    /// A chunk was read; `rate`: the engine's own tokens a second, where its PP has them.
    pub fn read(&mut self, done: u64, rate: f64) {
        let chunk = done.saturating_sub(self.read_to) as f64;
        self.read_to = done;
        if self.silence_s > 0.0 && rate > 0.0 && chunk > 0.0 {
            self.allow = self.silence_s.max(SLACK * chunk / rate);
        }
    }
    /// The prompt is read.
    pub fn read_ends(&mut self) {
        self.allow = self.silence_s;
    }
    pub fn expired(&self) -> bool {
        !self.stopped && self.allow > 0.0 && self.heard.elapsed().as_secs_f64() >= self.allow
    }
    /// Whether a look at the activity is due: the first of a silence, and one a stall window after the last.
    pub fn look_due(&self, stall_s: f64) -> bool {
        self.base.is_none_or(|(_, at)| at.elapsed().as_secs_f64() >= stall_s)
    }
    /// `now`: None when the activity cannot be read, which decides nothing.
    pub fn look(&mut self, now: Option<Activity>, gpu_busy: bool) -> Verdict {
        let Some(now) = now else { return Verdict::Fine };
        let before = self.base.replace((now, Instant::now()));
        match before {
            None => Verdict::Fine,
            Some((b, _)) if !gpu_busy && idle(b, now) => Verdict::Frozen,
            Some(_) if self.warned => Verdict::Fine,
            Some(_) => {
                self.warned = true;
                Verdict::Working
            }
        }
    }
}

/// No work between two samples.
fn idle(a: Activity, b: Activity) -> bool {
    b.0 - a.0 <= CPU_EPS_S && b.1.saturating_sub(a.1) <= IO_EPS_B
}

/// From /proc: user and system time, and the bytes that reached the disk.
#[cfg(target_os = "linux")]
pub fn activity(pid: u32) -> Option<Activity> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let f: Vec<&str> = stat.rsplit_once(')')?.1.split_whitespace().collect();
    let ticks = f.get(11)?.parse::<u64>().ok()? + f.get(12)?.parse::<u64>().ok()?;
    // SAFETY: sysconf only reads a constant of the system
    let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    let io = std::fs::read_to_string(format!("/proc/{pid}/io")).ok()?;
    let bytes = |k: &str| io.lines().find_map(|l| l.strip_prefix(k)?.trim().parse::<u64>().ok());
    Some((ticks as f64 / hz as f64, bytes("read_bytes:")? + bytes("write_bytes:")?))
}

#[cfg(not(target_os = "linux"))]
pub fn activity(_pid: u32) -> Option<Activity> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_without_work_between_them() {
        assert!(idle((10.0, 100), (10.2, 100)));
        assert!(!idle((10.0, 100), (13.0, 100)));
        assert!(!idle((10.0, 100), (10.0, 100 + (8 << 20))));
    }

    #[test]
    fn a_read_is_given_the_time_of_its_chunks() {
        let mut w = Watch::new(300.0);
        w.read_starts(1000);
        assert_eq!(w.allow, 320.0);
        w.read_starts(1_000_000);
        assert_eq!(w.allow, 300.0 + 32768.0 / 50.0);
        w.resumed(8000);
        w.read(10000, 0.0); // a PP without a rate changes nothing
        assert_eq!(w.allow, 300.0 + 32768.0 / 50.0);
        w.read(42000, 100.0);
        assert_eq!(w.allow, 960.0);
        w.read(42100, 100.0);
        assert_eq!(w.allow, 300.0);
        let mut w = Watch::new(0.0);
        w.read_starts(1000);
        w.read(100, 1.0);
        w.read_ends();
        assert!(w.allow == 0.0 && !w.expired());
    }

    #[test]
    fn a_stopped_request_has_its_own_time() {
        let mut w = Watch::new(1e-9);
        let tick = || std::thread::sleep(std::time::Duration::from_millis(1)); // past one step of any clock
        w.read_ends();
        tick();
        assert!(w.expired());
        assert_eq!(w.stops(), 1e-9);
        w.read_ends(); // a token that was on its way
        assert!(!w.expired());
        w.read_starts(0);
        tick();
        assert!(w.expired());
    }

    #[test]
    fn the_verdict() {
        let mut w = Watch::new(300.0);
        assert!(w.look_due(1000.0));
        assert!(matches!(w.look(None, false), Verdict::Fine));
        assert!(w.look_due(1000.0)); // no reading: nothing to compare with yet
        assert!(matches!(w.look(Some((1.0, 0)), false), Verdict::Fine));
        assert!(!w.look_due(1000.0));
        assert!(matches!(w.look(Some((1.0, 0)), true), Verdict::Working)); // the cards are at work
        assert!(matches!(w.look(Some((9.0, 0)), false), Verdict::Fine)); // said once
        assert!(matches!(w.look(Some((9.1, 0)), false), Verdict::Frozen));
        w.touch();
        assert!(matches!(w.look(Some((9.1, 0)), false), Verdict::Fine));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn this_process_has_an_activity() {
        assert!(activity(std::process::id()).is_some());
    }
}
