//! The resident engine process (`bin/sfnx --serve`): its line protocol, its batch slots, its death and restart.
//!
//! Four kinds of thread meet here. Each request runs its pass (pass.rs) on its own thread and is the only one to write
//! for itself; one reader thread per process passes every line on to the request it is for and frees the slots nobody waits
//! for (core.rs), and one looks whether the process is frozen; a restart runs on the thread that asked for it. What they share is in state.rs.
pub mod core;
mod pass;
pub mod protocol;
pub mod state;
pub mod watch;

use self::core::{Core, arg};
use crate::contract::{Cancel, Ended, Engine, Flow, GenRequest, Step};
use crate::error::Result;
use crate::value::{J, round};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub struct Spawn {
    pub exe: String,
    pub args: Vec<String>,
    pub cwd: PathBuf,
    pub log: Option<PathBuf>,
    /// The whole environment, not additions to this process's.
    pub env: Vec<(String, String)>,
    /// The format's stop tokens.
    pub eos: Vec<u32>,
    /// Seconds a request's engine may print nothing before it is ended; 0: for ever.
    pub silence_s: f64,
    /// Whether the cards are at work (the telemetry's reading): such an engine is not frozen.
    pub gpu_busy: Box<dyn Fn() -> bool + Send + Sync>,
}

/// How long each wait lasts; tests shorten them.
pub struct Limits {
    /// How often a wait looks at its request's cancel and at the engine.
    pub poll: Duration,
    /// A quiet request's keep-alives.
    pub beat: Duration,
    /// STRATA_ENGINE_READY_S (900; 0: None): from the start to READY.
    pub ready: Option<Duration>,
    /// STRATA_ENGINE_STALL_S (90; 0: None): quiet without any CPU or disk work, which is frozen.
    pub stall: Option<f64>,
    /// How long each step of ending the engine may take.
    pub quit: Duration,
    pub term: Duration,
    pub kill: Duration,
    /// Between the tries of a restart.
    pub retry: Duration,
    /// How long a slot the engine refused stays out of the picks.
    pub park: Duration,
    /// How long a request that left at its stop token waits for the slot's figures.
    pub bdone: Duration,
    /// How long an engine with slots may take to end a request it was told to stop.
    pub drain: Duration,
    pub activity: fn(u32) -> Option<watch::Activity>,
}

/// A number of seconds from the environment; None for 0 or less.
fn seconds(name: &str, default: f64) -> Option<f64> {
    let v = std::env::var(name).ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| !v.is_nan()).unwrap_or(default);
    (v > 0.0).then_some(v.min(1e9))
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            poll: Duration::from_millis(250),
            beat: Duration::from_secs(10),
            ready: seconds("STRATA_ENGINE_READY_S", 900.0).map(Duration::from_secs_f64),
            stall: seconds("STRATA_ENGINE_STALL_S", 90.0),
            quit: Duration::from_secs(20),
            term: Duration::from_secs(5),
            kill: Duration::from_secs(20),
            retry: Duration::from_secs(15),
            park: Duration::from_secs(2),
            bdone: Duration::from_secs(2),
            drain: Duration::from_secs(600),
            activity: watch::activity,
        }
    }
}

/// A journal line. A closed stdout is no reason to fail a request.
fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}").and_then(|()| out.flush());
}

/// STRATA_BATCH_TRACE: what goes to the engine and comes back, on stderr.
fn trace(what: &[&str]) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("STRATA_BATCH_TRACE").is_some_and(|v| !v.is_empty())) {
        let _ = writeln!(std::io::stderr(), "[batch-trace] {:?} {}", std::thread::current().id(), what.join(" ").trim_end());
    }
}

/// Starts the engine and waits for READY.
/// `made`: gets it before it starts.
pub fn start(spawn: Spawn, made: impl FnOnce(Arc<dyn Engine>)) -> Result<Arc<dyn Engine>> {
    let engine = Arc::new(Resident::new(spawn, Limits::default()));
    made(engine.clone());
    engine.first_start()?;
    Ok(engine)
}

/// The engine's process and everyone who waits for it. Dropping it ends the process.
pub struct Resident(Arc<Core>);

impl Resident {
    /// The process not started: restart() does.
    pub fn new(spawn: Spawn, limits: Limits) -> Resident {
        Resident(Core::new(spawn, limits))
    }
    pub fn first_start(&self) -> Result<()> {
        let stops = self.0.lock().stops;
        self.0.launch(stops)
    }
    /// Every slot free, nothing asked, nobody waiting and the control lines free.
    pub fn idle(&self) -> bool {
        let st = self.0.lock();
        let now = Instant::now();
        let free = |s: &state::Slot| s.is_free(now) && !s.decoding;
        let quiet = |r: &state::Run| !r.taken && !r.owes() && r.slots.iter().all(free);
        st.queue.is_empty() && st.run.as_ref().is_none_or(quiet)
    }
    /// The tokens each slot holds for a conversation's next turn.
    pub fn held(&self) -> Vec<Vec<u32>> {
        self.0.lock().run.as_ref().map_or(Vec::new(), |r| r.slots.iter().map(|s| s.held.clone()).collect())
    }
    /// The process's number, while there is one.
    pub fn pid(&self) -> Option<u32> {
        self.0.lock().proc.as_ref().map(|p| p.pid)
    }
    /// Gone once nothing, a thread included, has this engine any more.
    pub fn trace_of(&self) -> std::sync::Weak<dyn Send + Sync> {
        let core: Arc<dyn Send + Sync> = self.0.clone();
        Arc::downgrade(&core)
    }
}

impl Drop for Resident {
    fn drop(&mut self) {
        self.0.kill();
    }
}

impl Engine for Resident {
    fn generate(&self, r: &GenRequest, cancel: &Cancel, sink: &mut dyn FnMut(Step) -> Flow) -> Ended {
        pass::Pass::run(&self.0, r, cancel, sink)
    }
    fn alive(&self) -> bool {
        self.0.alive()
    }
    fn starting(&self) -> bool {
        self.0.lock().starting
    }
    fn max_context(&self) -> usize {
        self.0.lock().max_context
    }
    fn known_context(&self) -> usize {
        self.0.lock().known_context
    }
    fn restart(&self) -> Result<()> {
        self.0.restart()
    }
    fn close(&self) -> Result<()> {
        self.0.close()
    }
    fn kill(&self) {
        self.0.kill();
    }
    fn exit_code(&self) -> Option<i32> {
        let proc = self.0.lock().proc.clone();
        proc.and_then(|p| p.exit_code(Duration::from_secs(5)))
    }
    fn death_note(&self) -> String {
        self.0.death_note()
    }
    fn info(&self) -> J {
        J::Map(self.0.lock().info.clone())
    }
    fn batch(&self) -> usize {
        self.0.lock().run.as_ref().map_or(0, |r| r.facts.batch)
    }

    fn slots_view(&self) -> Vec<J> {
        let st = self.0.lock();
        let Some(run) = &st.run else { return Vec::new() };
        let view = |(b, s): (usize, &state::Slot)| {
            let Some(l) = &s.live else {
                return J::obj([("slot", b.into()), ("state", "idle".into()), ("held_tokens", s.held.len().into())]);
            };
            let reading = l.decoding_since.is_none();
            let rate = l.decoding_since.map(|t| round(l.generated as f64 / t.elapsed().as_secs_f64().max(1e-6), 1));
            J::obj([
                ("slot", b.into()),
                ("state", if reading { "reading" } else { "decoding" }.into()),
                ("request_id", l.request_id.clone().into()),
                ("prompt_tokens", l.prompt_tokens.into()),
                ("prompt_read", reading.then_some(l.prompt_read).into()),
                ("read_tok_s", l.read_tok_s.filter(|_| reading).into()),
                ("reused", l.reused.into()),
                ("read_ms", l.read_ms.into()),
                ("generated", l.generated.into()),
                ("context_tokens", (l.prompt_tokens + l.generated).into()),
                ("elapsed_s", round(Instant::now().duration_since(l.started).as_secs_f64(), 1).into()),
                ("tok_s", rate.into()),
            ])
        };
        run.slots.iter().enumerate().map(view).collect()
    }

    fn waiting(&self) -> usize {
        self.0.lock().waiting().0
    }
    fn admitting(&self) -> usize {
        self.0.lock().waiting().1
    }
    fn progress(&self) -> Option<(u64, u64)> {
        self.0.lock().run.as_ref().and_then(|r| r.progress)
    }
    fn read_rate(&self) -> Option<f64> {
        self.0.lock().run.as_ref().and_then(state::Run::read_rate)
    }
    fn model_path(&self) -> Option<String> {
        arg(&self.0.spawn.args, "--native").cloned()
    }
    fn log(&self) -> Option<(PathBuf, u64)> {
        let start = self.0.lock().log_start;
        self.0.spawn.log.clone().map(|p| (p, start))
    }
}
