//! The engine's side of the server against a process that speaks its protocol (examples/fake_engine.rs: what a prompt's
//! first four ids ask of it).
use sfnx_front::contract::{Cancel, Ended, Engine, Flow, GenRequest, Step};
use sfnx_front::engine::{Limits, Resident, Spawn};
use sfnx_front::error::Error;
use sfnx_front::value::J;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const END: u32 = 2;
const SILENT: u32 = 1;
const DIE_IN_REPLY: u32 = 2;
const REFUSED: u32 = 3;
const SLOT_REFUSED_ONCE: u32 = 4;
const SLOT_REFUSED: u32 = 5;
const BAD_DONE: u32 = 6;
const BAD_BDONE: u32 = 7;
const LATE_BDONE: u32 = 8;
const DIE_IN_READ: u32 = 9;
const KILLED_IN_REPLY: u32 = 10;
const DEAF: u32 = 11;
const SLOT_GIVEN_AWAY: u32 = 12;
const QUIET_READ: u32 = 13;
const BAD_TOKEN: u32 = 14;
const IGNORES_STOP: u32 = 15;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn example(name: &str) -> String {
    // cargo puts the examples beside the server; where this test's own program lies differs between its versions
    let path = Path::new(env!("CARGO_BIN_EXE_sfnx-front")).with_file_name("examples").join(name);
    assert!(path.exists(), "{} is not built: cargo build --example {name}", path.display());
    path.to_str().unwrap().to_owned()
}

struct Rig {
    dir: PathBuf,
    engine: Arc<Resident>,
}

impl Rig {
    /// An engine not started yet, its waits short.
    fn lazy(args: &str, tweak: impl FnOnce(&mut Spawn, &mut Limits)) -> Rig {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("engine-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
        std::fs::create_dir_all(&dir).unwrap();
        let args = format!("{args} --log DIR/requests --hold DIR/hold").replace("DIR", dir.to_str().unwrap());
        let mut spawn = Spawn {
            exe: example("fake_engine"),
            args: args.split_whitespace().map(str::to_owned).collect(),
            cwd: dir.clone(),
            log: None,
            env: Vec::new(),
            eos: vec![END],
            silence_s: 20.0,
            gpu_busy: Box::new(|| false),
        };
        let mut limits = Limits { retry: ms(10), park: ms(100), stall: None, ready: Some(Duration::from_secs(20)), ..Limits::default() };
        tweak(&mut spawn, &mut limits);
        Rig { dir, engine: Arc::new(Resident::new(spawn, limits)) }
    }
    fn with(args: &str, tweak: impl FnOnce(&mut Spawn, &mut Limits)) -> Rig {
        let rig = Rig::lazy(args, tweak);
        rig.engine.first_start().unwrap();
        rig
    }
    fn new(args: &str) -> Rig {
        Rig::with(args, |_, _| {})
    }
    fn file(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
    fn log(&self) -> Vec<String> {
        std::fs::read_to_string(self.file("requests")).unwrap_or_default().lines().map(str::to_owned).collect()
    }
    fn logged(&self, start: &str) -> Vec<String> {
        self.log().into_iter().filter(|l| l.starts_with(start)).collect()
    }
    fn go(&self, r: Req) -> Got {
        r.run(&*self.engine, &Cancel::default())
    }
    /// Nothing is left behind, and the engine was never sent what it may not be.
    fn clean(&self) {
        until("every slot free and nobody waiting", || self.engine.idle());
        assert_eq!(self.logged("VIOLATION"), [""; 0]);
        assert_eq!((self.engine.waiting(), self.engine.admitting()), (0, 0));
    }
    /// Ends the engine from outside, as the system does.
    fn kill_engine(&self) {
        let pid = self.pid();
        // SAFETY: the fake engine's own pid
        unsafe { libc::kill(pid, libc::SIGKILL) };
        until("the engine's death noticed", || !self.engine.alive());
    }
    fn pid(&self) -> i32 {
        self.engine.pid().unwrap() as i32
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        let trace = self.engine.trace_of();
        let closed = self.engine.close();
        self.engine = Arc::new(Resident::new(
            Spawn { exe: String::new(), args: vec![], cwd: PathBuf::new(), log: None, env: vec![], eos: vec![], silence_s: 0.0, gpu_busy: Box::new(|| false) },
            Limits::default(),
        ));
        if !thread::panicking() {
            closed.unwrap();
            until("no thread left with the engine", || trace.upgrade().is_none());
            std::fs::remove_dir_all(&self.dir).unwrap();
        }
    }
}

fn until(what: &str, f: impl Fn() -> bool) {
    let end = Instant::now() + Duration::from_secs(15);
    while !f() {
        assert!(Instant::now() < end, "not in time: {what}");
        thread::sleep(ms(2));
    }
}

#[derive(Clone, Copy)]
struct Req {
    n: u32,
    /// Tokens in its whole reply, before END.
    reply: u32,
    prompt: usize,
    max_new: usize,
    flag: u32,
    /// The sink says Stop at this many tokens.
    leave: usize,
}

/// Request `n`, with a short prompt and `reply` tokens to come.
fn req(n: u32, reply: u32) -> Req {
    Req { n, reply, prompt: 10, max_new: 900, flag: 0, leave: usize::MAX }
}

struct Got {
    tokens: Vec<u32>,
    beats: usize,
    end: Ended,
    took: Duration,
}

impl Req {
    fn ids(&self) -> Vec<u32> {
        let mut ids = vec![self.n, self.reply, self.prompt as u32, self.flag];
        ids.extend((4..self.prompt as u32).map(|i| 5000 + i % 1000));
        ids
    }
    fn run(&self, e: &dyn Engine, cancel: &Cancel) -> Got {
        self.run_with(e, cancel, &mut |_| {})
    }
    fn run_with(&self, e: &dyn Engine, cancel: &Cancel, each: &mut dyn FnMut(usize)) -> Got {
        let ids = self.ids();
        let sampling = J::Map(vec![]);
        let r = GenRequest { ids: &ids, keep: None, max_new: self.max_new, sampling: &sampling, embeddings: None, image_keys: &[] };
        let (mut tokens, mut beats) = (Vec::new(), 0);
        let t0 = Instant::now();
        let end = e.generate(&r, cancel, &mut |s| {
            match s {
                Step::Token(t) => {
                    let k = tokens.len() as u32;
                    let want = if k >= self.reply && self.flag != IGNORES_STOP { END } else { self.n * 1000 + k };
                    assert_eq!(t, want, "request {}'s token {k}", self.n);
                    tokens.push(t);
                    each(tokens.len());
                    assert!(tokens.len() <= self.leave, "a token after Stop");
                }
                Step::Beat => beats += 1,
            }
            if tokens.len() >= self.leave { Flow::Stop } else { Flow::Go }
        });
        Got { tokens, beats, end, took: t0.elapsed() }
    }
}

impl Got {
    /// The whole reply, and figures that count it.
    fn whole(&self, r: Req) -> &Self {
        if let Err(e) = &self.end.result {
            panic!("request {}: {e}", r.n);
        }
        let n = (r.reply as usize + 1).min(r.max_new);
        assert_eq!(self.tokens.len(), n, "request {}", r.n);
        let f = self.end.figures.as_ref().unwrap();
        assert_eq!(f.generated as usize, n, "request {}: {f:?}", r.n);
        assert_eq!(f.finish, if n > r.reply as usize { "stop" } else { "length" });
        self
    }
    fn died(&self) -> &str {
        match &self.end.result {
            Err(Error::EngineDied(m)) => m,
            r => panic!("not EngineDied: {r:?}"),
        }
    }
}

/// `f` on a thread, waited for but never for ever: a hang fails the test instead of the whole run.
fn spawn<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> impl FnOnce() -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || tx.send(f()));
    move || rx.recv_timeout(Duration::from_secs(50)).expect("a request that hangs or panicked")
}

fn send(rig: &Rig, r: Req, cancel: &Cancel) -> impl FnOnce() -> Got + use<> {
    let (e, c) = (rig.engine.clone(), cancel.clone());
    spawn(move || r.run(&*e, &c))
}

/// Request `n` and `n` + 1 on their way into two slots: the first is held on the solo path until the second waits. The one
/// with the odd number has the flag. Both end when their cancels are set.
fn two_in_slots(rig: &Rig, n: u32, flag: u32) -> [(Cancel, Box<dyn FnOnce() -> Got>); 2] {
    std::fs::write(rig.file("hold"), "").unwrap();
    let start = |n: u32| {
        let c = Cancel::default();
        let got = send(rig, Req { flag: if n % 2 == 1 { flag } else { 0 }, ..req(n, 990) }, &c);
        (c, Box::new(got) as Box<dyn FnOnce() -> Got>)
    };
    let first = start(n);
    until("the first at the engine", || rig.logged("GEN").iter().any(|l| l.contains(&format!(" n={n} "))));
    let second = start(n + 1);
    until("the second waiting", || rig.engine.waiting() == 1);
    std::fs::remove_file(rig.file("hold")).unwrap();
    [first, second]
}

fn decoding(rig: &Rig) -> usize {
    rig.engine.slots_view().iter().filter(|s| s.get("state") == Some(&J::from("decoding"))).count()
}

// ------------------------------------------------------------------------------------------------ plain requests

#[test]
fn a_request_alone() {
    for args in ["", "--raw", "--batch 2", "--batch 2 --raw"] {
        let rig = Rig::new(args);
        for n in 1..4 {
            let r = Req { prompt: 100, ..req(n, 20) };
            let got = rig.go(r);
            got.whole(r);
            assert_eq!(got.beats, 3); // a chunk each
            let f = got.end.figures.unwrap();
            assert_eq!((f.prompt_tokens, f.reused, f.drafts_accepted, f.drafts_offered, f.prompt_ms), (100, 3, 1, 2, 5.0));
        }
        let r = Req { max_new: 7, ..req(9, 20) };
        assert_eq!(rig.go(r).whole(r).end.figures.as_ref().unwrap().finish, "length");
        assert_eq!(rig.logged("GEN").len(), 4, "{args}");
        assert_eq!(rig.engine.max_context(), 4096);
        rig.clean();
    }
}

#[test]
fn requests_at_once_share_the_slots() {
    for raw in ["", "--raw"] {
        let rig = Rig::new(&format!("--batch 2 --step-us 2000 {raw}"));
        let sent: Vec<_> = [req(1, 200), req(2, 60), req(3, 60)]
            .map(|r| {
                let got = send(&rig, r, &Cancel::default());
                thread::sleep(ms(20));
                (r, got)
            })
            .into();
        let mut most = 0;
        until("a third one waiting for a slot", || rig.engine.admitting() == 1);
        assert_eq!(rig.engine.slots_view().len(), 2);
        for (r, got) in sent {
            most = most.max(decoding(&rig));
            got().whole(r);
        }
        assert!(most >= 1);
        assert!(rig.logged("BGEN").iter().any(|l| l.contains("working=1")), "{:?}", rig.log());
        rig.clean();
    }
}

#[test]
fn an_engine_with_fewer_slots_or_none() {
    let rig = Rig::new("--batch 4 --fit 2");
    assert_eq!(rig.engine.batch(), 2);
    assert_eq!(rig.engine.info().get("batch_slots"), Some(&J::Int(2)));
    rig.go(req(1, 9)).whole(req(1, 9));
    let rig = Rig::new("--batch 4 --fit 0 --step-us 1000");
    assert_eq!(rig.engine.batch(), 0);
    // still one after the other, whoever calls
    let all: Vec<_> = (1..6).map(|n| (req(n, 30), send(&rig, req(n, 30), &Cancel::default()))).collect();
    for (r, got) in all {
        got().whole(r);
    }
    rig.clean();
    // one slot: enough for two requests in turn, also when the long one's read gives way
    let rig = Rig::new("--batch 1 --chunk-us 2000");
    let long = Req { prompt: 3000, ..req(1, 30) };
    let first = send(&rig, long, &Cancel::default());
    thread::sleep(ms(50));
    rig.go(req(2, 30)).whole(req(2, 30));
    first().whole(long);
    rig.clean();
}

#[test]
fn a_consumer_that_stops_leaves_the_slot_and_the_lines() {
    let rig = Rig::new("--batch 2 --step-us 1000");
    let r = Req { leave: 5, ..req(1, 500) };
    let got = rig.go(r);
    assert!(got.end.result.is_ok() && got.tokens.len() == 5);
    assert_eq!(got.end.figures.unwrap().finish, "cancel"); // solo: read to its DONE
    rig.clean();
    let [(ca, a), (cb, b)] = two_in_slots(&rig, 11, 0);
    until("both in slots", || decoding(&rig) == 2);
    ca.set();
    assert_eq!(a().end.figures.unwrap().finish, "cancel");
    let got = rig.go(Req { leave: 5, ..req(2, 500) });
    assert!(got.end.result.is_ok() && got.took < ms(1000));
    until("the slot told to stop", || rig.logged("CANCELLED").iter().any(|l| l.ends_with(" 2")));
    rig.go(req(3, 20)).whole(req(3, 20));
    cb.set();
    assert!(b().end.result.is_ok());
    rig.clean();
}

#[test]
fn a_late_bdone_frees_the_slot_when_it_comes() {
    let rig = Rig::with("--batch 2 --step-us 2000", |_, l| l.bdone = ms(20));
    let [(ca, a), (cb, b)] = two_in_slots(&rig, 12, 0);
    until("both in slots", || decoding(&rig) == 2);
    ca.set();
    a();
    let r = Req { flag: LATE_BDONE, ..req(1, 5) };
    let got = Req { leave: 6, ..r }.run(&*rig.engine, &Cancel::default());
    assert!(got.tokens.len() == 6 && got.end.result.is_ok());
    assert!(!rig.engine.idle());
    rig.go(req(3, 9)).whole(req(3, 9)); // waits for that slot
    cb.set();
    b();
    rig.clean();
}

#[test]
fn a_request_at_its_stop_token_has_the_slots_figures() {
    let rig = Rig::new("--batch 2 --step-us 1000");
    let sent = [req(1, 60), req(2, 60)].map(|r| (r, send(&rig, Req { leave: 61, ..r }, &Cancel::default())));
    for (r, got) in sent {
        got().whole(r);
    }
    assert!(!rig.logged("BGEN").is_empty());
    rig.clean();
}

#[test]
fn pictures_go_with_their_file_and_never_give_way() {
    let rig = Rig::new("--batch 2 --chunk-us 3000 --raw");
    let ids = LONG.ids();
    let sampling = J::obj([("temperature", J::Float(0.5)), ("top_k", J::Int(20))]);
    let (e, path) = (rig.engine.clone(), PathBuf::from("/tmp/pictures.bin"));
    let run = move || {
        let r = GenRequest { ids: &ids, keep: Some(7), max_new: 64, sampling: &sampling, embeddings: Some(&path), image_keys: &[] };
        let mut n = 0;
        let end = e.generate(&r, &Cancel::default(), &mut |s| {
            n += usize::from(matches!(s, Step::Token(_)));
            Flow::Go
        });
        (n, end.figures.unwrap().finish)
    };
    let first = spawn(run.clone());
    thread::sleep(ms(50));
    rig.go(req(2, 9)).whole(req(2, 9));
    assert_eq!(first(), (10, "stop".to_owned()));
    let c = Cancel::default();
    let bg = send(&rig, req(7, 990), &c);
    thread::sleep(ms(50));
    assert_eq!(run(), (10, "stop".to_owned()));
    c.set();
    bg();
    assert_eq!(rig.logged("YIELD"), [""; 0]);
    let sent = [rig.logged("GENI"), rig.logged("BGENI")].concat();
    assert!(sent.len() >= 2 && sent.iter().all(|l| l.contains(" temperature=0.5 top_k=20 keep=7 /tmp/pictures.bin : ")), "{sent:?}");
    rig.clean();
}

#[test]
fn what_the_slots_view_shows() {
    let rig = Rig::new("--batch 2 --step-us 2000 --chunk-us 5000");
    let idle = |b: i128, held: i128| J::obj([("slot", J::Int(b)), ("state", "idle".into()), ("held_tokens", J::Int(held))]);
    assert_eq!(rig.engine.slots_view(), [idle(0, 0), idle(1, 0)]);
    let c = Cancel::default();
    c.name("chatcmpl-7");
    let bg = send(&rig, Req { prompt: 100, ..req(7, 990) }, &c);
    thread::sleep(ms(50));
    let c1 = Cancel::default();
    c1.name("chatcmpl-1");
    let long = send(&rig, LONG, &c1);
    until("one decoding, one reading", || {
        let v = rig.engine.slots_view();
        decoding(&rig) == 1 && v.iter().any(|s| s.get("read_tok_s").is_some_and(|r| *r != J::Null))
    });
    let v = rig.engine.slots_view();
    let names = |s: &J| if let J::Map(m) = s { m.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>().join(" ") } else { panic!() };
    let all = "slot state request_id prompt_tokens prompt_read read_tok_s reused read_ms generated context_tokens elapsed_s tok_s";
    assert!(v.iter().all(|s| names(s) == all), "{v:?}");
    let of = |id: &str| v.iter().find(|s| s.get("request_id") == Some(&J::from(id))).unwrap();
    let (d, r) = (of("chatcmpl-7"), of("chatcmpl-1"));
    assert_eq!((d.get("state"), d.get("prompt_read"), d.get("read_ms")), (Some(&"decoding".into()), Some(&J::Null), Some(&J::Float(5.0))));
    assert_eq!((r.get("state"), r.get("prompt_tokens"), r.get("generated")), (Some(&"reading".into()), Some(&J::Int(3000)), Some(&J::Int(0))));
    assert_eq!((r.get("tok_s"), r.get("reused"), r.get("read_ms")), (Some(&J::Null), Some(&J::Null), Some(&J::Null)));
    let (Some(J::Int(p)), Some(J::Int(g)), Some(J::Int(t))) = (d.get("prompt_tokens"), d.get("generated"), d.get("context_tokens")) else {
        panic!("{d:?}")
    };
    assert!(*g > 0 && p + g == *t);
    assert!(rig.engine.progress().is_some_and(|(done, all)| done <= all) && rig.engine.read_rate().is_some());
    c.set();
    bg();
    long().whole(LONG);
    assert!(rig.engine.slots_view().iter().all(|s| s.get("state") == Some(&"idle".into())));
}

// ------------------------------------------------------------------------------------------------ giving way

/// `first` sent, `second` a moment later: what each got.
fn race(rig: &Rig, first: Req, second: Req) -> (Got, Got) {
    let a = send(rig, first, &Cancel::default());
    thread::sleep(ms(100));
    let b = rig.go(second);
    let a = a();
    a.whole(first);
    b.whole(second);
    rig.clean();
    (a, b)
}

const LONG: Req = Req { n: 1, reply: 9, prompt: 3000, max_new: 64, flag: 0, leave: usize::MAX };

#[test]
fn a_long_prompt_gives_way_to_a_short_one() {
    let rig = Rig::new("--batch 2 --chunk-us 5000");
    let (a, b) = race(&rig, LONG, req(2, 9));
    assert!(b.took + ms(150) < a.took, "{:?} {:?}", a.took, b.took);
    assert_eq!(rig.logged("YIELD").len(), 1, "{:?}", rig.log());
}

#[test]
fn the_way_is_asked_between_far_apart_progress_lines() {
    let rig = Rig::with("--batch 2 --chunk-us 8000 --pp-every 80", |_, _| {});
    race(&rig, LONG, req(2, 9));
    let y = rig.logged("YIELD");
    assert!(y.len() == 1 && y[0].ends_with(&format!(" {}", 80 * 32)), "{y:?}");
}

#[test]
fn an_admission_gives_way_too() {
    let rig = Rig::new("--batch 3 --chunk-us 5000 --step-us 1000");
    let (c, bg) = (Cancel::default(), req(7, 990));
    let bg = send(&rig, bg, &c);
    thread::sleep(ms(30));
    let mut other = Vec::new();
    let a = send(&rig, LONG, &Cancel::default());
    thread::sleep(ms(150));
    let b = rig.go(req(2, 9));
    b.whole(req(2, 9));
    other.push(a());
    other[0].whole(LONG);
    assert!(b.took + ms(100) < other[0].took);
    c.set();
    bg();
    assert!(rig.logged("BGEN").iter().any(|l| l.contains("len=3000")));
    assert_eq!(rig.logged("YIELD").len(), 1, "{:?}", rig.log());
    rig.clean();
}

#[test]
fn no_way_is_given_to_a_long_one() {
    for more in ["", "--pp-every 80"] {
        let rig = Rig::new(&format!("--batch 2 --chunk-us 3000 {more}"));
        race(&rig, LONG, Req { n: 2, ..LONG });
        assert_eq!(rig.logged("YIELD"), [""; 0]);
        assert_eq!(rig.logged("BYIELD"), [""; 0]);
    }
}

#[test]
fn long_long_short_do_not_deadlock() {
    let rig = Rig::new("--batch 2 --chunk-us 4000");
    let sent = [LONG, Req { n: 2, ..LONG }, req(3, 9)].map(|r| {
        let got = send(&rig, r, &Cancel::default());
        thread::sleep(ms(100));
        (r, got)
    });
    for (r, got) in sent {
        got().whole(r);
    }
    rig.clean();
}

#[test]
fn left_alone_it_goes_back_to_the_solo_path_and_keeps_its_totals() {
    let rig = Rig::new("--batch 2 --slot-cache --step-us 2000");
    let long = Req { prompt: 50, ..req(1, 400) };
    let a = send(&rig, long, &Cancel::default());
    thread::sleep(ms(60));
    rig.go(req(2, 20)).whole(req(2, 20));
    let a = a();
    a.whole(long);
    let kinds: Vec<String> = rig.log().iter().filter(|l| l.contains("GEN")).map(|l| l.split(' ').next().unwrap().to_owned()).collect();
    assert_eq!(kinds.first().map(String::as_str), Some("GEN"));
    assert!(kinds.contains(&"BGEN".to_owned()));
    assert_eq!(kinds.last().map(String::as_str), Some("GEN"), "{kinds:?}");
    let f = a.end.figures.unwrap();
    assert_eq!((f.reused, f.prompt_ms, f.finish.as_str()), (3, 5.0, "stop")); // the first read's reuse, not its own output's
    assert!(f.decode_ms > 100.0, "{f:?}");
    rig.clean();
}

#[test]
fn a_next_turn_goes_back_to_its_slot() {
    let rig = Rig::new("--batch 2 --step-us 1000");
    let c = Cancel::default();
    let bg = send(&rig, req(7, 990), &c);
    thread::sleep(ms(20));
    let r = req(1, 9);
    rig.go(r).whole(r);
    until("the slot free", || rig.engine.held().iter().any(|h| h.first() == Some(&1)));
    let mut want = r.ids();
    want.extend((0..9).map(|k| 1000 + k)); // all but the last token, END
    assert!(rig.engine.held().contains(&want), "{:?}", rig.engine.held());
    let slot = rig.engine.held().iter().position(|h| *h == want).unwrap();
    // the conversation's next turn, as a request whose own prompt is all of that
    let mut next = want.clone();
    next[2] = next.len() as u32 + 1;
    let ids: Vec<u32> = [&want[..], &[77]].concat();
    let sampling = J::Map(vec![]);
    let g = GenRequest { ids: &ids, keep: None, max_new: 1, sampling: &sampling, embeddings: None, image_keys: &[] };
    let _ = rig.engine.generate(&g, &Cancel::default(), &mut |_| Flow::Go);
    assert!(rig.logged("BGEN").last().unwrap().starts_with(&format!("BGEN {slot} 1 ")), "{:?}", rig.log());
    c.set();
    bg();
}

// ------------------------------------------------------------------------------------------------ refusals

#[test]
fn a_refused_slot_is_tried_again_elsewhere() {
    let rig = Rig::new("--batch 2 --step-us 2000");
    let c = Cancel::default();
    let bg = send(&rig, req(7, 990), &c);
    thread::sleep(ms(30));
    let r = Req { flag: SLOT_REFUSED_ONCE, ..req(1, 9) };
    rig.go(r).whole(r);
    let got = rig.go(Req { flag: SLOT_REFUSED, ..req(2, 9) });
    assert!(matches!(got.end.result, Err(Error::Busy(_, Some(5)))), "{:?}", got.end.result);
    c.set();
    bg();
    until("the parked slots back", || {
        rig.go(req(3, 9)).whole(req(3, 9));
        rig.logged("GEN").len() >= 2
    });
    assert_eq!(rig.logged("VIOLATION"), [""; 0]);
}

#[test]
fn an_engine_err_answers_at_once() {
    for args in ["", "--batch 2"] {
        let rig = Rig::new(args);
        let got = rig.go(Req { flag: REFUSED, ..req(1, 9) });
        assert!(matches!(&got.end.result, Err(Error::EngineRefused(m)) if m == "refused: images are not enabled"), "{:?}", got.end.result);
        assert!(got.took < ms(1000) && got.end.figures.is_none());
        let got = rig.go(Req { max_new: 5000, ..req(1, 9) });
        assert!(matches!(&got.end.result, Err(Error::EngineRefused(m)) if m.contains("exceed the context")));
        rig.go(req(2, 9)).whole(req(2, 9));
        rig.clean();
    }
}

#[test]
fn a_slot_given_to_another_request_ends_with_an_error() {
    let rig = Rig::new("--batch 2 --step-us 1000");
    let [(_, a), (cb, b)] = two_in_slots(&rig, 11, SLOT_GIVEN_AWAY);
    let got = a();
    assert_eq!(rig.logged("GIVEN AWAY"), ["GIVEN AWAY 11"]);
    assert!(matches!(&got.end.result, Err(Error::SlotLost(m)) if m.contains("given to another request")), "{:?}", got.end.result);
    assert!(rig.engine.alive());
    cb.set();
    assert!(b().end.result.is_ok());
    rig.clean();
}

#[test]
fn a_line_out_of_shape_ends_the_engine() {
    for (args, flag, what) in [("", BAD_DONE, "not 8"), ("--batch 2", BAD_DONE, "not 8"), ("--batch 2", BAD_TOKEN, "T line has no token")] {
        let rig = Rig::new(args);
        let got = rig.go(Req { flag, ..req(1, 9) });
        assert!(got.died().contains(what) && got.died().ends_with("the server ended the engine"), "{}", got.died());
        assert!(!rig.engine.alive() && got.end.figures.is_none());
        rig.engine.restart().unwrap();
        rig.go(req(2, 9)).whole(req(2, 9));
        rig.clean();
    }
    let rig = Rig::new("--batch 2 --step-us 1000");
    let c = Cancel::default();
    let bg = send(&rig, req(7, 990), &c);
    thread::sleep(ms(20));
    let got = rig.go(Req { flag: BAD_BDONE, ..req(1, 9) });
    assert!(got.died().contains("finish=\"finished\""), "{}", got.died());
    bg().died();
    // a bad BDONE behind a request that has left: noticed by the reader, and the engine is ended
    rig.engine.restart().unwrap();
    let bg = send(&rig, req(7, 990), &c);
    thread::sleep(ms(20));
    let got = rig.go(Req { flag: BAD_BDONE, leave: 3, ..req(1, 9) });
    assert!(got.end.result.is_ok());
    bg();
    c.set();
}

// ------------------------------------------------------------------------------------------------ cancel

/// Cancels, and returns how long it took the engine to be told `line`.
fn told(rig: &Rig, cancel: &Cancel, line: &str) -> Duration {
    let before = rig.logged(line).len();
    let t0 = Instant::now();
    cancel.set();
    until(line, || rig.logged(line).len() > before);
    t0.elapsed()
}

#[test]
fn a_cancel_reaches_the_engine_within_half_a_second() {
    for (args, max_new, line) in [("", 900, "STOP"), ("--batch 2", 900, "STOP"), ("--batch 2", 1, "BSTOP")] {
        let rig = Rig::new(args);
        // a prompt read without a line, then one with
        for r in [Req { flag: QUIET_READ, max_new, ..req(1, 9) }, Req { prompt: 3000, max_new, ..req(2, 9) }] {
            let rig2 = Rig::new(&format!("{args} --chunk-us 20000"));
            let rig = if r.prompt > 100 { &rig2 } else { &rig };
            let c = Cancel::default();
            let got = send(rig, r, &c);
            until("the request at the engine", || !rig.logged("GEN").is_empty() || !rig.logged("BGEN").is_empty());
            thread::sleep(ms(50));
            assert!(told(rig, &c, line) < ms(500));
            let got = got();
            assert!(got.end.result.is_ok() && got.tokens.is_empty());
            let f = got.end.figures.unwrap();
            assert_eq!((f.finish.as_str(), f.generated), ("cancel", 0));
            assert!(f.prompt_tokens < 3000);
            rig.go(req(3, 9)).whole(req(3, 9)); // the next one reads its own lines
            rig.clean();
        }
    }
}

#[test]
fn a_cancel_while_decoding_or_waiting() {
    let rig = Rig::new("--batch 2 --step-us 3000");
    let [(ca, a), (cb, b)] = two_in_slots(&rig, 11, 0);
    until("both in slots", || decoding(&rig) == 2);
    // waiting for a slot
    let c = Cancel::default();
    let w = send(&rig, req(1, 9), &c);
    until("one waiting", || rig.engine.admitting() == 1);
    let t0 = Instant::now();
    c.set();
    let got = w();
    assert!(t0.elapsed() < ms(500) && got.end.result.is_ok() && got.end.figures.is_none() && got.tokens.is_empty());
    for (c, got) in [(ca, a), (cb, b)] {
        assert!(told(&rig, &c, "BSTOP") < ms(500));
        let f = got().end.figures.unwrap();
        assert_eq!(f.finish, "cancel");
    }
    rig.clean();
    // waiting for the control lines, which a quiet read has
    let (c, c2) = (Cancel::default(), Cancel::default());
    let a = send(&rig, Req { flag: QUIET_READ, ..req(1, 9) }, &c);
    until("the read", || rig.logged("GEN").iter().any(|l| l.contains(" n=1 ")));
    let b = send(&rig, req(2, 9), &c2);
    until("one waiting", || rig.engine.waiting() == 1);
    let t0 = Instant::now();
    c2.set();
    b();
    assert!(t0.elapsed() < ms(500));
    c.set();
    a();
    rig.clean();
    // set before the request comes: nothing is sent
    let sent = rig.log().len();
    assert!(send(&rig, req(5, 9), &c)().tokens.is_empty());
    assert_eq!(rig.log().len(), sent);
}

#[test]
fn a_sink_that_panics_leaves_nothing_behind() {
    // on the solo path, in a slot, and in a prompt read
    for (n, beside, at) in [(1, false, 5), (2, true, 5), (3, true, 1), (4, false, 1)] {
        let rig = Rig::new("--batch 2 --step-us 1000 --chunk-us 3000");
        let c = Cancel::default();
        let bg = beside.then(|| send(&rig, req(7, 990), &c));
        thread::sleep(ms(20));
        let e = rig.engine.clone();
        let r = Req { prompt: if at == 1 { 1000 } else { 10 }, ..req(n, 500) };
        let t = thread::spawn(move || {
            let ids = r.ids();
            let sampling = J::Map(vec![]);
            let g = GenRequest { ids: &ids, keep: None, max_new: 900, sampling: &sampling, embeddings: None, image_keys: &[] };
            let mut steps = 0;
            e.generate(&g, &Cancel::default(), &mut |_| {
                steps += 1;
                if steps == at { panic!("this panic is the test's") } else { Flow::Go }
            })
            .result
            .is_ok()
        });
        assert!(t.join().is_err());
        rig.go(req(5, 9)).whole(req(5, 9));
        c.set();
        if let Some(bg) = bg {
            assert!(bg().end.result.is_ok());
        }
        rig.go(req(6, 9)).whole(req(6, 9));
        rig.clean();
    }
}

// ------------------------------------------------------------------------------------------------ silence

/// An engine that uses no CPU and no disk, whatever it does: frozen once it is quiet for `s` seconds.
fn idle_after(s: f64) -> impl FnOnce(&mut Spawn, &mut Limits) {
    move |spawn, l| {
        spawn.silence_s = 0.0;
        (l.stall, l.activity) = (Some(s), |_| Some((12.0, 4096)));
    }
}

#[test]
fn an_engine_that_says_nothing_is_ended() {
    let rig = Rig::with("", |s, _| s.silence_s = 0.4);
    let got = rig.go(Req { flag: SILENT, ..req(1, 9) });
    assert!(got.died().contains("said nothing for") && got.died().ends_with("the server ended the engine"), "{}", got.died());
    assert!(got.took < ms(3000) && !rig.engine.alive());
    assert!(rig.engine.death_note().contains("#481"));
    assert_eq!(rig.logged("STOP"), [""; 0]); // nothing is listening
    rig.engine.restart().unwrap();
    rig.go(req(2, 9)).whole(req(2, 9));
    assert!(!rig.engine.death_note().contains("#481"));
    // with slots engine_silence_s has no say
    let rig = Rig::with("--batch 2 --chunk-us 1000000 --chunk 99", |s, _| s.silence_s = 0.1);
    let r = Req { prompt: 100, ..req(1, 3) };
    rig.go(r).whole(r);
}

#[test]
fn a_frozen_engine_ends_everyones_request_with_the_same_words() {
    let rig = Rig::with("--batch 2 --step-us 1000", idle_after(0.5));
    let [(_, a), (_, b)] = two_in_slots(&rig, 12, SILENT);
    until("both in slots", || decoding(&rig) == 2);
    let waiting = send(&rig, req(1, 9), &Cancel::default());
    let (a, b, waiting) = (a(), b(), waiting());
    assert!(a.died().contains("(frozen; STRATA_ENGINE_STALL_S sets this, 0 = off); the server ended the engine"), "{}", a.died());
    assert_eq!(a.died(), b.died());
    waiting.died();
    assert!([a, b, waiting].iter().all(|g| g.took < ms(5000)) && !rig.engine.alive());
    rig.engine.restart().unwrap();
    rig.go(req(2, 9)).whole(req(2, 9));
    rig.clean();
}

#[test]
fn an_engine_frozen_after_a_stop_or_with_nobody_left_is_ended() {
    // a prompt read stopped, solo and in a slot; a slot's decode stopped
    for (n, beside) in [(1, false), (2, true)] {
        let rig = Rig::with("--batch 2 --step-us 1000", idle_after(0.5));
        let c = Cancel::default();
        let bg = beside.then(|| send(&rig, req(7, 990), &c));
        thread::sleep(ms(30));
        let got = rig.go(Req { flag: DEAF, leave: 3, ..req(n, 500) });
        if beside {
            // it left its slot at once; the engine is ended with nobody but the other one there
            assert!(got.end.result.is_ok());
            bg.unwrap()().died();
        } else {
            assert!(got.died().contains("frozen"), "{}", got.died());
        }
        until("its end", || !rig.engine.alive());
        assert!(rig.engine.death_note().contains("#481"));
    }
    // both requests have left their slots before it freezes: nobody waits for it
    let rig = Rig::with("--batch 2 --step-us 1000", idle_after(0.5));
    let one = send(&rig, Req { leave: 100, ..req(1, 990) }, &Cancel::default());
    thread::sleep(ms(20));
    let two = rig.go(Req { flag: DEAF, leave: 200, ..req(2, 990) });
    assert!(one().end.result.is_ok() && two.end.result.is_ok());
    until("its end", || !rig.engine.alive());
}

#[test]
fn an_idle_engine_or_one_with_a_line_on_any_slot_is_not_frozen() {
    let rig = Rig::with("--batch 2 --step-us 2000 --chunk-us 2000", idle_after(0.4));
    thread::sleep(ms(1200));
    let c = Cancel::default();
    let bg = send(&rig, req(7, 990), &c);
    thread::sleep(ms(30));
    // its slot is quiet for well over the limit while the other one's tokens come
    let r = Req { flag: LATE_BDONE, ..req(1, 5) };
    rig.go(r);
    thread::sleep(ms(600));
    assert!(rig.engine.alive());
    c.set();
    bg();
    rig.clean();
    thread::sleep(ms(1200)); // idle again
    assert!(rig.engine.alive());
    rig.go(req(2, 9)).whole(req(2, 9));
}

#[test]
fn a_stop_never_acknowledged() {
    for (args, flag) in [("", DEAF), ("", IGNORES_STOP), ("--batch 2", IGNORES_STOP)] {
        let rig = Rig::with(&format!("{args} --step-us 1000"), |s, l| {
            s.silence_s = 0.5;
            l.drain = ms(500);
        });
        let got = rig.go(Req { flag, leave: 3, ..req(1, 500) });
        assert_eq!(rig.logged("STOP").len(), 1);
        assert!(got.died().contains("after it was stopped (STOP)"), "{}", got.died());
        assert!(got.took < ms(3000) && !rig.engine.alive());
    }
}

#[test]
fn a_long_first_chunk_is_allowed() {
    // 100 tokens at the slowest reading are 2 s on top of the silence
    let rig = Rig::with("--chunk-us 1000000 --chunk 99", |s, _| s.silence_s = 0.3);
    let r = Req { prompt: 100, ..req(1, 3) };
    thread::sleep(ms(2600)); // an idle engine's quiet does not count
    rig.go(r).whole(r);
}

static WORK: AtomicUsize = AtomicUsize::new(0);

#[test]
fn a_frozen_engine_is_ended_and_a_working_one_is_not() {
    let frozen = |l: &mut Limits| (l.stall, l.activity) = (Some(0.5), |_| Some((12.0, 4096)));
    for args in ["", "--batch 2"] {
        let rig = Rig::with(args, |s, l| {
            s.silence_s = 300.0;
            frozen(l);
        });
        let got = rig.go(Req { flag: SILENT, ..req(1, 9) });
        assert!(got.died().contains("frozen") && got.took < ms(5000), "{}", got.died());
    }
    // quiet for 1.2 s with work going on, with the cards at work, without a reading, and with the check off
    let quiet = Req { prompt: 100, ..req(1, 3) };
    let tweaks: [fn(&mut Spawn, &mut Limits); 4] = [
        |_, l| (l.stall, l.activity) = (Some(0.3), |_| Some((WORK.fetch_add(1, Ordering::SeqCst) as f64, 0))),
        |s, l| {
            (l.stall, l.activity) = (Some(0.3), |_| Some((12.0, 4096)));
            s.gpu_busy = Box::new(|| true);
        },
        |_, l| (l.stall, l.activity) = (Some(0.3), |_| None),
        |_, l| (l.stall, l.activity) = (None, |_| Some((12.0, 4096))),
    ];
    for t in tweaks {
        let rig = Rig::with("--chunk-us 1200000 --chunk 99", t);
        rig.go(quiet).whole(quiet);
    }
}

#[test]
fn keep_alives_while_the_engine_is_quiet_and_while_waiting() {
    let rig = Rig::with("--chunk-us 1000000 --chunk 99", |s, l| {
        s.silence_s = 0.0;
        l.beat = ms(300);
    });
    let r = Req { prompt: 100, ..req(1, 3) };
    let first = send(&rig, r, &Cancel::default());
    thread::sleep(ms(50));
    let second = rig.go(req(2, 3));
    second.whole(req(2, 3));
    let first = first();
    // a second's quiet: beats 300 ms apart at the least, looked at every 250 ms, and one for the PP line
    assert!((2..=4).contains(&first.beats), "{}", first.beats);
    assert!((1..=3).contains(&second.beats), "{}", second.beats);
}

// ------------------------------------------------------------------------------------------------ writing

#[test]
fn a_huge_request_does_not_hold_up_the_others_tokens() {
    for raw in ["", "--raw"] {
        // its line takes the engine's reader a second or so
        let rig = Rig::new(&format!("--batch 2 --step-us 1000 --slow-stdin-us 3000 --ctx 400000 --chunk 50000 {raw}"));
        let e = rig.engine.clone();
        let c = Cancel::default();
        let c2 = c.clone();
        let (gap, worst) = (Arc::new(Mutex::new(Instant::now())), Arc::new(Mutex::new(Duration::ZERO)));
        let (g, w) = (gap.clone(), worst.clone());
        let a = spawn(move || {
            req(7, 990).run_with(&*e, &c2, &mut |_| {
                let mut last = g.lock().unwrap();
                let mut worst = w.lock().unwrap();
                *worst = worst.max(last.elapsed());
                *last = Instant::now();
            })
        });
        thread::sleep(ms(50));
        *worst.lock().unwrap() = Duration::ZERO;
        let huge = Req { prompt: 330_000, max_new: 2, ..req(1, 9) };
        let t0 = Instant::now();
        rig.go(huge).whole(huge);
        assert!(t0.elapsed() > ms(400), "the write was quick: {:?}", t0.elapsed());
        let worst = *worst.lock().unwrap();
        assert!(worst < ms(250), "the other request's tokens stopped for {worst:?}");
        c.set();
        a();
        rig.clean();
    }
}

#[test]
fn an_engine_that_reads_no_more_input_is_ended() {
    let rig = Rig::with("--batch 2 --raw --ctx 400000 --deaf-after 1", idle_after(0.4));
    rig.go(req(1, 9)).whole(req(1, 9));
    let got = rig.go(Req { prompt: 330_000, max_new: 2, ..req(2, 9) });
    assert!(got.died().contains("frozen") && got.took < ms(5000), "{}", got.died());
}

// ------------------------------------------------------------------------------------------------ start and restart

#[test]
fn an_engine_that_never_says_ready() {
    let rig = Rig::lazy("--never-ready", |_, l| l.ready = Some(ms(400)));
    let t0 = Instant::now();
    let Err(Error::EngineDied(m)) = rig.engine.first_start() else { panic!("it started") };
    assert!(m.starts_with("the engine did not report READY within 0 s"), "{m}");
    let Err(Error::EngineDied(_)) = rig.engine.restart() else { panic!("it started") };
    assert!(t0.elapsed() < Duration::from_secs(10));
    assert_eq!(rig.logged("START").len(), 4);
    assert!(!rig.engine.starting() && !rig.engine.alive());
    assert_eq!(rig.go(req(1, 9)).died(), "the engine is unavailable; this request was not sent");
}

#[test]
fn a_start_that_fails_says_what_the_engine_said() {
    let with_log = |args: &str| {
        let rig = Rig::lazy(args, |s, _| s.log = Some(s.cwd.join("engine.log")));
        std::fs::write(rig.file("engine.log"), "an earlier start\n").unwrap();
        let Err(Error::EngineDied(m)) = rig.engine.first_start() else { panic!("it started") };
        (m, rig)
    };
    let (m, rig) = with_log("--exit 2 --stderr sfnx:_no_CUDA_device");
    assert!(m.starts_with("the engine exited before it was ready (see ") && m.contains("\nthe engine process ended: exit code 2\n"), "{m}");
    assert!(m.contains("\nthe engine log's last lines:\n  [sfnx] ") && m.ends_with("\n  sfnx:_no_CUDA_device"), "{m}");
    assert!(!m.contains("an earlier start"));
    let log = std::fs::read_to_string(rig.file("engine.log")).unwrap();
    assert!(log.lines().nth(1).unwrap().contains(" engine started: "), "{log}");
    assert_eq!(rig.engine.log().unwrap().1, "an earlier start\n".len() as u64);
    let (m, _rig) = with_log("--segv");
    assert!(m.contains("the engine process ended: killed by signal 11 (SIGSEGV, ") && m.ends_with("the engine itself wrote nothing)"), "{m}");
}

#[test]
fn a_program_that_is_not_there() {
    let rig = Rig::lazy("", |s, _| s.exe = "/no/such/engine".into());
    for _ in 0..2 {
        let t0 = Instant::now();
        let Err(Error::EngineDied(m)) = rig.engine.restart() else { panic!("it started") };
        assert_eq!(m, "the engine could not be started: /no/such/engine: No such file or directory (os error 2)");
        assert!(t0.elapsed() < ms(1000) && !rig.engine.starting()); // not tried again
    }
}

#[test]
fn not_alive_until_ready() {
    let rig = Rig::lazy("--batch 2 --gate DIR/gate", |_, _| {});
    std::fs::write(rig.file("gate"), "").unwrap();
    rig.engine.first_start().unwrap();
    assert!(rig.engine.alive());
    std::fs::remove_file(rig.file("gate")).unwrap();
    rig.kill_engine();
    let e = rig.engine.clone();
    let restart = spawn(move || e.restart());
    until("the new process", || rig.logged("START").len() == 2);
    thread::sleep(ms(50));
    assert_eq!((rig.engine.max_context(), rig.engine.known_context()), (0, 4096));
    assert!(!rig.engine.alive() && rig.engine.starting());
    std::fs::write(rig.file("gate"), "").unwrap();
    restart().unwrap();
    assert!(rig.engine.alive() && !rig.engine.starting() && rig.engine.max_context() == 4096);
    rig.engine.restart().unwrap(); // a running one is ended first, and its reader does not mark the new one dead
    thread::sleep(ms(200));
    assert!(rig.engine.alive());
    rig.go(req(1, 9)).whole(req(1, 9));
    rig.clean();
}

#[test]
fn a_restart_tries_again() {
    let rig = Rig::new("--fail-once DIR/fail");
    std::fs::write(rig.file("fail"), "").unwrap();
    rig.kill_engine();
    rig.engine.restart().unwrap();
    assert_eq!(rig.logged("START").len(), 3);
    assert!(rig.engine.alive());
}

#[test]
fn a_close_ends_a_restart_under_way() {
    let rig = Rig::new("--hang DIR/hang");
    std::fs::write(rig.file("hang"), "").unwrap();
    let e = rig.engine.clone();
    let restart = spawn(move || e.restart());
    until("the new process", || rig.logged("START").len() == 2);
    rig.engine.kill();
    assert!(restart().is_err());
    assert_eq!(rig.logged("START").len(), 2);
}

/// Three requests wait for the control lines, which a quiet read has.
fn with_waiters(rig: &Rig) -> (Box<dyn FnOnce() -> Got>, Vec<(Req, Box<dyn FnOnce() -> Got>)>) {
    let holder = send(rig, Req { flag: QUIET_READ, ..req(9, 9) }, &Cancel::default());
    until("the read", || rig.logged("GEN").len() == 1);
    let waiters = (1..4).map(|n| (req(n, 9), Box::new(send(rig, req(n, 9), &Cancel::default())) as Box<dyn FnOnce() -> Got>)).collect();
    until("three waiting", || rig.engine.waiting() == 3);
    (Box::new(holder), waiters)
}

#[test]
fn waiters_go_on_with_the_new_engine() {
    for slots in [2, 4] {
        let rig = Rig::new(&format!("--batch {slots}"));
        let (holder, waiters) = with_waiters(&rig);
        rig.engine.restart().unwrap();
        // the read that had the lines ends with its engine, one way or the other
        let _ = holder();
        for (r, got) in waiters {
            got().whole(r);
        }
        rig.clean();
    }
}

#[test]
fn waiters_end_when_the_engine_stays_down() {
    let rig = Rig::new("--batch 2");
    let (holder, waiters) = with_waiters(&rig);
    rig.kill_engine();
    holder().died();
    for (_, got) in waiters {
        let got = got();
        assert!(got.died().contains("engine stopped"), "{}", got.died());
        assert!(got.took < ms(5000));
    }
    rig.engine.restart().unwrap();
    rig.go(req(1, 9)).whole(req(1, 9));
    rig.clean();
}

#[test]
fn a_restart_that_fails_wakes_the_waiters() {
    let rig = Rig::with("--batch 2 --hang DIR/hang", |_, l| l.ready = Some(ms(300)));
    std::fs::write(rig.file("hang"), "").unwrap();
    let (holder, waiters) = with_waiters(&rig);
    assert!(rig.engine.restart().is_err());
    let _ = holder();
    for (_, got) in waiters {
        got().died();
    }
    assert_eq!((rig.engine.waiting(), rig.engine.admitting()), (0, 0));
}

#[test]
fn an_engine_that_dies_ends_every_request() {
    for (args, flag) in [("", DIE_IN_REPLY), ("", KILLED_IN_REPLY), ("--batch 2", DIE_IN_REPLY), ("--batch 2", DIE_IN_READ)] {
        let rig = Rig::new(args);
        let r = Req { prompt: 1000, flag, ..req(1, 50) };
        let got = rig.go(r);
        match (&got.end.result, flag) {
            (Err(Error::EngineRefused(m)), DIE_IN_REPLY | DIE_IN_READ) => assert!(m.contains("never rang")), // its last line, before its end
            (Err(Error::EngineDied(m)), KILLED_IN_REPLY) => assert_eq!(m, "the engine stopped unexpectedly (exit code -9)"),
            (r, _) => panic!("{r:?}"),
        }
        assert!(got.end.figures.is_none() && got.took < ms(3000));
        until("its end", || !rig.engine.alive());
        rig.engine.restart().unwrap();
        rig.go(req(2, 9)).whole(req(2, 9));
        rig.clean();
    }
}

#[test]
fn a_failed_window_names_its_error() {
    let rig = Rig::new("--batch 2 --fail-window --step-us 2000");
    let sent: Vec<_> = (1..3).map(|n| send(&rig, req(n, 500), &Cancel::default())).collect();
    for got in sent {
        assert!(got().end.result.is_err());
    }
    until("its end", || rig.engine.exit_code() == Some(1));
    let note = rig.engine.death_note();
    assert!(note.contains("exited (code 1)") && note.contains("verify batch: layer 34 never rang (graph finished)"), "{note}");
}

#[test]
fn the_death_note_reads_the_log() {
    let rig = Rig::with("", |s, _| s.log = Some(s.cwd.join("engine.log")));
    let add = |t: &str| {
        let old = std::fs::read_to_string(rig.file("engine.log")).unwrap();
        std::fs::write(rig.file("engine.log"), old + t).unwrap();
    };
    rig.kill_engine();
    assert!(rig.engine.death_note().contains("running out of RAM"));
    // a long trace behind the watchdog's line does not hide it
    add(&format!("sfnx: no progress for 60 s during a request (issue #29)\n{}", "trace: dump\n".repeat(3000)));
    assert!(rig.engine.death_note().contains("a hang it caught. Its log line: sfnx: no progress for 60 s"));
    rig.engine.close().unwrap();
    assert!(!rig.engine.death_note().is_empty() && rig.engine.exit_code().is_none());
}

#[test]
fn closing_goes_from_quit_to_kill() {
    let rig = Rig::new("--batch 2 --step-us 2000");
    let running = send(&rig, req(1, 990), &Cancel::default());
    thread::sleep(ms(50));
    let t0 = Instant::now();
    rig.engine.close().unwrap();
    assert!(t0.elapsed() < ms(3000));
    running(); // ended one way or the other
    assert_eq!(rig.logged("ENDS").len(), 1, "{:?}", rig.log());
    assert!(rig.engine.exit_code().is_none() && !rig.engine.alive());
    rig.engine.close().unwrap(); // nothing left to do

    let rig = Rig::with("--stubborn", |_, l| (l.quit, l.term) = (ms(300), ms(300)));
    let pid = rig.pid();
    let t0 = Instant::now();
    rig.engine.close().unwrap();
    assert!(t0.elapsed() >= ms(600) && t0.elapsed() < ms(5000));
    // SAFETY: signal 0 only asks
    assert_eq!(unsafe { libc::kill(pid, 0) }, -1, "it is still there");
}

// ------------------------------------------------------------------------------------------------ everything at once

/// A small generator, so a failing seed can be run again: STRESS_SEED.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }
}

/// Many clients with random lengths, cancels and early leaves, over an engine that is killed now and then. Every token is
/// checked to be its own request's next one (Req::run); at the end nothing is held, asked or waiting.
fn stress(args: &str, seed: u64, deaths: bool) -> (usize, usize) {
    let rig = Rig::with(&format!("{args} --ctx 8192"), |s, l| {
        s.silence_s = 10.0;
        (l.poll, l.bdone, l.park) = (ms(20), ms(30), ms(20));
    });
    let (whole, ended) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let lost = Arc::new(AtomicUsize::new(0));
    let turn = Arc::new(Mutex::new(())); // as the server's: one request starts a dead engine again
    let over = Arc::new(AtomicBool::new(false));
    let killer = deaths.then(|| {
        let (e, over) = (rig.engine.clone(), over.clone());
        let mut rng = Rng(seed ^ 0xdead);
        spawn(move || {
            while !over.load(Ordering::SeqCst) {
                thread::sleep(ms(150 + rng.below(400)));
                if let (true, Some(pid)) = (e.alive(), e.pid()) {
                    // SAFETY: the fake engine's own pid; it is not reaped while alive() holds
                    unsafe { libc::kill(pid as i32, libc::SIGKILL) };
                }
            }
        })
    });
    let clients: Vec<_> = (0..24u32)
        .map(|c| {
            let (e, whole, ended, turn) = (rig.engine.clone(), whole.clone(), ended.clone(), turn.clone());
            let (lost, log) = (lost.clone(), rig.file("requests"));
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9).wrapping_add(c as u64 * 7919 + 1));
            spawn(move || {
                for i in 0..25u32 {
                    if !e.alive() {
                        let _one = turn.lock().unwrap();
                        if !e.alive() {
                            e.restart().unwrap();
                        }
                    }
                    let prompt = if rng.below(4) == 0 { 500 + rng.below(3000) } else { 5 + rng.below(200) } as usize;
                    let reply = rng.below(120) as u32;
                    let mut r = Req { prompt, ..req(1 + c * 100 + i, reply) };
                    if rng.below(5) == 0 {
                        r.max_new = 1 + rng.below(40) as usize;
                    }
                    match rng.below(4) {
                        0 => r.leave = 1 + rng.below(60) as usize,
                        1 => r.leave = reply as usize + 1, // at its stop token, as a client does
                        _ => {}
                    }
                    if rng.below(12) == 0 {
                        r.flag = [LATE_BDONE, SLOT_REFUSED_ONCE, SLOT_GIVEN_AWAY][rng.below(3) as usize];
                    }
                    let cancel = Cancel::default();
                    let canceller = (rng.below(4) == 0).then(|| {
                        let (c, after) = (cancel.clone(), ms(rng.below(60)));
                        thread::spawn(move || {
                            thread::sleep(after);
                            c.set();
                        })
                    });
                    let got = r.run(&*e, &cancel);
                    let given = || {
                        let line = format!("GIVEN AWAY {}", r.n);
                        std::fs::read_to_string(&log).unwrap().lines().any(|l| l == line)
                    };
                    match &got.end.result {
                        Ok(()) if !cancel.is_set() => {
                            let all = (r.reply as usize + 1).min(r.max_new).min(r.leave);
                            assert_eq!(got.tokens.len(), all, "request {}", r.n);
                            assert!(got.tokens.len() == r.leave || r.flag != SLOT_GIVEN_AWAY || !given(), "request {} kept a lost slot", r.n);
                            if got.tokens.len() < r.leave {
                                got.whole(r);
                            }
                            whole.fetch_add(1, Ordering::SeqCst);
                        }
                        Ok(()) => {}
                        Err(Error::SlotLost(_)) if r.flag == SLOT_GIVEN_AWAY && given() => _ = lost.fetch_add(1, Ordering::SeqCst),
                        Err(Error::EngineDied(_)) if deaths => _ = ended.fetch_add(1, Ordering::SeqCst),
                        Err(e) => panic!("request {}: {e:?}", r.n),
                    }
                    if let Some(c) = canceller {
                        c.join().unwrap();
                    }
                }
            })
        })
        .collect();
    for c in clients {
        c();
    }
    over.store(true, Ordering::SeqCst);
    if let Some(k) = killer {
        k();
    }
    rig.clean();
    if deaths {
        rig.engine.restart().unwrap();
    }
    // the parked and the late ones are back: a last request runs alone
    let last = req(99_999, 9);
    rig.go(last).whole(last);
    rig.clean();
    println!("{} whole, {} ended, {} lost their slot", whole.load(Ordering::SeqCst), ended.load(Ordering::SeqCst), lost.load(Ordering::SeqCst));
    (whole.load(Ordering::SeqCst), ended.load(Ordering::SeqCst))
}

fn seed() -> u64 {
    let s = std::env::var("STRESS_SEED").ok().and_then(|s| s.parse().ok());
    let s = s.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 | 1);
    println!("STRESS_SEED={s}");
    s
}

#[test]
fn stress_with_slots() {
    let (whole, _) = stress("--batch 3 --slot-cache --raw", seed(), false);
    assert!(whole > 200, "{whole}");
}

#[test]
fn stress_with_slots_and_deaths() {
    let (whole, ended) = stress("--batch 4 --slot-cache", seed(), true);
    assert!(whole > 50 && ended > 0, "{whole} {ended}");
}

#[test]
fn stress_one_at_a_time_with_deaths() {
    let (whole, ended) = stress("--step-us 50 --chunk-us 50", seed(), true);
    assert!(whole > 50 && ended > 0, "{whole} {ended}");
}
