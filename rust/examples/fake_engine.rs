//! A stand-in for `bin/sfnx --serve` that speaks its protocol without a model, for tests/engine.rs.
//!
//! Its input side follows tools/sfnx_input.hpp: request lines are numbered as they arrive, and STOP, BSTOP and BYIELD
//! act on the numbers they came after. A prompt is `[N, L, P, FLAG, ..]`: request N, a reply of L tokens, P the length of
//! the request's own prompt (what follows it is its own output, so the reply goes on from there), and one of the FLAG
//! misbehaviours below. Token k of the reply is N * 1000 + k, and after the last comes END, so a token that reaches
//! another request, or comes twice, or not at all, shows.
//!
//! `--hold FILE`: while it exists, a reply on the solo path does not begin.
//! `--log FILE` gets a line per command taken and a VIOLATION line for what the real engine's client may never do.
use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const END: u32 = 2;
const SLOTS: usize = 8;

// what a request asks for instead of a plain answer
const SILENT: u32 = 1; // never answers
const DIE_IN_REPLY: u32 = 2; // ERR, then exit 1
const REFUSED: u32 = 3;
const SLOT_REFUSED_ONCE: u32 = 4;
const SLOT_REFUSED: u32 = 5;
const BAD_DONE: u32 = 6;
const BAD_BDONE: u32 = 7;
const LATE_BDONE: u32 = 8; // 40 windows after the last token
const DIE_IN_READ: u32 = 9;
const KILLED_IN_REPLY: u32 = 10;
const DEAF: u32 = 11; // once stopped it says nothing more
const SLOT_GIVEN_AWAY: u32 = 12; // after its 6th token in a slot, whose next tokens are another's
const ANOTHERS: u32 = 7;
const QUIET_READ: u32 = 13; // no line until it is stopped
const BAD_TOKEN: u32 = 14;
const IGNORES_STOP: u32 = 15; // goes on writing tokens for ever

#[derive(Default)]
struct Queue {
    lines: VecDeque<(String, Vec<u32>, u64)>,
    seq: u64,
    solo_seq: u64,
    slot_seq: [u64; SLOTS],
    stop: u64,
    solo_yield: u64,
    solo_yield_slot: Option<usize>,
    bstop: [u64; SLOTS],
    byield: [u64; SLOTS],
    eof: bool,
}

struct Input {
    q: Mutex<Queue>,
    cv: Condvar,
}

struct Args(Vec<String>);

impl Args {
    fn has(&self, k: &str) -> bool {
        self.0.iter().any(|a| a == k)
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.0.iter().position(|a| a == k).map(|i| self.0[i + 1].as_str())
    }
    fn num(&self, k: &str, default: u64) -> u64 {
        self.get(k).map_or(default, |v| v.parse().unwrap())
    }
}

struct Active {
    ids: Vec<u32>,
    seq: u64,
    at: usize,
    produced: u64,
    max_new: u64,
    late: u32,
    finish: &'static str,
}

struct Engine {
    a: Args,
    input: Arc<Input>,
    slots: Vec<Option<Active>>,
    refused_once: Vec<u32>,
    t0: Instant,
}

fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    // the server is gone: so is this
    if writeln!(out, "{line}").and_then(|()| out.flush()).is_err() {
        std::process::exit(0);
    }
}

fn note(log: Option<&str>, line: &str) {
    if let Some(p) = log {
        // one write: the main thread may end the process between two
        OpenOptions::new().append(true).create(true).open(p).unwrap().write_all(format!("{line}\n").as_bytes()).unwrap();
    }
}

fn read_input(input: &Input, a: &Args, t0: Instant) {
    let mut stdin = BufReader::with_capacity(4096, std::io::stdin());
    let log = a.get("--log");
    let mut requests = 0;
    loop {
        let mut line = Vec::new();
        // a reader that is slow with long lines
        loop {
            let buf = stdin.fill_buf().unwrap_or(&[]);
            if buf.is_empty() {
                input.q.lock().unwrap().eof = true;
                input.cv.notify_all();
                return;
            }
            let n = buf.iter().position(|b| *b == b'\n').map_or(buf.len(), |i| i + 1);
            line.extend_from_slice(&buf[..n]);
            stdin.consume(n);
            if line.ends_with(b"\n") {
                break;
            }
            std::thread::sleep(Duration::from_micros(a.num("--slow-stdin-us", 0)));
        }
        let line = String::from_utf8(line).unwrap().trim_end().to_owned();
        let words: Vec<&str> = line.split(' ').collect();
        let slot = || words[1].parse::<usize>().unwrap();
        let mut q = input.q.lock().unwrap();
        match words[0] {
            "STOP" => q.stop = q.seq,
            "BSTOP" => q.bstop[slot()] = q.slot_seq[slot()],
            "BYIELD" => {
                q.byield[slot()] = q.slot_seq[slot()];
                (q.solo_yield, q.solo_yield_slot) = (q.solo_seq, Some(slot()));
            }
            "GEN" | "GENI" | "BGEN" | "BGENI" => {
                let list = words[words.len() - 1];
                let ids: Vec<u32> = match list.strip_prefix("raw=") {
                    Some(n) => {
                        drop(q); // the lock is the main thread's too: not over a read
                        let mut bytes = vec![0; n.parse::<usize>().unwrap() * 4];
                        for part in bytes.chunks_mut(4096) {
                            stdin.read_exact(part).unwrap();
                            std::thread::sleep(Duration::from_micros(a.num("--slow-stdin-us", 0)));
                        }
                        q = input.q.lock().unwrap();
                        bytes.chunks(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
                    }
                    None => list.split(',').map(|t| t.parse().unwrap()).collect(),
                };
                if list.starts_with("raw=") != a.has("--raw") {
                    note(log, "VIOLATION ids of the wrong kind");
                }
                q.seq += 1;
                let n = q.seq;
                if words[0].starts_with('B') { q.slot_seq[slot()] = n } else { q.solo_seq = n }
                q.lines.push_back((words[..words.len() - 1].join(" "), ids, n));
                requests += 1;
            }
            _ => q.lines.push_back((line.clone(), Vec::new(), 0)),
        }
        drop(q);
        if !words[0].contains("GEN") {
            note(log, &format!("{line} @{}", t0.elapsed().as_millis()));
        }
        input.cv.notify_all();
        if requests == a.num("--deaf-after", u64::MAX) {
            std::thread::sleep(Duration::from_secs(3600)); // reads its input no more
        }
    }
}

impl Engine {
    fn note(&self, line: &str) {
        note(self.a.get("--log"), line);
    }
    fn us(&self, k: &str, default: u64) -> Duration {
        Duration::from_micros(self.a.num(k, default))
    }
    fn stopped(&self, slot: Option<usize>, seq: u64) -> bool {
        let q = self.input.q.lock().unwrap();
        q.stop == seq || slot.is_some_and(|b| q.bstop[b] >= seq)
    }
    /// The slot a read is to give way in.
    fn yields(&self, slot: Option<usize>, seq: u64) -> Option<usize> {
        let q = self.input.q.lock().unwrap();
        match slot {
            Some(b) => (q.byield[b] >= seq).then_some(b),
            None => q.solo_yield_slot.filter(|b| q.solo_yield >= seq && self.slots[*b].is_none()),
        }
    }

    fn die(&self, killed: bool) -> ! {
        if killed {
            // SAFETY: a signal to this process
            unsafe { libc::kill(libc::getpid(), libc::SIGKILL) };
        }
        say("ERR verify batch: layer 34 never rang (graph finished)");
        std::process::exit(1);
    }

    fn token(&self, ids: &[u32], at: usize) -> u32 {
        if at >= ids[1] as usize && ids[3] != IGNORES_STOP { END } else { ids[0] * 1000 + at as u32 }
    }

    /// One batched window: a token for every slot.
    fn window(&mut self) {
        std::thread::sleep(self.us("--step-us", 200));
        let working = self.slots.iter().flatten().count();
        if self.a.has("--fail-window") && working >= 2 {
            self.die(false);
        }
        for b in 0..self.slots.len() {
            let Some(mut s) = self.slots[b].take() else { continue };
            let flag = s.ids[3];
            if s.late > 0 {
                s.late -= 1;
                if s.late == 0 {
                    say(&format!("BDONE {b} {} {} 1.5 0 0 {}", s.produced, s.finish, s.produced));
                } else {
                    self.slots[b] = Some(s);
                }
                continue;
            }
            if self.stopped(Some(b), s.seq) && flag != IGNORES_STOP {
                if flag == DEAF {
                    std::thread::sleep(Duration::from_secs(3600));
                }
                self.note(&format!("CANCELLED {b} {}", s.ids[0]));
                // a window or a few later, in which the slot is still taken
                (s.finish, s.late) = ("cancel", 1 + (s.seq % 4) as u32 * 3);
                self.slots[b] = Some(s);
                continue;
            }
            let t = if flag == SLOT_GIVEN_AWAY && s.produced >= 6 { ANOTHERS } else { self.token(&s.ids, s.at) };
            say(&format!("BT {b} {t}"));
            s.at += 1;
            s.produced += 1;
            match flag {
                DIE_IN_REPLY if s.at >= 5 => self.die(false),
                KILLED_IN_REPLY if s.at >= 5 => self.die(true),
                SLOT_GIVEN_AWAY if s.produced == 6 => {
                    self.note(&format!("GIVEN AWAY {}", s.ids[0]));
                    say(&format!("BADM {b} 1"));
                }
                SILENT if s.at >= 5 => std::thread::sleep(Duration::from_secs(3600)),
                _ => {}
            }
            if t == END || s.produced >= s.max_new {
                s.finish = if t == END { "stop" } else { "length" };
                match flag {
                    BAD_BDONE => say(&format!("BDONE {b} {} finished 1.5 0 0 0", s.produced)),
                    LATE_BDONE => {
                        s.late = 40;
                        self.slots[b] = Some(s);
                    }
                    _ => say(&format!("BDONE {b} {} {} 1.5 3 5 {}", s.produced, s.finish, s.produced)),
                }
            } else {
                self.slots[b] = Some(s);
            }
        }
    }

    fn request(&mut self, line: &str, ids: Vec<u32>, seq: u64) {
        let words: Vec<&str> = line.split(' ').collect();
        let slot = words[0].starts_with('B').then(|| words[1].parse::<usize>().unwrap());
        let max_new: u64 = words[if slot.is_some() { 2 } else { 1 }].parse().unwrap();
        let (own, flag) = (ids[2] as usize, ids[3]);
        let working = self.slots.iter().flatten().count();
        self.note(&format!("{line} : n={} len={} working={working} seq={seq}", ids[0], ids.len()));
        // the request's own output behind its prompt, each token where it belongs
        for (k, t) in ids[own.min(ids.len())..].iter().enumerate() {
            if *t != ids[0] * 1000 + k as u32 {
                self.note(&format!("VIOLATION request {} goes on with {t} as its token {k}", ids[0]));
            }
        }
        if flag == REFUSED {
            return say("ERR refused: images are not enabled");
        }
        if let Some(b) = slot {
            let once = flag == SLOT_REFUSED_ONCE && !self.refused_once.contains(&ids[0]);
            if once || flag == SLOT_REFUSED || self.slots.get(b).is_none_or(|s| s.is_some()) {
                if !once && flag != SLOT_REFUSED {
                    self.note(&format!("VIOLATION slot {b} is not free"));
                }
                self.refused_once.push(ids[0]);
                return say(&format!("ERR BGEN: no such free slot {b} (--batch {})", self.slots.len()));
            }
        } else if working > 0 {
            self.note("VIOLATION a solo request beside a decoding slot");
        }
        if ids.len() as u64 + max_new + 8 > self.a.num("--ctx", 4096) {
            return say(&format!("ERR {}: prompt + max_new exceed the context", words[0]));
        }
        if flag == SILENT && slot.is_none() && own == ids.len() {
            std::thread::sleep(Duration::from_secs(3600));
        }

        let reused = if ids.len() > own { ids.len() - 1 } else { 3 };
        let done = |n: u64, read: usize, finish: &str| {
            if flag == BAD_DONE { "DONE 1 2 3".into() } else { format!("DONE {n} {read} 5.0 {:.1} {finish} 1 2 {reused}", n as f64 * 10.0) }
        };
        let end_read = |e: &Engine, read: usize, gave_way: Option<usize>| {
            if let Some(b) = gave_way {
                e.note(&format!("YIELD {b} {read}"));
                say(&format!("YIELDED {b} {read}"));
            }
            say(&done(0, read, "cancel"));
            if let Some(b) = slot {
                say(&format!("BADM {b} 0"));
            }
        };
        let chunk = self.a.num("--chunk", 32) as usize;
        let every = self.a.num("--pp-every", 1) as usize;
        for (i, read) in (chunk..ids.len()).step_by(chunk).enumerate() {
            std::thread::sleep(self.us("--chunk-us", 200));
            if flag == DIE_IN_READ && i >= 2 {
                self.die(false);
            }
            if (i + 1) % every != 0 {
                continue;
            }
            say(&format!("PP {read} {}", ids.len()));
            if self.stopped(slot, seq) {
                return end_read(self, read, None);
            }
            if let Some(b) = self.yields(slot, seq) {
                return end_read(self, read, Some(b));
            }
            self.window_if_any();
        }
        if flag == QUIET_READ {
            while !self.stopped(slot, seq) {
                std::thread::sleep(Duration::from_millis(2));
            }
            std::thread::sleep(Duration::from_millis(150)); // the chunk under way is read first
            return end_read(self, chunk, None);
        }
        if slot.is_none() {
            say(&format!("RESUME {reused}"));
        }
        let at = ids.len() - own;
        if let Some(b) = slot {
            let t = self.token(&ids, at);
            say(&format!("T {t}"));
            let goes_on = t != END && max_new > 1;
            say(&done(1, ids.len(), if t == END { "stop" } else { "length" }));
            say(&format!("BADM {b} {}", u8::from(goes_on)));
            if goes_on {
                self.slots[b] = Some(Active { ids, seq, at: at + 1, produced: 1, max_new, late: 0, finish: "" });
            }
            return;
        }
        let mut n = 0;
        let mut finish = "length";
        while n < max_new || flag == IGNORES_STOP {
            if self.stopped(slot, seq) && flag != IGNORES_STOP {
                if flag == DEAF {
                    std::thread::sleep(Duration::from_secs(3600));
                }
                finish = "cancel";
                break;
            }
            while n == 0 && self.a.get("--hold").is_some_and(|f| Path::new(f).exists()) {
                std::thread::sleep(Duration::from_millis(1));
            }
            let t = self.token(&ids, at + n as usize);
            n += 1;
            say(&if flag == BAD_TOKEN && n == 3 { "T x".to_owned() } else { format!("T {t}") });
            match flag {
                DIE_IN_REPLY if n >= 3 => self.die(false),
                KILLED_IN_REPLY if n >= 3 => self.die(true),
                _ => {}
            }
            if t == END {
                finish = "stop";
                break;
            }
            std::thread::sleep(self.us("--step-us", 200));
        }
        say(&done(n, ids.len(), finish));
    }

    fn window_if_any(&mut self) {
        if self.slots.iter().any(Option::is_some) {
            self.window();
        }
    }

    fn serve(&mut self) {
        loop {
            let next = {
                let mut q = self.input.q.lock().unwrap();
                while q.lines.is_empty() && !q.eof && self.slots.iter().all(Option::is_none) {
                    q = self.input.cv.wait(q).unwrap();
                }
                if q.lines.is_empty() && q.eof {
                    return;
                }
                q.lines.pop_front()
            };
            match next {
                None => self.window(),
                Some((l, ..)) if l == "QUIT" => return self.note(&format!("ENDS @{}", self.t0.elapsed().as_millis())),
                Some((l, ids, n)) if n > 0 => self.request(&l, ids, n),
                Some((l, ..)) => say(&format!("ERR {l}: not supported by sfnx")),
            }
        }
    }
}

fn main() {
    let a = Args(std::env::args().skip(1).collect());
    let t0 = Instant::now();
    note(a.get("--log"), "START");
    if let Some(text) = a.get("--stderr") {
        eprintln!("{text}");
    }
    if let Some(f) = a.get("--fail-once").map(Path::new).filter(|f| f.exists()) {
        std::fs::remove_file(f).unwrap();
        std::process::exit(1);
    }
    if a.has("--exit") {
        std::process::exit(a.num("--exit", 0) as i32);
    }
    if a.has("--segv") {
        // SAFETY: a signal to this process, without the runtime's own handler
        unsafe {
            libc::signal(libc::SIGSEGV, libc::SIG_DFL);
            libc::raise(libc::SIGSEGV);
        }
    }
    if a.has("--stubborn") {
        // SAFETY: SIGTERM ignored
        unsafe { libc::signal(libc::SIGTERM, libc::SIG_IGN) };
    }
    if a.has("--never-ready") || a.get("--hang").is_some_and(|f| Path::new(f).exists()) {
        say("INFO engine=0.0.0");
        std::thread::sleep(Duration::from_secs(3600));
    }
    while a.get("--gate").is_some_and(|g| !Path::new(g).exists()) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let asked = a.num("--batch", 0);
    let batch = a.num("--fit", asked);
    let more = if batch >= 1 { format!(" batch_slots={batch} slot_cache={}", u8::from(a.has("--slot-cache"))) } else { String::new() };
    say(&format!("INFO engine=fake version=0.2 turn=3{more}{}", if a.has("--raw") { " raw_ids=1" } else { "" }));
    say(&format!("READY {} stop", a.num("--ctx", 4096)));
    if a.has("--stubborn") {
        std::thread::sleep(Duration::from_secs(3600));
    }
    let input = Arc::new(Input { q: Mutex::default(), cv: Condvar::new() });
    let (i, args) = (input.clone(), Args(a.0.clone()));
    std::thread::spawn(move || read_input(&i, &args, t0));
    let slots = (0..batch).map(|_| None).collect();
    Engine { a, input, slots, refused_once: Vec::new(), t0 }.serve();
}
