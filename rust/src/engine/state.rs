//! What the server knows of the engine, all of it under one lock (`Core::st`), which nobody holds over a write, a wait
//! for the process or a call of the request's sink.
//!
//! The control lines (T, PP, RESUME, YIELDED, DONE, BADM, ERR) answer the request lines in the order these were sent, so
//! `asked` says whose each one is, whether or not that request still listens.
//!
//! A slot is in one of four uses:
//!   Free     anyone may claim it (claims are made with the control lines held)
//!   Owned    a `Hold` on some request's stack has it; dropping the Hold is the only way out, to Free or to Ending
//!   Ending   its request left while the engine still worked in it: the reader frees it when the engine is done there
//!   Parked   the engine refused it: free again at the time given
//! so a slot that is not free always has a request, the engine or the clock to free it.
use super::core::{Facts, Proc};
use super::protocol::SlotDone;
use super::watch::Watch;
use crate::contract::Figures;
use crate::value::J;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

/// What the reader passes to a request.
#[derive(Debug)]
pub enum Mail {
    Token(u32),
    /// The prompt read moved on.
    Read,
    /// The read gave way: (slot, tokens read).
    Yielded(usize, usize),
    Done(Figures),
    /// BADM: whether the slot goes on decoding.
    Admitted(bool),
    /// The engine's ERR for this request; it is idle again.
    Refused(String),
    SlotDone(SlotDone),
    /// The engine gave the slot to a request nobody sent.
    SlotGone,
    /// The engine broke the protocol and was ended for it.
    Broken(String),
    /// The engine's output closed.
    Dead,
}

/// A request line sent and not answered to its end.
pub struct Asked {
    /// None: the solo path (GEN).
    pub slot: Option<usize>,
    pub tx: Sender<Mail>,
}

pub enum Use {
    Free,
    Owned,
    Ending {
        /// The prompt and every token of the slot so far, when they are known.
        stream: Option<Vec<u32>>,
        since: Instant,
    },
    Parked(Instant),
}

pub struct Slot {
    pub usage: Use,
    /// The engine decodes in it (BADM <slot> 1 .. BDONE).
    pub decoding: bool,
    /// Who reads its lines while it is Owned.
    pub reader: Option<Sender<Mail>>,
    /// What the engine's lane holds for a next turn, as far as this side knows.
    pub held: Vec<u32>,
    pub used: Option<Instant>,
    pub live: Option<Live>,
}

/// The request in a slot, for the slots view.
pub struct Live {
    pub request_id: Option<String>,
    pub prompt_tokens: usize,
    pub prompt_read: u64,
    pub read_tok_s: Option<f64>,
    pub reused: Option<u64>,
    pub read_ms: Option<f64>,
    pub generated: usize,
    pub started: Instant,
    /// None: still reading.
    pub decoding_since: Option<Instant>,
}

/// How long a request that left may keep its slot waiting for a BDONE.
const ENDING_MAX: Duration = Duration::from_secs(600);

impl Slot {
    pub fn new() -> Slot {
        Slot { usage: Use::Free, decoding: false, reader: None, held: Vec::new(), used: None, live: None }
    }
    pub fn is_free(&self, now: Instant) -> bool {
        match &self.usage {
            Use::Free => true,
            Use::Owned => false,
            Use::Ending { since, .. } => now - *since >= ENDING_MAX,
            Use::Parked(until) => now >= *until,
        }
    }
    /// Nothing of its last request is left but what the lane holds.
    pub fn free(&mut self, held: Vec<u32>) {
        *self = Slot { held, used: Some(Instant::now()), ..Slot::new() };
    }
}

/// What a lane holds of `stream`: all but its last token, which no window has fed yet.
pub fn fed(mut stream: Vec<u32>) -> Vec<u32> {
    stream.pop();
    stream
}

/// How many of `prompt`'s tokens a slot holding `held` serves: all it holds when the prompt continues that, else up to its
/// last turn token, where the engine keeps a checkpoint (a chat's next turn renders the history again, but neither the
/// reply as it was decoded nor the header before it).
fn held_prefix(held: &[u32], prompt: &[u32], turn: Option<u32>) -> usize {
    if held.is_empty() {
        return 0;
    }
    if held.len() < prompt.len() && prompt.starts_with(held) {
        return held.len();
    }
    let k = turn.and_then(|t| held.iter().rposition(|x| *x == t)).unwrap_or(0);
    if k < prompt.len() && prompt[..k] == held[..k] { k } else { 0 }
}

/// The free slot that holds the longest start of the prompt, else an empty one, else the one used longest ago, so what
/// the others hold stays for their conversations' next turns.
pub fn pick_slot(slots: &[Slot], prompt: &[u32], turn: Option<u32>, now: Instant) -> Option<usize> {
    let free = || (0..slots.len()).filter(|b| slots[*b].is_free(now));
    let best = free().map(|b| (held_prefix(&slots[b].held, prompt, turn), b)).reduce(|a, b| if b.0 > a.0 { b } else { a })?;
    if best.0 >= 1 {
        return Some(best.1);
    }
    free().min_by_key(|b| (!slots[*b].held.is_empty(), slots[*b].used))
}

/// A prompt read's rate from when its PP lines arrive: they say how far it got and nothing about time. The first one
/// marks the start, with the reused prefix and the first chunk behind it.
#[derive(Default)]
pub struct ReadMeter(Option<((Instant, u64), (Instant, u64))>);

impl ReadMeter {
    pub fn note(&mut self, done: u64, now: Instant) {
        let first = self.0.map_or((now, done), |m| m.0);
        self.0 = Some((first, (now, done)));
    }
    pub fn rate(&self) -> Option<f64> {
        let (first, last) = self.0?;
        let span = (last.0 - first.0).as_secs_f64();
        (span >= 0.2).then(|| tenth((last.1 as f64 - first.1 as f64) / span))
    }
}

/// Python's round(x, 1).
pub fn tenth(x: f64) -> f64 {
    format!("{x:.1}").parse().expect("a formatted number")
}

/// One engine process from its READY on.
pub struct Run {
    pub generation: u64,
    pub facts: Facts,
    /// Its output closed, or it was ended: no more lines come.
    pub over: bool,
    /// A request holds the control lines (`Lines`).
    pub taken: bool,
    pub asked: VecDeque<Asked>,
    pub slots: Vec<Slot>,
    pub turn: Option<u32>,
    pub watch: Watch,
    pub progress: Option<(u64, u64)>,
    pub meter: ReadMeter,
    /// The read's rate as the engine's own PP gives it.
    pub reported_rate: Option<f64>,
}

impl Run {
    /// Whether the engine has a request to say something about.
    pub fn owes(&self) -> bool {
        !self.over && (!self.asked.is_empty() || self.slots.iter().any(|s| s.decoding))
    }
    pub fn read_rate(&self) -> Option<f64> {
        self.reported_rate.or_else(|| self.meter.rate())
    }
    /// Everyone who still listens learns that nothing more comes.
    pub fn bury(&mut self) {
        self.over = true;
        self.progress = None;
        let readers = self.slots.iter_mut().filter_map(|s| {
            s.decoding = false;
            s.reader.take()
        });
        for tx in self.asked.drain(..).map(|a| a.tx).chain(readers) {
            let _ = tx.send(Mail::Dead); // a request that has left does not listen
        }
        for s in self.slots.iter_mut().filter(|s| !matches!(s.usage, Use::Owned)) {
            s.free(Vec::new()); // no reader is left to do it
        }
    }
}

/// A request waiting for the control lines.
pub struct Waiter {
    pub ticket: u64,
    pub len: usize,
    /// The run whose slot it holds (a read that gave way); anyone else needs a free slot, or none at all in use.
    pub holds: Option<u64>,
    /// Its read gave way when this many grants had been made: another goes first.
    pub after: Option<u64>,
    /// False while its thread is in the request's sink and could not take the lines.
    pub here: bool,
}

#[derive(Default)]
pub struct State {
    pub proc: Option<Arc<Proc>>,
    pub run: Option<Run>,
    pub starting: bool,
    pub max_context: usize,
    pub known_context: usize,
    pub info: Vec<(String, J)>,
    pub log_start: u64,
    /// The server ended the engine for its silence.
    pub silenced: bool,
    /// An ERR that was its last line.
    pub last_err: Option<String>,
    /// Counts close() and kill(): a restart under way gives up at one.
    pub stops: u64,
    pub generations: u64,
    pub queue: Vec<Waiter>,
    pub tickets: u64,
    pub grants: u64,
}

impl State {
    /// The run a guard belongs to, while it is the current one.
    pub fn run_of(&mut self, generation: u64) -> Option<&mut Run> {
        self.run.as_mut().filter(|r| r.generation == generation)
    }
    fn ready(&self, run: &Run, w: &Waiter, now: Instant) -> bool {
        run.slots.is_empty() || w.holds == Some(run.generation) || run.slots.iter().any(|s| s.is_free(now))
    }
    /// The prompt lengths of the requests that could go on now with the control lines.
    pub fn ready_lens(&self, now: Instant) -> Vec<usize> {
        let Some(run) = &self.run else { return Vec::new() };
        self.queue.iter().filter(|w| self.ready(run, w, now)).map(|w| w.len).collect()
    }
    /// Whose turn the control lines are: the first come of those that can use them; after a read gave way the shortest of
    /// the others, which it gave way for.
    pub fn next_up(&self, now: Instant) -> Option<u64> {
        let run = self.run.as_ref()?;
        let can = |w: &&Waiter| w.here && self.ready(run, w, now);
        let gave_way = |w: &&Waiter| w.after == Some(self.grants);
        let others = || self.queue.iter().filter(can).filter(|w| !gave_way(w));
        let first = if self.queue.iter().any(|w| gave_way(&w)) { others().min_by_key(|w| (w.len, w.ticket)) } else { others().min_by_key(|w| w.ticket) };
        first.or_else(|| self.queue.iter().filter(can).min_by_key(|w| w.ticket)).map(|w| w.ticket)
    }
    /// (waiting for the control lines, waiting for a slot)
    pub fn waiting(&self) -> (usize, usize) {
        let ready = self.ready_lens(Instant::now()).len();
        if self.run.as_ref().is_none_or(|r| r.over) { (self.queue.len(), 0) } else { (ready, self.queue.len() - ready) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: u32 = 248045;

    fn slots(held: &[&[u32]], used: &[u64]) -> Vec<Slot> {
        let t0 = Instant::now();
        let at = |s: &u64| (*s > 0).then(|| t0 + Duration::from_secs(*s));
        held.iter().zip(used).map(|(h, u)| Slot { held: h.to_vec(), used: at(u), ..Slot::new() }).collect()
    }
    fn pick(s: &[Slot], prompt: &[u32]) -> Option<usize> {
        pick_slot(s, prompt, Some(T), Instant::now())
    }

    #[test]
    fn the_slot_that_holds_the_conversation() {
        let mut s = slots(&[&[1, 2, 3], &[], &[1, 2, 3, 4, 5]], &[5, 0, 9]);
        assert_eq!(pick(&s, &[1, 2, 3, 4, 5, 6]), Some(2));
        assert_eq!(pick(&s, &[1, 2, 3, 9]), Some(0));
        assert_eq!(pick(&s, &[7, 8]), Some(1)); // no match: the empty one
        assert_eq!(pick(&s, &[1, 2, 3]), Some(1)); // what is held is never the whole prompt
        s[1].usage = Use::Owned;
        assert_eq!(pick(&s, &[7, 8]), Some(0)); // then the one used longest ago
        s[0].usage = Use::Ending { stream: None, since: Instant::now() };
        s[2].usage = Use::Parked(Instant::now() + Duration::from_secs(5));
        assert_eq!(pick(&s, &[7, 8]), None);
        s[2].usage = Use::Parked(Instant::now());
        assert_eq!(pick(&s, &[7, 8]), Some(2)); // parked until now
    }

    #[test]
    fn a_rewritten_next_turn_goes_to_the_slot_of_its_chat() {
        let cat = |parts: &[&[u32]]| parts.concat();
        let hist = |from: u32| (from..from + 600).collect::<Vec<_>>();
        let (a, b, new) = (hist(1000), hist(2000), (3000..3100).collect::<Vec<_>>());
        let held_a = cat(&[&a, &[T, 7, 8, 9, 50, 51, 52]]);
        let held_b = cat(&[&b, &[T, 7, 8, 9, 60, 61]]);
        let mut s = slots(&[&held_a, &held_b], &[10, 20]);
        let next_a = cat(&[&a, &[T, 5, 6, 7, 8, 9], &new]);
        let next_b = cat(&[&b, &[T, 5, 6, 7, 8, 9], &new]);
        assert_eq!(pick(&s, &next_b), Some(1));
        assert_eq!(pick(&s, &next_a), Some(0));
        s[0].usage = Use::Owned;
        assert_eq!(pick(&s, &next_a), Some(1));
        s[0].usage = Use::Free;
        let other: Vec<u32> = (5000..5200).collect();
        assert_eq!(pick(&s, &other), Some(0));
        assert_eq!(pick(&s, &cat(&[&a[..300], &[T, 5, 6], &new])), Some(0));
        s[0].held.clear();
        assert_eq!(pick(&s, &other), Some(0));
        let longer = cat(&[&held_b, &[T, 1, 2]]);
        let mut s = slots(&[&held_a, &longer], &[10, 20]);
        assert_eq!(pick(&s, &cat(&[&longer, &[3, 4]])), Some(1));
        s[1].usage = Use::Owned;
        assert_eq!(pick(&s, &cat(&[&longer, &[3, 4]])), Some(0));
    }

    #[test]
    fn the_read_rate_starts_at_the_second_chunk() {
        let (mut m, t) = (ReadMeter::default(), Instant::now());
        assert_eq!(m.rate(), None);
        m.note(1000, t);
        assert_eq!(m.rate(), None);
        m.note(1100, t + Duration::from_millis(100));
        assert_eq!(m.rate(), None); // too close to say
        m.note(3000, t + Duration::from_secs(2));
        assert_eq!(m.rate(), Some(1000.0));
    }

    fn state(slots: usize, waiters: &[(u64, usize, Option<u64>)]) -> State {
        let run = Run {
            generation: 1,
            facts: Facts { batch: slots, raw_ids: false, slot_cache: false },
            over: false,
            taken: false,
            asked: VecDeque::new(),
            slots: (0..slots).map(|_| Slot::new()).collect(),
            turn: None,
            watch: Watch::new(0.0),
            progress: None,
            meter: ReadMeter::default(),
            reported_rate: None,
        };
        let queue = waiters.iter().map(|(ticket, len, after)| Waiter { ticket: *ticket, len: *len, holds: after.map(|_| 1), after: *after, here: true });
        State { run: Some(run), grants: 7, queue: queue.collect(), ..State::default() }
    }

    #[test]
    fn whose_turn_it_is() {
        let now = Instant::now();
        assert_eq!(state(2, &[]).next_up(now), None);
        assert_eq!(state(2, &[(4, 10, None), (3, 900, None)]).next_up(now), Some(3));
        // a read just gave way: the shortest of the others, then the read itself
        let mut s = state(2, &[(1, 5000, Some(7)), (3, 900, None), (4, 10, None)]);
        assert_eq!(s.next_up(now), Some(4));
        s.grants = 8;
        assert_eq!(s.next_up(now), Some(1));
        // nobody else can go: it does
        let mut s = state(1, &[(1, 5000, Some(7)), (4, 10, None)]);
        s.run.as_mut().unwrap().slots[0].usage = Use::Owned;
        assert_eq!(s.next_up(now), Some(1));
        assert_eq!(s.waiting(), (1, 1));
        // one whose client blocks it holds nobody up
        let mut s = state(2, &[(1, 10, None), (2, 10, None)]);
        s.queue[0].here = false;
        assert_eq!(s.next_up(now), Some(2));
    }
}
