//! One request's pass over the engine, start to end on its own thread.
//!
//!   waiting -> solo ----------------------------> done
//!      |        | others wait, or its read gave way
//!      |        v
//!      +----> admission -> decoding in the slot -> done
//!      ^        | gave way, or refused     | alone again
//!      +--------+--------------------------+
//!
//! Alone, a request runs on the solo path (GEN), the fastest stream; when another comes it is stopped and goes on in a
//! batch slot with its prompt and what it generated, which the engine still holds. A long prompt read gives way to a much
//! shorter request. The control lines are held from a request line to its answer's end (`Lines`), a slot for as long as
//! it is a request's (`Hold`); whatever way a pass ends, dropping these two leaves the engine and the server in step.
use super::core::{Core, Facts, Proc};
use super::protocol::{SlotDone, request_keys, request_line};
use super::say;
use super::state::{Asked, Live, Mail, ReadMeter, State, Use, Waiter, fed, pick_slot};
use crate::contract::{Cancel, Ended, Figures, Flow, GenRequest, Step};
use crate::error::{Error, Result};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, PoisonError};
use std::time::{Duration, Instant};

/// How often one request's read gives way, goes back to the solo path, and is sent to another slot after a refusal.
const YIELDS_MAX: u32 = 2;
const SOLO_AGAIN_MAX: u32 = 2;
const REFUSALS_MAX: u32 = 6;
/// Back to the solo path only with this many tokens still allowed.
const SOLO_AGAIN_MIN_LEFT: usize = 32;

/// The control lines: from a request line to the end of its answer nobody else sends one.
struct Lines<'a> {
    core: &'a Core,
    proc: Arc<Proc>,
    facts: Facts,
}

impl Drop for Lines<'_> {
    fn drop(&mut self) {
        // only a pass that unwinds leaves a solo request behind: stopped here, the reader drops the rest of its lines
        let left = self.core.lock().run_of(self.proc.generation).is_some_and(|r| r.asked.iter().any(|a| a.slot.is_none()));
        if left {
            let _ = self.core.send(&self.proc, b"STOP\n"); // an engine that is gone has nothing to stop
        }
        if let Some(run) = self.core.lock().run_of(self.proc.generation) {
            run.taken = false;
        }
        self.core.cv.notify_all();
    }
}

/// A slot that is this request's.
struct Hold<'a> {
    core: &'a Core,
    proc: Arc<Proc>,
    slot: usize,
    /// A request line named it, so what it held before is gone.
    used: bool,
    /// Given back: what happens to the slot from then on is others' business.
    gone: bool,
}

impl<'a> Hold<'a> {
    /// The best free slot for the prompt. The caller has the control lines.
    fn claim(core: &'a Core, proc: &Arc<Proc>, prompt: &[u32]) -> Option<Hold<'a>> {
        let mut st = core.lock();
        let run = st.run_of(proc.generation)?;
        let slot = pick_slot(&run.slots, prompt, run.turn, Instant::now())?;
        run.slots[slot].usage = Use::Owned;
        run.slots[slot].decoding = false;
        Some(Hold { core, proc: proc.clone(), slot, used: false, gone: false })
    }

    /// Gives the slot back: at once when the engine is done in it, else stopped and left for the reader to free at its
    /// end. `stream`: the prompt and every token this request took from `rx`.
    fn leave(mut self, rx: &Receiver<Mail>, stream: Vec<u32>) {
        self.give_back(Some((rx, stream)));
    }

    /// The engine refused it: nobody's for a moment, in which the engine's view and this one agree again.
    fn park(mut self) {
        self.gone = true;
        let until = Instant::now() + self.core.limits.park;
        if let Some(run) = self.core.lock().run_of(self.proc.generation) {
            run.slots[self.slot].free(Vec::new());
            run.slots[self.slot].usage = Use::Parked(until);
        }
    }

    fn give_back(&mut self, stream: Option<(&Receiver<Mail>, Vec<u32>)>) {
        if std::mem::replace(&mut self.gone, true) {
            return;
        }
        let (generation, b) = (self.proc.generation, self.slot);
        let busy = |st: &mut State| st.run_of(generation).is_some_and(|r| r.slots[b].decoding || r.asked.iter().any(|a| a.slot == Some(b)));
        let working = busy(&mut self.core.lock());
        if working {
            // while the slot is still this request's: sent later it could stop the next one in it
            let _ = self.core.send(&self.proc, format!("BSTOP {b}\n").as_bytes()); // an engine that is gone stops by itself
        }
        let mut st = self.core.lock();
        let working = busy(&mut st);
        if let Some(run) = st.run_of(generation) {
            let slot = &mut run.slots[b];
            // the reader passes lines on under this lock, so none is missed between the two
            let stream = stream.map(|(rx, mut s)| {
                s.extend(rx.try_iter().filter_map(|m| if let Mail::Token(t) = m { Some(t) } else { None }));
                s
            });
            slot.live = None;
            slot.reader = None;
            if working {
                slot.usage = Use::Ending { stream, since: Instant::now() };
            } else if self.used {
                slot.free(stream.map_or(Vec::new(), fed));
            } else {
                slot.usage = Use::Free;
            }
        }
        drop(st);
        self.core.cv.notify_all();
    }
}

impl Drop for Hold<'_> {
    fn drop(&mut self) {
        self.give_back(None);
    }
}

/// A place in the queue for the control lines.
struct Place<'a> {
    core: &'a Core,
    ticket: u64,
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.core.lock().queue.retain(|w| w.ticket != self.ticket);
        self.core.cv.notify_all();
    }
}

/// How a request line was answered.
#[derive(Default)]
struct Answer {
    yielded: Option<(usize, usize)>,
    /// The slot goes on decoding.
    goes_on: bool,
    refused: Option<String>,
}

/// The legs that ended with the request going on elsewhere.
#[derive(Default)]
struct Carry {
    decode_ms: f64,
    generated: u64,
    prompt_ms: Option<f64>,
}

pub struct Pass<'a> {
    core: &'a Core,
    r: &'a GenRequest<'a>,
    cancel: &'a Cancel,
    sink: &'a mut dyn FnMut(Step) -> Flow,
    keys: String,
    tx: Sender<Mail>,
    rx: Receiver<Mail>,
    /// The prompt and every token since.
    seq: Vec<u32>,
    /// Its age among the requests: the oldest that can use the control lines gets them.
    ticket: u64,
    /// The sink said Stop.
    stopped: bool,
    /// The last sign of life the client got, or could have had.
    beat: Instant,
    yields: u32,
    solo_again: u32,
    refusals: u32,
    /// The figures of the leg under way, and of the last one before it.
    leg: Option<Figures>,
    last: Option<Figures>,
    carry: Carry,
    /// What the first leg reused: a later one's count takes in this request's own output.
    reused: Option<u64>,
}

impl<'a> Pass<'a> {
    pub fn run(core: &'a Core, r: &'a GenRequest<'a>, cancel: &'a Cancel, sink: &'a mut dyn FnMut(Step) -> Flow) -> Ended {
        if !core.alive() {
            return Ended { figures: None, result: Err(Error::EngineDied("the engine is unavailable; this request was not sent".into())) };
        }
        let (tx, rx) = channel();
        let ticket = {
            let mut st = core.lock();
            st.tickets += 1;
            st.tickets
        };
        let mut p = Pass {
            core,
            r,
            cancel,
            sink,
            keys: request_keys(r),
            tx,
            rx,
            seq: r.ids.to_vec(),
            ticket,
            stopped: false,
            beat: Instant::now(),
            yields: 0,
            solo_again: 0,
            refusals: 0,
            leg: None,
            last: None,
            carry: Carry::default(),
            reused: None,
        };
        let result = p.legs();
        Ended { figures: p.figures(), result }
    }

    fn generated(&self) -> usize {
        self.seq.len() - self.r.ids.len()
    }
    fn left(&self) -> usize {
        self.r.max_new.saturating_sub(self.generated())
    }
    /// Nobody wants the rest.
    fn halted(&self) -> bool {
        self.stopped || self.cancel.is_set()
    }
    fn at_eos(&self) -> bool {
        self.generated() > 0 && self.seq.last().is_some_and(|t| self.core.spawn.eos.contains(t))
    }
    fn emit(&mut self, step: Step) {
        if !self.halted() && (self.sink)(step) == Flow::Stop {
            self.stopped = true;
        }
        self.beat = Instant::now();
    }

    fn legs(&mut self) -> Result<()> {
        let mut hold: Option<Hold> = None;
        let Some(mut lines) = self.take_lines(None, None)? else { return Ok(()) };
        let mut from_start = true; // at the start, or alone again: the solo path may be taken
        loop {
            if lines.facts.batch == 0 || (from_start && self.left() > 1 && self.alone()) {
                let mut reserved = None;
                let a = self.ask(&lines, None, &mut reserved)?;
                if let Some(e) = a.refused {
                    return Err(Error::EngineRefused(e));
                }
                match (a.yielded, reserved) {
                    (Some((slot, read)), Some(h)) if h.slot == slot => {
                        hold = Some(h);
                        match self.gave_way(lines, hold.as_ref(), read)? {
                            Some(l) => lines = l,
                            None => return Ok(()),
                        }
                    }
                    _ => {
                        let over = self.leg.as_ref().is_some_and(|f| f.finish != "cancel");
                        if lines.facts.batch == 0 || self.halted() || self.left() == 0 || over || self.at_eos() {
                            return Ok(());
                        }
                        self.leg_ends();
                    }
                }
            }
            from_start = false;

            // a slot of an engine since restarted is nobody's any more
            let mut h = match hold.take().filter(|h| h.proc.generation == lines.proc.generation) {
                Some(h) => h,
                None => match Hold::claim(self.core, &lines.proc, &self.seq) {
                    Some(h) => h,
                    None => {
                        // waited for without the lines: a read that gave way has its slot and needs them to go on
                        drop(lines);
                        match self.take_lines(None, None)? {
                            Some(l) => lines = l,
                            None => return Ok(()),
                        }
                        continue;
                    }
                },
            };
            h.used = true;
            let a = self.ask(&lines, Some(h.slot), &mut None)?;
            if let Some(e) = a.refused {
                // "BGEN:": the engine's view of its slots is another one than ours for a moment, and nothing was read
                if self.halted() {
                    return Ok(());
                }
                if !e.starts_with("BGEN:") || self.left() == 0 {
                    return Err(Error::EngineRefused(e));
                }
                self.refusals += 1;
                say(&format!(
                    "[sfnx] parallel: the engine refused slot {} ({e}); trying another slot ({}/{REFUSALS_MAX}) (issue #1994)",
                    h.slot, self.refusals
                ));
                if self.refusals > REFUSALS_MAX {
                    return Err(Error::Busy("the engine's batch slots are not free right now; try again in a moment".into(), Some(5)));
                }
                h.park();
                continue;
            }
            if !a.goes_on {
                match a.yielded {
                    Some((slot, read)) if slot == h.slot && !self.halted() => {
                        h.used = false; // it holds the part read
                        hold = Some(h);
                        match self.gave_way(lines, hold.as_ref(), read)? {
                            Some(l) => lines = l,
                            None => return Ok(()),
                        }
                        continue;
                    }
                    _ => return Ok(()),
                }
            }
            drop(lines);
            if !self.decode(h)? {
                return Ok(());
            }
            self.leg_ends();
            self.solo_again += 1;
            from_start = true;
            match self.take_lines(None, None)? {
                Some(l) => lines = l,
                None => return Ok(()),
            }
        }
    }

    // ------------------------------------------------------------------------------------------------ waiting

    /// Waits until it is this request's turn on the control lines; None once nobody wants it any more. `hold`: the slot its
    /// read waits in; without one it also waits for a slot to be free. `after`: see Waiter.
    fn take_lines(&mut self, hold: Option<&Hold<'a>>, after: Option<u64>) -> Result<Option<Lines<'a>>> {
        let core = self.core;
        let since = Instant::now();
        let mut said = false;
        let place = {
            let (ticket, holds) = (self.ticket, hold.map(|h| h.proc.generation));
            core.lock().queue.push(Waiter { ticket, len: self.seq.len(), holds, after, here: true });
            Place { core, ticket }
        };
        loop {
            if self.halted() {
                return Ok(None);
            }
            let mut st = core.lock();
            let alive = core.alive_in(&st);
            if !alive && !st.starting {
                return Err(Error::EngineDied("the engine stopped while this request waited; it was not sent".into()));
            }
            let now = Instant::now();
            if alive && st.next_up(now) == Some(place.ticket) {
                let proc = st.proc.clone();
                if let (Some(run), Some(proc)) = (st.run.as_mut().filter(|r| !r.taken), proc) {
                    run.taken = true;
                    let facts = run.facts;
                    st.grants += 1;
                    drop(st);
                    drop(place);
                    return Ok(Some(Lines { core, proc, facts }));
                }
            }
            if let (Some(stall), Some(run), false) = (core.limits.stall, &st.run, said)
                && since.elapsed().as_secs_f64() >= stall
                && !run.slots.is_empty()
                && run.slots.iter().all(|s| !s.is_free(now))
            {
                let which = |f: fn(&Use) -> bool| (0..run.slots.len()).filter(|b| f(&run.slots[*b].usage)).collect::<Vec<_>>();
                let (busy, owned) = (which(|_| true), which(|u| matches!(u, Use::Owned)));
                let ending = which(|u| matches!(u, Use::Ending { .. }));
                say(&format!(
                    "[sfnx] parallel: a request has waited {:.0} s for a free slot (busy: {busy:?}, in use: {owned:?}, ending: \
                     {ending:?}) (issue #1603)",
                    since.elapsed().as_secs_f64()
                ));
                said = true;
            }
            let (st, _) = core.cv.wait_timeout(st, core.limits.poll).unwrap_or_else(PoisonError::into_inner);
            drop(st);
            if self.beat.elapsed() >= core.limits.beat {
                let here = |yes: bool| {
                    if let Some(w) = core.lock().queue.iter_mut().find(|w| w.ticket == place.ticket) {
                        w.here = yes;
                    }
                    core.cv.notify_all();
                };
                here(false); // a client that does not take its keep-alive holds nobody else up
                self.emit(Step::Beat);
                here(true);
            }
        }
    }

    /// Its read stopped after `read` tokens, which wait in its slot: the lines go to the request it gave way for.
    fn gave_way(&mut self, lines: Lines<'a>, hold: Option<&Hold<'a>>, read: usize) -> Result<Option<Lines<'a>>> {
        self.yields += 1;
        let grants = {
            let mut st = self.core.lock();
            if let (Some(h), Some(run)) = (hold, st.run_of(lines.proc.generation)) {
                run.slots[h.slot].held = self.seq[..read.min(self.seq.len())].to_vec();
            }
            st.grants
        };
        drop(lines);
        self.take_lines(hold, Some(grants))
    }

    fn alone(&self) -> bool {
        let st = self.core.lock();
        st.ready_lens(Instant::now()).is_empty() && st.run.as_ref().is_some_and(|r| r.slots.iter().all(|s| s.is_free(Instant::now())))
    }

    /// Someone waits who could go on with the control lines, with a prompt under half this one's: worth giving way to.
    fn shorter_waits(&self) -> bool {
        self.yields < YIELDS_MAX
            && self.r.embeddings.is_none()
            && self.core.lock().ready_lens(Instant::now()).iter().any(|n| n * 2 <= self.seq.len())
    }

    // ------------------------------------------------------------------------------------------- control lines

    /// The next line for this request; None after a quiet moment.
    fn mail(&mut self, proc: &Arc<Proc>) -> Result<Option<Mail>> {
        match self.rx.recv_timeout(self.core.limits.poll) {
            Ok(Mail::Dead) => Err(self.core.died(proc)),
            Ok(Mail::Broken(what)) => Err(Error::EngineDied(what)),
            Ok(m) => {
                self.beat = Instant::now();
                Ok(Some(m))
            }
            Err(_) => {
                if self.beat.elapsed() >= self.core.limits.beat {
                    self.emit(Step::Beat);
                }
                Ok(None)
            }
        }
    }

    /// Sends the request from here on (GEN, or BGEN with a slot) and reads its answer to the end, also when it is stopped
    /// on the way, so the next request finds the lines clear.
    fn ask(&mut self, lines: &Lines<'a>, slot: Option<usize>, reserved: &mut Option<Hold<'a>>) -> Result<Answer> {
        let line = request_line(slot, self.left(), &self.keys, self.r.embeddings, &self.seq, lines.facts.raw_ids);
        {
            let mut st = self.core.lock();
            let Some(run) = st.run_of(lines.proc.generation).filter(|r| !r.over) else {
                drop(st);
                return Err(self.core.died(&lines.proc));
            };
            if !run.owes() {
                run.watch.touch(); // else its quiet began earlier: only a line of its own ends that
            }
            run.asked.push_back(Asked { slot, tx: self.tx.clone() });
            run.watch.read_starts(self.seq.len());
            run.progress = None;
            run.meter = ReadMeter::default();
            run.reported_rate = None;
            if let Some(b) = slot {
                run.slots[b].held = Vec::new();
                run.slots[b].live = Some(Live {
                    request_id: self.cancel.request_id().map(str::to_owned),
                    prompt_tokens: self.seq.len(),
                    prompt_read: 0,
                    read_tok_s: None,
                    reused: None,
                    read_ms: None,
                    generated: 0,
                    started: Instant::now(),
                    decoding_since: None,
                });
            }
        }
        self.core.send(&lines.proc, &line)?;
        drop(line);

        let mut a = Answer::default();
        let mut stop: Option<Stop> = None;
        let mut asked_way = false;
        loop {
            let mail = self.mail(&lines.proc)?;
            let between = matches!(mail, None | Some(Mail::Read));
            match mail {
                Some(Mail::Token(t)) => {
                    self.seq.push(t);
                    if slot.is_none() && lines.facts.batch > 0 && stop.is_none() && !self.core.lock().ready_lens(Instant::now()).is_empty() {
                        stop = Some(self.stop(&lines.proc, slot)); // others wait: on in a slot, beside them
                    }
                    self.emit(Step::Token(t));
                }
                Some(Mail::Read) => self.emit(Step::Beat),
                Some(Mail::Yielded(b, read)) => a.yielded = Some((b, read)),
                Some(Mail::Done(f)) => {
                    self.leg = Some(f);
                    if slot.is_none() {
                        return Ok(a);
                    }
                }
                Some(Mail::Admitted(goes_on)) => {
                    a.goes_on = goes_on;
                    return Ok(a);
                }
                Some(Mail::Refused(e)) => {
                    a.refused = Some(e);
                    return Ok(a);
                }
                _ => {}
            }
            if let Some(s) = &stop {
                self.overdue(&lines.proc, s);
            } else if self.halted() {
                stop = Some(self.stop(&lines.proc, slot));
            } else if between && !asked_way && lines.facts.batch > 0 && (slot.is_some() || self.generated() == 0) && self.shorter_waits() {
                // also between two progress lines far apart: the engine looks at it at its next chunk boundary
                if slot.is_none() {
                    *reserved = Hold::claim(self.core, &lines.proc, &self.seq); // where the part read will wait
                }
                if let Some(b) = slot.or(reserved.as_ref().map(|h| h.slot)) {
                    let _ = self.core.send(&lines.proc, format!("BYIELD {b}\n").as_bytes()); // a failure ends the engine: the next line says so
                    asked_way = true;
                }
            }
        }
    }

    /// Stops this request in the engine: STOP acts on the latest request line, so only while its sender has the lines;
    /// BSTOP on a slot's latest, its read included.
    fn stop(&self, proc: &Arc<Proc>, slot: Option<usize>) -> Stop {
        let allow = self.core.lock().run_of(proc.generation).map_or(0.0, |r| {
            if !r.slots.is_empty() {
                return self.core.limits.drain.as_secs_f64();
            }
            r.watch.touch();
            std::mem::take(&mut r.watch.allow) // from here the stop's own time counts
        });
        let line = slot.map_or("STOP\n".to_owned(), |b| format!("BSTOP {b}\n"));
        let _ = self.core.send(proc, line.as_bytes()); // a failure ends the engine: the next line says so
        Stop { at: Instant::now(), allow }
    }

    /// A stopped request may take as long as the engine may be quiet, also when it is not quiet. After that the engine is
    /// ended, which ends the wait for its lines.
    fn overdue(&self, proc: &Arc<Proc>, s: &Stop) {
        if s.allow > 0.0 && s.at.elapsed().as_secs_f64() >= s.allow {
            self.core.silent(proc, &format!("the engine did not finish the request after it was stopped (STOP) within {:.0} s", s.allow));
        }
    }

    // ------------------------------------------------------------------------------------------------- a slot

    /// Reads the slot's tokens to its BDONE. True when the request, alone again, was stopped to go on in the solo path.
    fn decode(&mut self, hold: Hold<'a>) -> Result<bool> {
        let b = hold.slot;
        let proc = hold.proc.clone();
        if let Some(live) = self.core.lock().run_of(proc.generation).and_then(|r| r.slots[b].live.as_mut()) {
            live.decoding_since = Some(Instant::now());
            live.generated = self.generated();
            live.reused = self.leg.as_ref().map(|f| f.reused);
            live.read_ms = self.leg.as_ref().map(|f| f.prompt_ms);
        }
        let mut stop: Option<Stop> = None;
        let mut going_solo = false;
        loop {
            if self.stopped {
                // at its stop token the BDONE is right behind, with the figures; else the slot ends without this request
                let end = Instant::now() + if self.at_eos() { self.core.limits.bdone } else { Duration::ZERO };
                while let Ok(m) = self.rx.recv_timeout(end.saturating_duration_since(Instant::now())) {
                    match m {
                        Mail::Token(t) => self.seq.push(t),
                        Mail::SlotDone(d) => {
                            self.slot_done(d);
                            break;
                        }
                        Mail::SlotGone => {
                            say(&format!("[sfnx] parallel: slot {b} went to another request before this one's BDONE"));
                            break;
                        }
                        _ => break,
                    }
                }
                hold.leave(&self.rx, std::mem::take(&mut self.seq));
                return Ok(false);
            }
            match self.mail(&proc)? {
                Some(Mail::Token(t)) => {
                    self.seq.push(t);
                    let n = self.generated();
                    if let Some(live) = self.core.lock().run_of(proc.generation).and_then(|r| r.slots[b].live.as_mut()) {
                        live.generated = n;
                    }
                    self.emit(Step::Token(t));
                    if !going_solo && !self.halted() && self.may_go_solo(&proc) {
                        going_solo = true;
                        stop = Some(self.stop(&proc, Some(b)));
                    }
                }
                Some(Mail::SlotDone(d)) => {
                    let on = going_solo && d.finish == "cancel" && !self.halted() && self.left() > 0 && !self.at_eos();
                    self.slot_done(d);
                    hold.leave(&self.rx, self.seq.clone());
                    return Ok(on);
                }
                Some(Mail::SlotGone) => {
                    return Err(Error::SlotLost(format!("batch slot {b} was given to another request while this one decoded in it")));
                }
                _ => {}
            }
            match &stop {
                Some(s) => self.overdue(&proc, s),
                None if self.cancel.is_set() => stop = Some(self.stop(&proc, Some(b))),
                None => {}
            }
        }
    }

    /// Alone in a slot, with enough left to be worth it and an engine that can go on from the slot's conversation.
    /// STRATA_PARALLEL_SOLO=0 keeps the request in its slot.
    fn may_go_solo(&self, proc: &Proc) -> bool {
        if self.r.embeddings.is_some() || self.solo_again >= SOLO_AGAIN_MAX || self.left() < SOLO_AGAIN_MIN_LEFT || self.at_eos() {
            return false;
        }
        let now = Instant::now();
        let mut st = self.core.lock();
        let quiet = st.queue.is_empty();
        let alone = st.run_of(proc.generation).is_some_and(|r| r.facts.slot_cache && r.slots.iter().filter(|s| !s.is_free(now)).count() == 1);
        drop(st);
        quiet && alone && std::env::var_os("STRATA_PARALLEL_SOLO").is_none_or(|v| v != "0")
    }

    // ------------------------------------------------------------------------------------------------ figures

    /// The slot's own end, over the figures of its admission.
    fn slot_done(&mut self, d: SlotDone) {
        let f = self.leg.get_or_insert_default();
        f.generated = d.produced;
        f.decode_ms = d.ms;
        f.finish = d.finish;
        f.drafts_accepted = d.drafts_accepted;
        f.drafts_offered = d.drafts_offered;
    }

    /// The request goes on in another leg, whose figures replace this one's: its tokens and time are kept to be added.
    fn leg_ends(&mut self) {
        if let Some(f) = self.leg.take() {
            self.reused.get_or_insert(f.reused);
            self.carry.decode_ms += f.decode_ms;
            self.carry.generated += f.generated;
            self.carry.prompt_ms.get_or_insert(f.prompt_ms);
            self.last = Some(f);
        }
    }

    /// The pass's totals: every leg's tokens and decode time, the prompt figures of the leg that read the prompt.
    fn figures(&mut self) -> Option<Figures> {
        let mut f = match self.leg.take() {
            Some(f) => f,
            // no leg since the last one that ended: its share is in the carry
            None => Figures { generated: 0, decode_ms: 0.0, ..self.last.take()? },
        };
        f.generated += self.carry.generated;
        f.decode_ms += self.carry.decode_ms;
        f.prompt_ms = f.prompt_ms.max(self.carry.prompt_ms.unwrap_or(0.0));
        f.reused = self.reused.unwrap_or(f.reused);
        Some(f)
    }
}

/// A stop sent, and the seconds the engine has to end the request.
struct Stop {
    at: Instant,
    allow: f64,
}
