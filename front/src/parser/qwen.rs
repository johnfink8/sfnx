//! Qwen's format: `<think>..</think>`, then the answer, with calls as `<tool_call><function=NAME>..</function></tool_call>`.
use super::call::{CALL_END, CALL_START, CallEnd, FUNC_START, Loose, LooseOpen, Scan, name_of, parse_tool_call};
use super::{Base, Track, find, hold, resume, skip_space};
use crate::contract::{Event, Parser, ToolCall};
use crate::value::{J, jinja_trim};

const THINK_END: &str = "</think>";
/// The most characters of a `<tool_call>` inside the thinking that are held while waiting for its end.
const HELD_CALL_MAX: usize = 32768;

#[derive(Clone, Copy, PartialEq)]
enum State {
    Reasoning,
    /// A `<tool_call>` inside the thinking, held whole until it ends.
    HeldCall,
    Content,
    Call,
}

/// What was read of a `<tool_call>` in the answer while it waits for more.
#[derive(Default)]
struct Opener {
    outside_code: bool,
    after: usize,
    loose: LooseOpen,
    name_end: usize,
}

#[derive(Default)]
struct Held {
    end: CallEnd,
    think: usize,
    chars: usize,
    counted: usize,
}

pub struct Qwen {
    b: Base,
    state: State,
    /// The model's own `</think>` is followed by a line break, so one right after a quote that is not is a quoted tag.
    quoted_think_end: bool,
    /// Calls inside the thinking, each with its text, until what follows shows whether they were acts or quotes.
    pending: Vec<(String, Option<ToolCall>)>,
    rescued: u64,
    refused: u64,
    opener: Opener,
    held: Held,
    end: CallEnd,
    scan: Scan,
}

impl Qwen {
    pub fn new(thinking: bool, tools: &J, quoted_think_end: bool, declared_only: bool) -> Qwen {
        Qwen {
            b: Base::new(tools, declared_only),
            state: if thinking { State::Reasoning } else { State::Content },
            quoted_think_end,
            pending: vec![],
            rescued: 0,
            refused: 0,
            opener: Opener::default(),
            held: Held::default(),
            end: CallEnd::default(),
            scan: Scan::default(),
        }
    }

    /// Settles the waiting calls: events for real ones, or all of it back as reasoning.
    fn release(&mut self, deliver: bool, out: &mut Vec<Event>) {
        for (raw, call) in std::mem::take(&mut self.pending) {
            match call {
                Some(call) if deliver => {
                    self.rescued += 1;
                    out.push(Event::ToolCall(call));
                }
                call => {
                    self.refused += call.is_some() as u64;
                    self.b.say(raw, Event::Reasoning, out);
                }
            }
        }
    }

    /// Whether the `</think>` at `i` is a quoted one; None until the character after it is here.
    fn quoted(&self, i: usize) -> Option<bool> {
        let text = self.b.buf.text();
        let before = text[..i].chars().next_back().or(self.b.track.line.last);
        if !self.quoted_think_end || !matches!(before, Some('"' | '\'' | '`')) {
            return Some(false);
        }
        text[i + THINK_END.len()..].chars().next().map(|c| !matches!(c, '\r' | '\n'))
    }

    /// One step in the thinking; false: more text is needed.
    fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
        if let Some(last) = self.pending.last_mut() {
            // more calls or white space keep them waiting, `</think>` makes them acts, other text shows quotes
            let space = skip_space(self.b.buf.text(), 0);
            last.0 += &self.b.buf.take(space);
            let text = self.b.buf.text();
            if text.is_empty() {
                return false;
            }
            if text.starts_with(CALL_START) {
                self.hold_call();
            } else if text.starts_with(THINK_END) {
                self.release(true, out);
            } else if CALL_START.starts_with(text) || THINK_END.starts_with(text) {
                return false;
            } else {
                self.release(false, out);
            }
            return true;
        }
        let (text, tools) = (self.b.buf.text(), self.b.tools.any());
        let end = text.find(THINK_END);
        if let Some(call) = tools.then(|| text[..end.unwrap_or(text.len())].find(CALL_START)).flatten() {
            self.b.send(call, Event::Reasoning, out);
            if self.b.track.opener_ok() {
                self.hold_call();
            } else {
                self.b.send(CALL_START.len(), Event::Reasoning, out);
            }
            return true;
        }
        let Some(end) = end else {
            let keep = hold(text, if tools { &[THINK_END, CALL_START] } else { &[THINK_END] });
            self.b.send(text.len() - keep, Event::Reasoning, out);
            return false;
        };
        match self.quoted(end) {
            None => {
                self.b.send(end, Event::Reasoning, out);
                return false;
            }
            Some(true) => self.b.send(end + THINK_END.len(), Event::Reasoning, out),
            Some(false) => {
                self.b.send(end, Event::Reasoning, out);
                self.b.buf.skip(THINK_END.len());
                self.b.track = Track::default();
                self.answer();
            }
        }
        true
    }

    fn hold_call(&mut self) {
        self.state = State::HeldCall;
        self.held = Held::default();
    }

    fn answer(&mut self) {
        self.state = State::Content;
        self.b.lead = true;
        self.b.breaks = 0;
    }

    fn held_call(&mut self, out: &mut Vec<Event>) -> bool {
        let body = &self.b.buf.text()[CALL_START.len()..];
        let h = &mut self.held;
        let think = find(body, THINK_END, h.think);
        let end = h.end.look(body).filter(|end| think.is_none_or(|t| t >= *end));
        h.chars += body[h.counted..].chars().count();
        h.counted = body.len();
        if let Some(end) = end {
            let schema = self.b.tools.get(name_of(&body[..end]));
            let call = schema.and_then(|s| parse_tool_call(&body[..end], Some(s)).ok());
            let raw = self.b.buf.take(CALL_START.len() + end + CALL_END.len());
            if call.is_some() || !self.pending.is_empty() {
                self.pending.push((raw, call));
            } else {
                self.b.say(raw, Event::Reasoning, out);
            }
        } else if let Some(think) = think {
            // the thinking ended inside it: it never was a call
            self.release(false, out);
            self.b.send(CALL_START.len() + think, Event::Reasoning, out);
        } else if h.chars > HELD_CALL_MAX {
            // a tag in the prose that never closes
            self.release(false, out);
            self.b.send(self.b.buf.text().len(), Event::Reasoning, out);
        } else {
            h.think = resume(body, THINK_END, h.think);
            return false;
        }
        self.state = State::Reasoning;
        true
    }

    /// Holds the `<tool_call>` at `i` and the line breaks before it.
    fn wait(&mut self, i: usize, out: &mut Vec<Event>) -> bool {
        let sent = self.b.send_before(i, out);
        self.opener.after -= sent;
        self.opener.name_end = self.opener.name_end.saturating_sub(sent);
        self.opener.outside_code = true;
        false
    }

    /// The `<tool_call>` at `i` opens no call: it is the answer's text.
    fn prose(&mut self, i: usize, out: &mut Vec<Event>) -> bool {
        self.b.send(i + CALL_START.len(), Event::Content, out);
        self.b.breaks = 0;
        self.opener = Opener::default();
        true
    }

    fn content(&mut self, out: &mut Vec<Event>) -> bool {
        if self.b.drop_lead() {
            return false;
        }
        let text = self.b.buf.text();
        let Some(i) = find(text, CALL_START, self.b.breaks) else {
            // the line breaks before a partial tag are held with it: a call drops them
            self.b.send_before(text.len() - hold(text, &[CALL_START]), out);
            return false;
        };
        if !self.opener.outside_code {
            let mut track = self.b.track.clone();
            track.add(&text[..i]);
            if track.in_code() {
                return self.prose(i, out);
            }
        }
        let at = skip_space(text, self.opener.after.max(i + CALL_START.len()));
        self.opener.after = at;
        let after = &text[at..];
        let opens = after.starts_with(FUNC_START);
        if self.b.tools.any() && !opens {
            match self.opener.loose.look(after, &self.b.tools) {
                Loose::Wait => return self.wait(i, out),
                Loose::Call(name, len) => {
                    let from = self.b.buf.at + at;
                    self.b.buf.s.replace_range(from..from + len, &format!("{FUNC_START}{name}>"));
                    self.opener = Opener::default();
                    return true;
                }
                Loose::No => {}
            }
        }
        if !opens {
            if FUNC_START.starts_with(after) {
                return self.wait(i, out);
            }
            self.b.unread += after.starts_with('<') as u64;
            return self.prose(i, out);
        }
        if self.b.tools.any() || self.b.tools.declared_only {
            // a call counts only for a declared tool, and the name must be whole to tell
            let from = self.opener.name_end.max(at + FUNC_START.len());
            let Some(end) = memchr::memchr2(b'>', b'\n', &text.as_bytes()[from..]).map(|e| from + e) else {
                self.opener.name_end = text.len();
                return self.wait(i, out);
            };
            if text.as_bytes()[end] == b'>' && !self.b.tools.callable(jinja_trim(&text[at + FUNC_START.len()..end])) {
                return self.prose(i, out);
            }
        }
        self.b.send_to_call(i, CALL_START, out);
        self.opener = Opener::default();
        self.state = State::Call;
        self.end = CallEnd::default();
        self.scan = Scan::default();
        true
    }

    fn call(&mut self, out: &mut Vec<Event>) -> bool {
        let text = self.b.buf.text();
        let Some(end) = self.end.look(text) else {
            self.scan.read(text, &self.b.tools, out);
            return false;
        };
        let body = &text[..end];
        self.scan.read(body, &self.b.tools, out);
        self.scan.close(body, out);
        let call = parse_tool_call(body, self.b.tools.get(name_of(body)));
        let announced = self.scan.call.take();
        match call {
            Ok(call) => {
                let id = announced.map_or(call.id, |a| a.id);
                out.push(Event::ToolCall(ToolCall { id, ..call }));
                self.b.buf.skip(end + CALL_END.len());
            }
            Err(_) => {
                // announced, it stays a call without an end, as one the reply was cut in; else it is text
                self.b.unread += 1;
                let raw = self.b.buf.take(end + CALL_END.len());
                if announced.is_none() {
                    self.b.say(format!("{CALL_START}{raw}"), Event::Content, out);
                }
            }
        }
        self.answer();
        true
    }
}

impl Parser for Qwen {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        let mut out = vec![];
        self.b.buf.push(delta);
        while match self.state {
            State::Reasoning => self.reasoning(&mut out),
            State::HeldCall => self.held_call(&mut out),
            State::Content => self.content(&mut out),
            State::Call => self.call(&mut out),
        } {}
        out
    }

    /// What is held goes out: an unfinished call as text, unless it was announced; then its JSON stays open and no
    /// ToolCall follows. Calls waiting in the thinking are real only when the reply ended by itself: a cut one could
    /// have gone on to say they were quotes.
    fn finish(&mut self, reason: Option<&str>) -> Vec<Event> {
        let mut out = vec![];
        let natural = matches!(reason, None | Some("stop"));
        self.release(natural && self.state == State::Reasoning && self.b.buf.is_empty(), &mut out);
        if self.state == State::Call && self.scan.call.is_some() {
            self.scan.read(self.b.buf.text(), &self.b.tools, &mut out);
            // only its </tool_call> is missing: its arguments have all been sent, and the call itself carries none
            if let (true, Some(call)) = (self.scan.done(), self.scan.call.take()) {
                out.push(call.call(J::Map(vec![])));
            }
            self.b.buf.take_all();
            self.end = CallEnd::default();
            self.scan = Scan::default();
            return out;
        }
        if self.state == State::Reasoning && self.b.buf.text() == THINK_END {
            self.b.buf.take_all();
            self.state = State::Content;
        }
        if !self.b.buf.is_empty() {
            let text = self.b.buf.take_all();
            out.push(match self.state {
                State::Reasoning | State::HeldCall => Event::Reasoning(text),
                State::Content => Event::Content(text),
                State::Call => Event::Content(format!("{CALL_START}{text}")),
            });
        }
        out
    }

    fn thinking(&self) -> bool {
        matches!(self.state, State::Reasoning | State::HeldCall)
    }
    fn in_reasoning(&self) -> bool {
        self.state == State::Reasoning
    }
    fn in_content(&self) -> bool {
        self.state == State::Content
    }
    fn held(&self) -> &str {
        self.b.buf.text()
    }
    fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }
    fn in_code(&self) -> bool {
        self.b.track.in_code()
    }
    fn think_end(&self) -> &str {
        THINK_END
    }
    fn counts(&self) -> (u64, u64, u64) {
        (self.rescued, self.refused, self.b.unread)
    }
}
