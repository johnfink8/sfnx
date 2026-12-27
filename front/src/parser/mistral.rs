//! Mistral's format: the model opens its thinking itself, `[THINK]..[/THINK]`, answers, then writes its calls as
//! `[TOOL_CALLS]NAME[ARGS]{JSON}`, one after another. Each tag is one control token.
use super::{Announced, Base, Track, find, hold, skip_space};
use crate::contract::{Event, Parser, ToolCall};
use crate::json::loads;
use crate::value::{J, jinja_space, jinja_trim};

const THINK: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
pub const CALLS: &str = "[TOOL_CALLS]";
pub const ARGS: &str = "[ARGS]";
const CALL_ID: &str = "[CALL_ID]";
/// A longer name before `[ARGS]` is text that looked like a call.
const NAME_MAX: usize = 256;

#[derive(Clone, Copy, PartialEq)]
enum State {
    Reasoning,
    Content,
    Call,
}

#[derive(PartialEq)]
enum Object {
    /// Only white space so far.
    Blank,
    Open,
    /// The byte after its closing brace.
    Whole(usize),
    /// The text starts no object.
    None,
}

/// Looks for the end of the JSON object a growing text starts with.
#[derive(Default)]
struct ObjectEnd {
    at: usize,
    depth: usize,
    string: bool,
    escaped: bool,
}

impl ObjectEnd {
    fn look(&mut self, text: &str) -> Object {
        if self.depth == 0 {
            self.at = skip_space(text, self.at);
            match text.as_bytes().get(self.at) {
                None => return Object::Blank,
                Some(b'{') => {}
                Some(_) => return Object::None,
            }
        }
        for b in &text.as_bytes()[self.at..] {
            self.at += 1;
            if self.escaped {
                self.escaped = false;
                continue;
            }
            match b {
                b'\\' if self.string => self.escaped = true,
                b'"' => self.string = !self.string,
                b'{' | b'[' if !self.string => self.depth += 1,
                b'}' | b']' if !self.string => {
                    self.depth -= 1;
                    if self.depth == 0 {
                        return Object::Whole(self.at);
                    }
                }
                _ => {}
            }
        }
        Object::Open
    }
}

pub struct Mistral {
    b: Base,
    state: State,
    /// The model may still open its thinking; until then nothing goes out.
    opening: bool,
    /// The call being read, once `[ARGS]` is here.
    name: Option<String>,
    object: ObjectEnd,
    announced: Option<Announced>,
    /// How much of its arguments went out.
    sent: usize,
}

impl Mistral {
    pub fn new(thinking: bool, tools: &J, declared_only: bool) -> Mistral {
        Mistral {
            b: Base::new(tools, declared_only),
            state: State::Content,
            opening: thinking,
            name: None,
            object: ObjectEnd::default(),
            announced: None,
            sent: 0,
        }
    }

    fn call_over(&mut self) {
        self.state = State::Content;
        self.b.breaks = 0;
        self.name = None;
        self.object = ObjectEnd::default();
        self.announced = None;
        self.sent = 0;
    }

    fn not_call(&mut self, raw: String, out: &mut Vec<Event>) {
        self.b.unread += 1;
        self.call_over();
        self.b.say(raw, Event::Content, out);
    }

    /// False: more text is needed.
    fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
        let text = self.b.buf.text();
        let end = text.find(THINK_END);
        if let Some(call) = text[..end.unwrap_or(text.len())].find(CALLS) {
            // a call written before `[/THINK]` ends the thinking
            self.b.send(call, Event::Reasoning, out);
            self.state = State::Content;
        } else if let Some(end) = end {
            self.b.send(end, Event::Reasoning, out);
            self.b.buf.skip(THINK_END.len());
            self.b.track = Track::default();
            self.b.lead = true;
            self.state = State::Content;
        } else {
            self.b.send(text.len() - hold(text, &[THINK_END, CALLS]), Event::Reasoning, out);
            return false;
        }
        self.b.breaks = 0;
        true
    }

    fn content(&mut self, out: &mut Vec<Event>) -> bool {
        if self.b.drop_lead() {
            return false;
        }
        let text = self.b.buf.text();
        let Some(i) = find(text, CALLS, self.b.breaks) else {
            self.b.send_before(text.len() - hold(text, &[CALLS]), out);
            return false;
        };
        self.b.send_to_call(i, CALLS, out);
        self.state = State::Call;
        true
    }

    fn call(&mut self, out: &mut Vec<Event>) -> bool {
        let name = match &self.name {
            Some(name) => name.clone(),
            None => {
                let text = self.b.buf.text();
                let Some(args) = text.find(ARGS) else {
                    if text.contains('\n') || text.chars().count() > NAME_MAX + CALL_ID.len() + 64 {
                        let raw = format!("{CALLS}{}", self.b.buf.take_all());
                        self.not_call(raw, out);
                    }
                    return false;
                };
                let name = jinja_trim(text[..args].split(CALL_ID).next().unwrap_or("")).to_owned();
                if name.is_empty() || name.chars().count() > NAME_MAX || !self.b.tools.callable(&name) {
                    let raw = format!("{CALLS}{}", self.b.buf.take(args + ARGS.len()));
                    self.not_call(raw, out);
                    return true;
                }
                self.b.buf.skip(args + ARGS.len());
                self.name.insert(name).clone()
            }
        };
        let text = self.b.buf.text();
        let end = match self.object.look(text) {
            Object::Blank => return false,
            Object::None => {
                let raw = format!("{CALLS}{name}{ARGS}{}", self.b.buf.take_all());
                self.not_call(raw, out);
                return true;
            }
            Object::Open => None,
            Object::Whole(end) => Some(end),
        };
        let call = self.announced.get_or_insert_with(|| Announced::new(name.clone(), out));
        let upto = end.unwrap_or(text.len());
        if upto > self.sent {
            let piece = &text[self.sent..upto];
            call.args(if self.sent == 0 { piece.trim_start_matches(jinja_space) } else { piece }.to_owned(), out);
            self.sent = upto;
        }
        let Some(end) = end else { return false };
        let id = call.id.clone();
        match loads(&self.b.buf.take(end)) {
            Ok(arguments @ J::Map(_)) => {
                out.push(Event::ToolCall(ToolCall { id, name, arguments }));
                self.call_over();
                self.b.lead = true;
            }
            // its arguments went out as they came: it stays a call without an end
            _ => self.not_call(String::new(), out),
        }
        true
    }
}

impl Parser for Mistral {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        let mut out = vec![];
        self.b.buf.push(delta);
        if self.opening {
            if self.b.buf.text().starts_with(THINK) {
                self.b.buf.skip(THINK.len());
                self.state = State::Reasoning;
            } else if THINK.starts_with(self.b.buf.text()) {
                return out;
            }
            self.opening = false;
        }
        while match self.state {
            State::Reasoning => self.reasoning(&mut out),
            State::Content => self.content(&mut out),
            State::Call => self.call(&mut out),
        } {}
        out
    }

    /// What is held goes out as text; a call the reply ended inside stays unfinished when it was announced.
    fn finish(&mut self, _reason: Option<&str>) -> Vec<Event> {
        let mut out = vec![];
        if self.state == State::Call {
            if self.announced.is_none() {
                let args = self.name.take().map_or(String::new(), |n| n + ARGS);
                let raw = format!("{CALLS}{args}{}", self.b.buf.text());
                self.not_call(raw, &mut out);
            }
            self.b.buf.take_all();
            self.call_over();
            return out;
        }
        if !self.b.buf.is_empty() {
            self.opening = false;
            let text = self.b.buf.take_all();
            out.push(if self.state == State::Reasoning { Event::Reasoning(text) } else { Event::Content(text) });
        }
        out
    }

    fn thinking(&self) -> bool {
        self.in_reasoning()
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
        false
    }
    fn in_code(&self) -> bool {
        self.b.track.in_code()
    }
    fn think_end(&self) -> &str {
        THINK_END
    }
    fn counts(&self) -> (u64, u64, u64) {
        (0, 0, self.b.unread)
    }
}
