//! The body of a Qwen call, `<function=NAME><parameter=P>VALUE</parameter>..</function>`: where it ends, what it says,
//! and its arguments as JSON while they are being written.
use super::{Announced, Tools, call_id, find, hold, resume, skip_space};
use crate::contract::{Event, ToolCall};
use crate::json::{dumps, loads};
use crate::value::{J, jinja_space, jinja_trim};

pub const CALL_START: &str = "<tool_call>";
pub const CALL_END: &str = "</tool_call>";
pub const FUNC_START: &str = "<function=";
const FUNC_END: &str = "</function>";
const PARAM_START: &str = "<parameter=";
const PARAM_END: &str = "</parameter>";

#[derive(PartialEq)]
enum Opens {
    Yes,
    /// `text` may still become the tag.
    Maybe,
    No,
}

fn opens(text: &str, tag: &str) -> Opens {
    if text.starts_with(tag) {
        Opens::Yes
    } else if tag.starts_with(text) {
        Opens::Maybe
    } else {
        Opens::No
    }
}

#[derive(PartialEq)]
enum Found {
    At(usize),
    /// A candidate whose follower has not arrived.
    Held(usize),
    No,
}

/// Looks for a parameter value's end in a growing text: the first `</parameter>` followed (after white space) by the next
/// `<parameter=` or `</function>`. The same text inside a value (a file that documents the call format) is the value's.
#[derive(Default)]
struct ParamEnd {
    from: usize,
    candidate: Option<(usize, usize)>,
    /// The first `</parameter>` of the text not sent yet.
    first: Option<usize>,
}

impl ParamEnd {
    fn at(from: usize) -> ParamEnd {
        ParamEnd { from, ..Default::default() }
    }

    fn look(&mut self, text: &str) -> Found {
        loop {
            if let Some((at, next)) = &mut self.candidate {
                *next = skip_space(text, *next);
                match (opens(&text[*next..], PARAM_START), opens(&text[*next..], FUNC_END)) {
                    (Opens::Yes, _) | (_, Opens::Yes) => return Found::At(*at),
                    (Opens::Maybe, _) | (_, Opens::Maybe) => return Found::Held(*at),
                    _ => {
                        self.from = *at + 1;
                        self.candidate = None;
                    }
                }
            }
            let Some(at) = find(text, PARAM_END, self.from) else {
                self.from = resume(text, PARAM_END, self.from);
                return Found::No;
            };
            self.first.get_or_insert(at);
            self.candidate = Some((at, at + PARAM_END.len()));
        }
    }
}

#[derive(Clone, Copy, Default)]
enum Part {
    #[default]
    Open,
    Name,
    Between,
    ParamName,
    Value,
    Closed,
    /// Not in the call format: the first `</tool_call>` ends it.
    Loose,
}

/// Looks for a call body's end in a growing text: the `</tool_call>` after the call's own `</function>`, found by walking
/// its parameters, so a value may hold either tag.
#[derive(Default)]
pub struct CallEnd {
    part: Part,
    at: usize,
    value: ParamEnd,
}

impl CallEnd {
    pub fn look(&mut self, text: &str) -> Option<usize> {
        loop {
            if let Part::Open | Part::Between | Part::Closed = self.part {
                self.at = skip_space(text, self.at);
            }
            let rest = &text[self.at..];
            self.part = match self.part {
                Part::Open => match opens(rest, FUNC_START) {
                    Opens::Yes => Part::Name,
                    Opens::Maybe => return None,
                    Opens::No => Part::Loose,
                },
                Part::Name | Part::ParamName => {
                    let Some(gt) = memchr::memchr(b'>', rest.as_bytes()) else {
                        self.at = text.len();
                        return None;
                    };
                    self.at += gt + 1;
                    self.value = ParamEnd::at(self.at);
                    if let Part::Name = self.part { Part::Between } else { Part::Value }
                }
                Part::Between => match (opens(rest, PARAM_START), opens(rest, FUNC_END)) {
                    (Opens::Yes, _) => Part::ParamName,
                    (_, Opens::Yes) => {
                        self.at += FUNC_END.len();
                        Part::Closed
                    }
                    (Opens::No, Opens::No) => Part::Loose,
                    _ => return None,
                },
                Part::Value => {
                    let Found::At(end) = self.value.look(text) else { return None };
                    self.at = end + PARAM_END.len();
                    Part::Between
                }
                Part::Closed => match opens(rest, CALL_END) {
                    Opens::Yes => return Some(self.at),
                    Opens::Maybe => return None,
                    Opens::No => Part::Loose,
                },
                Part::Loose => {
                    let end = find(text, CALL_END, self.at);
                    self.at = resume(text, CALL_END, self.at);
                    return end;
                }
            };
        }
    }
}

/// A string's JSON without its quotes.
fn escaped(s: &str) -> String {
    let json = dumps(&J::from(s));
    json[1..json.len() - 1].to_owned()
}

/// A value without the line break after its opening tag and the one before its closing tag.
fn trim_value(v: &str) -> &str {
    let v = v.strip_prefix('\n').unwrap_or(v);
    v.strip_suffix('\n').unwrap_or(v)
}

/// The JSON types a parameter may have. Its value is written without quotes, so the declared type decides what `123` is.
#[derive(Clone, Copy, Default)]
struct Kinds {
    string: bool,
    null: bool,
    boolean: bool,
    number: bool,
    array: bool,
    object: bool,
}

/// How many references and choices a declaration is followed through.
const KINDS_DEPTH: usize = 16;

impl Kinds {
    /// None: the schema does not say.
    fn of(tool: Option<&J>, param: &str) -> Option<Kinds> {
        let root = tool?.get("parameters")?;
        let mut kinds = Kinds::default();
        kinds.add(root.get("properties")?.get(param)?, root, KINDS_DEPTH).then_some(kinds)
    }

    fn only_text(self) -> bool {
        self.string && !(self.null || self.boolean || self.number || self.array || self.object)
    }

    /// Adds what `schema` allows; false: it does not say.
    fn add(&mut self, schema: &J, root: &J, depth: usize) -> bool {
        let Some(depth) = depth.checked_sub(1) else { return false };
        let all = |kinds: &mut Kinds, l: &[J], one: &dyn Fn(&mut Kinds, &J) -> bool| !l.is_empty() && l.iter().all(|x| one(kinds, x));
        match schema.get("type") {
            Some(J::Str(t)) => return self.name(t),
            Some(J::List(l)) => return all(self, l, &|k, t| t.str().is_some_and(|t| k.name(t))),
            _ => {}
        }
        if let Some(v) = schema.get("const") {
            return self.value(v);
        }
        if let Some(l) = schema.get("enum").and_then(J::list) {
            return all(self, l, &|k, v| k.value(v));
        }
        if let Some(l) = ["anyOf", "oneOf"].iter().find_map(|k| schema.get(k)?.list()) {
            return all(self, l, &|k, s| k.add(s, root, depth));
        }
        let target = schema.get("$ref").and_then(J::str).and_then(|r| r.strip_prefix("#/")).and_then(|path| {
            path.split('/').try_fold(root, |at, key| at.get(&key.replace("~1", "/").replace("~0", "~")))
        });
        target.is_some_and(|t| self.add(t, root, depth))
    }

    fn name(&mut self, kind: &str) -> bool {
        match kind {
            "string" => self.string = true,
            "null" => self.null = true,
            "boolean" => self.boolean = true,
            "number" | "integer" => self.number = true,
            "array" => self.array = true,
            "object" => self.object = true,
            _ => return false,
        }
        true
    }

    fn value(&mut self, v: &J) -> bool {
        self.name(match v {
            J::Null => "null",
            J::Bool(_) => "boolean",
            J::Int(_) | J::Float(_) => "number",
            J::Str(_) => "string",
            J::List(_) => "array",
            J::Map(_) => "object",
        })
    }

    /// A written value: text where the parameter takes text and the value is of none of its other types.
    fn read(kinds: Option<Kinds>, value: &str) -> J {
        let text = || J::from(value);
        match (loads(value), kinds) {
            (Err(_), _) => text(),
            (Ok(v), Some(k)) if k.string => {
                let mut is = Kinds::default();
                is.value(&v);
                let other = is.null && k.null || is.boolean && k.boolean || is.number && k.number || is.array && k.array || is.object && k.object;
                if other { v } else { text() }
            }
            (Ok(v), _) => v,
        }
    }
}

/// The name a body opens with, or "".
pub fn name_of(body: &str) -> &str {
    let open = jinja_trim(body).strip_prefix(FUNC_START).unwrap_or("");
    jinja_trim(open.split('>').next().unwrap_or(""))
}

/// One call's body (`<function=..>..</function>`) with its schema, if declared.
pub fn parse_tool_call(body: &str, schema: Option<&J>) -> Result<ToolCall, String> {
    let body = jinja_trim(body);
    let open = body.strip_prefix(FUNC_START).and_then(|b| b.split_once('>'));
    let Some((name, mut rest)) = open else {
        return Err(format!("malformed tool call: {}", body.chars().take(80).collect::<String>()));
    };
    let mut args = J::Map(vec![]);
    while let Some(at) = rest.find(PARAM_START) {
        let (param, after) = rest[at + PARAM_START.len()..].split_once('>').ok_or("substring not found")?;
        let value;
        (value, rest) = match ParamEnd::default().look(after) {
            Found::At(end) | Found::Held(end) => (&after[..end], &after[end + PARAM_END.len()..]),
            Found::No => (after, ""),
        };
        args.set(param, Kinds::read(Kinds::of(schema, param), trim_value(value)));
    }
    Ok(ToolCall { id: call_id(), name: jinja_trim(name).to_owned(), arguments: args })
}

#[derive(Default, PartialEq)]
enum In {
    #[default]
    Name,
    Between,
    Text,
    Raw,
    Done,
}

/// The streamed view of a call being written: its name, then its arguments' JSON, parameters that are only ever text as
/// they come and others once they are whole.
#[derive(Default)]
pub struct Scan {
    pub call: Option<Announced>,
    at: usize,
    part: In,
    /// How far a tag's `>` was looked for.
    gt: usize,
    more: bool,
    started: bool,
    value: ParamEnd,
    /// The open parameter's.
    kinds: Option<Kinds>,
}

impl Scan {
    pub fn done(&self) -> bool {
        self.part == In::Done
    }

    fn gt(&mut self, text: &str, from: usize) -> Option<usize> {
        self.gt = self.gt.max(from);
        let gt = memchr::memchr(b'>', text.get(self.gt..)?.as_bytes()).map(|i| self.gt + i);
        self.gt = gt.unwrap_or(text.len());
        gt
    }

    /// Reads on in the call's body, `text`.
    pub fn read(&mut self, text: &str, tools: &Tools, out: &mut Vec<Event>) {
        while self.at <= text.len() {
            if self.part == In::Name {
                let Some(open) = find(text, FUNC_START, 0).map(|a| a + FUNC_START.len()) else { return };
                let Some(gt) = self.gt(text, open) else { return };
                let call = Announced::new(text[open..gt].to_owned(), out);
                call.args("{".into(), out);
                self.call = Some(call);
                self.at = gt + 1;
                self.part = In::Between;
            }
            let Some(call) = self.call.take() else { return };
            let go = self.step(text, &call, tools, out);
            self.call = Some(call);
            if !go {
                return;
            }
        }
    }

    /// One tag or value; false: the rest has not arrived.
    fn step(&mut self, text: &str, call: &Announced, tools: &Tools, out: &mut Vec<Event>) -> bool {
        match self.part {
            In::Name | In::Done => return false,
            In::Between => {
                self.at = skip_space(text, self.at);
                if text[self.at..].starts_with(PARAM_START) {
                    let open = self.at + PARAM_START.len();
                    let Some(gt) = self.gt(text, open) else { return false };
                    let param = &text[open..gt];
                    self.kinds = Kinds::of(tools.get(&call.name), param);
                    let string = self.kinds.is_some_and(Kinds::only_text);
                    let comma = if self.more { "," } else { "" };
                    call.args(format!("{comma}\"{}\":", escaped(param)), out);
                    if string {
                        call.args("\"".into(), out);
                    }
                    self.more = true;
                    self.at = gt + 1;
                    self.started = false;
                    self.value = ParamEnd::at(self.at);
                    self.part = if string { In::Text } else { In::Raw };
                } else if text[self.at..].starts_with(FUNC_END) {
                    call.args("}".into(), out);
                    self.at += FUNC_END.len();
                    self.part = In::Done;
                } else {
                    return false;
                }
            }
            In::Text => {
                if !self.started {
                    match text.as_bytes().get(self.at) {
                        None => return false,
                        Some(b'\n') => self.at += 1,
                        _ => {}
                    }
                    self.started = true;
                }
                let end = match self.value.look(text) {
                    Found::At(end) => {
                        let value = &text[self.at.min(end)..end];
                        call.args(escaped(value.strip_suffix('\n').unwrap_or(value)) + "\"", out);
                        self.at = end + PARAM_END.len();
                        self.part = In::Between;
                        return true;
                    }
                    // from the first `</parameter>` on nothing goes out while one of them is undecided
                    Found::Held(at) => self.value.first.unwrap_or(at),
                    Found::No => {
                        self.value.first = None;
                        text.len() - hold(&text[self.at..], &[PARAM_END])
                    }
                };
                // a line break here may be the one before `</parameter>`
                let end = if end > self.at && text.as_bytes()[end - 1] == b'\n' { end - 1 } else { end };
                if end > self.at {
                    call.args(escaped(&text[self.at..end]), out);
                    self.at = end;
                }
                return false;
            }
            In::Raw => {
                let Found::At(end) = self.value.look(text) else { return false };
                let value = trim_value(&text[self.at..end]);
                call.args(dumps(&Kinds::read(self.kinds, value)), out);
                self.at = end + PARAM_END.len();
                self.part = In::Between;
            }
        }
        true
    }

    /// Closes the JSON of a call that ended without a clean `</function>`, so clients can still read it.
    pub fn close(&mut self, text: &str, out: &mut Vec<Event>) {
        let Some(call) = &self.call else { return };
        let tail = match self.part {
            In::Done => return,
            In::Text => "\"}".to_owned(),
            In::Raw => format!("\"{}\"}}", escaped(text.get(self.at..).unwrap_or("").trim_matches('\n'))),
            _ => "}".to_owned(),
        };
        call.args(tail, out);
        self.part = In::Done;
    }
}

pub enum Loose {
    /// The opener names this tool and ends at this byte.
    Call(String, usize),
    Wait,
    No,
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Word {
    #[default]
    Tag,
    First,
    /// `function` and white space.
    Function,
    /// `=`, `function=` or `function:`, then a name.
    Equals,
    Name,
    /// `function NAME`, which no complete opener matches but an unfinished one may look like.
    Spaced,
    SpacedEnd,
    End,
    Never,
}

/// Reads an opener that drifted by a token from `<function=NAME>`: `<=NAME>`, `<function:NAME>`, `<function =NAME>` or
/// `<NAME>`. It arrives in pieces, so what may still become one is told from what cannot.
#[derive(Default)]
pub struct LooseOpen {
    at: usize,
    word: Word,
    name: (usize, usize),
    function: bool,
    odd_space: bool,
    /// An unfinished opener has no line break in it, and no white space but spaces and tabs before its `=`.
    whole_only: bool,
}

impl LooseOpen {
    /// `text`: what follows `<tool_call>` and white space.
    pub fn look(&mut self, text: &str, tools: &Tools) -> Loose {
        for (i, c) in text[self.at..].char_indices() {
            let i = self.at + i;
            let named = c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-');
            let space = jinja_space(c);
            if c == '\n' {
                self.whole_only = true;
            }
            self.word = match (self.word, c) {
                (Word::Tag, '<') if i == 0 => Word::Tag,
                (Word::Tag, _) if i == 0 => Word::Never,
                (Word::Tag | Word::Equals | Word::Function, _) if space => {
                    self.odd_space |= self.word == Word::Function && !matches!(c, ' ' | '\t');
                    self.word
                }
                (Word::Tag, '=') => Word::Equals,
                (Word::Tag, _) if named => {
                    self.name.0 = i;
                    Word::First
                }
                (Word::Equals, _) if named => {
                    self.name.0 = i;
                    Word::Name
                }
                (Word::First | Word::Name | Word::Spaced, _) if named => self.word,
                (Word::First, _) if space || matches!(c, '=' | ':' | '>') => {
                    self.name.1 = i;
                    let function = &text[self.name.0..i] == "function";
                    self.function |= function;
                    match c {
                        '>' => return self.whole(text, i, tools),
                        '=' | ':' => if function { Word::Equals } else { Word::Never },
                        _ if function => {
                            self.odd_space = !matches!(c, ' ' | '\t');
                            Word::Function
                        }
                        _ => Word::End,
                    }
                }
                (Word::Function, '=' | ':') => {
                    self.whole_only |= self.odd_space;
                    Word::Equals
                }
                (Word::Function, _) if named => Word::Spaced,
                (Word::Name, _) if space => {
                    self.name.1 = i;
                    Word::End
                }
                (Word::Name, '>') => {
                    self.name.1 = i;
                    return self.whole(text, i, tools);
                }
                (Word::Function | Word::End, '>') => return self.whole(text, i, tools),
                (Word::End | Word::SpacedEnd, _) if space => self.word,
                (Word::Spaced, _) if space => Word::SpacedEnd,
                _ => Word::Never,
            };
            if self.word == Word::Never {
                return Loose::No;
            }
        }
        self.at = text.len();
        if text.is_empty() || self.whole_only {
            return Loose::No;
        }
        let start = match self.word {
            Word::Tag => "",
            Word::First => &text[self.name.0..],
            _ => &text[self.name.0..self.name.1.max(self.name.0)],
        };
        let marked = self.function || !matches!(self.word, Word::Tag | Word::First | Word::End) || start.starts_with("function");
        if marked || self.equals(text) || tools.starts_one(start) { Loose::Wait } else { Loose::No }
    }

    fn equals(&self, text: &str) -> bool {
        text[1..].trim_start_matches(jinja_space).starts_with('=')
    }

    fn whole(&self, text: &str, gt: usize, tools: &Tools) -> Loose {
        let name = &text[self.name.0..self.name.1];
        if tools.callable(name) { Loose::Call(name.to_owned(), gt + 1) } else { Loose::No }
    }
}
