//! Chat completions: the chunks of a reply, and the whole answer from them.
use crate::contract::Event;
use crate::error::{Error, Result};
use crate::json;
use crate::service::Out;
use crate::structured::Validator;
use crate::value::J;
use rustc_hash::{FxHashMap, FxHashSet};
use std::hash::{BuildHasher, RandomState};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// 32 random hex digits in the shape of a version 4 UUID. RandomState draws its keys from the system.
pub(crate) fn random_hex() -> String {
    let half = |n: u8| RandomState::new().hash_one((n, std::process::id())) as u128;
    let n = half(0) << 64 | half(1);
    format!("{:032x}", n & !(0xf << 76) & !(0x3 << 62) | 0x4 << 76 | 0x2 << 62)
}

/// Seconds since 1970.
pub(crate) fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// One reply's chunks. With a validator the content is held until it is checked, and only the reasoning streams.
pub struct Stream {
    id: String,
    created: u64,
    model: String,
    prompt_tokens: usize,
    calls: usize,
    /// The calls sent piece by piece: their index, and the ones whose whole ToolCall came.
    streamed: FxHashMap<String, usize>,
    finished: FxHashSet<String>,
    held: Option<Held>,
    /// A last chunk of its own has the usage (`stream_options.include_usage`).
    tell_usage: bool,
    usage: J,
}

struct Held {
    validator: Validator,
    content: String,
    /// The role chunk is out.
    started: bool,
    beat: Instant,
    due: bool,
}

impl Stream {
    pub fn new(model: &str, prompt_tokens: usize, validator: Option<Validator>, tell_usage: bool) -> Stream {
        Stream {
            id: format!("chatcmpl-{}", &random_hex()[..24]),
            created: now(),
            model: model.to_owned(),
            prompt_tokens,
            calls: 0,
            streamed: FxHashMap::default(),
            finished: FxHashSet::default(),
            held: validator.map(|validator| Held { validator, content: String::new(), started: false, beat: Instant::now(), due: false }),
            tell_usage,
            usage: J::Null,
        }
    }

    fn chunk(&self, delta: J, finish: J) -> J {
        self.of_choices(vec![J::obj([("index", J::Int(0)), ("delta", delta), ("finish_reason", finish)])])
    }

    fn of_choices(&self, choices: Vec<J>) -> J {
        let mut chunk = J::obj([
            ("id", J::from(self.id.as_str())),
            ("object", J::from("chat.completion.chunk")),
            ("created", J::from(self.created)),
            ("model", J::from(self.model.as_str())),
            ("choices", J::List(choices)),
        ]);
        if self.tell_usage {
            chunk.set("usage", self.usage.clone());
        }
        chunk
    }

    /// The finished reply's usage, whether its stream tells it or not (J::Null until then).
    pub fn usage(&self) -> &J {
        &self.usage
    }

    fn role(&self) -> J {
        self.chunk(J::obj([("role", J::from("assistant")), ("content", J::from(""))]), J::Null)
    }

    fn call(&self, call: J) -> J {
        self.chunk(J::obj([("tool_calls", J::List(vec![call]))]), J::Null)
    }

    /// The chunks before anything is generated.
    pub fn start(&mut self) -> Vec<J> {
        if self.held.is_some() { vec![] } else { vec![self.role()] }
    }

    /// The chunks of one step (none: a keep-alive is due only for Out::Ping, or when `keep_alive_due` says so).
    pub fn push(&mut self, out: &Out) -> Result<Vec<J>> {
        let ev = match out {
            Out::Ping => {
                if let Some(h) = &mut self.held {
                    (h.beat, h.due) = (Instant::now(), false);
                }
                return Ok(vec![]);
            }
            Out::Event(ev) => ev,
            Out::Done(_) => return self.finish(out),
        };
        let chunk = match ev {
            Event::Reasoning(t) | Event::Content(t) if t.is_empty() => return Ok(vec![]),
            Event::Reasoning(t) => {
                let chunk = self.chunk(J::obj([("reasoning_content", J::from(t.as_str()))]), J::Null);
                let mut chunks = vec![];
                if let Some(h) = &mut self.held {
                    (h.beat, h.due) = (Instant::now(), false);
                    if !std::mem::replace(&mut h.started, true) {
                        chunks.push(self.role());
                    }
                }
                chunks.push(chunk);
                return Ok(chunks);
            }
            Event::Content(t) => match &mut self.held {
                Some(h) => {
                    h.content.push_str(t);
                    J::Null
                }
                None => self.chunk(J::obj([("content", J::from(t.as_str()))]), J::Null),
            },
            Event::ToolStart { id, name } => {
                let index = self.calls;
                self.streamed.insert(id.clone(), index);
                self.calls += 1;
                self.call(whole_call(index, id, name, String::new()))
            }
            Event::ToolArgs { id, text } => {
                let Some(index) = self.streamed.get(id) else {
                    return Err(Error::invalid(format!("the reply's tool call {id} has arguments but no start")));
                };
                self.call(J::obj([("index", J::from(*index)), ("function", J::obj([("arguments", J::from(text.as_str()))]))]))
            }
            Event::ToolCall(c) if self.streamed.contains_key(&c.id) => {
                self.finished.insert(c.id.clone());
                return Ok(vec![]);
            }
            Event::ToolCall(c) => {
                self.calls += 1;
                self.call(whole_call(self.calls - 1, &c.id, &c.name, json::dumps(&c.arguments)))
            }
        };
        if let Some(h) = &mut self.held {
            h.due |= h.beat.elapsed() >= Duration::from_secs(1);
            return Ok(vec![]);
        }
        Ok(vec![chunk])
    }

    /// A held answer has sent nothing for a second, though no Out::Ping came: true once, then a second later again.
    pub fn keep_alive_due(&mut self) -> bool {
        let Some(h) = &mut self.held else { return false };
        let due = std::mem::take(&mut h.due);
        if due {
            h.beat = Instant::now();
        }
        due
    }

    fn finish(&mut self, out: &Out) -> Result<Vec<J>> {
        let Out::Done(d) = out else { return Ok(vec![]) };
        // a streamed call without its whole ToolCall is one the output ended inside: not "tool_calls"
        let whole = self.calls > 0 && self.streamed.keys().all(|id| self.finished.contains(id));
        let finish = match d.finish.as_str() {
            "stop" if whole => "tool_calls",
            "cancel" => "stop",
            f => f,
        };
        let mut end = vec![self.chunk(J::Map(vec![]), J::from(finish))];
        self.usage = J::obj([
            ("prompt_tokens", J::from(self.prompt_tokens)),
            ("completion_tokens", J::from(d.completion_tokens)),
            ("total_tokens", J::from(self.prompt_tokens + d.completion_tokens)),
            // the part of the prompt the conversation cache already held
            ("prompt_tokens_details", J::obj([("cached_tokens", J::from(d.reused))])),
        ]);
        if self.tell_usage {
            end.push(self.of_choices(vec![]));
        }
        if let Some(last) = end.last_mut().filter(|_| d.timings.truthy()) {
            last.set("timings", d.timings.clone()); // llama.cpp's field: the speed its clients show
        }
        let Some(h) = &self.held else { return Ok(end) };
        let content = h.validator.check(&h.content, finish)?;
        let mut chunks = if h.started { vec![] } else { vec![self.role()] };
        chunks.push(self.chunk(J::obj([("content", J::from(content))]), J::Null));
        chunks.append(&mut end);
        Ok(chunks)
    }
}

fn whole_call(index: usize, id: &str, name: &str, arguments: String) -> J {
    J::obj([
        ("index", J::from(index)),
        ("id", J::from(id)),
        ("type", J::from("function")),
        ("function", J::obj([("name", J::from(name)), ("arguments", J::from(arguments))])),
    ])
}

struct Call {
    id: J,
    name: String,
    arguments: String,
}

/// The non-streamed answer, from the chunks of a stream that tells its usage.
pub fn collect(chunks: &[J]) -> J {
    let text = |v: Option<&J>| v.and_then(J::str).unwrap_or("").to_owned();
    let finish = |c: &J| c.get("choices")?.list()?.first()?.get("finish_reason").filter(|f| !f.is_null()).cloned();
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut calls: Vec<(i128, Call)> = vec![];
    for c in chunks {
        let delta = c.get("choices").and_then(J::list).and_then(|l| l.first()).and_then(|c| c.get("delta"));
        let Some(delta) = delta else { continue };
        content.push_str(delta.get("content").and_then(J::str).unwrap_or(""));
        reasoning.push_str(delta.get("reasoning_content").and_then(J::str).unwrap_or(""));
        for tc in delta.get("tool_calls").and_then(J::list).unwrap_or(&[]) {
            // streamed calls arrive in pieces: merge them by index
            let index = if let Some(J::Int(i)) = tc.get("index") { *i } else { calls.len() as i128 };
            let at = calls.iter().position(|(i, _)| *i == index).unwrap_or_else(|| {
                calls.push((index, Call { id: J::Null, name: String::new(), arguments: String::new() }));
                calls.len() - 1
            });
            let cur = &mut calls[at].1;
            if let Some(id) = tc.get("id").filter(|id| id.truthy()) {
                cur.id = id.clone();
            }
            if let Some(f) = tc.get("function") {
                cur.name.push_str(&text(f.get("name")));
                cur.arguments.push_str(f.get("arguments").and_then(J::str).unwrap_or(""));
            }
        }
    }
    let last = chunks.last().expect("a reply has its role chunk and its last one");
    let of_last = |key: &str| last.get(key).cloned().unwrap_or_default();
    let finish = chunks.iter().rev().find_map(finish).unwrap_or_default();
    calls.sort_by_key(|(i, _)| *i);
    if finish.str() != Some("tool_calls") {
        calls.retain(|(_, c)| json::loads(&c.arguments).is_ok()); // a call the output ended inside
    }
    let mut msg = J::obj([("role", J::from("assistant")), ("content", if content.is_empty() { J::Null } else { J::from(content) })]);
    if !reasoning.is_empty() {
        msg.set("reasoning_content", J::from(reasoning));
    }
    if !calls.is_empty() {
        let one = |(_, c): (i128, Call)| {
            let function = J::obj([("name", J::from(c.name)), ("arguments", J::from(c.arguments))]);
            J::obj([("id", c.id), ("type", J::from("function")), ("function", function)])
        };
        msg.set("tool_calls", J::List(calls.into_iter().map(one).collect()));
    }
    let mut out = J::obj([
        ("id", of_last("id")),
        ("object", J::from("chat.completion")),
        ("created", of_last("created")),
        ("model", of_last("model")),
        ("choices", J::List(vec![J::obj([("index", J::Int(0)), ("message", msg), ("finish_reason", finish)])])),
        ("usage", of_last("usage")),
    ]);
    if let Some(t) = last.get("timings").filter(|t| t.truthy()) {
        out.set("timings", t.clone());
    }
    out
}
