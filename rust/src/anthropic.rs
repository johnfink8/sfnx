//! Anthropic's Messages API: the events of a reply, and the whole message from them.
use crate::contract::Event;
use crate::json;
use crate::openai::random_hex;
use crate::service::{Done, Out};
use crate::value::J;
use rustc_hash::FxHashSet;

#[derive(Clone, Copy, PartialEq)]
enum Block {
    Thinking,
    Text,
    ToolUse,
}

pub struct Stream {
    model: String,
    prompt_tokens: usize,
    index: i64,
    open: Option<Block>,
    used_tool: bool,
    /// The calls sent piece by piece, and the ones whose whole ToolCall came.
    streamed: FxHashSet<String>,
    finished: FxHashSet<String>,
}

impl Stream {
    pub fn new(model: &str, prompt_tokens: usize) -> Stream {
        Stream {
            model: model.to_owned(),
            prompt_tokens,
            index: -1,
            open: None,
            used_tool: false,
            streamed: FxHashSet::default(),
            finished: FxHashSet::default(),
        }
    }

    pub fn start(&mut self) -> Vec<J> {
        let message = J::obj([
            ("id", J::from(format!("msg_{}", &random_hex()[..24]))),
            ("type", J::from("message")),
            ("role", J::from("assistant")),
            ("model", J::from(self.model.as_str())),
            ("content", J::List(vec![])),
            ("stop_reason", J::Null),
            ("stop_sequence", J::Null),
            ("usage", J::obj([("input_tokens", J::from(self.prompt_tokens)), ("output_tokens", J::Int(0))])),
        ]);
        vec![J::obj([("type", J::from("message_start")), ("message", message)])]
    }

    fn close(&mut self, out: &mut Vec<J>) {
        if self.open.take().is_some() {
            out.push(J::obj([("type", J::from("content_block_stop")), ("index", J::from(self.index))]));
        }
    }

    fn open(&mut self, want: Block, block: J, out: &mut Vec<J>) {
        self.close(out);
        self.index += 1;
        self.open = Some(want);
        out.push(J::obj([("type", J::from("content_block_start")), ("index", J::from(self.index)), ("content_block", block)]));
    }

    fn delta(&self, kind: &str, key: &str, text: &str) -> J {
        let delta = J::obj([("type", J::from(kind)), (key, J::from(text))]);
        J::obj([("type", J::from("content_block_delta")), ("index", J::from(self.index)), ("delta", delta)])
    }

    /// Each event's name is its "type".
    pub fn push(&mut self, out: &Out) -> Vec<J> {
        let mut evs = vec![];
        let tool = |id: &str, name: &str| {
            J::obj([("type", J::from("tool_use")), ("id", J::from(id)), ("name", J::from(name)), ("input", J::Map(vec![]))])
        };
        match out {
            Out::Ping => {}
            Out::Done(d) => self.finish(d, &mut evs),
            Out::Event(Event::Reasoning(t) | Event::Content(t)) if t.is_empty() => {}
            Out::Event(Event::Reasoning(t)) => {
                if self.open != Some(Block::Thinking) {
                    let block = J::obj([("type", J::from("thinking")), ("thinking", J::from("")), ("signature", J::from(""))]);
                    self.open(Block::Thinking, block, &mut evs);
                }
                evs.push(self.delta("thinking_delta", "thinking", t));
            }
            Out::Event(Event::Content(t)) => {
                if self.open != Some(Block::Text) {
                    self.open(Block::Text, J::obj([("type", J::from("text")), ("text", J::from(""))]), &mut evs);
                }
                evs.push(self.delta("text_delta", "text", t));
            }
            Out::Event(Event::ToolStart { id, name }) => {
                self.streamed.insert(id.clone());
                self.used_tool = true;
                self.open(Block::ToolUse, tool(id, name), &mut evs);
            }
            Out::Event(Event::ToolArgs { text, .. }) => evs.push(self.delta("input_json_delta", "partial_json", text)),
            Out::Event(Event::ToolCall(c)) if self.streamed.contains(&c.id) => {
                self.finished.insert(c.id.clone());
            }
            Out::Event(Event::ToolCall(c)) => {
                self.used_tool = true;
                self.open(Block::ToolUse, tool(&c.id, &c.name), &mut evs);
                evs.push(self.delta("input_json_delta", "partial_json", &json::dumps(&c.arguments)));
            }
        }
        evs
    }

    fn finish(&mut self, d: &Done, out: &mut Vec<J>) {
        self.close(out);
        let stop = match d.finish.as_str() {
            _ if d.stop_sequence.is_some() => "stop_sequence",
            // a streamed call without its whole ToolCall is one the output ended inside
            "stop" if self.used_tool && self.streamed.is_subset(&self.finished) => "tool_use",
            "length" => "max_tokens",
            _ => "end_turn",
        };
        // The final counts (message_start could only say the whole prompt): what was read now stays for the next request,
        // a cache write; input_tokens keeps the last token, as 0 makes Claude Code count the prompt twice.
        let prompt = self.prompt_tokens as i128;
        let reused = (d.reused as i128).min(prompt - 1).max(0);
        let delta = J::obj([("stop_reason", J::from(stop)), ("stop_sequence", J::from(d.stop_sequence.clone()))]);
        let usage = J::obj([
            ("input_tokens", J::Int(1)),
            ("cache_creation_input_tokens", J::Int(prompt - reused - 1)),
            ("cache_read_input_tokens", J::Int(reused)),
            ("output_tokens", J::from(d.completion_tokens)),
        ]);
        out.push(J::obj([("type", J::from("message_delta")), ("delta", delta), ("usage", usage)]));
        out.push(J::obj([("type", J::from("message_stop"))]));
    }
}

/// A content block being put together: its text so far, and a call's input as JSON pieces.
struct Open {
    block: J,
    text: String,
    json: Option<String>,
}

pub fn collect(events: &[J]) -> J {
    let mut msg = J::Map(vec![]);
    let mut blocks: Vec<Open> = vec![];
    let text = |v: Option<&J>| v.and_then(J::str).unwrap_or("").to_owned();
    for e in events {
        match e.get("type").and_then(J::str).unwrap_or("") {
            "message_start" => msg = e.get("message").cloned().unwrap_or(J::Map(vec![])),
            "content_block_start" => {
                blocks.push(Open { block: e.get("content_block").cloned().unwrap_or(J::Map(vec![])), text: String::new(), json: None })
            }
            "content_block_delta" => {
                let (Some(d), Some(b)) = (e.get("delta"), blocks.last_mut()) else { continue };
                match d.get("type").and_then(J::str) {
                    Some("text_delta") => b.text.push_str(&text(d.get("text"))),
                    Some("thinking_delta") => b.text.push_str(&text(d.get("thinking"))),
                    // input_json_delta pieces: parsed when complete
                    _ => b.json.get_or_insert_default().push_str(d.get("partial_json").and_then(J::str).unwrap_or("")),
                }
            }
            "content_block_stop" => {
                let Some(b) = blocks.last_mut() else { continue };
                if let Some(s) = b.json.take() {
                    match json::loads(if s.is_empty() { "{}" } else { &s }) {
                        Ok(v) => b.block.set("input", v),
                        Err(_) => drop(blocks.pop()), // a call the output ended inside: it has no input to give
                    }
                }
            }
            "message_delta" => {
                for key in ["stop_reason", "stop_sequence"] {
                    msg.set(key, e.get("delta").and_then(|d| d.get(key)).cloned().unwrap_or_default());
                }
                let mut usage = msg.get("usage").cloned().unwrap_or(J::Map(vec![]));
                for (k, v) in e.get("usage").and_then(J::map).unwrap_or(&[]) {
                    usage.set(k, v.clone());
                }
                msg.set("usage", usage);
            }
            _ => {}
        }
    }
    let whole = |b: Open| {
        let mut block = b.block;
        match block.get("type").and_then(J::str) {
            Some("text") => block.set("text", J::from(b.text)),
            Some("thinking") => block.set("thinking", J::from(b.text)),
            _ => {}
        }
        block
    };
    msg.set("content", J::List(blocks.into_iter().map(whole).collect()));
    msg
}
