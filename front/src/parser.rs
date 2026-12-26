//! The reply's text into reasoning, content and tool calls: Qwen's format and Mistral's.
//! A tag split across pieces is held back until it is whole. Every search goes on from where the last piece left it, so
//! a piece costs its own length however long the text held before it is.
mod call;
mod mistral;
mod qwen;

use crate::contract::{Event, Parser, ToolCall};
use crate::value::{J, jinja_space};
use rustc_hash::FxHashMap;
use std::hash::{BuildHasher, RandomState};

pub use call::parse_tool_call;

pub fn qwen(thinking: bool, tools: &J, quoted_think_end: bool, declared_only: bool) -> Box<dyn Parser> {
    Box::new(qwen::Qwen::new(thinking, tools, quoted_think_end, declared_only))
}

pub fn mistral(thinking: bool, tools: &J, declared_only: bool) -> Box<dyn Parser> {
    Box::new(mistral::Mistral::new(thinking, tools, declared_only))
}

/// `call_` and 24 hex digits of a version 4 UUID.
fn call_id() -> String {
    let r = || RandomState::new().hash_one(0u8);
    let hex = format!("{:016x}{:016x}", r() & !0xf000 | 0x4000, r() & !(3 << 62) | 1 << 63);
    format!("call_{}", &hex[..24])
}

fn find(text: &str, tag: &str, from: usize) -> Option<usize> {
    text.get(from..)?.find(tag).map(|i| from + i)
}

/// Where the next search for `tag` starts when `text` did not hold it from `from` on.
fn resume(text: &str, tag: &str, from: usize) -> usize {
    text.floor_char_boundary((text.len() + 1).saturating_sub(tag.len())).max(from)
}

/// The first character at or after `from` that is no white space.
fn skip_space(text: &str, from: usize) -> usize {
    text.len() - text[from..].trim_start_matches(jinja_space).len()
}

/// Length of the longest end of `text` that is a proper start of one of `tags`.
fn hold(text: &str, tags: &[&str]) -> usize {
    let ends = |tag: &str| (1..tag.len()).rev().find(|n| text.as_bytes().ends_with(&tag.as_bytes()[..*n])).unwrap_or(0);
    tags.iter().map(|t| ends(t)).max().unwrap_or(0)
}

/// The text not yet settled, taken from the front.
#[derive(Default)]
struct Buf {
    s: String,
    at: usize,
}

impl Buf {
    fn text(&self) -> &str {
        &self.s[self.at..]
    }
    fn push(&mut self, delta: &str) {
        if self.at * 2 >= self.s.len() {
            self.s.drain(..self.at);
            self.at = 0;
        }
        self.s.push_str(delta);
    }
    fn is_empty(&self) -> bool {
        self.at == self.s.len()
    }
    fn skip(&mut self, n: usize) {
        self.at += n;
    }
    fn take(&mut self, n: usize) -> String {
        let out = self.text()[..n].to_owned();
        self.skip(n);
        out
    }
    fn take_all(&mut self) -> String {
        self.take(self.text().len())
    }
}

/// What decides code from the current line: its first three characters after white space, its backticks, its last one.
#[derive(Clone, Default)]
struct Line {
    head: usize,
    /// The backtick or tilde all of `head` is made of.
    mark: Option<char>,
    run: usize,
    /// Three marks in a row again, after the first three.
    again: bool,
    ticks: usize,
    last: Option<char>,
}

impl Line {
    fn add(&mut self, part: &str) {
        self.last = part.chars().next_back().or(self.last);
        self.ticks += part.bytes().filter(|b| *b == b'`').count();
        for c in part.chars() {
            if self.head > 0 && (self.mark.is_none() || self.again) {
                break;
            }
            if self.head == 0 {
                if !jinja_space(c) {
                    self.mark = Some(c).filter(|c| matches!(c, '`' | '~'));
                    self.head = 1;
                }
            } else if self.head < 3 {
                self.mark = self.mark.filter(|m| *m == c);
                self.head += 1;
            } else {
                self.run = if self.mark == Some(c) { self.run + 1 } else { 0 };
                self.again = self.run == 3;
            }
        }
    }
    /// The mark of a line that starts with three of it.
    fn fence(&self) -> Option<char> {
        self.mark.filter(|_| self.head == 3)
    }
}

/// The text that has gone out: its open code fence, the backticks of its paragraph, its current line.
#[derive(Clone, Default)]
struct Track {
    fence: Option<char>,
    ticks: usize,
    line: Line,
}

impl Track {
    fn add(&mut self, text: &str) {
        let mut parts = text.split('\n');
        self.line.add(parts.next().unwrap_or(""));
        for part in parts {
            let line = std::mem::take(&mut self.line);
            if self.fence.is_some() {
                if line.fence() == self.fence {
                    self.fence = None;
                }
            } else if line.fence().is_some() && !line.again {
                self.fence = line.fence();
            } else if line.head == 0 {
                self.ticks = 0;
            } else {
                self.ticks += line.ticks;
            }
            self.line.add(part);
        }
    }
    /// A `<tool_call>` here is at the start of a line, outside a fence and outside inline code.
    fn opener_ok(&self) -> bool {
        self.fence.is_none() && self.line.head == 0 && self.ticks % 2 == 0
    }
    fn in_code(&self) -> bool {
        self.fence.is_some() || (self.ticks + self.line.ticks) % 2 == 1
    }
}

/// The request's tools by name.
struct Tools {
    list: Vec<J>,
    by_name: FxHashMap<String, usize>,
    /// `namespace__tool`, the Responses API's spelling of `namespace.tool`.
    alias: Vec<String>,
    declared_only: bool,
}

impl Tools {
    fn new(tools: &J, declared_only: bool) -> Tools {
        let list = tools.list().unwrap_or(&[]).to_vec();
        let by_name: FxHashMap<String, usize> = list.iter().enumerate().filter_map(|(i, t)| Some((t.get("name")?.str()?.to_owned(), i))).collect();
        let alias = by_name.keys().filter(|k| k.contains('.')).map(|k| k.replacen('.', "__", 1)).collect();
        Tools { list, by_name, alias, declared_only }
    }
    fn any(&self) -> bool {
        !self.list.is_empty()
    }
    fn get(&self, name: &str) -> Option<&J> {
        self.by_name.get(name).map(|i| &self.list[*i])
    }
    /// Whether a call of `name` is one: a declared tool's; with none declared, any unless `declared_only`.
    fn callable(&self, name: &str) -> bool {
        if !self.any() {
            return !self.declared_only;
        }
        self.by_name.contains_key(name) || self.alias.iter().any(|a| a == name)
    }
    fn starts_one(&self, start: &str) -> bool {
        self.by_name.keys().chain(&self.alias).any(|k| k.starts_with(start))
    }
}

/// What both formats keep.
struct Base {
    buf: Buf,
    track: Track,
    tools: Tools,
    /// Line breaks right after the thinking or a call are dropped.
    lead: bool,
    /// The line breaks at the front of `buf` that wait for what follows: a call drops them.
    breaks: usize,
    unread: u64,
}

impl Base {
    fn new(tools: &J, declared_only: bool) -> Base {
        Base { buf: Buf::default(), track: Track::default(), tools: Tools::new(tools, declared_only), lead: false, breaks: 0, unread: 0 }
    }

    /// The first `n` bytes held go out as reasoning or content.
    fn send(&mut self, n: usize, kind: fn(String) -> Event, out: &mut Vec<Event>) {
        if n > 0 {
            let text = self.buf.take(n);
            self.track.add(&text);
            out.push(kind(text));
        }
    }

    fn say(&mut self, text: String, kind: fn(String) -> Event, out: &mut Vec<Event>) {
        if !text.is_empty() {
            self.track.add(&text);
            out.push(kind(text));
        }
    }

    /// Drops the line breaks the answer starts with; true while nothing else has come.
    fn drop_lead(&mut self) -> bool {
        if self.lead {
            self.buf.skip(self.buf.text().bytes().take_while(|b| *b == b'\n').count());
            self.lead = self.buf.is_empty();
        }
        self.lead
    }

    /// Sends the content before `end` but not the line breaks right before it; returns how much went out.
    fn send_before(&mut self, end: usize, out: &mut Vec<Event>) -> usize {
        let b = self.buf.text().as_bytes();
        let mut j = end;
        while j > self.breaks && b[j - 1] == b'\n' {
            j -= 1;
        }
        if j <= self.breaks {
            j = 0;
        }
        self.breaks = end - j;
        self.send(j, Event::Content, out);
        j
    }

    /// The text before a call at `i`, without its line breaks; nothing when it is all white space.
    fn send_to_call(&mut self, i: usize, tag: &str, out: &mut Vec<Event>) {
        let before = &self.buf.text()[..i];
        let kept = if before.trim_start_matches(jinja_space).is_empty() { 0 } else { before.trim_end_matches('\n').len() };
        self.send(kept, Event::Content, out);
        self.buf.skip(i - kept + tag.len());
        self.breaks = 0;
    }
}

/// A call announced before it is whole.
struct Announced {
    id: String,
    name: String,
}

impl Announced {
    fn new(name: String, out: &mut Vec<Event>) -> Announced {
        let id = call_id();
        out.push(Event::ToolStart { id: id.clone(), name: name.clone() });
        Announced { id, name }
    }
    fn args(&self, text: String, out: &mut Vec<Event>) {
        if !text.is_empty() {
            out.push(Event::ToolArgs { id: self.id.clone(), text });
        }
    }
    fn call(self, arguments: J) -> Event {
        Event::ToolCall(ToolCall { id: self.id, name: self.name, arguments })
    }
}

#[cfg(test)]
mod tests;
