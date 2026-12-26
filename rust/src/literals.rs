//! The control tags a message's text may quote (front/frontend.py, mark_think_literals): swapped for private-use
//! marks before the template runs, and back after it, with the spans they take in the prompt.
use crate::value::{J, py_space, py_strip};
use aho_corasick::{AhoCorasick, MatchKind};
use rustc_hash::FxHashMap;

const FIXED: [(&str, u32); 10] = [
    ("<think>", 0xF0E01),
    ("</think>", 0xF0E02),
    ("<|vision_start|>", 0xF0E03),
    ("<|image_pad|>", 0xF0E04),
    ("<|vision_end|>", 0xF0E05),
    ("<|video_pad|>", 0xF0E06),
    ("</tool_call>", 0xF0E07),
    ("<tool_call>", 0xF0E08),
    ("<tool_response>", 0xF0E09),
    ("</tool_response>", 0xF0E0A),
];
const TOOL_TAGS: std::ops::RangeInclusive<u32> = 0xF0E07..=0xF0E0A;
const CONTROL_MARK0: u32 = 0xF0E10;
const OPEN: &str = "<tool_response>";
const CLOSE: &str = "</tool_response>";

struct Set {
    find: AhoCorasick,
    marks: Vec<char>,
}

impl Set {
    fn new(tags: &[(String, char)]) -> Result<Set, String> {
        Ok(Set {
            find: AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(tags.iter().map(|t| &t.0)).map_err(|e| e.to_string())?,
            marks: tags.iter().map(|t| t.1).collect(),
        })
    }

    fn mark(&self, text: &str) -> Option<String> {
        let mut out = String::new();
        let mut pos = 0;
        for m in self.find.find_iter(text) {
            out.push_str(&text[pos..m.start()]);
            out.push(self.marks[m.pattern().as_usize()]);
            pos = m.end();
        }
        (pos > 0).then(|| {
            out.push_str(&text[pos..]);
            out
        })
    }

    fn marked(&self, text: &str) -> String {
        self.mark(text).unwrap_or_else(|| text.to_owned())
    }

    fn mark_deep(&self, v: &mut J) {
        match v {
            J::Str(s) => {
                if let Some(m) = self.mark(s) {
                    *s = m;
                }
            }
            J::List(l) => l.iter_mut().for_each(|x| self.mark_deep(x)),
            J::Map(m) => m.iter_mut().for_each(|(_, x)| self.mark_deep(x)),
            _ => {}
        }
    }
}

pub struct Literals {
    all: Set,
    own: Set, // what an assistant message's text is searched for: its raw call text stays as the model wrote it
    tags: FxHashMap<char, String>,
    tool_response_wrap: bool,
}

impl Literals {
    pub fn new(controls: &[String], tool_response_wrap: bool) -> Result<Literals, String> {
        let mut tags: Vec<(String, char)> = FIXED.iter().map(|(t, m)| (t.to_string(), char::from_u32(*m).unwrap())).collect();
        let extra = controls.iter().filter(|c| !FIXED.iter().any(|(t, _)| t == c));
        for (k, c) in extra.enumerate() {
            tags.push((c.clone(), char::from_u32(CONTROL_MARK0 + k as u32).ok_or("too many control tokens to mark")?));
        }
        // Python replaces tag by tag, longest first; one leftmost-longest pass is the same only when no two can overlap
        for (a, _) in &tags {
            for (b, _) in &tags {
                let inside = a != b && a.contains(b.as_str());
                let across = (1..a.len().min(b.len())).any(|n| a.as_bytes()[a.len() - n..] == b.as_bytes()[..n]);
                if inside || across {
                    return Err(format!("the control tags {a} and {b} can overlap"));
                }
            }
        }
        let own: Vec<_> = tags.iter().filter(|t| !TOOL_TAGS.contains(&(t.1 as u32))).cloned().collect();
        Ok(Literals { all: Set::new(&tags)?, own: Set::new(&own)?, tags: tags.into_iter().map(|(t, m)| (m, t)).collect(), tool_response_wrap })
    }

    fn has(&self, v: &J) -> bool {
        match v {
            J::Str(s) => self.all.find.is_match(s),
            J::List(l) => l.iter().any(|x| self.has(x)),
            J::Map(m) => m.iter().any(|(_, x)| self.has(x)),
            _ => false,
        }
    }

    /// Marks the messages and tools in place; false: none of them holds a tag, and nothing changed.
    pub fn mark(&self, messages: &mut [J], tools: &mut J) -> bool {
        if !messages.iter().any(|m| self.has(m)) && !self.has(tools) {
            return false;
        }
        for m in messages {
            let role = m.get("role").and_then(J::str).unwrap_or("").to_owned();
            let assistant = role == "assistant";
            let set = if assistant { &self.own } else { &self.all };
            let mut kept = None;
            if let Some(content) = m.get("content") {
                if role == "user" && self.tool_response_wrap {
                    kept = self.keep_wrap(content);
                }
                if let (true, J::Str(c)) = (assistant, content) {
                    if c.trim_start_matches(py_space).starts_with("<think>") && c.contains("</think>") {
                        let i = c.find("<think>").unwrap() + "<think>".len();
                        let j = c.find("</think>").unwrap();
                        kept = Some(J::Str(format!("{}{}</think>{}", &c[..i], set.marked(&c[i..j]), set.marked(&c[j + "</think>".len()..]))));
                    }
                }
            }
            let J::Map(fields) = m else { continue };
            for (k, v) in fields {
                if k == "content" && kept.is_some() {
                    *v = kept.take().unwrap();
                } else if k != "role" {
                    set.mark_deep(v);
                }
            }
        }
        self.all.mark_deep(tools);
        true
    }

    fn keep_wrap(&self, content: &J) -> Option<J> {
        let whole = |body: &str| body.len() >= OPEN.len() + CLOSE.len() && body.starts_with(OPEN) && body.ends_with(CLOSE);
        let wrap = |text: &str, first: bool, last: bool| {
            let i = if first { text.find(OPEN).unwrap() + OPEN.len() } else { 0 };
            let j = if last { text.rfind(CLOSE).unwrap() } else { text.len() };
            let mut out = String::new();
            if first {
                out += &self.all.marked(&text[..i - OPEN.len()]);
                out += OPEN;
            }
            out += &self.all.marked(&text[i..j]);
            if last {
                out += CLOSE;
                out += &self.all.marked(&text[j + CLOSE.len()..]);
            }
            out
        };
        match content {
            J::Str(s) => whole(py_strip(s)).then(|| J::Str(wrap(s, true, true))),
            J::List(parts) if !parts.is_empty() => {
                let texts: Vec<&str> = parts.iter().map(|p| p.get("text").and_then(J::str)).collect::<Option<_>>()?;
                let (n, joined) = (parts.len(), texts.concat());
                if !whole(py_strip(&joined))
                    || !texts[0].trim_start_matches(py_space).starts_with(OPEN)
                    || !texts[n - 1].trim_end_matches(py_space).ends_with(CLOSE)
                {
                    return None;
                }
                let mut out = parts.clone();
                for (k, p) in out.iter_mut().enumerate() {
                    if k > 0 && k < n - 1 {
                        self.all.mark_deep(p);
                    } else if let J::Map(fields) = p {
                        for (key, v) in fields {
                            if key == "text" {
                                *v = J::Str(wrap(texts[k], k == 0, k == n - 1));
                            }
                        }
                    }
                }
                Some(J::List(out))
            }
            _ => None,
        }
    }

    /// The prompt with the marks turned back into the tags' text, and the byte spans those take.
    pub fn restore(&self, prompt: &str) -> (String, Vec<(usize, usize)>) {
        let mut out = String::with_capacity(prompt.len() + 64);
        let (mut spans, mut pos) = (Vec::new(), 0);
        for at in memchr::memchr_iter(0xF3, prompt.as_bytes()) {
            let c = prompt[at..].chars().next().unwrap(); // 0xF3 only ever leads a character
            if let Some(tag) = self.tags.get(&c) {
                out.push_str(&prompt[pos..at]);
                spans.push((out.len(), out.len() + tag.len()));
                out.push_str(tag);
                pos = at + c.len_utf8();
            }
        }
        out.push_str(&prompt[pos..]);
        (out, spans)
    }
}
