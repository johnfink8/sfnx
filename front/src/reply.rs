//! The reply's text on its way to the parser: bytes into characters, and stop strings.
use crate::error::{Error, Result};
use crate::tokenizer::Tokenizer;
use crate::value::J;

/// Holds a character split across tokens until it is whole; invalid bytes become U+FFFD as Python's decoder makes them.
#[derive(Default)]
pub struct Detokenizer {
    held: Vec<u8>,
}

impl Detokenizer {
    /// An id outside the vocabulary has no text: it shows as U+FFFD, like bytes that are no character.
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.bytes(tok.bytes(id).unwrap_or(&[0xff]))
    }

    fn bytes(&mut self, bytes: &[u8]) -> String {
        self.held.extend_from_slice(bytes);
        let (mut out, mut at) = (String::new(), 0);
        loop {
            match std::str::from_utf8(&self.held[at..]) {
                Ok(s) => {
                    out.push_str(s);
                    at = self.held.len();
                    break;
                }
                Err(e) => {
                    let good = at + e.valid_up_to();
                    out.push_str(&String::from_utf8_lossy(&self.held[at..good]));
                    at = good;
                    let Some(bad) = e.error_len() else { break };
                    // half a surrogate pair is no character, but Python's decoder waits for its third byte
                    if let [0xed, 0xa0..=0xbf] = self.held[at..] {
                        break;
                    }
                    out.push('\u{fffd}');
                    at += bad;
                }
            }
        }
        self.held.drain(..at);
        out
    }

    /// The first bytes of a character are held.
    pub fn pending(&self) -> bool {
        !self.held.is_empty()
    }
}

/// OpenAI's limit on `stop`.
const STOP_MAX: usize = 4;

/// OpenAI's `stop` or Anthropic's `stop_sequences`, empty strings left out.
pub fn stop_strings(req: &J) -> Result<Vec<String>> {
    let given = |key: &str| req.get(key).filter(|v| !v.is_null());
    let strings = |v: &J| v.list()?.iter().map(|x| x.str().map(str::to_owned)).collect::<Option<Vec<_>>>();
    let stops = if let Some(stop) = given("stop") {
        let stops = match stop {
            J::Str(s) => Some(vec![s.clone()]),
            v => strings(v),
        };
        let stops = stops.ok_or_else(|| Error::invalid("stop must be a string or a list of strings"))?;
        if stops.len() > STOP_MAX {
            return Err(Error::Invalid(format!("stop takes at most {STOP_MAX} strings")));
        }
        stops
    } else if let Some(stop) = given("stop_sequences") {
        strings(stop).ok_or_else(|| Error::invalid("stop_sequences must be a list of strings"))?
    } else {
        vec![]
    };
    Ok(stops.into_iter().filter(|s| !s.is_empty()).collect())
}

/// Cuts the answer at the first stop string, holding back only a tail that may be the start of one.
pub struct StopMatcher {
    pub hit: Option<String>,
    stops: Vec<String>,
    held: String,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> StopMatcher {
        StopMatcher { hit: None, stops, held: String::new() }
    }

    /// The text that is safe to send now; after a match nothing more comes.
    pub fn push(&mut self, text: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        let mut buf = std::mem::take(&mut self.held) + text;
        // of two that start at the same place, the one the request names first
        let first = self.stops.iter().filter_map(|s| Some((buf.find(s.as_str())?, s))).min_by_key(|(i, _)| *i);
        if let Some((i, stop)) = first {
            self.hit = Some(stop.clone());
            buf.truncate(i);
            return buf;
        }
        let longest = self.stops.iter().map(String::len).max().unwrap_or(0);
        let from = buf.ceil_char_boundary(buf.len().saturating_sub(longest));
        let starts = |tail: &str| self.stops.iter().any(|s| s.starts_with(tail));
        if let Some((i, _)) = buf[from..].char_indices().find(|(i, _)| starts(&buf[from + i..])) {
            self.held = buf.split_off(from + i);
        }
        buf
    }

    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// Whether the text ends inside a Markdown fence or inline code span.
pub fn in_open_code(text: &str) -> bool {
    if text.matches("```").count() % 2 == 1 {
        return true;
    }
    let line = text.rsplit('\n').next().unwrap_or("").replace("```", "");
    line.matches('`').count() % 2 == 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_matcher_holds_back_only_a_possible_prefix() {
        let mut m = StopMatcher::new(vec!["</s>".into()]);
        assert_eq!(m.push("a <"), "a ");
        assert_eq!(m.push("b"), "<b");
        assert_eq!(m.push("c </"), "c ");
        assert_eq!(m.push("s> d"), "");
        assert_eq!(m.hit.as_deref(), Some("</s>"));
        assert_eq!(m.push("more"), "");
    }

    fn cut(stops: &[&str]) -> (String, Option<String>) {
        let mut m = StopMatcher::new(stops.iter().map(|s| s.to_string()).collect());
        let mut out: String = "alpha END beta STOP gamma".chars().map(|c| m.push(&c.to_string())).collect();
        out += &m.flush();
        (out, m.hit)
    }

    #[test]
    fn the_answer_is_cut_at_the_first_stop_string() {
        assert_eq!(cut(&["END"]), ("alpha ".into(), Some("END".into())));
        assert_eq!(cut(&["STOP", "beta", "zzz"]), ("alpha END ".into(), Some("beta".into())));
        assert_eq!(cut(&["ENDX", "gammaZ"]), ("alpha END beta STOP gamma".into(), None));
        assert_eq!(cut(&[]), ("alpha END beta STOP gamma".into(), None));
    }

    #[test]
    fn stop_fields() {
        let of = |s: &str| stop_strings(&crate::json::loads(s).unwrap()).map_err(|e| e.to_string());
        assert_eq!(of(r#"{"stop": "a"}"#), Ok(vec!["a".into()]));
        assert_eq!(of(r#"{"stop": ["a", ""], "stop_sequences": ["b"]}"#), Ok(vec!["a".into()]));
        assert_eq!(of(r#"{"stop": null, "stop_sequences": ["b"]}"#), Ok(vec!["b".into()]));
        for (bad, why) in [
            (r#"{"stop": ["a", "b", "c", "d", "e"]}"#, "stop takes at most 4 strings"),
            (r#"{"stop": 5}"#, "stop must be a string or a list of strings"),
            (r#"{"stop_sequences": "END"}"#, "stop_sequences must be a list of strings"),
            (r#"{"stop_sequences": [1]}"#, "stop_sequences must be a list of strings"),
        ] {
            assert_eq!(of(bad), Err(why.into()));
        }
    }

    #[test]
    fn open_code() {
        for open in ["detects `", "a `b` and `", "```\nx = 1\n"] {
            assert!(in_open_code(open), "{open}");
        }
        for closed in ["a `b` done.", "```\nx\n```\nok", "`a\nb"] {
            assert!(!in_open_code(closed), "{closed}");
        }
    }

    #[test]
    fn a_split_character_is_held() {
        let mut d = Detokenizer::default();
        assert_eq!(d.bytes(b"a\xf0\x9f"), "a");
        assert!(d.pending());
        assert_eq!(d.bytes(b"\x98\x80b"), "😀b");
        assert_eq!(d.bytes(b"\xe2\x82"), "");
        assert_eq!(d.bytes(b"x\xff"), "\u{fffd}x\u{fffd}");
        assert!(!d.pending());
        assert_eq!(d.bytes(b"\xed\xa0"), "");
        assert!(d.pending());
        assert_eq!(d.bytes(b"a"), "\u{fffd}\u{fffd}a");
    }
}
