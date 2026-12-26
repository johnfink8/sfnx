//! JSON as Python's json module reads and writes it: NaN and the infinities, whole numbers kept whole, a repeated key's
//! last value in its first place, ", " and ": " between items, characters outside ASCII as they are.
use crate::value::{J, py_float, py_string};
use rustc_hash::FxHashMap;

/// Deeper than any request; well inside a connection thread's stack.
const DEPTH_MAX: usize = 400;
/// One takes 32 bytes and more, and a request body may hold a hundred million.
const VALUES_MAX: usize = 5_000_000;

struct Reader<'a> {
    s: &'a str,
    b: &'a [u8],
    at: usize,
    values: usize,
}

/// json.loads, with its messages.
pub fn loads(s: &str) -> Result<J, String> {
    let mut r = Reader { s, b: s.as_bytes(), at: 0, values: 0 };
    r.space();
    let v = r.value(0)?;
    r.space();
    if r.at < r.b.len() {
        return Err(r.bad("Extra data", r.at));
    }
    Ok(v)
}

impl Reader<'_> {
    fn bad(&self, what: &str, at: usize) -> String {
        let before = &self.s[..self.s.floor_char_boundary(at)];
        let line = before.matches('\n').count() + 1;
        let col = before.rsplit('\n').next().unwrap_or("").chars().count() + 1;
        format!("{what}: line {line} column {col} (char {})", before.chars().count())
    }

    fn space(&mut self) {
        while matches!(self.b.get(self.at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn word(&mut self, w: &str) -> bool {
        let hit = self.b[self.at..].starts_with(w.as_bytes());
        if hit {
            self.at += w.len();
        }
        hit
    }

    fn value(&mut self, depth: usize) -> Result<J, String> {
        if depth > DEPTH_MAX {
            return Err(self.bad("Nested too deeply", self.at));
        }
        self.values += 1;
        if self.values > VALUES_MAX {
            return Err(self.bad("Too many values", self.at));
        }
        match self.b.get(self.at) {
            Some(b'"') => self.string().map(J::Str),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'n') if self.word("null") => Ok(J::Null),
            Some(b't') if self.word("true") => Ok(J::Bool(true)),
            Some(b'f') if self.word("false") => Ok(J::Bool(false)),
            Some(b'N') if self.word("NaN") => Ok(J::Float(f64::NAN)),
            Some(b'I') if self.word("Infinity") => Ok(J::Float(f64::INFINITY)),
            Some(b'-') if self.word("-Infinity") => Ok(J::Float(f64::NEG_INFINITY)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(self.bad("Expecting value", self.at)),
        }
    }

    fn digits(&self, mut at: usize) -> usize {
        while matches!(self.b.get(at), Some(b'0'..=b'9')) {
            at += 1;
        }
        at
    }

    fn number(&mut self) -> Result<J, String> {
        let start = self.at;
        let first = start + (self.b[start] == b'-') as usize;
        let mut end = if self.b.get(first) == Some(&b'0') { first + 1 } else { self.digits(first) };
        if end == first {
            return Err(self.bad("Expecting value", start));
        }
        let mut whole = true;
        if self.b.get(end) == Some(&b'.') && self.digits(end + 1) > end + 1 {
            end = self.digits(end + 1);
            whole = false;
        }
        if matches!(self.b.get(end), Some(b'e' | b'E')) {
            let sign = end + 1 + matches!(self.b.get(end + 1), Some(b'+' | b'-')) as usize;
            if self.digits(sign) > sign {
                end = self.digits(sign);
                whole = false;
            }
        }
        self.at = end;
        let text = &self.s[start..end];
        if whole {
            return text.parse().map(J::Int).map_err(|_| self.bad("A whole number wider than 128 bits", start));
        }
        Ok(J::Float(text.parse().expect("the number's grammar was checked")))
    }

    fn hex4(&self, at: usize) -> Result<u32, String> {
        let h = self.b.get(at..at + 4).filter(|h| h.iter().all(u8::is_ascii_hexdigit));
        h.map(|h| h.iter().fold(0, |n, c| n * 16 + (*c as char).to_digit(16).expect("checked above")))
            .ok_or_else(|| self.bad("Invalid \\uXXXX escape", at - 1))
    }

    fn string(&mut self) -> Result<String, String> {
        let open = self.at;
        self.at += 1;
        let mut out = String::new();
        loop {
            let from = self.at;
            while self.b.get(self.at).is_some_and(|c| *c != b'"' && *c != b'\\' && *c >= 0x20) {
                self.at += 1;
            }
            out.push_str(&self.s[from..self.at]);
            match self.b.get(self.at) {
                None => return Err(self.bad("Unterminated string starting at", open)),
                Some(b'"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    let esc = self.at;
                    let Some(c) = self.b.get(esc + 1) else { return Err(self.bad("Unterminated string starting at", open)) };
                    self.at += 2;
                    match c {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut n = self.hex4(self.at)?;
                            self.at += 4;
                            if (0xd800..0xdc00).contains(&n) && self.b[self.at..].starts_with(b"\\u") {
                                let low = self.hex4(self.at + 2)?;
                                if (0xdc00..0xe000).contains(&low) {
                                    self.at += 6;
                                    n = 0x10000 + ((n - 0xd800) << 10) + (low - 0xdc00);
                                }
                            }
                            // Python keeps half a surrogate pair and fails once the text is encoded
                            out.push(char::from_u32(n).ok_or_else(|| self.bad("Half a surrogate pair, which is no text", esc))?);
                        }
                        _ => return Err(self.bad("Invalid \\escape", esc)),
                    }
                }
                Some(_) => return Err(self.bad("Invalid control character at", self.at)),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<J, String> {
        self.at += 1;
        self.space();
        let mut out = vec![];
        if self.word("]") {
            return Ok(J::List(out));
        }
        loop {
            out.push(self.value(depth + 1)?);
            self.space();
            if self.word("]") {
                return Ok(J::List(out));
            }
            let comma = self.at;
            if !self.word(",") {
                return Err(self.bad("Expecting ',' delimiter", self.at));
            }
            self.space();
            if self.b.get(self.at) == Some(&b']') {
                return Err(self.bad("Illegal trailing comma before end of array", comma));
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<J, String> {
        self.at += 1;
        self.space();
        let mut out: Vec<(String, J)> = vec![];
        let mut seen: FxHashMap<String, usize> = FxHashMap::default();
        if self.word("}") {
            return Ok(J::Map(out));
        }
        loop {
            if self.b.get(self.at) != Some(&b'"') {
                return Err(self.bad("Expecting property name enclosed in double quotes", self.at));
            }
            let k = self.string()?;
            self.space();
            if !self.word(":") {
                return Err(self.bad("Expecting ':' delimiter", self.at));
            }
            self.space();
            let v = self.value(depth + 1)?;
            if out.len() == 16 {
                seen = out.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect();
            }
            let had = if out.len() < 16 { out.iter().position(|(x, _)| *x == k) } else { seen.get(&k).copied() };
            match had {
                Some(i) => out[i].1 = v,
                None => {
                    if out.len() >= 16 {
                        seen.insert(k.clone(), out.len());
                    }
                    out.push((k, v));
                }
            }
            self.space();
            if self.word("}") {
                return Ok(J::Map(out));
            }
            let comma = self.at;
            if !self.word(",") {
                return Err(self.bad("Expecting ',' delimiter", self.at));
            }
            self.space();
            if self.b.get(self.at) == Some(&b'}') {
                return Err(self.bad("Illegal trailing comma before end of object", comma));
            }
        }
    }
}

/// json.dumps(v, ensure_ascii=False).
pub fn dumps(v: &J) -> String {
    let mut out = String::new();
    write(v, None, 0, &mut out);
    out
}

/// json.dumps(v, ensure_ascii=False, indent=n).
pub fn dumps_indent(v: &J, n: usize) -> String {
    let mut out = String::new();
    write(v, Some(n), 0, &mut out);
    out
}

fn write(v: &J, indent: Option<usize>, level: usize, out: &mut String) {
    let line = |level: usize, out: &mut String| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * level));
        }
    };
    let comma = if indent.is_some() { "," } else { ", " };
    match v {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Int(i) => out.push_str(&i.to_string()),
        J::Float(f) => py_float(*f, out),
        J::Str(s) => py_string(s, out),
        J::List(l) if l.is_empty() => out.push_str("[]"),
        J::Map(m) if m.is_empty() => out.push_str("{}"),
        J::List(l) => {
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                line(level + 1, out);
                write(x, indent, level + 1, out);
            }
            line(level, out);
            out.push(']');
        }
        J::Map(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                line(level + 1, out);
                py_string(k, out);
                out.push_str(": ");
                write(x, indent, level + 1, out);
            }
            line(level, out);
            out.push('}');
        }
    }
}
