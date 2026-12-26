//! A JSON value and Python's spelling of it.
use minijinja::value::{Value, ValueKind};
use std::sync::Arc;

#[derive(Clone, Debug, Default, PartialEq)]
pub enum J {
    #[default]
    Null,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    List(Vec<J>),
    Map(Vec<(String, J)>),
}

impl J {
    pub fn obj<const N: usize>(items: [(&str, J); N]) -> J {
        J::Map(items.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
    }

    /// Python's `d[key] = v`: in the key's place, else at the end. Panics on a value that is no map.
    pub fn set(&mut self, key: &str, v: J) {
        let J::Map(m) = self else { panic!("set {key:?} on a value that is not an object") };
        match m.iter_mut().find(|(k, _)| k == key) {
            Some(x) => x.1 = v,
            None => m.push((key.to_owned(), v)),
        }
    }

    /// `set` for each of many: a request may bring millions of keys. Panics on a value that is no map.
    pub fn update(&mut self, items: impl IntoIterator<Item = (String, J)>) {
        let J::Map(m) = self else { panic!("update on a value that is not an object") };
        let mut at: rustc_hash::FxHashMap<String, usize> = m.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect();
        for (k, v) in items {
            match at.get(&k) {
                Some(i) => m[*i].1 = v,
                None => {
                    at.insert(k.clone(), m.len());
                    m.push((k, v));
                }
            }
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, J::Null)
    }

    pub fn list(&self) -> Option<&[J]> {
        match self {
            J::List(l) => Some(l),
            _ => None,
        }
    }

    pub fn map(&self) -> Option<&[(String, J)]> {
        match self {
            J::Map(m) => Some(m),
            _ => None,
        }
    }

    /// A number, never a bool.
    pub fn num(&self) -> Option<f64> {
        match self {
            J::Int(i) => Some(*i as f64),
            J::Float(f) => Some(*f),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&J> {
        match self {
            J::Map(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Python's bool(x).
    pub fn truthy(&self) -> bool {
        match self {
            J::Null => false,
            J::Bool(b) => *b,
            J::Int(i) => *i != 0,
            J::Float(f) => *f != 0.0,
            J::Str(s) => !s.is_empty(),
            J::List(l) => !l.is_empty(),
            J::Map(m) => !m.is_empty(),
        }
    }

    pub fn into_value(self) -> Value {
        match self {
            J::Null => Value::from(()),
            J::Bool(b) => Value::from(b),
            J::Int(i) => i64::try_from(i).map(Value::from).unwrap_or_else(|_| Value::from(i)),
            J::Float(f) => Value::from(f),
            J::Str(s) => Value::from(Arc::<str>::from(s)),
            J::List(l) => Value::from(l.into_iter().map(J::into_value).collect::<Vec<_>>()),
            J::Map(m) => Value::from_pairs(m.into_iter().map(|(k, v)| (Value::from(k), v.into_value()))),
        }
    }
}

impl From<&str> for J {
    fn from(s: &str) -> J {
        J::Str(s.to_owned())
    }
}

impl From<String> for J {
    fn from(s: String) -> J {
        J::Str(s)
    }
}

impl From<bool> for J {
    fn from(b: bool) -> J {
        J::Bool(b)
    }
}

impl From<f64> for J {
    fn from(f: f64) -> J {
        J::Float(f)
    }
}

macro_rules! whole {
    ($($t:ty),*) => {$(impl From<$t> for J {
        fn from(n: $t) -> J {
            J::Int(n as i128)
        }
    })*};
}
whole!(i32, u16, u32, i64, u64, usize);

impl<T: Into<J>> From<Option<T>> for J {
    fn from(v: Option<T>) -> J {
        v.map_or(J::Null, Into::into)
    }
}

impl From<Vec<J>> for J {
    fn from(l: Vec<J>) -> J {
        J::List(l)
    }
}

/// str.isspace(), which str.strip() uses: White_Space and the four separators U+001C..U+001F.
pub fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

/// repr(float), which json.dumps writes.
pub fn py_float(f: f64, out: &mut String) {
    if f.is_nan() {
        return out.push_str("NaN");
    }
    if f.is_infinite() {
        return out.push_str(if f > 0.0 { "Infinity" } else { "-Infinity" });
    }
    let mut sci = format!("{:e}", f.abs());
    // halfway between two shortest spellings Python takes the even digit, as rounding to that many digits does
    let digits = sci.bytes().take_while(|c| *c != b'e').filter(u8::is_ascii_digit).count();
    let even = format!("{:.*e}", digits - 1, f.abs());
    if even.parse() == Ok(f.abs()) {
        sci = even;
    }
    let (mant, exp) = sci.split_once('e').expect("LowerExp writes an exponent");
    let exp: i32 = exp.parse().expect("LowerExp writes a decimal exponent");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    if f.is_sign_negative() {
        out.push('-');
    }
    if !(-4..16).contains(&exp) {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push_str(&format!("e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs()));
    } else if exp < 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-exp - 1) as usize));
        out.push_str(&digits);
    } else {
        let whole = exp as usize + 1;
        if digits.len() <= whole {
            out.push_str(&digits);
            out.extend(std::iter::repeat_n('0', whole - digits.len()));
            out.push_str(".0");
        } else {
            out.push_str(&digits[..whole]);
            out.push('.');
            out.push_str(&digits[whole..]);
        }
    }
}

pub fn py_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// repr(v), as error messages quote a request's value.
pub fn py_repr(v: &J) -> String {
    let mut out = String::new();
    repr(v, &mut out);
    out
}

fn repr(v: &J, out: &mut String) {
    match v {
        J::Null => out.push_str("None"),
        J::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
        J::Int(i) => out.push_str(&i.to_string()),
        J::Float(f) if f.is_nan() => out.push_str("nan"),
        J::Float(f) if f.is_infinite() => out.push_str(if *f > 0.0 { "inf" } else { "-inf" }),
        J::Float(f) => py_float(*f, out),
        J::Str(s) => {
            let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
            out.push(quote);
            for c in s.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => out.extend(['\\', c]),
                    c if printable(c) => out.push(c),
                    c if (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
                    c if (c as u32) < 0x10000 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push_str(&format!("\\U{:08x}", c as u32)),
                }
            }
            out.push(quote);
        }
        J::List(l) => {
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                out.push_str(if i > 0 { ", " } else { "" });
                repr(x, out);
            }
            out.push(']');
        }
        J::Map(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                out.push_str(if i > 0 { ", " } else { "" });
                repr(&J::from(k.as_str()), out);
                out.push_str(": ");
                repr(x, out);
            }
            out.push('}');
        }
    }
}

/// str.isprintable() for one character.
fn printable(c: char) -> bool {
    use unicode_properties::{GeneralCategoryGroup as G, UnicodeGeneralCategory};
    c == ' ' || !matches!(c.general_category_group(), G::Other | G::Separator)
}

/// json.dumps(v, ensure_ascii=False).
pub fn py_json(v: &Value, out: &mut String) -> Result<(), minijinja::Error> {
    let bad = |m: String| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, m);
    match v.kind() {
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number if v.is_integer() => out.push_str(&v.to_string()),
        ValueKind::Number => py_float(f64::try_from(v.clone())?, out),
        ValueKind::String => py_string(v.as_str().ok_or_else(|| bad("a string that is not text".into()))?, out),
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            for (i, x) in v.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(&x, out)?;
            }
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            for (i, k) in v.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_string(k.as_str().ok_or_else(|| bad("an object's key is not a string".into()))?, out);
                out.push_str(": ");
                py_json(&v.get_item(&k)?, out)?;
            }
            out.push('}');
        }
        k => return Err(bad(format!("Object of type {k} is not JSON serializable"))),
    }
    Ok(())
}
