//! JSON in and out: serde_json's, but numbers kept as they were sent, and written with Python's spacing and floats where a
//! model reads it: the chat templates were trained on json.dumps' text.
use crate::value::{J, py_float};
use rustc_hash::FxHashMap;
use serde::de::{DeserializeSeed, Deserializer, Error as _, MapAccess, SeqAccess, Visitor};
use serde::ser::{Serialize, SerializeMap, Serializer};
use serde_json::ser::{Formatter, PrettyFormatter};
use std::cell::Cell;
use std::fmt;
use std::io;

/// One takes 32 bytes and more, and a request body may hold a hundred million.
const VALUES_MAX: usize = 5_000_000;
/// How serde_json hands a number over as its text (its arbitrary_precision feature).
const NUMBER: &str = "$serde_json::private::Number";

pub fn loads(s: &str) -> Result<J, String> {
    read(s, false)
}

/// `loads`, but a repeated key is an error, not replaced by its last value.
pub fn loads_unique(s: &str) -> Result<J, String> {
    read(s, true)
}

fn read(s: &str, unique: bool) -> Result<J, String> {
    let mut d = serde_json::Deserializer::from_str(s);
    let v = Reader { unique, left: &Cell::new(VALUES_MAX) }.deserialize(&mut d).map_err(|e| e.to_string())?;
    d.end().map_err(|e| e.to_string())?;
    Ok(v)
}

#[derive(Clone, Copy)]
struct Reader<'a> {
    unique: bool,
    /// How many more values there may be.
    left: &'a Cell<usize>,
}

impl<'de> DeserializeSeed<'de> for Reader<'_> {
    type Value = J;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<J, D::Error> {
        self.left.set(self.left.get().checked_sub(1).ok_or_else(|| D::Error::custom("too many values"))?);
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Reader<'_> {
    type Value = J;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("JSON")
    }

    fn visit_unit<E>(self) -> Result<J, E> {
        Ok(J::Null)
    }

    fn visit_bool<E>(self, b: bool) -> Result<J, E> {
        Ok(J::Bool(b))
    }

    fn visit_i64<E>(self, n: i64) -> Result<J, E> {
        Ok(J::Int(n.into()))
    }

    fn visit_u64<E>(self, n: u64) -> Result<J, E> {
        Ok(J::Int(n.into()))
    }

    fn visit_f64<E: serde::de::Error>(self, f: f64) -> Result<J, E> {
        if f.is_finite() { Ok(J::Float(f)) } else { Err(E::custom("number out of range")) }
    }

    fn visit_str<E>(self, s: &str) -> Result<J, E> {
        Ok(J::from(s))
    }

    fn visit_string<E>(self, s: String) -> Result<J, E> {
        Ok(J::Str(s))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<J, A::Error> {
        let mut out = vec![];
        while let Some(v) = items.next_element_seed(self)? {
            out.push(v);
        }
        Ok(J::List(out))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut items: A) -> Result<J, A::Error> {
        let mut out: Vec<(String, J)> = vec![];
        let mut at: FxHashMap<String, usize> = FxHashMap::default();
        while let Some(k) = items.next_key::<String>()? {
            if k == NUMBER {
                return number(&items.next_value::<String>()?).map_err(A::Error::custom);
            }
            let v = items.next_value_seed(self)?;
            match at.get(&k) {
                Some(_) if self.unique => return Err(A::Error::custom(format!("duplicate JSON key: {k}"))),
                Some(i) => out[*i].1 = v,
                None => {
                    at.insert(k.clone(), out.len());
                    out.push((k, v));
                }
            }
        }
        Ok(J::Map(out))
    }
}

fn number(text: &str) -> Result<J, &'static str> {
    if text.bytes().all(|c| c == b'-' || c.is_ascii_digit()) {
        return text.parse().map(J::Int).map_err(|_| "a whole number wider than 128 bits");
    }
    let f: f64 = text.parse().map_err(|_| "a number that is none")?;
    if f.is_finite() { Ok(J::Float(f)) } else { Err("number out of range") }
}

impl Serialize for J {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            J::Null => s.serialize_unit(),
            J::Bool(b) => s.serialize_bool(*b),
            J::Int(n) => s.serialize_i128(*n),
            J::Float(f) => s.serialize_f64(*f),
            J::Str(t) => s.serialize_str(t),
            J::List(l) => l.serialize(s),
            J::Map(m) => {
                let mut out = s.serialize_map(Some(m.len()))?;
                m.iter().try_for_each(|(k, v)| out.serialize_entry(k, v))?;
                out.end()
            }
        }
    }
}

/// Python's floats, with these between items and after a key.
struct Python(&'static str, &'static str);

impl Formatter for Python {
    fn write_f64<W: ?Sized + io::Write>(&mut self, w: &mut W, f: f64) -> io::Result<()> {
        let mut text = String::new();
        py_float(f, &mut text);
        w.write_all(text.as_bytes())
    }
    fn begin_array_value<W: ?Sized + io::Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(self.0.as_bytes()) }
    }
    fn begin_object_key<W: ?Sized + io::Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(w, first)
    }
    fn begin_object_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(self.1.as_bytes())
    }
}

fn write(v: &(impl Serialize + ?Sized), how: impl Formatter) -> serde_json::Result<String> {
    let mut out = vec![];
    v.serialize(&mut serde_json::Serializer::with_formatter(&mut out, how))?;
    Ok(String::from_utf8(out).expect("serde_json writes UTF-8"))
}

const ALWAYS: &str = "the server's own values have only strings as keys";

/// As Python's json.dumps writes it: `{"a": [1, 2.0]}`.
pub fn dumps(v: &J) -> String {
    write(v, Python(", ", ": ")).expect(ALWAYS)
}

/// The same without the spaces.
pub fn compact(v: &J) -> String {
    write(v, Python(",", ":")).expect(ALWAYS)
}

/// Over several lines, for people.
pub fn pretty(v: &J) -> String {
    write(v, PrettyFormatter::new()).expect(ALWAYS)
}

/// A template's value as `dumps` writes it.
pub fn dumps_value(v: &minijinja::Value) -> serde_json::Result<String> {
    write(v, Python(", ", ": "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_come_back_as_they_were_sent() {
        for s in ["0", "-7", "18446744073709551616", "-170141183460469231731687303715884105728", "1.0", "0.1", "1e-05", "1e+16", "-0.0", "123456789012345.6"] {
            assert_eq!(dumps(&loads(s).unwrap()), s);
        }
        assert_eq!((loads("1").unwrap(), loads("1.0").unwrap(), loads("1E2").unwrap()), (J::Int(1), J::Float(1.0), J::Float(100.0)));
        for bad in ["NaN", "Infinity", "-Infinity", "1e999", "01", "1.", &"9".repeat(60)] {
            assert!(loads(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn text_and_objects() {
        let s = r#"{"b": "é\"\\\n\t\b\f\u0001\u007f😀/", "a": [], "c": {}, "d": [null, true, {"x": 1}]}"#;
        let same = s.replace("\\u007f", "\u{7f}");
        assert_eq!(dumps(&loads(s).unwrap()), same);
        assert_eq!(compact(&loads(r#"{"a": [1, 2.0], "b": {"c": null}}"#).unwrap()), r#"{"a":[1,2.0],"b":{"c":null}}"#);
        assert_eq!(pretty(&loads(r#"{"a": [1], "b": {}}"#).unwrap()), "{\n  \"a\": [\n    1\n  ],\n  \"b\": {}\n}");
        // a repeated key: its last value in its first place
        assert_eq!(dumps(&loads(r#"{"a": 1, "b": 2, "a": 3}"#).unwrap()), r#"{"a": 3, "b": 2}"#);
        assert!(loads_unique(r#"{"x": {"a": 1, "a": 1}}"#).unwrap_err().starts_with("duplicate JSON key: a"));
        for bad in ["", "{", "[1,]", "{} x", r#""\ud800""#, "\"a\nb\""] {
            assert!(loads(bad).is_err(), "{bad}");
        }
        assert!(loads(&"[".repeat(100_000)).unwrap_err().contains("recursion limit"));
        assert!(loads(&format!("[{}0]", "0,".repeat(VALUES_MAX))).unwrap_err().contains("too many values"));
    }
}
