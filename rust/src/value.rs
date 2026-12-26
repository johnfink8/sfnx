//! A request's JSON values, read from the Python objects, and Python's spelling of them.
use minijinja::value::{Value, ValueKind};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub enum J {
    Null,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    List(Vec<J>),
    Map(Vec<(String, J)>),
}

impl J {
    pub fn from_py(o: &Bound<'_, PyAny>) -> PyResult<J> {
        if o.is_none() {
            return Ok(J::Null);
        }
        if let Ok(s) = o.cast::<PyString>() {
            return Ok(J::Str(s.to_str()?.to_owned()));
        }
        if let Ok(d) = o.cast::<PyDict>() {
            let mut out = Vec::with_capacity(d.len());
            for (k, v) in d.iter() {
                let k = k.cast::<PyString>().map_err(|_| PyTypeError::new_err("an object's key is not a string"))?;
                out.push((k.to_str()?.to_owned(), J::from_py(&v)?));
            }
            return Ok(J::Map(out));
        }
        if let Ok(l) = o.cast::<PyList>() {
            return l.iter().map(|x| J::from_py(&x)).collect::<PyResult<_>>().map(J::List);
        }
        if let Ok(b) = o.cast::<PyBool>() {
            return Ok(J::Bool(b.is_true()));
        }
        if o.cast::<PyInt>().is_ok() {
            return o.extract::<i128>().map(J::Int).map_err(|_| PyValueError::new_err("an integer is wider than 128 bits"));
        }
        if let Ok(f) = o.cast::<PyFloat>() {
            return Ok(J::Float(f.value()));
        }
        Err(PyTypeError::new_err(format!("{} is not a JSON value", o.get_type().name()?)))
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

/// str.isspace(), which str.strip() uses: White_Space and the four separators U+001C..U+001F.
pub fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

/// repr(float), which json.dumps writes.
fn py_float(f: f64, out: &mut String) {
    if f.is_nan() {
        return out.push_str("NaN");
    }
    if f.is_infinite() {
        return out.push_str(if f > 0.0 { "Infinity" } else { "-Infinity" });
    }
    let sci = format!("{:e}", f.abs());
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

fn py_string(s: &str, out: &mut String) {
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
