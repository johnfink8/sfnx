//! A request's fields in the types their API gives them. A field of another type is refused by its name, never read as
//! something near it.
use crate::error::{Error, Result};
use crate::value::J;

/// The refusal of the field at `at`.
pub fn refuse(at: &str, message: impl Into<String>) -> Error {
    Error::Param { message: message.into(), param: Some(at.to_owned()), code: None }
}

/// The refusal of what the API has and this server does not.
pub fn unsupported(at: &str, message: impl Into<String>) -> Error {
    Error::Param { message: message.into(), param: Some(at.to_owned()), code: Some("unsupported_parameter".to_owned()) }
}

pub fn missing(at: &str) -> Error {
    Error::Param { message: format!("{at} is required"), param: Some(at.to_owned()), code: Some("missing_required_parameter".to_owned()) }
}

pub fn wrong(at: &str, want: &str, v: &J) -> Error {
    refuse(at, format!("{at} must be {want}, not {}", kind_of(v)))
}

/// A value's type in JSON's words.
pub fn kind_of(v: &J) -> &'static str {
    match v {
        J::Null => "null",
        J::Bool(_) => "a boolean",
        J::Int(_) | J::Float(_) => "a number",
        J::Str(_) => "a string",
        J::List(_) => "an array",
        J::Map(_) => "an object",
    }
}

/// The path of `key` in what is at `at` ("": the request itself).
pub fn under(at: &str, key: &str) -> String {
    if at.is_empty() { key.to_owned() } else { format!("{at}.{key}") }
}

/// A field that is there: null is as good as none.
pub fn given<'a>(v: &'a J, key: &str) -> Option<&'a J> {
    v.get(key).filter(|v| !v.is_null())
}

fn typed<'a, T>(v: &'a J, key: &str, at: &str, want: &str, read: impl Fn(&'a J) -> Option<T>) -> Result<Option<T>> {
    given(v, key).map(|x| read(x).ok_or_else(|| wrong(&under(at, key), want, x))).transpose()
}

pub fn text<'a>(v: &'a J, key: &str, at: &str) -> Result<Option<&'a str>> {
    typed(v, key, at, "a string", J::str)
}

/// A string that must be there and not be empty.
pub fn name<'a>(v: &'a J, key: &str, at: &str) -> Result<&'a str> {
    text(v, key, at)?.filter(|s| !s.is_empty()).ok_or_else(|| missing(&under(at, key)))
}

pub fn object<'a>(v: &'a J, key: &str, at: &str) -> Result<Option<&'a J>> {
    typed(v, key, at, "an object", |x| x.map().map(|_| x))
}

pub fn array<'a>(v: &'a J, key: &str, at: &str) -> Result<Option<&'a [J]>> {
    typed(v, key, at, "an array", J::list)
}

pub fn flag(v: &J, key: &str, at: &str) -> Result<Option<bool>> {
    typed(v, key, at, "true or false", |x| if let J::Bool(b) = x { Some(*b) } else { None })
}

pub fn whole(v: &J, key: &str, at: &str) -> Result<Option<i128>> {
    typed(v, key, at, "an integer", |x| if let J::Int(n) = x { Some(*n) } else { None })
}

pub fn number(v: &J, key: &str, at: &str) -> Result<Option<f64>> {
    typed(v, key, at, "a number", J::num)
}

/// An array's items, each an object, with their paths.
pub fn objects<'a>(items: &'a [J], at: &str) -> Result<Vec<(String, &'a J)>> {
    let one = |(i, x): (usize, &'a J)| {
        let at = format!("{at}[{i}]");
        if x.map().is_some() { Ok((at, x)) } else { Err(wrong(&at, "an object", x)) }
    };
    items.iter().enumerate().map(one).collect()
}
