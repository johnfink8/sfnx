//! JSON answers: the format asked for in the prompt, and the answer checked before it is sent.
//! The engine has no grammar decoder: a failed generation is an error, never retried or returned as a success.
use crate::convert::LATE_NOTE;
use crate::error::{Error, Result};
use crate::json;
use crate::value::{J, py_float, py_string, py_strip};
use jsonschema::{Draft, Keyword, ValidationError};
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::{Map, Number, Value};
use std::cell::{Cell, RefCell};
use std::sync::{Arc, Mutex, PoisonError};

/// Checks answers against a schema, or (None) that they are one JSON object.
#[derive(Clone)]
pub struct Validator(Option<Arc<Compiled>>);

struct Compiled {
    /// None once dropped.
    schema: Option<jsonschema::Validator>,
    /// The most keywords and references one value's check goes through, one inside the other.
    chain: usize,
    /// Set by a reference that cannot be followed.
    lost: Lost,
    /// The patterns as the checker has them and as they were given, the longest first.
    patterns: Vec<(String, String)>,
}

type Lost = Arc<Mutex<Option<String>>>;

/// How deep a check may go, and how many subschemas a schema with references may
/// have: both bound the stack `deep` needs, and the first the time, which grows with its square.
const CHAIN_MAX: usize = 10_000;
const NODES_MAX: usize = 10_000;
/// How many subschemas the checker may build of a schema: some it builds anew at every reference.
const GROWTH_MAX: usize = 100_000;
const TOO_LARGE: &str = "the schema grows too large with everything it refers to in place";
const STACK: usize = 512 << 20;

/// The messages with the format's requirement as a late note, and what checks the answer.
pub fn prepare_format(format: Option<&J>, messages: Vec<J>, with_tools: bool) -> Result<(Vec<J>, Option<Validator>)> {
    let Some(format) = format.filter(|f| !f.is_null()) else { return Ok((messages, None)) };
    if format.map().is_none() {
        return Err(Error::invalid("response_format must be an object"));
    }
    let object = J::obj([("type", J::from("object"))]);
    let (schema, validator) = match format.get("type").and_then(J::str) {
        Some("text") => return Ok((messages, None)),
        Some("json_object") => (&object, Validator(None)),
        Some("json_schema") => {
            let spec = format.get("json_schema");
            let Some(schema) = spec.and_then(|s| s.get("schema")).filter(|s| s.map().is_some()) else {
                return Err(Error::invalid("response_format.json_schema needs a schema object"));
            };
            let of = |key: &str| spec.and_then(|s| s.get(key));
            if of("name").and_then(J::str).is_none_or(str::is_empty) {
                return Err(Error::invalid("response_format.json_schema needs a name"));
            }
            if of("strict").is_some_and(|s| !matches!(s, J::Bool(_))) {
                return Err(Error::invalid("response_format.json_schema.strict must be boolean"));
            }
            if !deep(|| only_objects(schema, schema, &mut vec![], &mut 0))?? {
                return Err(Error::invalid(
                    "response_format schema must accept only JSON objects at its root (type object, or anyOf/oneOf of object schemas)",
                ));
            }
            local_refs(schema)?;
            (schema, compile(schema)?)
        }
        _ => return Err(Error::invalid("response_format.type must be text, json_object or json_schema")),
    };
    let lead = if with_tools { "If you answer instead of calling a tool, your answer must be" } else { "Return" };
    let mut directive = format!(
        "OUTPUT FORMAT REQUIREMENT: {lead} exactly one raw JSON object matching the JSON Schema below. \
         No Markdown, headings, ``` code fences, commentary, or text outside the JSON. \
         Use every required field, correct types, and only allowed fields. \
         Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n"
    );
    compact(schema, &mut directive).map_err(Error::Invalid)?;
    // In the system message, ~30k tokens back, the model ignored it and fenced its JSON. A message of its own, not part
    // of the user's: the next turn's history has that user message without it, and must match this prompt.
    let mut messages = messages;
    messages.push(J::obj([("role", J::from("user")), ("content", J::from(directive)), (LATE_NOTE, J::Bool(true))]));
    Ok((messages, Some(validator)))
}

impl Validator {
    /// A strict tool's own schema.
    pub fn of_schema(schema: &J) -> Result<Validator> {
        let spec = J::obj([("name", J::from("arguments")), ("schema", schema.clone())]);
        let format = J::obj([("type", J::from("json_schema")), ("json_schema", spec)]);
        let (_, validator) = prepare_format(Some(&format), vec![], false)?;
        Ok(validator.expect("a json_schema format has a validator"))
    }

    /// The answer's JSON in its canonical spelling; Error::Structured when it is not what was asked for.
    pub fn check(&self, text: &str, finish: &str) -> Result<String> {
        let fail = |m: String| Err(Error::Structured(m));
        if finish != "stop" {
            return fail(format!("structured output was incomplete (finish_reason={finish}); increase the output budget"));
        }
        let mut canonical = String::new();
        let value = match strict_loads(extract_json(text)).and_then(|v| compact(&v, &mut canonical).map(|()| v)) {
            Ok(v) => v,
            Err(e) => return fail(format!("model did not return valid JSON: {e}")),
        };
        let wrong = match &self.0 {
            None if value.map().is_some() => None,
            None => Some(("/".to_owned(), "the answer is not a JSON object".to_owned())),
            Some(c) => match c.first_error(&value) {
                Ok(w) => w,
                Err(e) => return fail(format!("could not validate structured output: {e}")),
            },
        };
        match wrong {
            Some((path, message)) => fail(format!("model output failed the JSON Schema at {path}: {message}")),
            None => Ok(canonical),
        }
    }
}

/// The checker's parts hold one another as deep as the references go, and are freed the same way.
impl Drop for Compiled {
    fn drop(&mut self) {
        let schema = self.schema.take();
        let _ = deep(|| drop(schema)); // without a thread for it, it is freed here
    }
}

impl Compiled {
    /// Where the value breaks the schema, and how; Err when that could not be told.
    fn first_error(&self, value: &J) -> std::result::Result<Option<(String, String)>, String> {
        if depth(value) * self.chain > CHAIN_MAX {
            return Err("maximum recursion depth exceeded".into());
        }
        let value = plain(value);
        let lost = || self.lost.lock().unwrap_or_else(PoisonError::into_inner).take();
        let first = deep(|| {
            self.schema.as_ref().expect("there until dropped").iter_errors(&value).next().map(|e| {
                let path: Vec<String> = e.instance_path().iter().map(|s| s.to_string()).collect();
                (format!("/{}", path.join("/")), given(e.to_string(), &self.patterns))
            })
        });
        match (lost(), first) {
            (Some(e), _) => Err(e),
            (None, first) => first.map_err(|e| e.to_string()),
        }
    }
}

/// The checker's sentence with the patterns as the client wrote them.
fn given(mut message: String, patterns: &[(String, String)]) -> String {
    for (ours, theirs) in patterns {
        if !message.contains(PLAIN) {
            break;
        }
        message = message.replace(ours, theirs).replace(&Value::from(ours.as_str()).to_string(), &Value::from(theirs.as_str()).to_string());
    }
    message
}

/// Runs on a stack of its own: a schema's and an answer's nesting is the client's and the model's to choose.
fn deep<T: Send>(f: impl FnOnce() -> T + Send) -> Result<T> {
    std::thread::scope(|s| match std::thread::Builder::new().stack_size(STACK).spawn_scoped(s, f) {
        Ok(t) => t.join().map_err(|_| Error::invalid("the JSON Schema checker failed")),
        Err(e) => Err(Error::invalid(format!("the JSON Schema checker could not start: {e}"))),
    })
}

fn depth(v: &J) -> usize {
    1 + match v {
        J::List(l) => l.iter().map(depth).max().unwrap_or(0),
        J::Map(m) => m.iter().map(|(_, v)| depth(v)).max().unwrap_or(0),
        _ => 0,
    }
}

/// True when every value `node` accepts is a JSON object, so "return one JSON object" stays true: `type: object`, an
/// anyOf/oneOf whose branches all qualify, an allOf with a qualifying member, or a local `$ref` to one of these.
/// Anything that can also be another kind of value (`type: ["object", "null"]` included) is not, and a `$ref` cycle
/// never qualifies.
fn only_objects<'a>(node: &'a J, root: &'a J, refs: &mut Vec<&'a str>, steps: &mut usize) -> Result<bool> {
    *steps += 1;
    if *steps > GROWTH_MAX {
        return Err(Error::invalid(format!("invalid response_format schema: {TOO_LARGE}")));
    }
    if node.map().is_none() {
        return Ok(false);
    }
    if node.get("type").and_then(J::str) == Some("object") {
        return Ok(true);
    }
    if let Some(r) = node.get("$ref").and_then(J::str).filter(|r| r.starts_with('#') && !refs.contains(r)) {
        if refs.len() > CHAIN_MAX {
            return Err(Error::invalid("invalid response_format schema: too many references in a row"));
        }
        let mut target = root;
        for part in r[1..].split('/').skip(1) {
            match target.get(&part.replace("~1", "/").replace("~0", "~")) {
                Some(t) => target = t,
                None => return Ok(false),
            }
        }
        refs.push(r);
        let ok = only_objects(target, root, refs, steps);
        refs.pop();
        return ok;
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(l) = node.get(key).and_then(J::list).filter(|l| !l.is_empty()) {
            let mut all = true;
            for b in l {
                all = all && only_objects(b, root, refs, steps)?;
            }
            if all {
                return Ok(true);
            }
        }
    }
    for b in node.get("allOf").and_then(J::list).unwrap_or(&[]) {
        if only_objects(b, root, refs, steps)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn local_refs(node: &J) -> Result<()> {
    match node {
        J::Map(m) => m.iter().try_for_each(|(k, v)| {
            if matches!(k.as_str(), "$ref" | "$dynamicRef") && v.str().is_some_and(|r| !r.starts_with('#')) {
                return Err(Error::invalid("response_format supports only local schema references (#...)"));
            }
            local_refs(v)
        }),
        J::List(l) => l.iter().try_for_each(local_refs),
        _ => Ok(()),
    }
}

/// json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
fn compact(v: &J, out: &mut String) -> std::result::Result<(), String> {
    match v {
        J::Float(f) if !f.is_finite() => {
            let name = if f.is_nan() { "nan" } else if *f > 0.0 { "inf" } else { "-inf" };
            return Err(format!("Out of range float values are not JSON compliant: {name}"));
        }
        J::List(l) => {
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                compact(x, out)?;
            }
            out.push(']');
        }
        J::Map(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                py_string(k, out);
                out.push(':');
                compact(x, out)?;
            }
            out.push('}');
        }
        _ => out.push_str(&json::dumps(v)),
    }
    Ok(())
}

/// The first JSON object in the answer: out of a code fence, or the prose around it.
fn extract_json(text: &str) -> &str {
    let mut s = py_strip(text);
    if s.starts_with("```")
        && let Some(first) = s.find('\n')
        && let Some(end) = s[first + 1..].find("```")
    {
        s = py_strip(&s[first + 1..first + 1 + end]);
    }
    let Some(start) = s.find('{') else { return s };
    let (mut depth, mut in_str, mut esc) = (0usize, false, false);
    for (i, b) in s.bytes().enumerate().skip(start) {
        match b {
            _ if esc => esc = false,
            b'\\' if in_str => esc = true,
            b'"' => in_str = !in_str,
            b'{' if !in_str => depth += 1,
            b'}' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    return &s[start..=i];
                }
            }
            _ => {}
        }
    }
    &s[start..]
}

/// json::loads, but a repeated key and the constants JSON does not have are errors.
fn strict_loads(s: &str) -> std::result::Result<J, String> {
    let mut scan = Scan { s, at: 0 };
    match scan.value(0) {
        Err(Some(e)) => Err(e),
        _ => json::loads(s), // the syntax errors are its to tell
    }
}

struct Scan<'a> {
    s: &'a str,
    at: usize,
}

impl Scan<'_> {
    fn space(&mut self) -> Option<u8> {
        let rest = &self.s.as_bytes()[self.at..];
        self.at += rest.iter().take_while(|b| b" \t\n\r".contains(b)).count();
        self.s.as_bytes().get(self.at).copied()
    }

    fn token(&mut self, len: usize) -> std::result::Result<J, Option<String>> {
        let text = &self.s[self.at..self.at + len];
        self.at += len;
        json::loads(text).map_err(|_| None)
    }

    fn string(&mut self) -> std::result::Result<J, Option<String>> {
        let mut esc = false;
        let end = self.s.as_bytes()[self.at + 1..].iter().position(|b| {
            let end = *b == b'"' && !esc;
            esc = *b == b'\\' && !esc;
            end
        });
        self.token(end.ok_or(None)? + 2)
    }

    /// Err(None): a syntax error.
    fn value(&mut self, depth: usize) -> std::result::Result<(), Option<String>> {
        let first = self.space().ok_or(None)?;
        for word in ["NaN", "Infinity", "-Infinity"] {
            if self.s[self.at..].starts_with(word) {
                return Err(Some(format!("invalid JSON constant: {word}")));
            }
        }
        let close = match first {
            b'"' => return self.string().map(drop),
            b'{' => b'}',
            b'[' => b']',
            _ => {
                let n = self.s.as_bytes()[self.at..].iter().take_while(|b| b.is_ascii_alphanumeric() || b"+-.".contains(b)).count();
                return self.token(n).map(drop);
            }
        };
        if depth > 400 {
            return Err(None); // json::loads refuses it too
        }
        self.at += 1;
        let mut keys = vec![];
        let mut next = self.space().ok_or(None)?;
        while next != close || !keys.is_empty() {
            if close == b'}' {
                if next != b'"' {
                    return Err(None);
                }
                keys.push(self.string()?);
                if self.space() != Some(b':') {
                    return Err(None);
                }
                self.at += 1;
            } else {
                keys.push(J::Null);
            }
            self.value(depth + 1)?;
            next = self.space().ok_or(None)?;
            if next == close {
                break;
            }
            if next != b',' {
                return Err(None);
            }
            self.at += 1;
            next = self.space().ok_or(None)?;
        }
        self.at += 1;
        let mut seen = FxHashSet::default();
        match keys.iter().filter_map(J::str).find(|k| !seen.insert(*k)) {
            Some(k) => Err(Some(format!("duplicate JSON key: {k}"))),
            None => Ok(()),
        }
    }
}

fn number(v: &J) -> Number {
    let mut text = String::new();
    match v {
        J::Float(f) => py_float(*f, &mut text),
        _ => text = json::dumps(v),
    }
    serde_json::from_str(&text).expect("a finite number's spelling is JSON")
}

/// The value as the checker takes it. NaN and the infinities were refused before.
fn plain(v: &J) -> Value {
    match v {
        J::Null => Value::Null,
        J::Bool(b) => Value::Bool(*b),
        J::Int(_) | J::Float(_) => Value::Number(number(v)),
        J::Str(s) => Value::String(s.clone()),
        J::List(l) => Value::Array(l.iter().map(plain).collect()),
        J::Map(m) => Value::Object(m.iter().map(|(k, v)| (k.clone(), plain(v))).collect()),
    }
}

/// The draft `$schema` names; the newest for none and for a name nobody knows, as the jsonschema package has it.
fn draft_of(schema: &J) -> Result<Draft> {
    let name = match schema.get("$schema") {
        None | Some(J::Null) => "",
        Some(J::Str(s)) => s,
        Some(_) => return Err(Error::invalid("invalid response_format schema: $schema must be a string")),
    };
    let name = name.strip_suffix(['#', '?']).unwrap_or(name);
    let name = name.split_once(':').map_or(String::new(), |(scheme, rest)| format!("{}:{rest}", scheme.to_ascii_lowercase()));
    Ok(match name.as_str() {
        "http://json-schema.org/draft-03/schema" => {
            return Err(Error::invalid("invalid response_format schema: JSON Schema draft 3 is not supported, use draft 4 or later"));
        }
        "http://json-schema.org/draft-04/schema" => Draft::Draft4,
        "http://json-schema.org/draft-06/schema" => Draft::Draft6,
        "http://json-schema.org/draft-07/schema" => Draft::Draft7,
        "https://json-schema.org/draft/2019-09/schema" => Draft::Draft201909,
        _ => Draft::Draft202012,
    })
}

fn compile(schema: &J) -> Result<Validator> {
    let bad = |m: String| Error::invalid(format!("invalid response_format schema: {m}"));
    let draft = draft_of(schema)?;
    compact(schema, &mut String::new()).map_err(Error::Invalid)?;
    let compiled = deep(|| {
        let judged = for_meta(schema);
        let meta = match draft {
            Draft::Draft4 => jsonschema::draft4::meta::validator(),
            Draft::Draft6 => jsonschema::draft6::meta::validator(),
            Draft::Draft7 => jsonschema::draft7::meta::validator(),
            Draft::Draft201909 => jsonschema::draft201909::meta::validator(),
            _ => jsonschema::draft202012::meta::validator(),
        };
        // the patterns are Python's, checked in `adapt`; no other format is checked
        if let Some(e) = meta.iter_errors(&judged).find(|e| e.kind().keyword() != "format") {
            return Err(e.to_string());
        }
        let mut walk =
            Walk { draft, bases: FxHashMap::default(), order: vec![], lost: FxHashMap::default(), dynamic: vec![], names: RefCell::default(), resources: Cell::new(0), patterns: RefCell::default() };
        walk.find_dynamic(schema, schema);
        walk.visit(schema, schema);
        let chain = walk.bound()?;
        let lost = Lost::default();
        let hit = lost.clone();
        let adapted = walk.adapt(schema, true)?;
        let mut patterns = walk.patterns.take();
        patterns.sort_by_key(|(ours, _)| std::cmp::Reverse(ours.len()));
        let mut options = jsonschema::options();
        if draft == Draft::Draft4 {
            options = options.with_keyword("type", |_, v, _| Ok(Box::new(Type4(v.clone())) as Box<dyn Keyword>));
        }
        options
            .with_draft(draft)
            .should_validate_formats(false)
            .with_retriever(NoRemote)
            .with_keyword("multipleOf", |_, v, _| Ok(Box::new(MultipleOf(v.clone())) as Box<dyn Keyword>))
            .with_keyword("contentEncoding", |_, _, _| Ok(Box::new(Any) as Box<dyn Keyword>))
            .with_keyword("contentMediaType", |_, _, _| Ok(Box::new(Any) as Box<dyn Keyword>))
            .with_keyword(LOST, move |_, v, _| {
                Ok(Box::new(LostRef(v.as_str().unwrap_or("").to_owned(), hit.clone())) as Box<dyn Keyword>)
            })
            .build(&adapted)
            .map_err(|e| given(e.to_string(), &patterns))
            .map(|schema| Validator(Some(Arc::new(Compiled { schema: Some(schema), chain, lost, patterns }))))
    })?;
    compiled.map_err(bad)
}

struct NoRemote;

impl jsonschema::Retrieve for NoRemote {
    fn retrieve(&self, uri: &jsonschema::Uri<String>) -> std::result::Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        Err(format!("{uri} is not fetched").into())
    }
}

struct Any;

impl Keyword for Any {
    fn validate<'i>(&self, _: &'i Value) -> std::result::Result<(), ValidationError<'i>> {
        Ok(())
    }
    fn is_valid(&self, _: &Value) -> bool {
        true
    }
}

/// Stands for a reference that leads nowhere, or back to itself: a check that comes here cannot be finished.
const LOST: &str = "sfnx: lost reference";

struct LostRef(String, Lost);

impl Keyword for LostRef {
    fn validate<'i>(&self, v: &'i Value) -> std::result::Result<(), ValidationError<'i>> {
        self.is_valid(v);
        Err(ValidationError::custom(self.0.as_str()))
    }
    fn is_valid(&self, _: &Value) -> bool {
        *self.1.lock().unwrap_or_else(PoisonError::into_inner) = Some(self.0.clone());
        false
    }
}

/// Draft 4's types, where only a number spelled as an integer is one, of any size.
struct Type4(Value);

impl Keyword for Type4 {
    fn validate<'i>(&self, v: &'i Value) -> std::result::Result<(), ValidationError<'i>> {
        if self.is_valid(v) {
            return Ok(());
        }
        let names = match &self.0 {
            Value::Array(l) => l.iter().map(Value::to_string).collect::<Vec<_>>().join(", "),
            one => one.to_string(),
        };
        Err(ValidationError::custom(format!("{v} is not of type {names}")))
    }
    fn is_valid(&self, v: &Value) -> bool {
        let is = |t: &Value| match t.as_str() {
            Some("null") => v.is_null(),
            Some("boolean") => v.is_boolean(),
            Some("string") => v.is_string(),
            Some("array") => v.is_array(),
            Some("object") => v.is_object(),
            Some("number") => v.is_number(),
            Some("integer") => v.is_number() && !v.to_string().contains(['.', 'e', 'E']),
            _ => false,
        };
        self.0.as_array().map_or_else(|| is(&self.0), |l| l.iter().any(is))
    }
}

/// Python's arithmetic: with a fraction the rounded quotient decides, so 0.3 is no multiple of 0.1.
struct MultipleOf(Value);

impl Keyword for MultipleOf {
    fn validate<'i>(&self, v: &'i Value) -> std::result::Result<(), ValidationError<'i>> {
        if self.is_valid(v) { Ok(()) } else { Err(ValidationError::custom(format!("{v} is not a multiple of {}", self.0))) }
    }
    fn is_valid(&self, v: &Value) -> bool {
        let whole = |v: &Value| v.to_string().parse::<i128>().ok();
        if !v.is_number() {
            return true;
        }
        let float = |v: &Value| v.to_string().parse::<f64>().unwrap_or(f64::NAN);
        match (whole(v), whole(&self.0)) {
            (Some(n), Some(by)) => n.checked_rem(by) == Some(0),
            (None, Some(by)) => float(v) % by as f64 == 0.0,
            _ => {
                let (n, by) = (float(v), float(&self.0));
                let q = n / by;
                if q.is_finite() { q.trunc() == q } else { odd(n).is_multiple_of(odd(by)) }
            }
        }
    }
}

/// The odd part of a float's 53 digits: what decides whether a far larger float is a multiple.
fn odd(f: f64) -> u64 {
    let bits = f.to_bits();
    let m = bits & ((1 << 52) - 1) | if f.is_normal() { 1 << 52 } else { 0 };
    m >> m.trailing_zeros().min(63)
}

/// What a subschema judges of the value its schema judges.
#[derive(Clone, Copy, PartialEq)]
enum Judges {
    Same,
    Parts,
    Names,
}

/// How a keyword holds subschemas.
#[derive(Clone, Copy, PartialEq)]
enum Holds {
    /// Itself one, or a list of them.
    Schemas,
    /// By name.
    Named,
    /// By name, for references to lead to.
    Definitions,
    /// Values, not schemas.
    Data,
    Unknown,
}

/// What a keyword holds, and whether its subschemas judge the same value (true) or a part of it.
fn keyword(k: &str) -> (Holds, bool) {
    match k {
        "allOf" | "anyOf" | "oneOf" | "not" | "if" | "then" | "else" => (Holds::Schemas, true),
        "dependentSchemas" | "dependencies" => (Holds::Named, true),
        "additionalProperties" | "additionalItems" | "contains" | "propertyNames" | "unevaluatedItems" | "unevaluatedProperties"
        | "items" | "prefixItems" => (Holds::Schemas, false),
        "properties" | "patternProperties" => (Holds::Named, false),
        "$defs" | "definitions" => (Holds::Definitions, false),
        "enum" | "const" | "default" | "examples" | "type" | "required" | "dependentRequired" => (Holds::Data, false),
        _ => (Holds::Unknown, false),
    }
}

type Names<'a> = FxHashMap<&'a str, (&'a J, String)>;

/// A schema's subschemas as a check reaches them.
struct Walk<'a> {
    draft: Draft,
    /// Each subschema reached, by address: the resource (a schema with an id) its references start from.
    bases: FxHashMap<*const J, &'a J>,
    order: Vec<&'a J>,
    /// The references that cannot be followed, by their schema's address: the keywords and why.
    lost: FxHashMap<*const J, Vec<(&'static str, String)>>,
    /// The schemas a dynamic or recursive reference may lead to besides its own target, with their bases.
    dynamic: Vec<(&'a J, &'a J)>,
    /// Per base, the schemas with a name of their own and the pointers to them.
    names: RefCell<FxHashMap<*const J, Names<'a>>>,
    /// How many schemas with an id were adapted.
    resources: Cell<usize>,
    /// Every pattern as adapted, and as given.
    patterns: RefCell<Vec<(String, String)>>,
}

impl<'a> Walk<'a> {
    fn old(&self) -> bool {
        matches!(self.draft, Draft::Draft4 | Draft::Draft6 | Draft::Draft7)
    }

    fn id(&self, node: &'a J) -> Option<&'a str> {
        node.get(if self.draft == Draft::Draft4 { "id" } else { "$id" }).and_then(J::str)
    }

    fn base(&self, node: &'a J, base: &'a J) -> &'a J {
        if self.id(node).is_some_and(|id| !id.starts_with('#')) { node } else { base }
    }

    fn references(&self, node: &'a J) -> Vec<(&'static str, &'a str)> {
        let also = match self.draft {
            Draft::Draft202012 => "$dynamicRef",
            Draft::Draft201909 => "$recursiveRef",
            _ => "",
        };
        ["$ref", also].into_iter().filter_map(|k| node.get(k).and_then(J::str).map(|r| (k, r))).collect()
    }

    fn find_dynamic(&mut self, node: &'a J, base: &'a J) {
        if self.old() {
            return;
        }
        match node {
            J::Map(m) => {
                let base = self.base(node, base);
                if m.iter().any(|(k, _)| k == "$dynamicAnchor" || k == "$recursiveAnchor") {
                    self.dynamic.push((node, base));
                }
                m.iter().for_each(|(_, v)| self.find_dynamic(v, base));
            }
            J::List(l) => l.iter().for_each(|v| self.find_dynamic(v, base)),
            _ => {}
        }
    }

    /// Every schema the reference may lead to, with its base; none when it leads nowhere.
    fn targets(&self, key: &str, r: &str, base: &'a J) -> Vec<(&'a J, &'a J)> {
        let Some(own) = self.follow(r, base) else { return vec![] };
        let also = |(node, _): &&(&'a J, &'a J)| match key {
            "$dynamicRef" => node.get("$dynamicAnchor").and_then(J::str).is_some_and(|a| percent_decode(&r[1..]) == a),
            "$recursiveRef" => node.get("$recursiveAnchor").is_some_and(J::truthy),
            _ => false,
        };
        std::iter::once(own).chain(self.dynamic.iter().filter(also).copied()).collect()
    }

    /// The pointer to the schema a reference names.
    fn place(&self, r: &str, base: &'a J) -> Option<String> {
        let name = percent_decode(&r[1..]);
        if name.is_empty() || name.starts_with('/') {
            return None;
        }
        self.named(base, &name).map(|(_, at)| at)
    }

    /// The schema of that name inside `base`, and the pointer to it.
    fn named(&self, base: &'a J, name: &str) -> Option<(&'a J, String)> {
        let mut names = self.names.borrow_mut();
        let known = names.entry(base).or_insert_with(|| {
            let mut found = FxHashMap::default();
            self.find_names(base, &mut String::from("#"), &mut found);
            found
        });
        known.get(name).cloned()
    }

    /// The names in `node`, the first of each; `at` is the pointer to it.
    fn find_names(&self, node: &'a J, at: &mut String, found: &mut Names<'a>) {
        let own = ["$anchor", "$dynamicAnchor"].into_iter().map(|k| node.get(k).and_then(J::str));
        for name in own.chain([self.id(node).and_then(|i| i.strip_prefix('#'))]).flatten() {
            found.entry(name).or_insert_with(|| (node, at.clone()));
        }
        let mut step = |part: &str, v: &'a J| {
            if self.id(v).is_none_or(|id| id.starts_with('#')) {
                let len = at.len();
                at.push('/');
                at.push_str(&part.replace('~', "~0").replace('/', "~1"));
                self.find_names(v, at, found);
                at.truncate(len);
            } // else its names are its own
        };
        match node {
            J::Map(m) => m.iter().for_each(|(k, v)| step(k, v)),
            J::List(l) => l.iter().enumerate().for_each(|(i, v)| step(&i.to_string(), v)),
            _ => {}
        }
    }

    /// Where a reference from inside `base` leads, and the base there.
    fn follow(&self, r: &str, base: &'a J) -> Option<(&'a J, &'a J)> {
        let r = percent_decode(&r[1..]);
        if !r.is_empty() && !r.starts_with('/') {
            return self.named(base, &r).map(|(t, _)| (t, base));
        }
        let (mut at, mut from) = (base, base);
        for part in r.split('/').skip(1) {
            let part = part.replace("~1", "/").replace("~0", "~");
            at = match at {
                J::List(l) => l.get(part.parse::<usize>().ok()?)?,
                _ => at.get(&part)?,
            };
            from = self.base(at, from);
        }
        Some((at, from))
    }

    /// The subschemas and what each judges.
    fn inside(&self, node: &'a J) -> Vec<(&'a J, Judges)> {
        let mut out = vec![];
        if self.old() && node.get("$ref").is_some() {
            return out;
        }
        for (k, v) in node.map().unwrap_or(&[]) {
            let (holds, same) = keyword(k);
            let same = match k.as_str() {
                _ if same => Judges::Same,
                "propertyNames" => Judges::Names,
                _ => Judges::Parts,
            };
            match (holds, v) {
                (Holds::Schemas, J::List(l)) => out.extend(l.iter().map(|x| (x, same))),
                (Holds::Schemas, _) => out.push((v, same)),
                (Holds::Named, J::Map(m)) => out.extend(m.iter().map(|(_, x)| (x, same))),
                _ => {}
            }
        }
        out.retain(|(x, _)| x.map().is_some());
        out
    }

    fn visit(&mut self, root: &'a J, base: &'a J) {
        let mut todo = vec![(root, base)];
        while let Some((node, base)) = todo.pop() {
            let base = self.base(node, base);
            if node.map().is_none() || self.bases.insert(node, base).is_some() {
                continue;
            }
            self.order.push(node);
            todo.extend(self.inside(node).into_iter().map(|(x, _)| (x, base)));
            for (key, r) in self.references(node) {
                let targets = self.targets(key, r, base);
                if targets.is_empty() {
                    self.lose(node, key, format!("PointerToNowhere: {r} does not exist in the schema"));
                }
                todo.extend(targets);
            }
        }
    }

    fn lose(&mut self, node: &'a J, key: &'static str, why: String) {
        self.lost.entry(node).or_default().push((key, why));
    }

    /// Marks the references that lead back to their own schema for the same value, refuses what the checker would
    /// build without end or far too large, and returns the longest way one value's check goes.
    fn bound(&mut self) -> std::result::Result<usize, String> {
        let order = self.order.clone();
        let place: FxHashMap<*const J, usize> = order.iter().enumerate().map(|(i, n)| (*n as *const J, i)).collect();
        let of = |n: &J| place.get(&(n as *const J)).copied();
        let mut refs: Vec<Vec<(&'static str, usize)>> = vec![];
        for node in &order {
            let base = self.bases[&(*node as *const J)];
            let to = |(k, r)| self.targets(k, r, base).into_iter().filter_map(move |(t, _)| Some((k, of(t)?)));
            refs.push(self.references(node).into_iter().flat_map(to).collect());
        }
        if refs.iter().any(|r| !r.is_empty()) && order.len() > NODES_MAX {
            return Err(format!("a schema with references may have at most {NODES_MAX} subschemas"));
        }
        let inside: Vec<Vec<(usize, Judges)>> =
            order.iter().map(|n| self.inside(n).into_iter().filter_map(|(x, same)| Some((of(x)?, same))).collect()).collect();
        let ways = |refs: &[Vec<(&'static str, usize)>], same_only: bool| -> Vec<Vec<usize>> {
            let kids = |i: usize| inside[i].iter().filter(move |(_, j)| *j == Judges::Same || !same_only).map(|(x, _)| *x);
            (0..order.len()).map(|i| kids(i).chain(refs[i].iter().map(|(_, t)| *t)).collect()).collect()
        };
        let group = groups(&ways(&refs, true));
        for (i, node) in order.iter().enumerate() {
            let mut keys: Vec<_> = refs[i].iter().filter(|(_, t)| group[*t] == group[i]).map(|(k, _)| *k).collect();
            keys.dedup();
            for key in keys {
                self.lose(node, key, "maximum recursion depth exceeded".into());
                refs[i].retain(|(k, _)| *k != key);
            }
        }
        let same = ways(&refs, true);
        let unevaluated: Vec<bool> =
            order.iter().map(|n| !self.old() && ["unevaluatedProperties", "unevaluatedItems"].iter().any(|k| n.get(k).is_some())).collect();
        let names = |i: usize| inside[i].iter().filter(|(_, j)| *j == Judges::Names && self.draft != Draft::Draft4);
        if unevaluated.contains(&true) || (0..order.len()).any(|i| names(i).next().is_some()) {
            // a loop through these the checker follows without end
            let all = ways(&refs, false);
            let group = groups(&all);
            let mut size = vec![0; order.len()];
            group.iter().for_each(|g| size[*g] += 1);
            for i in 0..order.len() {
                let what = if unevaluated[i] && (size[group[i]] > 1 || all[i].contains(&i)) {
                    "unevaluatedProperties and unevaluatedItems are"
                } else if names(i).any(|(x, _)| group[*x] == group[i]) {
                    "propertyNames is"
                } else {
                    continue;
                };
                return Err(format!("{what} not supported where a schema refers back to itself"));
            }
            let again = order.iter().map(|n| self.built_again(n).into_iter().filter_map(of).collect()).collect();
            Build { inside: &inside, refs: &refs, unevaluated: &unevaluated, again, count: 0 }.node(0, &mut FxHashSet::default())?;
        }
        let mut done = vec![None; order.len()];
        let longest = (0..order.len()).map(|i| way(i, &same, &mut done).0).max().unwrap_or(1);
        if done.iter().flatten().any(|(_, visits)| *visits > GROWTH_MAX) {
            return Err(TOO_LARGE.into());
        }
        Ok(longest)
    }

    /// The parts for which the checker builds a second copy to track what `unevaluated..` leaves over.
    fn built_again(&self, node: &'a J) -> Vec<&'a J> {
        let parts = ["additionalProperties", "patternProperties", "unevaluatedProperties", "contains", "unevaluatedItems"];
        let of = |k: &str| match node.get(k) {
            Some(J::Map(m)) if k == "patternProperties" => m.iter().map(|(_, v)| v).collect(),
            v => v.into_iter().collect::<Vec<_>>(),
        };
        parts.into_iter().flat_map(of).collect()
    }

    /// The schema for the checker: Python's patterns in its engine's spelling, the lost references marked, and no
    /// `$schema`, since the draft is settled. `known`: in a place the draft defines, where a bad pattern is an error;
    /// elsewhere it only stops the check that comes to it.
    fn pattern(&self, p: &str) -> std::result::Result<String, String> {
        let ours = python_pattern(p)?;
        self.patterns.borrow_mut().push((ours.clone(), p.to_owned()));
        Ok(ours)
    }

    fn adapt(&self, node: &'a J, known: bool) -> std::result::Result<Value, String> {
        let J::Map(m) = node else { return Ok(plain(node)) };
        let lost = self.lost.get(&(node as *const J));
        let mut out = Map::new();
        if let Some((_, why)) = lost.and_then(|l| l.first()) {
            out.insert(LOST.into(), Value::String(why.clone()));
        }
        for (k, v) in m {
            if k == "$schema" || k == LOST || lost.is_some_and(|l| l.iter().any(|(key, _)| key == k)) {
                continue;
            }
            let known = known && (k != "$defs" || !self.old());
            if known && k == "enum" && self.draft == Draft::Draft4 {
                // the checker's own draft 4 leaves this out
                let rule = serde_json::json!({"minItems": 1, "uniqueItems": true});
                jsonschema::draft4::validate(&rule, &plain(v)).map_err(|e| e.to_string())?;
            }
            let mut bad = None;
            let v = match v {
                J::Str(p) if k == "pattern" => match self.pattern(p) {
                    Ok(p) => Value::String(p),
                    Err(e) => {
                        bad = Some((p, e));
                        Value::Null
                    }
                },
                J::Map(m) if k == "patternProperties" => {
                    let mut named = Map::new();
                    for (p, x) in m {
                        match self.pattern(p) {
                            Ok(p) => drop(named.insert(p, self.adapt(x, known)?)),
                            Err(e) => bad = Some((p, e)),
                        }
                    }
                    Value::Object(named)
                }
                // by its place: the checker loses the root of what a name leads to
                J::Str(r) if k == "$ref" => {
                    let named = self.bases.get(&(node as *const J)).and_then(|b| self.place(r, b));
                    Value::String(percent_encode(&named.unwrap_or_else(|| percent_decode(r))))
                }
                // the checker counts in integers only
                J::Float(f) if (k.starts_with("min") || k.starts_with("max")) && !k.ends_with("imum") && f.fract() == 0.0 && f.abs() < 1e18 => {
                    Value::from(*f as i64)
                }
// only what starts a resource counts, not its name, which may be no URI or another's
                J::Str(id) if self.id(node) == Some(id) && matches!(k.as_str(), "$id" | "id") && !id.starts_with('#') => {
                    self.resources.set(self.resources.get() + 1);
                    Value::String(format!("r{}", self.resources.get()))
                }
                _ => subschemas(k, v, &mut |x, there| self.adapt(x, known && there))?,
            };
            match bad {
                // draft 4 says nothing of these names
                Some((p, _)) if known && (k == "pattern" || self.draft != Draft::Draft4) => {
                    return Err(format!("{} is not a 'regex'", crate::responses::py_repr(&J::from(p.as_str()))));
                }
                Some((_, e)) => drop(out.insert(LOST.into(), Value::String(e))),
                None => drop(out.insert(k.clone(), v)),
            }
        }
        if self.old() && lost.is_some() {
            out.retain(|k, _| k == LOST); // a reference's neighbours do not count
        }
        Ok(Value::Object(out))
    }
}

/// Each point's group: those that lead to one another share one. Numbered from 0.
fn groups(ways: &[Vec<usize>]) -> Vec<usize> {
    struct Tarjan<'a> {
        ways: &'a [Vec<usize>],
        /// Per point the order it was met in, from 1, and the earliest it leads back to.
        met: Vec<(usize, usize)>,
        count: usize,
        open: Vec<usize>,
        group: Vec<Option<usize>>,
        groups: usize,
    }
    impl Tarjan<'_> {
        fn go(&mut self, i: usize) {
            self.count += 1;
            self.met[i] = (self.count, self.count);
            self.open.push(i);
            for &x in &self.ways[i] {
                if self.met[x].0 == 0 {
                    self.go(x);
                }
                if self.group[x].is_none() {
                    self.met[i].1 = self.met[i].1.min(self.met[x].1);
                }
            }
            if self.met[i].0 == self.met[i].1 {
                while let Some(x) = self.open.pop() {
                    self.group[x] = Some(self.groups);
                    if x == i {
                        break;
                    }
                }
                self.groups += 1;
            }
        }
    }
    let n = ways.len();
    let mut t = Tarjan { ways, met: vec![(0, 0); n], count: 0, open: vec![], group: vec![None; n], groups: 0 };
    for i in 0..n {
        if t.met[i].0 == 0 {
            t.go(i);
        }
    }
    t.group.into_iter().map(|g| g.expect("every point was met")).collect()
}

/// For one value from point `i` on, without loops: the longest way, and how many points it comes by, each as often as
/// it is reached.
fn way(i: usize, ways: &[Vec<usize>], done: &mut Vec<Option<(usize, usize)>>) -> (usize, usize) {
    if let Some(n) = done[i] {
        return n;
    }
    let (mut longest, mut visits) = (0, 1usize);
    for &x in &ways[i] {
        let (l, v) = way(x, ways, done);
        longest = longest.max(l);
        visits = visits.saturating_add(v);
    }
    done[i] = Some((longest + 1, visits));
    (longest + 1, visits)
}

/// Counts the subschemas the checker builds, by going its way. It builds the target of a `$ref` once, but not under
/// `propertyNames`, where it starts afresh, and not while it tracks what an `unevaluated..` keyword leaves over.
struct Build<'a> {
    inside: &'a [Vec<(usize, Judges)>],
    refs: &'a [Vec<(&'static str, usize)>],
    unevaluated: &'a [bool],
    again: Vec<Vec<usize>>,
    count: usize,
}

impl Build<'_> {
    fn one_more(&mut self) -> std::result::Result<(), String> {
        self.count += 1;
        if self.count > GROWTH_MAX { Err(TOO_LARGE.into()) } else { Ok(()) }
    }

    fn node(&mut self, i: usize, seen: &mut FxHashSet<usize>) -> std::result::Result<(), String> {
        self.one_more()?;
        let (inside, refs) = (self.inside, self.refs);
        for (x, judges) in &inside[i] {
            match judges {
                Judges::Names => self.node(*x, &mut FxHashSet::default())?,
                _ => self.node(*x, seen)?,
            }
        }
        for (_, t) in &refs[i] {
            if seen.insert(*t) {
                self.node(*t, seen)?;
            }
        }
        if self.unevaluated[i] {
            self.track(i, seen)?; // the properties
            self.track(i, seen)?; // the items
        }
        Ok(())
    }

    fn track(&mut self, i: usize, seen: &mut FxHashSet<usize>) -> std::result::Result<(), String> {
        self.one_more()?;
        let (inside, refs) = (self.inside, self.refs);
        for (x, _) in inside[i].iter().filter(|(_, j)| *j == Judges::Same) {
            self.track(*x, seen)?;
            self.node(*x, seen)?;
        }
        for (_, t) in &refs[i] {
            self.track(*t, seen)?;
        }
        for k in 0..self.again[i].len() {
            self.node(self.again[i][k], seen)?;
        }
        Ok(())
    }
}

/// A keyword's value with each subschema in it changed; `change` is told whether the drafts define its place.
fn subschemas<'a, E>(k: &str, v: &'a J, change: &mut dyn FnMut(&'a J, bool) -> std::result::Result<Value, E>) -> std::result::Result<Value, E> {
    match (keyword(k).0, v) {
        (Holds::Schemas, J::List(l)) => l.iter().map(|x| change(x, true)).collect::<std::result::Result<_, _>>().map(Value::Array),
        (Holds::Schemas, _) => change(v, true),
        (Holds::Named | Holds::Definitions, J::Map(m)) => {
            m.iter().map(|(name, x)| Ok((name.clone(), change(x, true)?))).collect::<std::result::Result<_, _>>().map(Value::Object)
        }
        (Holds::Unknown, J::Map(_)) => change(v, false),
        _ => Ok(plain(v)),
    }
}

/// The schema as its draft's own schema is to judge it: the texts that would be held to a format Python does not check,
/// or checks its own way, in a spelling every format takes.
fn for_meta(node: &J) -> Value {
    let J::Map(m) = node else { return plain(node) };
    let plain_uri = |s: &str| Value::String(s.chars().map(|c| if c == '#' { c } else { 'a' }).collect());
    let change = |(k, v): &(String, J)| {
        let v = match (k.as_str(), v) {
            ("$schema", J::Str(_)) => return None,
            ("pattern", J::Str(_)) => Value::String(String::new()),
            ("$ref" | "$dynamicRef" | "$recursiveRef" | "$id" | "id", J::Str(s)) => plain_uri(s),
            ("patternProperties", J::Map(m)) => Value::Object(m.iter().enumerate().map(|(i, (_, x))| (format!("p{i}"), for_meta(x))).collect()),
            (k, v) => subschemas::<std::convert::Infallible>(k, v, &mut |x, _| Ok(for_meta(x))).unwrap_or_else(|e| match e {}),
        };
        Some((k.clone(), v))
    };
    Value::Object(m.iter().filter_map(change).collect())
}

/// A reference's fragment as a URI may spell it.
fn percent_encode(s: &str) -> String {
    let one = |b: u8| if b.is_ascii_alphanumeric() || b"#/$-._~".contains(&b) { char::from(b).to_string() } else { format!("%{b:02X}") };
    s.bytes().map(one).collect()
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let (mut out, mut i) = (vec![], 0);
    while i < b.len() {
        let hex = b.get(i + 1..i + 3).filter(|h| b[i] == b'%' && h.iter().all(u8::is_ascii_hexdigit));
        match hex.and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok()) {
            Some(c) => {
                out.push(c);
                i += 3;
            }
            None => {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A pattern of Python's `re` in the checker's engine. Where they part: `$` also matches before a last line break, the
/// classes know all of Unicode, and what `re` refuses (`\p`, `(?<name>`) is an error. The empty lookahead in front
/// keeps the checker from reading the pattern as JavaScript's.
fn python_pattern(p: &str) -> std::result::Result<String, String> {
    let mut r = Re { c: p.chars().collect(), at: 0, multiline: false };
    let mut out = String::from(PLAIN);
    r.pattern(&mut out)?;
    Ok(out)
}

struct Re {
    c: Vec<char>,
    at: usize,
    multiline: bool,
}

enum Esc {
    Char(char),
    /// The inside of a character class, and whether it is negated.
    Set(&'static str, bool),
}

const PLAIN: &str = "(?=)";
const DIGIT: &str = r"\p{Nd}";
const WORD: &str = r"\p{L}\p{N}_";
const SPACE: &str = r"\s\x1c-\x1f";

impl Re {
    fn peek(&self) -> Option<char> {
        self.c.get(self.at).copied()
    }

    fn eat(&mut self, s: &str) -> bool {
        let hit = s.chars().enumerate().all(|(i, x)| self.c.get(self.at + i) == Some(&x));
        if hit {
            self.at += s.chars().count();
        }
        hit
    }

    fn take(&mut self, max: usize, f: impl Fn(&char) -> bool) -> String {
        let s: String = self.c[self.at..].iter().take(max).take_while(|c| f(c)).collect();
        self.at += s.chars().count();
        s
    }

    fn until(&mut self, end: char) -> std::result::Result<String, String> {
        let s = self.take(usize::MAX, |c| *c != end);
        if self.eat(&end.to_string()) { Ok(s) } else { Err(format!("missing {end}, unterminated name")) }
    }

    fn pattern(&mut self, out: &mut String) -> std::result::Result<(), String> {
        let mut open = 0usize;
        // what a quantifier would repeat: nothing, one item, or an item already repeated
        let mut item = 0;
        while let Some(c) = self.peek() {
            let start = self.at;
            self.at += 1;
            match c {
                '\\' => {
                    let edge = |first: &str, second: &str| {
                        format!("(?:(?<=[{WORD}])(?{first}[{WORD}])|(?<![{WORD}])(?{second}[{WORD}]))")
                    };
                    item = 0;
                    match self.peek() {
                        Some('A') => out.push('^'),
                        Some('Z' | 'z') => out.push_str(r"\z"),
                        Some('b') => out.push_str(&edge("!", "=")),
                        Some('B') => out.push_str(&edge("=", "!")),
                        Some('1'..='9') => {
                            let octal = self.c[self.at..].iter().take(3).filter(|c| ('0'..='7').contains(*c)).count() == 3;
                            if !octal {
                                let n = self.take(2, char::is_ascii_digit);
                                out.push_str(&format!("(?:\\{n})"));
                                item = 1;
                                continue;
                            }
                            literal(self.octal()?, out);
                            item = 1;
                            continue;
                        }
                        _ => {
                            match self.escape(false)? {
                                Esc::Char(c) => literal(c, out),
                                Esc::Set(s, neg) => out.push_str(&format!("[{}{s}]", if neg { "^" } else { "" })),
                            }
                            item = 1;
                            continue;
                        }
                    }
                    self.at += 1;
                }
                '[' => {
                    self.class(out)?;
                    item = 1;
                }
                '(' => {
                    item = 0;
                    if !self.eat("?") {
                        out.push('(');
                        open += 1;
                    } else if let Some(k) = [":", "=", "!", "<=", "<!", ">"].into_iter().find(|k| self.eat(k)) {
                        out.push_str(&format!("(?{k}"));
                        open += 1;
                    } else if self.eat("P<") {
                        let name = self.until('>')?;
                        out.push_str(&format!("(?P<{}>", group_name(&name)?));
                        open += 1;
                    } else if self.eat("P=") {
                        let name = self.until(')')?;
                        out.push_str(&format!("(?P={})", group_name(&name)?));
                        item = 1;
                    } else if self.eat("#") {
                        self.until(')')?;
                    } else {
                        let flags = self.take(usize::MAX, |c| c.is_ascii_alphabetic() || *c == '-');
                        let known = flags.replace('u', "");
                        if flags.is_empty() || known.chars().any(|c| !"ims-".contains(c)) {
                            return Err(format!("unknown extension ?{flags}"));
                        }
                        self.multiline |= known.contains('m');
                        if self.eat(":") {
                            open += 1;
                        } else if start > 0 {
                            return Err("global flags not at the start of the expression".into());
                        } else if !self.eat(")") {
                            return Err("missing -, : or )".into());
                        }
                        let end = if self.c[self.at - 1] == ':' { ':' } else { ')' };
                        match (known.is_empty(), end) {
                            (true, ')') => {}
                            _ => out.push_str(&format!("(?{known}{end}")),
                        }
                    }
                }
                ')' => {
                    open = open.checked_sub(1).ok_or("unbalanced parenthesis")?;
                    out.push(')');
                    item = 1;
                }
                '|' | '^' => {
                    out.push(c);
                    item = 0;
                }
                '$' => {
                    out.push_str(if self.multiline { "$" } else { r"(?:\z|(?=\n\z))" });
                    item = 0;
                }
                '.' => {
                    out.push('.');
                    item = 1;
                }
                '*' | '+' | '?' | '{' => {
                    let mut count = c.to_string();
                    if c == '{' {
                        let lo = self.take(usize::MAX, char::is_ascii_digit);
                        let comma = self.eat(",");
                        let hi = if comma { self.take(usize::MAX, char::is_ascii_digit) } else { lo.clone() };
                        if (lo.is_empty() && !comma) || !self.eat("}") {
                            self.at = start + 1;
                            literal('{', out);
                            item = 1;
                            continue;
                        }
                        count = format!("{{{},{hi}}}", if lo.is_empty() { "0" } else { &lo });
                        let big = |s: &str| s.parse::<u32>().map_err(|_| "the repetition number is too large".to_owned());
                        if !hi.is_empty() && big(&hi)? < big(if lo.is_empty() { "0" } else { &lo })? {
                            return Err("min repeat greater than max repeat".into());
                        }
                    }
                    match item {
                        0 => return Err("nothing to repeat".into()),
                        1 => item = 2,
                        _ => return Err("multiple repeat".into()),
                    }
                    out.push_str(&count);
                    if let Some(k) = ["?", "+"].into_iter().find(|k| self.eat(k)) {
                        out.push_str(k);
                    }
                }
                _ => {
                    literal(c, out);
                    item = 1;
                }
            }
        }
        if open > 0 { Err("missing ), unterminated subpattern".into()) } else { Ok(()) }
    }

    fn octal(&mut self) -> std::result::Result<char, String> {
        let digits = self.take(3, |c| ('0'..='7').contains(c));
        let n = u32::from_str_radix(&digits, 8).unwrap_or(0);
        char::from_u32(n).filter(|_| n <= 0o377).ok_or_else(|| format!("octal escape value \\{digits} outside of range 0-0o377"))
    }

    /// After a backslash.
    fn escape(&mut self, class: bool) -> std::result::Result<Esc, String> {
        let c = self.peek().ok_or("bad escape (end of pattern)")?;
        if c == '0' || class && ('1'..='7').contains(&c) {
            return self.octal().map(Esc::Char);
        }
        self.at += 1;
        let hex = |r: &mut Re, n: usize| {
            let h = r.take(n, char::is_ascii_hexdigit);
            let c = u32::from_str_radix(&h, 16).ok().filter(|_| h.len() == n).and_then(char::from_u32);
            c.map(Esc::Char).ok_or_else(|| format!("incomplete or bad escape \\{c}{h}", c = r.c[r.at - h.len() - 1]))
        };
        Ok(match c {
            'a' => Esc::Char('\u{7}'),
            'b' if class => Esc::Char('\u{8}'),
            'f' => Esc::Char('\u{c}'),
            'n' => Esc::Char('\n'),
            'r' => Esc::Char('\r'),
            't' => Esc::Char('\t'),
            'v' => Esc::Char('\u{b}'),
            'x' => hex(self, 2)?,
            'u' => hex(self, 4)?,
            'U' => hex(self, 8)?,
            'd' | 'D' => Esc::Set(DIGIT, c == 'D'),
            'w' | 'W' => Esc::Set(WORD, c == 'W'),
            's' | 'S' => Esc::Set(SPACE, c == 'S'),
            c if c.is_ascii_alphanumeric() => return Err(format!("bad escape \\{c}")),
            c => Esc::Char(c),
        })
    }

    fn class(&mut self, out: &mut String) -> std::result::Result<(), String> {
        const OPEN: &str = "unterminated character set";
        out.push('[');
        if self.eat("^") {
            out.push('^');
        }
        let first = self.at;
        let one = |r: &mut Re| {
            let c = r.peek().ok_or(OPEN)?;
            r.at += 1;
            if c == '\\' { r.escape(true) } else { Ok(Esc::Char(c)) }
        };
        loop {
            if self.peek() == Some(']') && self.at > first {
                self.at += 1;
                out.push(']');
                return Ok(());
            }
            let lo = one(self)?;
            let range = self.peek() == Some('-') && self.c.get(self.at + 1).is_some_and(|c| *c != ']');
            match lo {
                Esc::Char(lo) if range => {
                    self.at += 1;
                    match one(self)? {
                        Esc::Char(hi) if lo <= hi => out.push_str(&format!("\\x{{{:x}}}-\\x{{{:x}}}", lo as u32, hi as u32)),
                        _ => return Err("bad character range".into()),
                    }
                }
                Esc::Set(..) if range => return Err("bad character range".into()),
                Esc::Char(c) => out.push_str(&format!("\\x{{{:x}}}", c as u32)),
                Esc::Set(s, false) => out.push_str(s),
                Esc::Set(s, true) => out.push_str(&format!("[^{s}]")),
            }
        }
    }
}

fn literal(c: char, out: &mut String) {
    if c.is_ascii_alphanumeric() || c == ' ' || !c.is_ascii() {
        out.push(c);
    } else {
        out.push_str(&format!("\\x{{{:x}}}", c as u32));
    }
}

fn group_name(name: &str) -> std::result::Result<&str, String> {
    let ok = !name.starts_with(|c: char| c.is_ascii_digit()) && !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_');
    if ok { Ok(name) } else { Err(format!("bad character in group name '{name}'")) }
}
