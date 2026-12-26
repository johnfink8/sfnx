//! JSON answers: the format asked for in the prompt, and the answer checked before it is sent.
//! The engine has no grammar decoder: a failed generation is an error, never retried or returned as a success.
use crate::convert::LATE_NOTE;
use crate::error::{Error, Result};
use crate::json;
use crate::value::J;
use jsonschema::{Draft, Keyword, ValidationError};
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::{Map, Value};
use std::cell::{Cell, RefCell};
use std::sync::Arc;

/// Checks answers against a schema, or (None) that they are one JSON object.
#[derive(Clone)]
pub struct Validator(Option<Arc<Compiled>>);

struct Compiled {
    /// None once dropped.
    schema: Option<jsonschema::Validator>,
    /// The most keywords and references one value's check goes through, one inside the other.
    chain: usize,
    /// The patterns as the checker has them and as they were given, the longest first.
    patterns: Vec<(String, String)>,
}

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
                // a reference that leads nowhere has a reason of its own
                local_refs(schema)?;
                compile(schema)?;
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
    directive.push_str(&json::compact(schema));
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

    /// The answer's JSON in its canonical spelling; Error::Structured when it is not what was asked for. One that the
    /// token limit cut off comes back as it is: its finish reason says so.
    pub fn check(&self, text: &str, finish: &str) -> Result<String> {
        if finish == "length" {
            return Ok(text.to_owned());
        }
        let fail = |m: String| Err(Error::Structured(m));
        if finish != "stop" {
            return fail(format!("structured output was incomplete (finish_reason={finish})"));
        }
        let value = match json::loads_unique(extract_json(text)) {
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
            None => Ok(json::compact(&value)),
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
            return Err("the answer is nested too deeply for this schema".into());
        }
        let value = plain(value);
        deep(|| {
            self.schema.as_ref().expect("there until dropped").iter_errors(&value).next().map(|e| {
                let path: Vec<String> = e.instance_path().iter().map(|s| s.to_string()).collect();
                (format!("/{}", path.join("/")), given(e.to_string(), &self.patterns))
            })
        })
        .map_err(|e| e.to_string())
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

/// The first JSON object in the answer: out of a code fence, or the prose around it.
fn extract_json(text: &str) -> &str {
    let mut s = text.trim();
    if s.starts_with("```")
        && let Some(first) = s.find('\n')
        && let Some(end) = s[first + 1..].find("```")
    {
        s = s[first + 1..first + 1 + end].trim();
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

/// The value as the checker takes it.
fn plain(v: &J) -> Value {
    match v {
        J::Null => Value::Null,
        J::Bool(b) => Value::Bool(*b),
        J::Int(_) | J::Float(_) => Value::Number(serde_json::from_str(&json::dumps(v)).expect("a finite number's spelling is JSON")),
        J::Str(s) => Value::String(s.clone()),
        J::List(l) => Value::Array(l.iter().map(plain).collect()),
        J::Map(m) => Value::Object(m.iter().map(|(k, v)| (k.clone(), plain(v))).collect()),
    }
}

/// The draft `$schema` names; the newest for none and for a name nobody knows.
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
    let compiled = deep(|| {
        let judged = for_meta(schema);
        let meta = match draft {
            Draft::Draft4 => jsonschema::draft4::meta::validator(),
            Draft::Draft6 => jsonschema::draft6::meta::validator(),
            Draft::Draft7 => jsonschema::draft7::meta::validator(),
            Draft::Draft201909 => jsonschema::draft201909::meta::validator(),
            _ => jsonschema::draft202012::meta::validator(),
        };
        // the patterns are checked in `adapt` and by the build; no other format is checked
        if let Some(e) = meta.iter_errors(&judged).find(|e| e.kind().keyword() != "format") {
            return Err(e.to_string());
        }
        let mut walk =
            Walk { draft, bases: FxHashMap::default(), order: vec![], dynamic: vec![], names: RefCell::default(), resources: Cell::new(0), patterns: RefCell::default() };
        walk.find_dynamic(schema, schema);
        walk.visit(schema, schema)?;
        let chain = walk.bound()?;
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
            .with_keyword("contentEncoding", |_, _, _| Ok(Box::new(Any) as Box<dyn Keyword>))
            .with_keyword("contentMediaType", |_, _, _| Ok(Box::new(Any) as Box<dyn Keyword>))
            .build(&adapted)
            .map_err(|e| given(e.to_string(), &patterns))
            .map(|schema| Validator(Some(Arc::new(Compiled { schema: Some(schema), chain, patterns }))))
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

    fn visit(&mut self, root: &'a J, base: &'a J) -> std::result::Result<(), String> {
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
                    return Err(format!("{key} {r:?} leads nowhere in the schema"));
                }
                todo.extend(targets);
            }
        }
        Ok(())
    }

    /// Refuses what the checker would follow or build without end, or far too large; returns the longest way one
    /// value's check goes.
    fn bound(&self) -> std::result::Result<usize, String> {
        let order = &self.order;
        let place: FxHashMap<*const J, usize> = order.iter().enumerate().map(|(i, n)| (*n as *const J, i)).collect();
        let of = |n: &J| place.get(&(n as *const J)).copied();
        let mut refs: Vec<Vec<(&'static str, usize)>> = vec![];
        for node in order {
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
            if let Some((key, _)) = refs[i].iter().find(|(_, t)| group[*t] == group[i]) {
                let r = node.get(key).and_then(J::str).unwrap_or("");
                return Err(format!("{key} {r:?} leads back to itself for the same value, so its check would never end"));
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

    /// The pattern in the checker's spelling.
    fn pattern(&self, p: &str) -> std::result::Result<String, String> {
        let ours = js_pattern(p).map_err(|e| format!("the pattern {p:?} is not a JavaScript regular expression: {e}"))?;
        self.patterns.borrow_mut().push((ours.clone(), p.to_owned()));
        Ok(ours)
    }

    /// The schema for the checker: the patterns in its spelling, and no `$schema`, since the draft is settled. `known`:
    /// in a place the draft defines, where a bad pattern is an error; elsewhere it is one only if a reference leads there.
    fn adapt(&self, node: &'a J, known: bool) -> std::result::Result<Value, String> {
        let J::Map(m) = node else { return Ok(plain(node)) };
        let mut out = Map::new();
        for (k, v) in m {
            if k == "$schema" {
                continue;
            }
            let known = known && (k != "$defs" || !self.old());
            if known && k == "enum" && self.draft == Draft::Draft4 {
                // the checker's own draft 4 leaves this out
                let rule = serde_json::json!({"minItems": 1, "uniqueItems": true});
                jsonschema::draft4::validate(&rule, &plain(v)).map_err(|e| e.to_string())?;
            }
            let pattern = |p: &String| self.pattern(p).or_else(|e| if known { Err(e) } else { Ok(p.clone()) });
            let v = match v {
                J::Str(p) if k == "pattern" => Value::String(pattern(p)?),
                J::Map(m) if k == "patternProperties" => {
                    let mut named = Map::new();
                    for (p, x) in m {
                        named.insert(pattern(p)?, self.adapt(x, known)?);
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
            out.insert(k.clone(), v);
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

/// The schema as its draft's own schema is to judge it: the patterns and references, which are checked here, in a
/// spelling every format takes.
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

/// A JavaScript pattern in the checker's engine, which reads its classes, escapes and lone braces another way. The empty
/// lookahead in front keeps the checker from translating it as well: its own translation stops at any lookaround.
fn js_pattern(p: &str) -> std::result::Result<String, String> {
    let mut r = Js { c: p.chars().collect(), at: 0 };
    let mut out = String::from(PLAIN);
    while let Some(c) = r.next() {
        match c {
            '\\' => r.outside(&mut out)?,
            '[' => r.class(&mut out)?,
            '.' => out.push_str(r"[^\n\r\x{2028}\x{2029}]"),
            '{' => match r.count() {
                Some(count) => out.push_str(&count),
                None => literal('{', &mut out),
            },
            '(' | ')' | '|' | '^' | '$' | '*' | '+' | '?' => {
                out.push(c);
                // a group's name or kind is not text
                if c == '(' && r.peek() == Some('?') {
                    out.push_str(&r.take(|c| !matches!(c, ')' | ':' | '=' | '!' | '>')));
                    out.extend(r.next());
                }
            }
            c => literal(c, &mut out),
        }
    }
    Ok(out)
}

struct Js {
    c: Vec<char>,
    at: usize,
}

enum Esc {
    Char(char),
    /// The inside of a character class, and whether it is negated.
    Set(String, bool),
}

const PLAIN: &str = "(?=)";
const DIGIT: &str = "0-9";
const WORD: &str = "0-9A-Za-z_";
const SPACE: &str = r"\t-\r\x20\x{a0}\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}\x{feff}";

impl Js {
    fn peek(&self) -> Option<char> {
        self.c.get(self.at).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek();
        self.at += usize::from(c.is_some());
        c
    }

    fn take(&mut self, f: impl Fn(&char) -> bool) -> String {
        let s: String = self.c[self.at..].iter().take_while(|c| f(c)).collect();
        self.at += s.chars().count();
        s
    }

    /// `{n}`, `{n,}` or `{n,m}` after its brace; any other brace is text.
    fn count(&mut self) -> Option<String> {
        let start = self.at;
        let inside = self.take(|c| c.is_ascii_digit() || *c == ',');
        if self.next() == Some('}') && inside.starts_with(|c: char| c.is_ascii_digit()) && inside.matches(',').count() < 2 {
            return Some(format!("{{{inside}}}"));
        }
        self.at = start;
        None
    }

    /// After a backslash outside a class.
    fn outside(&mut self, out: &mut String) -> std::result::Result<(), String> {
        let edge = |first: &str, second: &str| format!("(?:(?<=[{WORD}])(?{first}[{WORD}])|(?<![{WORD}])(?{second}[{WORD}]))");
        match self.peek() {
            Some('b') => out.push_str(&edge("!", "=")),
            Some('B') => out.push_str(&edge("=", "!")),
            Some('1'..='9') => {
                out.push_str(&format!("(?:\\{})", self.take(char::is_ascii_digit)));
                return Ok(());
            }
            Some('k') => {
                self.at += 1;
                let name = self.take(|c| *c != '>');
                self.next().filter(|_| name.starts_with('<')).ok_or(r"\k needs a <name>")?;
                out.push_str(&format!(r"\k{name}>"));
                return Ok(());
            }
            _ => {
                match self.escape()? {
                    Esc::Char(c) => literal(c, out),
                    Esc::Set(s, negated) => out.push_str(&format!("[{}{s}]", if negated { "^" } else { "" })),
                }
                return Ok(());
            }
        }
        self.at += 1;
        Ok(())
    }

    /// After a backslash, what means the same in a class and outside.
    fn escape(&mut self) -> std::result::Result<Esc, String> {
        let c = self.next().ok_or("it ends in a backslash")?;
        Ok(match c {
            'd' | 'D' => Esc::Set(DIGIT.into(), c == 'D'),
            'w' | 'W' => Esc::Set(WORD.into(), c == 'W'),
            's' | 'S' => Esc::Set(SPACE.into(), c == 'S'),
            'p' | 'P' => {
                let name = self.take(|c| *c != '}');
                self.next().filter(|_| name.starts_with('{')).ok_or(r"\p needs a {name}")?;
                Esc::Set(format!(r"\p{name}}}"), c == 'P')
            }
            'f' => Esc::Char('\u{c}'),
            'n' => Esc::Char('\n'),
            'r' => Esc::Char('\r'),
            't' => Esc::Char('\t'),
            'v' => Esc::Char('\u{b}'),
            '0' if !self.peek().is_some_and(|c| c.is_ascii_digit()) => Esc::Char('\0'),
            'c' => {
                let letter = self.next().filter(char::is_ascii_alphabetic).ok_or(r"\c needs a letter")?;
                Esc::Char(char::from(letter as u8 % 32))
            }
            'x' => Esc::Char(self.hex(2).and_then(char::from_u32).ok_or(r"\x needs two hex digits")?),
            'u' => Esc::Char(self.unicode().ok_or(r"\u needs four hex digits or {a code point}")?),
            c if c.is_alphanumeric() => return Err(format!("\\{c} is no escape")),
            c => Esc::Char(c),
        })
    }

    fn hex(&mut self, n: usize) -> Option<u32> {
        let digits: String = self.c.get(self.at..self.at + n)?.iter().collect();
        let value = digits.bytes().all(|b| b.is_ascii_hexdigit()).then(|| u32::from_str_radix(&digits, 16).ok())??;
        self.at += n;
        Some(value)
    }

    fn unicode(&mut self) -> Option<char> {
        if self.peek() == Some('{') {
            self.at += 1;
            let digits = self.take(char::is_ascii_hexdigit);
            return self.next().filter(|c| *c == '}').and_then(|_| char::from_u32(u32::from_str_radix(&digits, 16).ok()?));
        }
        let first = self.hex(4)?;
        if !(0xd800..0xdc00).contains(&first) {
            return char::from_u32(first);
        }
        let low = (self.next() == Some('\\') && self.next() == Some('u')).then(|| self.hex(4))??;
        char::decode_utf16([first as u16, low as u16]).next()?.ok()
    }

    /// After a class's opening bracket.
    fn class(&mut self, out: &mut String) -> std::result::Result<(), String> {
        let negated = self.peek() == Some('^');
        self.at += usize::from(negated);
        if self.peek() == Some(']') {
            self.at += 1;
            out.push_str(if negated { r"[\s\S]" } else { r"[^\s\S]" });
            return Ok(());
        }
        let one = |r: &mut Js| match r.next().ok_or("a [ is never closed")? {
            '\\' if r.peek() == Some('b') => {
                r.at += 1;
                Ok(Esc::Char('\u{8}'))
            }
            '\\' => r.escape(),
            c => Ok(Esc::Char(c)),
        };
        out.push_str(if negated { "[^" } else { "[" });
        while self.peek() != Some(']') {
            let lo = one(self)?;
            let range = self.peek() == Some('-') && self.c.get(self.at + 1).is_some_and(|c| *c != ']');
            match lo {
                Esc::Char(lo) if range => {
                    self.at += 1;
                    match one(self)? {
                        Esc::Char(hi) if lo <= hi => out.push_str(&format!("\\x{{{:x}}}-\\x{{{:x}}}", lo as u32, hi as u32)),
                        Esc::Char(hi) => return Err(format!("the range {lo}-{hi} is out of order")),
                        Esc::Set(..) => return Err("a range ends in a class".into()),
                    }
                }
                Esc::Set(..) if range => return Err("a range starts with a class".into()),
                Esc::Char(c) => literal(c, out),
                Esc::Set(s, false) => out.push_str(&s),
                Esc::Set(s, true) => out.push_str(&format!("[^{s}]")),
            }
        }
        self.at += 1;
        out.push(']');
        Ok(())
    }
}

fn literal(c: char, out: &mut String) {
    if c.is_ascii_alphanumeric() || !c.is_ascii() {
        out.push(c);
    } else {
        out.push_str(&format!("\\x{{{:x}}}", c as u32));
    }
}
