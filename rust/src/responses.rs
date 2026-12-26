//! OpenAI's Responses API, stateless, over the chat path. Nothing is stored: the client sends the whole conversation in
//! `input` every time, the reasoning, messages and calls of earlier answers included. Codex CLI is the first client.
use crate::contract::Event;
use crate::convert::{Chat, LATE_NOTE, effort_kwargs};
use crate::error::{Error, Result};
use crate::json;
use crate::openai::{now, random_hex};
use crate::service::{Done, Out};
use crate::structured::{Validator, prepare_format};
use crate::value::{J, py_float, py_strip};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rustc_hash::FxHashMap;
use unicode_properties::{GeneralCategory as Gc, UnicodeGeneralCategory};

/// Our own reasoning replay strings; others' are ignored. Base64, not encrypted: the client already holds the text.
pub const ENCRYPTED_PREFIX: &str = "strata.r1:";
const UNSUPPORTED: Option<&str> = Some("unsupported_parameter");

/// The request read and checked: everything before the prompt is planned.
pub struct Request {
    pub chat: Chat,
    /// The request with the shared max tokens filled in; also the sampling fields.
    pub req: J,
    pub validator: Option<Validator>,
    /// Hosted tools left out because this server cannot run them.
    pub skipped: Vec<String>,
    /// What the assembler needs from the tools: opaque to the caller.
    pub tools: ToolNames,
}

#[derive(Clone, Default)]
pub struct ToolNames {
    /// By the name the model sees.
    names: FxHashMap<String, Tool>,
    /// The strict function tools' argument checks: the engine has no grammar, so a strict call is checked afterwards.
    strict: FxHashMap<String, Validator>,
}

#[derive(Clone)]
struct Tool {
    namespace: J,
    name: String,
    custom: bool,
}

/// `effort`: the server's default level; `max_tokens`: the shared Chat settings' own.
pub fn read(req: &J, effort: Option<&str>, max_tokens: Option<i128>) -> Result<Request> {
    read_with(req, effort, max_tokens, &effort_kwargs)
}

/// `read` with the reading of a thinking level given.
pub fn read_with(req: &J, effort: Option<&str>, max_tokens: Option<i128>, levels: &dyn Fn(&J) -> Result<J>) -> Result<Request> {
    check_request(req)?;
    let messages = input_messages(req)?;
    let (tools, names, skipped) = request_tools(req)?;
    let kwargs = template_kwargs(req, effort, levels)?;
    let (messages, validator) = text_format(req)
        .and_then(|format| prepare_format(format.as_ref(), messages, tools.truthy()))
        .map_err(|e| param(e.to_string().replace("response_format", "text.format"), "text.format"))?;
    let strict = call_validators(req, &names).map_err(|e| param(e.to_string(), "tools"))?;
    let mut req = req.clone();
    if let Some(n) = max_tokens.filter(|_| field(&req, "max_output_tokens").is_null()) {
        req.set("max_output_tokens", J::Int(n));
    }
    Ok(Request { chat: Chat { messages, tools, kwargs }, req, validator, skipped, tools: ToolNames { names, strict } })
}

/// `{"error": {"message", "type", "param", "code"}}`
pub fn error_body(message: &str, kind: &str, param: Option<&str>, code: Option<&str>) -> J {
    let error = [("message", J::from(message)), ("type", J::from(kind)), ("param", J::from(param)), ("code", J::from(code))];
    J::obj([("error", J::obj(error))])
}

fn param(message: impl Into<String>, param: impl Into<String>) -> Error {
    Error::Param { message: message.into(), param: Some(param.into()), code: None }
}

fn param_code(message: impl Into<String>, param: impl Into<String>, code: Option<&str>) -> Error {
    Error::Param { message: message.into(), param: Some(param.into()), code: code.map(str::to_owned) }
}

/// JSON of the wrong shape where no check names the field.
fn malformed(what: String) -> Error {
    Error::invalid(format!("the request is malformed (TypeError: {what})"))
}

const NULL: &J = &J::Null;

/// Python's d.get(key)
fn field<'a>(v: &'a J, key: &str) -> &'a J {
    v.get(key).unwrap_or(NULL)
}

/// Python's name of a value's type.
fn py_type(v: &J) -> &'static str {
    match v {
        J::Null => "NoneType",
        J::Bool(_) => "bool",
        J::Int(_) => "int",
        J::Float(_) => "float",
        J::Str(_) => "str",
        J::List(_) => "list",
        J::Map(_) => "dict",
    }
}

/// repr(v)
pub(crate) fn py_repr(v: &J) -> String {
    let join = |items: Vec<String>| items.join(", ");
    match v {
        J::Null => "None".into(),
        J::Bool(b) => if *b { "True" } else { "False" }.into(),
        J::Int(i) => i.to_string(),
        J::Float(f) if f.is_nan() => "nan".into(),
        J::Float(f) if f.is_infinite() => if *f > 0.0 { "inf" } else { "-inf" }.into(),
        J::Float(f) => {
            let mut s = String::new();
            py_float(*f, &mut s);
            s
        }
        J::Str(s) => {
            let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
            let mut out = String::from(quote);
            for c in s.chars() {
                let hidden = matches!(
                    c.general_category(),
                    Gc::Control
                        | Gc::Format
                        | Gc::Surrogate
                        | Gc::PrivateUse
                        | Gc::Unassigned
                        | Gc::LineSeparator
                        | Gc::ParagraphSeparator
                        | Gc::SpaceSeparator
                );
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => out.extend(['\\', c]),
                    ' ' => out.push(' '),
                    c if hidden && (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
                    c if hidden && (c as u32) < 0x10000 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c if hidden => out.push_str(&format!("\\U{:08x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push(quote);
            out
        }
        J::List(l) => format!("[{}]", join(l.iter().map(py_repr).collect())),
        J::Map(m) => format!("{{{}}}", join(m.iter().map(|(k, v)| format!("{}: {}", py_repr(&J::from(k.as_str())), py_repr(v))).collect())),
    }
}

/// str(v)
fn py_str(v: &J) -> String {
    v.str().map_or_else(|| py_repr(v), str::to_owned)
}

/// `for x in v or []`: a string's characters and an object's keys are no objects, so they only count.
fn items(v: &J) -> Result<Vec<J>> {
    Ok(match v {
        v if !v.truthy() => vec![],
        J::List(l) => l.clone(),
        J::Str(s) => s.chars().map(|c| J::from(c.to_string())).collect(),
        J::Map(m) => m.iter().map(|(k, _)| J::from(k.as_str())).collect(),
        v => return Err(malformed(format!("'{}' object is not iterable", py_type(v)))),
    })
}

/// "".join(parts)
fn join(parts: &[&J]) -> Result<String> {
    let mut out = String::new();
    for (i, p) in parts.iter().enumerate() {
        let not_text = || malformed(format!("sequence item {i}: expected str instance, {} found", py_type(p)));
        out.push_str(p.str().ok_or_else(not_text)?);
    }
    Ok(out)
}

/// A message's (or a tool output's) content in the template's form: a string, or text and image parts.
fn content(content: &J, at: &str) -> Result<J> {
    let l = match content {
        J::Null => return Ok(J::from("")),
        J::Str(_) => return Ok(content.clone()),
        J::List(l) => l,
        _ => return Err(param("expected a string or an array of content parts", at)),
    };
    let text = |t: &J| J::obj([("type", J::from("text")), ("text", if t.truthy() { t.clone() } else { J::from("") })]);
    let mut parts = vec![];
    let mut image = false;
    for (j, part) in l.iter().enumerate() {
        if part.str().is_some() {
            parts.push(J::obj([("type", J::from("text")), ("text", part.clone())]));
            continue;
        }
        if part.map().is_none() {
            return Err(param("expected a content part object", format!("{at}[{j}]")));
        }
        match field(part, "type").str() {
            Some("input_text" | "output_text" | "text" | "summary_text" | "reasoning_text") => parts.push(text(field(part, "text"))),
            Some("refusal") => parts.push(text(field(part, "refusal"))),
            Some("input_image" | "image_url") => {
                let url = field(part, "image_url");
                if !url.truthy() {
                    let m = "only images given as image_url (a data: or http(s) URL) are supported; this server keeps no files";
                    return Err(param_code(m, format!("{at}[{j}]"), UNSUPPORTED));
                }
                let url = if url.map().is_some() { field(url, "url") } else { url };
                let source = if url.truthy() { url.clone() } else { J::from("") };
                parts.push(J::obj([("type", J::from("image")), ("source", source)]));
                image = true;
            }
            _ => {
                let kind = py_repr(field(part, "type"));
                let m = format!("content parts of type {kind} are not supported (text and images are)");
                return Err(param_code(m, format!("{at}[{j}].type"), UNSUPPORTED));
            }
        }
    }
    if image {
        return Ok(J::List(parts));
    }
    join(&parts.iter().map(|p| field(p, "text")).collect::<Vec<_>>()).map(J::Str)
}

/// The thinking a reasoning item carries: its reasoning_text content, else our own encrypted_content. A summary alone,
/// or another server's encrypted_content, carries none that can go back into the prompt.
fn reasoning_text(item: &J, at: &str) -> Result<String> {
    let parts = items(field(item, "content"))?;
    let texts: Vec<&J> = parts.iter().filter(|p| matches!(field(p, "type").str(), Some("reasoning_text" | "text"))).collect();
    if !texts.is_empty() {
        let empty = J::from("");
        return join(&texts.iter().map(|p| Some(field(p, "text")).filter(|t| t.truthy()).unwrap_or(&empty)).collect::<Vec<_>>());
    }
    let Some(b64) = field(item, "encrypted_content").str().and_then(|e| e.strip_prefix(ENCRYPTED_PREFIX)) else {
        return Ok(String::new());
    };
    let text = STANDARD.decode(b64).ok().and_then(|b| String::from_utf8(b).ok()).and_then(|s| json::loads(&s).ok());
    text.and_then(|v| v.get("text").and_then(J::str).map(str::to_owned)).ok_or_else(|| {
        let m = "this reasoning item's encrypted_content is damaged";
        param_code(m, format!("{at}.encrypted_content"), Some("invalid_encrypted_content"))
    })
}

/// A function_call's arguments (a JSON string) as the mapping the template renders. Arguments that are not a JSON object
/// (a call the output ended inside) are kept as text rather than refusing the whole conversation.
fn arguments(raw: &J, at: &str) -> Result<J> {
    let s = match raw {
        J::Map(_) => return Ok(raw.clone()),
        J::Null => return Ok(J::Map(vec![])),
        J::Str(s) if py_strip(s).is_empty() => return Ok(J::Map(vec![])),
        J::Str(s) => s,
        _ => return Err(param("function_call arguments must be a JSON string", at)),
    };
    Ok(match json::loads(s) {
        Ok(v @ J::Map(_)) => v,
        Ok(v) => J::obj([("arguments", v)]),
        Err(_) => J::obj([("arguments", raw.clone())]),
    })
}

/// The messages while the input is read: the calls' ids beside them, for the order of the results.
#[derive(Default)]
struct Reading {
    messages: Vec<J>,
    /// Each message's own call_id (a tool result), and its calls' (an assistant turn).
    ids: Vec<(J, Vec<J>)>,
    /// Reasoning waiting for the assistant turn it belongs to.
    thinking: Vec<String>,
    /// The assistant message the next function_call joins.
    open: Option<usize>,
}

impl Reading {
    fn push(&mut self, message: J, call_id: J) {
        self.messages.push(message);
        self.ids.push((call_id, vec![]));
    }

    fn other(&mut self, message: J, call_id: J) {
        self.push(message, call_id);
        self.open = None;
        self.thinking.clear();
    }

    fn turn(&mut self, text: String) -> usize {
        let mut m = J::obj([("role", J::from("assistant")), ("content", J::from(text))]);
        if !self.thinking.is_empty() {
            m.set("reasoning_content", J::from(self.thinking.concat()));
            self.thinking.clear();
        }
        self.push(m, J::Null);
        self.open = Some(self.messages.len() - 1);
        self.messages.len() - 1
    }
}

/// `instructions` + `input` as the chat template's messages.
pub fn input_messages(req: &J) -> Result<Vec<J>> {
    let mut r = Reading::default();
    let instructions = field(req, "instructions");
    if !matches!(instructions, J::Null) && instructions.str() != Some("") {
        r.push(J::obj([("role", J::from("system")), ("content", content(instructions, "instructions")?)]), J::Null);
    }
    let one;
    let input = match field(req, "input") {
        J::Null => {
            let m = "input is required: a string or an array of input items";
            return Err(param_code(m, "input", Some("missing_required_parameter")));
        }
        J::List(l) => l.as_slice(),
        s @ J::Str(_) => {
            one = [J::obj([("type", J::from("message")), ("role", J::from("user")), ("content", s.clone())])];
            &one
        }
        _ => return Err(param("input must be a string or an array of input items", "input")),
    };
    for (i, item) in input.iter().enumerate() {
        read_item(&mut r, item, &format!("input[{i}]"))?;
    }
    order_tool_results(&mut r)?;
    let mut messages = r.messages;
    // leading system/developer messages (Codex: instructions, then its developer message) become one system message at
    // the start; later ones become user messages in place: a system message there is one the template refuses
    let lead = |m: &J| field(m, "role").str() == Some("system") && field(m, "content").str().is_some();
    let n = messages.iter().take_while(|m| lead(m)).count();
    if n > 1 {
        let texts: Vec<&str> = messages[..n].iter().filter_map(|m| field(m, "content").str()).collect();
        let system = J::obj([("role", J::from("system")), ("content", J::from(texts.join("\n\n")))]);
        messages.splice(..n, [system]);
    }
    for m in messages.iter_mut().skip(1).filter(|m| field(m, "role").str() == Some("system")) {
        m.set("role", J::from("user"));
        m.set(LATE_NOTE, J::Bool(true));
    }
    Ok(messages)
}

fn read_item(r: &mut Reading, item: &J, at: &str) -> Result<()> {
    if item.map().is_none() {
        return Err(param("expected an input item object", at));
    }
    let given = field(item, "type");
    let kind = match given.str() {
        _ if !given.truthy() => if item.get("role").is_some() { "message" } else { "" },
        k => k.unwrap_or(""),
    };
    match kind {
        "message" => {
            let role = field(item, "role");
            let Some(name @ ("user" | "assistant" | "system" | "developer")) = role.str() else {
                return Err(param(format!("unknown message role {}", py_repr(role)), format!("{at}.role")));
            };
            let content = content(field(item, "content"), &format!("{at}.content"))?;
            if name == "assistant" {
                let text = match &content {
                    J::List(l) => join(&l.iter().filter(|p| field(p, "type").str() == Some("text")).map(|p| field(p, "text")).collect::<Vec<_>>())?,
                    c => c.str().unwrap_or("").to_owned(),
                };
                r.turn(text);
            } else {
                let role = if name == "developer" { "system" } else { name };
                r.other(J::obj([("role", J::from(role)), ("content", content)]), J::Null);
            }
        }
        "reasoning" => {
            let text = reasoning_text(item, at)?;
            if !text.is_empty() {
                // thinking starts a new model turn
                let written = |m: &J| m.get("tool_calls").is_some() || field(m, "content").truthy();
                if r.open.is_some_and(|i| written(&r.messages[i])) {
                    r.open = None;
                }
                r.thinking.push(text);
            }
        }
        "function_call" | "custom_tool_call" => {
            let Some(name) = field(item, "name").str().filter(|n| !n.is_empty()) else {
                return Err(param("a function_call needs a name", format!("{at}.name")));
            };
            let namespace = field(item, "namespace");
            let name = if namespace.truthy() { format!("{}.{name}", py_str(namespace)) } else { name.to_owned() };
            let args = if kind == "function_call" {
                arguments(field(item, "arguments"), &format!("{at}.arguments"))?
            } else {
                J::obj([("input", J::from(field(item, "input").str().unwrap_or("")))])
            };
            let turn = match r.open.filter(|_| r.thinking.is_empty()) {
                Some(i) => i,
                None => r.turn(String::new()),
            };
            let call = J::obj([("function", J::obj([("name", J::from(name)), ("arguments", args)]))]);
            if let J::Map(m) = &mut r.messages[turn] {
                match m.iter_mut().find(|(k, _)| k == "tool_calls") {
                    Some((_, J::List(calls))) => calls.push(call),
                    _ => m.push(("tool_calls".to_owned(), J::List(vec![call]))),
                }
            }
            r.ids[turn].1.push(field(item, "call_id").clone());
        }
        "function_call_output" | "custom_tool_call_output" => {
            let out = match field(item, "output") {
                out @ J::Map(_) => J::from(json::dumps(out)), // some clients send a JSON result as an object
                out => content(out, &format!("{at}.output"))?,
            };
            r.other(J::obj([("role", J::from("tool")), ("content", out)]), field(item, "call_id").clone());
        }
        "additional_tools" => {} // tools the client adds as an input item: see request_tools
        "item_reference" => {
            let m = "item references need stored responses, and this server keeps none: send the items themselves";
            return Err(param_code(m, at, UNSUPPORTED));
        }
        _ => {
            let kind = if given.truthy() { py_repr(given) } else { "None".into() };
            return Err(param_code(format!("input items of type {kind} are not supported"), format!("{at}.type"), UNSUPPORTED));
        }
    }
    Ok(())
}

/// The template places tool results by position: each run of tool messages is put in the order of the calls of the
/// assistant turn before it (a client may send the results in the order they finished).
fn order_tool_results(r: &mut Reading) -> Result<()> {
    let is_tool = |m: &J| field(m, "role").str() == Some("tool");
    let hashable = |id: &J| match id {
        J::List(_) | J::Map(_) => Err(malformed(format!("cannot use '{0}' as a dict key (unhashable type: '{0}')", py_type(id)))),
        _ => Ok(()),
    };
    let mut i = 0;
    while i < r.messages.len() {
        if !is_tool(&r.messages[i]) {
            i += 1;
            continue;
        }
        let n = r.messages[i..].iter().take_while(|m| is_tool(m)).count();
        let order: &[J] = if i > 0 { &r.ids[i - 1].1 } else { &[] };
        order.iter().filter(|id| id.truthy()).chain(r.ids[i..i + n].iter().map(|(id, _)| id)).try_for_each(hashable)?;
        let rank = |id: &J| order.iter().rposition(|x| id.truthy() && x == id).unwrap_or(order.len());
        let mut run: Vec<(usize, J)> = (i..i + n).map(|k| (rank(&r.ids[k].0), std::mem::take(&mut r.messages[k]))).collect();
        run.sort_by_key(|(rank, _)| *rank);
        for (k, (_, m)) in run.into_iter().enumerate() {
            r.messages[i + k] = m;
        }
        i += n;
    }
    Ok(())
}

/// The template's tools (J::Null: none), what each name the model sees stands for, and the hosted tools left out.
fn request_tools(req: &J) -> Result<(J, FxHashMap<String, Tool>, Vec<String>)> {
    let (mut tools, mut names, mut skipped) = (vec![], FxHashMap::default(), vec![]);
    let mut given = match field(req, "tools") {
        J::List(l) => l.clone(),
        t if t.truthy() => return Err(param("tools must be an array", "tools")),
        _ => vec![],
    };
    // `additional_tools` input items carry more definitions; they join the request's own, and an item without a usable
    // array adds nothing
    for item in field(req, "input").list().unwrap_or(&[]) {
        if field(item, "type").str() == Some("additional_tools") {
            given.extend_from_slice(field(item, "tools").list().unwrap_or(&[]));
        }
    }
    for (i, tool) in given.iter().enumerate() {
        let at = format!("tools[{i}]");
        if tool.map().is_none() {
            return Err(param("expected a tool object", at));
        }
        match field(tool, "type").str() {
            Some(kind @ ("function" | "custom")) => add_tool(tool, kind == "custom", &at, NULL, NULL, &mut tools, &mut names)?,
            Some("namespace") => {
                for (j, member) in items(field(tool, "tools"))?.iter().enumerate() {
                    let at = format!("{at}.tools[{j}]");
                    let custom = match member.get("type").map(J::str) {
                        None if member.map().is_some() => false,
                        Some(Some("function")) => false,
                        Some(Some("custom")) => true,
                        _ => return Err(param("a namespace holds function tools", at)),
                    };
                    add_tool(member, custom, &at, field(tool, "name"), field(tool, "description"), &mut tools, &mut names)?;
                }
            }
            Some(kind) => skipped.push(kind.to_owned()), // the model cannot run hosted tools: left out
            None => return Err(param("a tool needs a type", format!("{at}.type"))),
        }
    }
    let none = tools.is_empty() || field(req, "tool_choice").str() == Some("none");
    Ok((if none { J::Null } else { J::List(tools) }, names, skipped))
}

fn add_tool(tool: &J, custom: bool, at: &str, namespace: &J, about: &J, tools: &mut Vec<J>, names: &mut FxHashMap<String, Tool>) -> Result<()> {
    let Some(name) = field(tool, "name").str().filter(|n| !n.is_empty()) else {
        return Err(param("a tool needs a name", format!("{at}.name")));
    };
    let flat = if namespace.truthy() { format!("{}.{name}", py_str(namespace)) } else { name.to_owned() };
    let mut description = Some(field(tool, "description")).filter(|d| d.truthy()).cloned().unwrap_or_else(|| J::from(""));
    let text = |d: &J| match d {
        J::Str(s) => Ok(s.clone()),
        J::List(_) => Err(malformed("can only concatenate list (not \"str\") to list".into())),
        d => Err(malformed(format!("unsupported operand type(s) for +: '{}' and 'str'", py_type(d)))),
    };
    if about.truthy() {
        let more = match &description {
            J::Str(s) if s.is_empty() => String::new(),
            J::Str(s) => format!("\n\n{s}"),
            d => return Err(malformed(format!("can only concatenate str (not \"{}\") to str", py_type(d)))),
        };
        description = J::from(text(about)? + &more);
    }
    let params = if custom {
        // free-form text, maybe in a grammar the model reads
        let format = field(tool, "format");
        let definition = field(format, "definition");
        if field(format, "type").str() == Some("grammar") && definition.truthy() {
            let syntax = format.get("syntax").map_or(String::new(), py_str);
            let grammar = format!("\n\nThe input must follow this {syntax} grammar:\n{}", py_str(definition));
            let add = |e: Error| Error::invalid(e.to_string().replace("for +:", "for +=:"));
            description = J::from(text(&description).map_err(add)? + &grammar);
        }
        let input = J::obj([("type", J::from("string")), ("description", J::from("the raw input"))]);
        J::obj([("type", J::from("object")), ("properties", J::obj([("input", input)])), ("required", J::List(vec![J::from("input")]))])
    } else {
        parameters(tool)
    };
    tools.push(J::obj([("name", J::from(flat.as_str())), ("description", description), ("parameters", params)]));
    let entry = Tool { namespace: namespace.clone(), name: name.to_owned(), custom };
    if namespace.truthy() {
        // Qwen writes Codex's MCP tools as `mcp__server__tool` (the flat name it learned), not `mcp__server.tool`: map
        // that spelling back as well
        names.insert(flat, entry.clone());
        names.entry(format!("{}__{name}", py_str(namespace))).or_insert(entry);
    } else {
        names.insert(flat, entry);
    }
    Ok(())
}

fn parameters(tool: &J) -> J {
    let none = || J::obj([("type", J::from("object")), ("properties", J::Map(vec![]))]);
    Some(field(tool, "parameters")).filter(|p| p.truthy()).cloned().unwrap_or_else(none)
}

/// The checks of the request's own strict function tools, top level or in a namespace, by the name the model sees.
fn call_validators(req: &J, names: &FxHashMap<String, Tool>) -> Result<FxHashMap<String, Validator>> {
    let mut strict = J::Map(vec![]);
    for tool in field(req, "tools").list().unwrap_or(&[]) {
        match field(tool, "type").str() {
            Some("function") if field(tool, "strict").truthy() => strict.set(&py_str(field(tool, "name")), tool.clone()),
            Some("namespace") => {
                for member in items(field(tool, "tools"))?.iter().filter(|m| field(m, "strict").truthy()) {
                    strict.set(&format!("{}.{}", py_str(field(tool, "name")), py_str(field(member, "name"))), member.clone());
                }
            }
            _ => {}
        }
    }
    let mut out = FxHashMap::default();
    for (flat, tool) in strict.map().unwrap_or(&[]).iter().filter(|(flat, _)| names.contains_key(flat)) {
        let bad = |e: Error| Error::invalid(format!("tool {} parameters: {e}", py_repr(&J::from(flat.as_str()))));
        out.insert(flat.clone(), Validator::of_schema(&parameters(tool)).map_err(bad)?);
    }
    Ok(out)
}

/// `text.format` as the chat path's response_format (None: plain text).
fn text_format(req: &J) -> Result<Option<J>> {
    let text = field(req, "text");
    if !text.is_null() && text.map().is_none() {
        return Err(Error::invalid("text must be an object"));
    }
    let format = field(text, "format");
    if format.is_null() {
        return Ok(None);
    }
    if format.map().is_none() {
        return Err(Error::invalid("text.format must be an object"));
    }
    let kind = field(format, "type");
    match kind.str() {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(J::obj([("type", kind.clone())]))),
        Some("json_schema") => {
            let spec = ["name", "schema", "strict", "description"].into_iter().filter_map(|k| Some((k.to_owned(), format.get(k)?.clone())));
            Ok(Some(J::obj([("type", kind.clone()), ("json_schema", J::Map(spec.collect()))])))
        }
        _ if kind.is_null() => Ok(None),
        _ => Err(Error::invalid("text.format.type must be text, json_object or json_schema")),
    }
}

/// What this stateless server cannot do, refused before anything runs.
fn check_request(req: &J) -> Result<()> {
    let refused = [
        (
            "previous_response_id",
            "this server keeps no responses (stateless): send the whole conversation in input instead of previous_response_id",
        ),
        ("conversation", "this server keeps no conversations (stateless): send the whole conversation in input"),
        ("background", "background responses are not supported: use stream or wait for the answer"),
        ("prompt", "stored prompt templates are not supported: send instructions and input"),
    ];
    if let Some((key, why)) = refused.into_iter().find(|(key, _)| field(req, key).truthy()) {
        return Err(param_code(why, key, UNSUPPORTED));
    }
    if !matches!(field(req, "max_output_tokens"), J::Null | J::Int(1..)) {
        return Err(param("max_output_tokens must be a positive whole number", "max_output_tokens"));
    }
    if !matches!(field(req, "reasoning"), J::Null | J::Map(_)) {
        return Err(param("reasoning must be an object", "reasoning"));
    }
    Ok(())
}

/// The thinking settings, read as on the chat path: Responses' reasoning.effort, and the vLLM extensions clients written
/// for vLLM send here too, a flat "reasoning_effort" (which wins) and "chat_template_kwargs".
fn template_kwargs(req: &J, shared: Option<&str>, levels: &dyn Fn(&J) -> Result<J>) -> Result<J> {
    let levels = |v: &J| levels(v).map_err(|e| param(e.to_string(), "reasoning.effort"));
    let flat = field(req, "reasoning_effort");
    let effort = if flat.truthy() { flat } else { field(field(req, "reasoning"), "effort") };
    let mut kwargs = if effort.is_null() { levels(&J::from(shared))? } else { levels(effort)? };
    for (k, v) in field(req, "chat_template_kwargs").map().unwrap_or(&[]) {
        if k == "enable_thinking" && !v.truthy() {
            kwargs = J::obj([("enable_thinking", J::Bool(false))]);
        } else if k == "reasoning_effort" && kwargs.get("enable_thinking").is_none() {
            for (k, v) in levels(v)?.map().unwrap_or(&[]) {
                kwargs.set(k, v.clone());
            }
        }
    }
    Ok(kwargs)
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Reasoning,
    Message,
    Function,
    Custom,
}

/// One output item.
struct Item {
    kind: Kind,
    id: String,
    status: &'static str,
    /// The thinking, the answer, or a call's arguments or input.
    text: String,
    /// A message's text part is there.
    part: bool,
    /// A call's own: the call_id, the name the client knows, the namespace, and the name the model wrote.
    call_id: String,
    name: String,
    namespace: J,
    flat: String,
    encrypted: Option<String>,
}

impl Item {
    fn new(kind: Kind) -> Item {
        let prefix = match kind {
            Kind::Reasoning => "rs",
            Kind::Message => "msg",
            Kind::Function => "fc",
            Kind::Custom => "ctc",
        };
        Item {
            kind,
            id: new_id(prefix),
            status: "in_progress",
            text: String::new(),
            part: false,
            call_id: String::new(),
            name: String::new(),
            namespace: J::Null,
            flat: String::new(),
            encrypted: None,
        }
    }

    fn is_call(&self) -> bool {
        matches!(self.kind, Kind::Function | Kind::Custom)
    }

    fn text_part(&self) -> J {
        let empty = || J::List(vec![]);
        J::obj([("type", J::from("output_text")), ("text", J::from(self.text.as_str())), ("annotations", empty()), ("logprobs", empty())])
    }

    fn json(&self) -> J {
        let text = || J::from(self.text.as_str());
        let head = |kind: &str| J::obj([("id", J::from(self.id.as_str())), ("type", J::from(kind)), ("status", J::from(self.status))]);
        match self.kind {
            Kind::Reasoning => {
                let mut v = head("reasoning");
                v.set("summary", J::List(vec![]));
                v.set("content", J::List(vec![J::obj([("type", J::from("reasoning_text")), ("text", text())])]));
                if let Some(e) = &self.encrypted {
                    v.set("encrypted_content", J::from(e.as_str()));
                }
                v
            }
            Kind::Message => {
                let mut v = head("message");
                v.set("role", J::from("assistant"));
                v.set("content", J::List(if self.part { vec![self.text_part()] } else { vec![] }));
                v
            }
            Kind::Function | Kind::Custom => {
                let (kind, key) = if self.kind == Kind::Custom { ("custom_tool_call", "input") } else { ("function_call", "arguments") };
                let mut v = head(kind);
                v.set("call_id", J::from(self.call_id.as_str()));
                v.set("name", J::from(self.name.as_str()));
                v.set(key, text());
                if self.namespace.truthy() {
                    v.set("namespace", self.namespace.clone());
                }
                v
            }
        }
    }
}

fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", random_hex())
}

/// One response: its output items and its typed events. The non-streamed answer is the `response` of the last event, so
/// both modes are the same items.
pub struct Assembler {
    tools: ToolNames,
    encrypted: bool,
    /// The structured answer's check; its text is held until then.
    validator: Option<Validator>,
    held: String,
    prompt_tokens: usize,
    seq: u64,
    items: Vec<Item>,
    /// The last item is still being written.
    open: bool,
    /// A tool call was made: this turn is not the final answer.
    called: bool,
    /// Without its output, which `items` has.
    response: J,
}

impl Assembler {
    pub fn new(r: &Request, model: &str, prompt_tokens: usize) -> Assembler {
        let req = &r.req;
        let or = |key: &str, other: J| req.get(key).cloned().unwrap_or(other);
        let truthy_or = |key: &str, other: J| Some(field(req, key)).filter(|v| v.truthy()).cloned().unwrap_or(other);
        let reasoning = field(req, "reasoning");
        let plain = || J::obj([("format", J::obj([("type", J::from("text"))]))]);
        let include = field(req, "include").list().unwrap_or(&[]);
        let response = J::obj([
            ("id", J::from(new_id("resp"))),
            ("object", J::from("response")),
            ("created_at", J::from(now())),
            ("status", J::from("in_progress")),
            ("background", J::Bool(false)),
            ("error", J::Null),
            ("incomplete_details", J::Null),
            ("instructions", field(req, "instructions").clone()),
            ("max_output_tokens", field(req, "max_output_tokens").clone()),
            ("model", J::from(model)),
            ("output", J::List(vec![])),
            ("parallel_tool_calls", or("parallel_tool_calls", J::Bool(true))),
            ("previous_response_id", J::Null),
            ("reasoning", J::obj([("effort", field(reasoning, "effort").clone()), ("summary", field(reasoning, "summary").clone())])),
            ("store", J::Bool(false)),
            ("temperature", field(req, "temperature").clone()),
            ("text", Some(field(req, "text")).filter(|t| t.map().is_some()).cloned().unwrap_or_else(plain)),
            ("tool_choice", or("tool_choice", J::from("auto"))),
            ("tools", truthy_or("tools", J::List(vec![]))),
            ("top_p", field(req, "top_p").clone()),
            ("truncation", J::from("disabled")),
            ("usage", J::Null),
            ("user", J::Null),
            ("metadata", truthy_or("metadata", J::Map(vec![]))),
        ]);
        Assembler {
            tools: r.tools.clone(),
            encrypted: include.iter().any(|i| i.str() == Some("reasoning.encrypted_content")),
            validator: r.validator.clone(),
            held: String::new(),
            prompt_tokens,
            seq: 0,
            items: vec![],
            open: false,
            called: false,
            response,
        }
    }

    fn event<const N: usize>(&mut self, kind: &str, data: [(&str, J); N]) -> J {
        let head = [("type", J::from(kind)), ("sequence_number", J::from(self.seq))];
        self.seq += 1;
        J::Map(head.into_iter().chain(data).map(|(k, v)| (k.to_owned(), v)).collect())
    }

    /// An event about the last item's text.
    fn about<const N: usize>(&mut self, kind: &str, data: [(&str, J); N]) -> J {
        let at = self.items.len().saturating_sub(1);
        let id = self.items.last().map(|i| J::from(i.id.as_str()));
        let head = [("type", J::from(kind)), ("sequence_number", J::from(self.seq)), ("item_id", J::from(id)), ("output_index", J::from(at))];
        self.seq += 1;
        J::Map(head.into_iter().chain(data).map(|(k, v)| (k.to_owned(), v)).collect())
    }

    fn snapshot(&mut self, kind: &str) -> J {
        let mut response = self.response.clone();
        response.set("output", J::List(self.items.iter().map(Item::json).collect()));
        self.event(kind, [("response", response)])
    }

    pub fn start(&mut self) -> Vec<J> {
        vec![self.snapshot("response.created"), self.snapshot("response.in_progress")]
    }

    /// The keep-alive that clients count as activity: SSE comments are not events, and Codex's idle timer ignores them.
    pub fn in_progress(&mut self) -> J {
        self.snapshot("response.in_progress")
    }

    fn current(&mut self) -> Option<&mut Item> {
        self.items.last_mut().filter(|_| self.open)
    }

    fn is_open(&self, kind: Kind) -> bool {
        self.open && self.items.last().is_some_and(|i| i.kind == kind)
    }

    fn open(&mut self, item: Item, out: &mut Vec<J>) {
        let (at, shown, message) = (self.items.len(), item.json(), item.kind == Kind::Message);
        self.items.push(item);
        self.open = true;
        out.push(self.event("response.output_item.added", [("output_index", J::from(at)), ("item", shown)]));
        if message {
            let item = &mut self.items[at];
            item.part = true;
            let part = item.text_part();
            out.push(self.about("response.content_part.added", [("content_index", J::Int(0)), ("part", part)]));
        }
    }

    fn close(&mut self, status: &'static str, out: &mut Vec<J>) {
        let encrypted = self.encrypted;
        let Some(item) = self.current() else { return };
        item.status = status;
        let (kind, part, name) = (item.kind, item.text_part(), J::from(item.name.as_str()));
        let text = J::from(item.text.as_str());
        if kind == Kind::Reasoning && encrypted {
            let whole = json::dumps(&J::obj([("text", text.clone())]));
            item.encrypted = Some(format!("{ENCRYPTED_PREFIX}{}", STANDARD.encode(whole)));
        }
        let (at, shown) = (self.items.len() - 1, self.items[self.items.len() - 1].json());
        self.open = false;
        let index = || ("content_index", J::Int(0));
        match kind {
            Kind::Message => {
                out.push(self.about("response.output_text.done", [index(), ("text", text), ("logprobs", J::List(vec![]))]));
                out.push(self.about("response.content_part.done", [index(), ("part", part)]));
            }
            Kind::Reasoning => out.push(self.about("response.reasoning_text.done", [index(), ("text", text)])),
            Kind::Function => out.push(self.about("response.function_call_arguments.done", [("name", name), ("arguments", text)])),
            Kind::Custom => out.push(self.about("response.custom_tool_call_input.done", [("input", text)])),
        }
        out.push(self.event("response.output_item.done", [("output_index", J::from(at)), ("item", shown)]));
    }

    /// Adds to the open item's text, and says so.
    fn write(&mut self, text: &str, out: &mut Vec<J>) {
        let Some(item) = self.current() else { return };
        item.text.push_str(text);
        let (kind, delta, index) = (item.kind, ("delta", J::from(text)), ("content_index", J::Int(0)));
        out.push(match kind {
            Kind::Reasoning => self.about("response.reasoning_text.delta", [index, delta]),
            Kind::Message => self.about("response.output_text.delta", [index, delta, ("logprobs", J::List(vec![]))]),
            Kind::Function => self.about("response.function_call_arguments.delta", [delta]),
            Kind::Custom => self.about("response.custom_tool_call_input.delta", [delta]),
        });
    }

    fn open_call(&mut self, id: &str, name: &str, out: &mut Vec<J>) {
        self.close("completed", out);
        // The first call of a JSON-format turn: this turn is not the final answer, so what the model wrote before the
        // call goes out as it is, ahead of the call, and the schema is checked on the turn that ends in text.
        if !std::mem::replace(&mut self.called, true) {
            let held = std::mem::take(&mut self.held);
            self.release(&held, out);
        }
        let tool = self.tools.names.get(name).cloned();
        let tool = tool.unwrap_or_else(|| Tool { namespace: J::Null, name: name.to_owned(), custom: false });
        let mut item = Item::new(if tool.custom { Kind::Custom } else { Kind::Function });
        (item.call_id, item.name, item.namespace, item.flat) = (id.to_owned(), tool.name, tool.namespace, name.to_owned());
        self.open(item, out);
    }

    /// The call this id is of is the open item.
    fn in_call(&self, id: &str) -> bool {
        self.open && self.items.last().is_some_and(|i| i.is_call() && i.call_id == id)
    }

    /// A held structured answer (or the words written beside a tool call) as one message item.
    fn release(&mut self, text: &str, out: &mut Vec<J>) {
        if py_strip(text).is_empty() {
            return;
        }
        self.open(Item::new(Kind::Message), out);
        self.write(text, out);
        self.close("completed", out);
    }

    /// Checks a structured answer and strict calls at Out::Done. A cancelled request ends without its last events.
    pub fn push(&mut self, out: &Out) -> Result<Vec<J>> {
        let mut evs = vec![];
        let ev = match out {
            Out::Ping => return Ok(evs),
            Out::Done(d) if d.finish == "cancel" => return Ok(evs),
            Out::Done(d) => return self.finish(d),
            Out::Event(ev) => ev,
        };
        match ev {
            Event::Reasoning(t) | Event::Content(t) if t.is_empty() => {}
            Event::Reasoning(t) => {
                if !self.is_open(Kind::Reasoning) {
                    self.close("completed", &mut evs);
                    self.open(Item::new(Kind::Reasoning), &mut evs);
                }
                self.write(t, &mut evs);
            }
            Event::Content(t) if self.validator.is_some() => {
                self.close("completed", &mut evs); // sent once it is checked
                self.held.push_str(t);
            }
            Event::Content(t) => {
                if !self.is_open(Kind::Message) {
                    self.close("completed", &mut evs);
                    self.open(Item::new(Kind::Message), &mut evs);
                }
                self.write(t, &mut evs);
            }
            Event::ToolStart { id, name } => self.open_call(id, name, &mut evs),
            Event::ToolArgs { id, text } => {
                // a custom tool's input is sent whole, at its end
                if self.in_call(id) && self.is_open(Kind::Function) {
                    self.write(text, &mut evs);
                }
            }
            Event::ToolCall(c) => {
                if !self.in_call(&c.id) {
                    // a call that was not announced while written
                    self.open_call(&c.id, &c.name, &mut evs);
                    if self.is_open(Kind::Function) {
                        self.write(&json::dumps(&c.arguments), &mut evs);
                    }
                }
                if self.is_open(Kind::Custom) {
                    let input = c.arguments.get("input").and_then(J::str).map(str::to_owned);
                    self.write(&input.unwrap_or_else(|| json::dumps(&c.arguments)), &mut evs);
                }
                self.close("completed", &mut evs);
            }
        }
        Ok(evs)
    }

    fn finish(&mut self, d: &Done) -> Result<Vec<J>> {
        let mut out = vec![];
        let length = d.finish == "length";
        // a call still open was cut off: incomplete, whatever the finish
        let unfinished = self.current().is_some_and(|i| i.is_call());
        self.close(if length || unfinished { "incomplete" } else { "completed" }, &mut out);
        if !length {
            self.check_calls(unfinished)?;
        }
        if let Some(v) = &self.validator {
            let held = std::mem::take(&mut self.held);
            let text = if self.called { held } else { v.check(&held, &d.finish)? }; // beside a tool call: as written
            self.release(&text, &mut out);
        }
        let (n, prompt) = (d.completion_tokens, self.prompt_tokens);
        let usage = J::obj([
            ("input_tokens", J::from(prompt)),
            ("input_tokens_details", J::obj([("cached_tokens", J::from(d.reused.min(prompt as u64)))])),
            ("output_tokens", J::from(n)),
            ("output_tokens_details", J::obj([("reasoning_tokens", J::from(d.reasoning_tokens))])),
            ("total_tokens", J::from(prompt + n)),
        ]);
        self.response.set("usage", usage);
        self.response.set("status", J::from(if length { "incomplete" } else { "completed" }));
        if length {
            self.response.set("incomplete_details", J::obj([("reason", J::from("max_output_tokens"))]));
        } else {
            self.response.set("completed_at", J::from(now()));
        }
        out.push(self.snapshot(if length { "response.incomplete" } else { "response.completed" }));
        Ok(out)
    }

    /// Strict tools: each call's arguments against the tool's schema, so a violation fails the request loudly instead of
    /// reaching the client as valid.
    fn check_calls(&self, unfinished: bool) -> Result<()> {
        if self.tools.strict.is_empty() {
            return Ok(());
        }
        if unfinished {
            return Err(Error::Structured("the reply ended inside a function call".into()));
        }
        for item in self.items.iter().filter(|i| i.kind == Kind::Function) {
            if let Some(v) = self.tools.strict.get(&item.flat) {
                v.check(&item.text, "stop").map_err(|e| Error::Structured(format!("{} arguments: {e}", item.name)))?;
            }
        }
        Ok(())
    }

    /// An error after the stream started, when the HTTP status is already sent.
    pub fn failed(&mut self, message: &str, code: &str) -> J {
        if let Some(item) = self.current() {
            item.status = "incomplete";
            self.open = false;
        }
        self.response.set("status", J::from("failed"));
        self.response.set("error", J::obj([("code", J::from(code)), ("message", J::from(message))]));
        self.snapshot("response.failed")
    }
}

/// The last event's response (J::Null after a cancelled request, whose last event has none).
pub fn collect(events: &[J]) -> J {
    events.last().and_then(|e| e.get("response")).cloned().unwrap_or_default()
}
