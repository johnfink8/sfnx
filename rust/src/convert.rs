//! A request's messages and tools in the template's shape.
use crate::error::{Error, Result};
use crate::json::{dumps, loads};
use crate::value::{J, py_float, py_space, py_strip};
use std::sync::{Mutex, PoisonError};
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

/// The message key of a note added after the conversation, which the next turn's prompt may not carry.
pub const LATE_NOTE: &str = "strata_late_note";

/// What the template renders: the messages, the flat tools (J::Null: none), and the template kwargs (a J::Map) in the
/// client's thinking levels.
#[derive(Clone, Debug)]
pub struct Chat {
    pub messages: Vec<J>,
    pub tools: J,
    pub kwargs: J,
}

const IMAGE: [&str; 3] = ["image_url", "input_image", "image"];

/// A body that is JSON but the wrong shape, in the words clients know: Python's name for the error and its message.
fn malformed(error: &str, message: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("the request is malformed ({error}: {message})"))
}

fn type_name(v: &J) -> &'static str {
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

fn no_attribute(v: &J, name: &str) -> Error {
    malformed("AttributeError", format!("'{}' object has no attribute '{name}'", type_name(v)))
}

/// repr(v)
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
        J::Str(s) => repr_str(s, out),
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
                repr_str(k, out);
                out.push_str(": ");
                repr(x, out);
            }
            out.push('}');
        }
    }
}

fn repr_str(s: &str, out: &mut String) {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    out.push(quote);
    for c in s.chars() {
        let hidden = || matches!(c.general_category_group(), GeneralCategoryGroup::Other | GeneralCategoryGroup::Separator);
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\\' => out.push_str("\\\\"),
            c if c == quote => out.extend(['\\', c]),
            ' '..='~' => out.push(c),
            c if !hidden() => out.push(c),
            c if (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if (c as u32) < 0x10000 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push_str(&format!("\\U{:08x}", c as u32)),
        }
    }
    out.push(quote);
}

/// str(v)
fn py_str(v: &J) -> String {
    v.str().map_or_else(|| py_repr(v), str::to_owned)
}

/// json.dumps(v), which escapes everything outside printable ASCII.
pub fn py_ascii(v: &J) -> String {
    ascii(&dumps(v))
}

/// JSON text with everything outside printable ASCII escaped.
pub(crate) fn ascii(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    for c in json.chars() {
        match c {
            ' '..='~' => out.push(c),
            c => c.encode_utf16(&mut [0; 2]).iter().for_each(|u| out.push_str(&format!("\\u{u:04x}"))),
        }
    }
    out
}

/// `"".join(parts)`
fn join<'a>(parts: impl IntoIterator<Item = &'a J>) -> Result<String> {
    let mut out = String::new();
    for (i, p) in parts.into_iter().enumerate() {
        let s = p.str().ok_or_else(|| malformed("TypeError", format!("sequence item {i}: expected str instance, {} found", type_name(p))))?;
        out.push_str(s);
    }
    Ok(out)
}

fn kind(part: &J) -> Option<&str> {
    part.get("type").and_then(J::str)
}

fn is_image(part: &J) -> bool {
    kind(part).is_some_and(|k| IMAGE.contains(&k))
}

/// A part read as text: "text", "input_text", or an object that names no type.
fn is_text(part: &J) -> bool {
    match part.get("type") {
        None | Some(J::Null) => part.map().is_some(),
        Some(k) => matches!(k.str(), Some("text" | "input_text")),
    }
}

fn has_image(content: &J) -> bool {
    content.list().is_some_and(|l| l.iter().any(is_image))
}

fn text_of(content: &J) -> Result<String> {
    let empty = J::Str(String::new());
    match content {
        J::Null | J::Map(_) => Ok(String::new()),
        J::Str(s) => Ok(s.clone()),
        J::List(l) => join(l.iter().filter(|p| is_text(p)).map(|p| p.get("text").unwrap_or(&empty))),
        v => Err(malformed("TypeError", format!("'{}' object is not iterable", type_name(v)))),
    }
}

/// An image part's source: a data: URL, an http(s) URL or a local file's path.
fn image_source(part: &J) -> Result<J> {
    let first = |v: Option<&J>| v.filter(|v| v.truthy()).cloned();
    let src = if kind(part) == Some("image") {
        let none = J::Map(vec![]);
        let src = part.get("source").filter(|s| s.truthy()).unwrap_or(&none);
        if src.map().is_none() {
            return Err(no_attribute(src, "get"));
        }
        if kind(src) == Some("base64") {
            let field = |key: &str, default: &str| src.get(key).map_or_else(|| default.to_owned(), py_str);
            return Ok(format!("data:{};base64,{}", field("media_type", "image/png"), field("data", "")).into());
        }
        first(src.get("url")).or_else(|| first(src.get("path")))
    } else {
        match part.get("image_url") {
            Some(J::Map(_)) => first(part.get("image_url").and_then(|u| u.get("url"))),
            url => first(url),
        }
    };
    match src {
        None => Ok("".into()),
        Some(J::Str(s)) => Ok(J::Str(s)),
        Some(v) => Err(no_attribute(&v, "startswith")),
    }
}

/// A message's content for the template: a string when there is no image, else its text and image items in order.
fn parts_of(content: &J) -> Result<J> {
    if !has_image(content) {
        return text_of(content).map(J::Str);
    }
    let mut items = vec![];
    for part in content.list().unwrap_or(&[]) {
        if is_image(part) {
            items.push(J::obj([("type", "image".into()), ("source", image_source(part)?)]));
        } else if let (true, Some(text)) = (is_text(part), part.get("text")) {
            items.push(J::obj([("type", "text".into()), ("text", text.clone())]));
        }
    }
    Ok(J::List(items))
}

/// The content with a "refusal" part as its text. A part of a type this server does not read is left out of the prompt
/// further on, not refused: real clients send files and server tools' blocks next to text the model can answer from.
fn readable(content: Option<&J>) -> J {
    let mut content = content.cloned().unwrap_or_default();
    if let J::List(parts) = &mut content {
        for p in parts.iter_mut().filter(|p| kind(p) == Some("refusal")) {
            let text = p.get("refusal").filter(|r| r.truthy()).cloned().unwrap_or_else(|| "".into());
            *p = J::obj([("type", "text".into()), ("text", text)]);
        }
    }
    content
}

/// The image sources in prompt order.
pub fn images_of(messages: &[J]) -> Vec<String> {
    let items = messages.iter().filter_map(|m| m.get("content")?.list()).flatten();
    items.filter(|p| kind(p) == Some("image")).filter_map(|p| Some(p.get("source")?.str()?.to_owned())).collect()
}

/// The template takes a system message only at the start. A later one (Claude Code's hook context) becomes a user
/// message in its place: merged into the first it would change the prompt's start, and cost the kept prefix every turn.
fn late_system_to_user(messages: &mut [J]) {
    for m in messages.iter_mut().skip(1) {
        if m.get("role").and_then(J::str) == Some("system") {
            m.set("role", "user".into());
            m.set(LATE_NOTE, true.into());
        }
    }
}

/// A list of objects; some clients send it double-encoded, as a JSON string.
fn object_list(value: Option<&J>, name: &str) -> Result<Vec<J>> {
    let value = match value {
        None | Some(J::Null) => return Ok(vec![]),
        Some(J::Str(s)) => loads(s).map_err(|_| Error::Invalid(format!("{name} must be a list of objects (a string was sent that is not JSON)")))?,
        Some(v) => v.clone(),
    };
    match value {
        J::List(l) if l.iter().all(|m| m.map().is_some()) => Ok(l),
        _ => Err(Error::Invalid(format!("{name} must be a list of objects"))),
    }
}

/// Sets of tool names, the least recently seen first, each in the order it first came in.
static TOOL_ORDERS: Mutex<Vec<(Vec<String>, Vec<String>)>> = Mutex::new(vec![]);
const TOOL_ORDERS_MAX: usize = 64;

/// A stable order for a conversation's tools, so a client that shuffles them keeps its cached prefix: a set of names
/// comes back in the order it was first seen. Tools that share a name are left as sent.
pub fn stable_tool_order(mut tools: Vec<J>, name_of: &dyn Fn(&J) -> String) -> Vec<J> {
    let names: Vec<String> = tools.iter().map(name_of).collect();
    let mut set = names.clone();
    set.sort_unstable();
    if tools.len() < 2 || set.windows(2).any(|w| w[0] == w[1]) {
        return tools;
    }
    let order = {
        let mut seen = TOOL_ORDERS.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(i) = seen.iter().position(|(s, _)| *s == set) else {
            seen.push((set, names));
            if seen.len() > TOOL_ORDERS_MAX {
                seen.remove(0);
            }
            return tools;
        };
        let entry = seen.remove(i);
        let order = entry.1.clone();
        seen.push(entry);
        order
    };
    let place: rustc_hash::FxHashMap<&str, usize> = order.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
    tools.sort_by_cached_key(|t| place.get(name_of(t).as_str()).copied());
    tools
}

/// The tool itself: OpenAI wraps it in {"type": "function", "function": {..}}.
fn unwrapped(tool: &J, openai: bool) -> &J {
    if openai && kind(tool) == Some("function") { tool.get("function").unwrap_or(tool) } else { tool }
}

/// A request's tools, unwrapped, each with a name and a schema that is an object if it is there.
fn tool_list(value: Option<&J>, openai: bool) -> Result<Vec<J>> {
    if !value.is_some_and(J::truthy) {
        return Ok(vec![]);
    }
    let (shape, key) = if openai {
        (r#"{"type": "function", "function": {"name": ..., "parameters": {...}}}"#, "parameters")
    } else {
        (r#"{"name": ..., "input_schema": {...}}"#, "input_schema")
    };
    let tools = object_list(value, "tools").map_err(|_| Error::Invalid(format!("tools must be a list of tool objects, each {shape}")))?;
    for (i, t) in tools.iter().enumerate() {
        let tool = unwrapped(t, openai);
        let Some(name) = tool.get("name").and_then(J::str).filter(|n| !n.is_empty()) else {
            return Err(Error::Invalid(format!("tools[{i}] has no name: each tool must be {shape}")));
        };
        if let Some(schema) = tool.get(key).filter(|s| !s.is_null() && s.map().is_none()) {
            return Err(Error::Invalid(format!(
                "tools[{i}] ({name}): \"{key}\" must be an object (the JSON schema of its parameters), not {}",
                type_name(schema)
            )));
        }
    }
    let name_of = |t: &J| unwrapped(t, openai).get("name").and_then(J::str).unwrap_or("").to_owned();
    Ok(stable_tool_order(tools, &name_of).iter().map(|t| unwrapped(t, openai).clone()).collect())
}

fn none_if_empty(tools: Vec<J>) -> J {
    if tools.is_empty() { J::Null } else { J::List(tools) }
}

/// A call's arguments from a client's history as the object the template renders. What is no JSON object (cut-off JSON,
/// a list, a number) is kept as text under "arguments": it must not refuse the whole conversation.
pub fn tool_arguments(raw: Option<&J>) -> J {
    let text = |s: String| J::obj([("arguments", s.into())]);
    match raw {
        None | Some(J::Null) => J::Map(vec![]),
        Some(J::Str(s)) if py_strip(s).is_empty() => J::Map(vec![]),
        Some(J::Str(s)) => match loads(s) {
            Ok(v @ J::Map(_)) => v,
            _ => text(s.clone()),
        },
        Some(v @ J::Map(_)) => v.clone(),
        Some(v) => text(dumps(v)),
    }
}

fn call_of(name: Option<&J>, arguments: Option<&J>, id: Option<&J>) -> J {
    let function = J::obj([("name", name.cloned().unwrap_or_default()), ("arguments", tool_arguments(arguments))]);
    let mut call = J::obj([("function", function)]);
    if let Some(id) = id.filter(|id| !id.is_null()) {
        call.set("id", id.clone());
    }
    call
}

pub fn openai_to_messages(req: &J) -> Result<Chat> {
    let mut messages = vec![];
    for m in object_list(req.get("messages"), "messages")? {
        let mut role = m.get("role").cloned().unwrap_or_default();
        if role.str() == Some("developer") {
            role = "system".into();
        }
        // the system prompt takes text only
        let images = matches!(role.str(), Some("user" | "tool" | "assistant"));
        let content = readable(m.get("content"));
        let content = if images { parts_of(&content)? } else { text_of(&content)?.into() };
        let tool = role.str() == Some("tool");
        let mut out = J::obj([("role", role), ("content", content)]);
        if let Some(id) = m.get("tool_call_id").filter(|id| tool && !id.is_null()) {
            out.set("tool_call_id", id.clone());
        }
        if let Some(r) = m.get("reasoning_content").filter(|r| r.truthy()) {
            out.set("reasoning_content", r.clone());
        }
        if let Some(calls) = m.get("tool_calls").filter(|c| c.truthy()) {
            let mut list = vec![];
            for c in object_list(Some(calls), "tool_calls")? {
                let function = c.get("function").unwrap_or(&c);
                if function.map().is_none() {
                    return Err(Error::invalid("tool_calls must be a list of objects (each with a \"function\" object)"));
                }
                list.push(call_of(function.get("name"), function.get("arguments"), c.get("id")));
            }
            out.set("tool_calls", J::List(list));
        }
        messages.push(out);
    }
    let tools = none_if_empty(tool_list(req.get("tools"), true)?);
    // `false` is a level (thinking off), so only a missing or empty field falls through to the other
    let given = req.get("reasoning_effort").filter(|e| !e.is_null() && e.str() != Some(""));
    let mut kwargs = effort_kwargs(given.or_else(|| req.get("reasoning")?.get("effort")).unwrap_or(&J::Null))?;
    // the vLLM / llama.cpp convention
    if let Some(given) = req.get("chat_template_kwargs").filter(|k| k.truthy()) {
        for (k, v) in given.map().ok_or_else(|| no_attribute(given, "items"))? {
            if k == "enable_thinking" && !v.truthy() {
                kwargs = J::obj([("enable_thinking", false.into())]);
            } else if k == "reasoning_effort" && kwargs.get("enable_thinking").is_none() {
                update(&mut kwargs, effort_kwargs(v)?);
            }
        }
    }
    late_system_to_user(&mut messages);
    Ok(Chat { messages, tools, kwargs })
}

fn update(kwargs: &mut J, more: J) {
    if let J::Map(more) = more {
        more.into_iter().for_each(|(k, v)| kwargs.set(&k, v));
    }
}

const BILLING_HEADER: &str = "x-anthropic-billing-header:";
/// Only stamps that start this early in the system prompt are the header's.
const STAMP_WITHIN: usize = 160;

/// Claude Code's system prompt starts with a header whose `cch` changes on every request and whose version's fourth
/// part changes on every session. Both become f's, as llama.cpp makes them: the kept prefix would end there each turn.
fn pin_billing_stamp(system: String) -> String {
    if !system.starts_with(BILLING_HEADER) {
        return system;
    }
    let chars = |a: usize, b: usize| system[a..b].chars().count();
    let find = |what: &str, from: usize| system[from..].find(what).map(|i| from + i);
    let mut pins = vec![];
    if let Some(at) = find("cch=", BILLING_HEADER.len()).filter(|at| chars(0, *at) <= STAMP_WITHIN) {
        let from = at + "cch=".len();
        if let Some(end) = find(";", from).filter(|end| (1..=16).contains(&chars(from, *end))) {
            pins.push((from, end));
        }
    }
    if let Some(at) = find("cc_version=", 0).filter(|at| chars(0, *at) <= STAMP_WITHIN) {
        let from = at + "cc_version=".len();
        if let Some(end) = find(";", at).filter(|end| from < *end && chars(from, *end) <= 64) {
            if let Some((dot, _)) = system[from..end].match_indices('.').nth(2) {
                pins.push((from + dot + 1, end));
            }
        }
    }
    // a version without its `;` runs on into the cch stamp: the parts are pinned one by one, from the last
    pins.sort_unstable();
    let mut out = String::with_capacity(system.len());
    let mut at = 0;
    for (from, end) in pins {
        let from = from.max(at);
        if from < end {
            out.push_str(&system[at..from]);
            out.extend(std::iter::repeat_n('f', chars(from, end)));
            at = end;
        }
    }
    out + &system[at..]
}

/// The request's thinking budget in tokens, Anthropic's own field: the caller sets it as "reasoning_budget_tokens", which
/// the request may already have, and then wins.
pub fn anthropic_budget(req: &J) -> Option<i128> {
    let thinking = req.get("thinking").filter(|t| kind(t) != Some("disabled"))?;
    let own = req.get("reasoning_budget_tokens").is_some_and(|b| !b.is_null());
    match thinking.get("budget_tokens") {
        Some(J::Int(n)) if *n > 0 && !own => Some(*n),
        _ => None,
    }
}

pub fn anthropic_to_messages(req: &J, think_unasked: bool) -> Result<Chat> {
    let mut messages = vec![];
    if let Some(system) = req.get("system").filter(|s| s.truthy()) {
        let text = pin_billing_stamp(text_of(&readable(Some(system)))?);
        messages.push(J::obj([("role", "system".into()), ("content", text.into())]));
    }
    for m in object_list(req.get("messages"), "messages")? {
        anthropic_message(&m, &mut messages)?;
    }
    let tools = tool_list(req.get("tools"), false)?;
    let tools = tools.iter().map(|t| {
        J::obj([
            ("name", t.get("name").cloned().unwrap_or_default()),
            ("description", t.get("description").cloned().unwrap_or_else(|| "".into())),
            ("parameters", t.get("input_schema").cloned().unwrap_or(J::Map(vec![]))),
        ])
    });
    let tools = none_if_empty(tools.collect());
    let thinking = req.get("thinking").filter(|t| !t.is_null());
    let off = J::obj([("enable_thinking", false.into())]);
    let budget = thinking.and_then(|t| t.get("budget_tokens")).filter(|b| b.truthy());
    let own_budget = anthropic_budget(req).is_some() || req.get("reasoning_budget_tokens").is_some_and(J::truthy);
    let kwargs = if thinking.is_some_and(|t| kind(t) == Some("disabled")) {
        off
    } else if let Some(effort) = req.get("output_config").and_then(|c| c.get("effort")).filter(|e| e.truthy()) {
        effort_kwargs(effort)?
    } else if let Some(budget) = budget {
        budget_effort(budget)?
    } else if thinking.is_none() && !own_budget && !think_unasked {
        // Anthropic's thinking is opt-in: a helper call that allows a few dozen tokens would spend them all thinking
        off
    } else {
        J::Map(vec![])
    };
    late_system_to_user(&mut messages);
    Ok(Chat { messages, tools, kwargs })
}

/// One message, after the tool results in it, which are messages of their own.
fn anthropic_message(m: &J, messages: &mut Vec<J>) -> Result<()> {
    let content = readable(m.get("content"));
    let role = || m.get("role").cloned().ok_or_else(|| malformed("KeyError", "'role'"));
    if let J::Str(_) = content {
        messages.push(J::obj([("role", role()?), ("content", content)]));
        return Ok(());
    }
    let user = m.get("role").and_then(J::str) == Some("user");
    if user && has_image(&content) && !content.list().unwrap_or(&[]).iter().any(|b| kind(b) == Some("tool_result")) {
        messages.push(J::obj([("role", "user".into()), ("content", parts_of(&content)?)]));
        return Ok(());
    }
    let blocks = match &content {
        J::List(l) => l.as_slice(),
        v if !v.truthy() => &[],
        J::Map(_) => return Err(no_attribute(&"".into(), "get")), // its keys, which are text
        v => return Err(malformed("TypeError", format!("'{}' object is not iterable", type_name(v)))),
    };
    let field = |b: &J, key: &str| b.get(key).cloned().unwrap_or_else(|| "".into());
    let (mut text, mut reasoning, mut calls, mut parts) = (vec![], vec![], vec![], vec![]);
    for block in blocks {
        if block.map().is_none() {
            return Err(no_attribute(block, "get"));
        }
        match kind(block) {
            Some("text") => {
                text.push(field(block, "text"));
                parts.push(block.clone());
            }
            Some("thinking") => reasoning.push(field(block, "thinking")),
            Some("tool_use") => calls.push(call_of(block.get("name"), block.get("input"), block.get("id"))),
            Some("tool_result") => {
                // a tool's image reaches the encoder like a user's
                let mut result = J::obj([("role", "tool".into()), ("content", parts_of(&readable(block.get("content")))?)]);
                if let Some(id) = block.get("tool_use_id").filter(|id| !id.is_null()) {
                    result.set("tool_call_id", id.clone());
                }
                messages.push(result);
            }
            _ if is_image(block) => parts.push(block.clone()),
            _ => {}
        }
    }
    if calls.is_empty() && reasoning.is_empty() && parts.is_empty() {
        return Ok(());
    }
    let parts = J::List(parts);
    let role = role()?;
    let content = if has_image(&parts) { parts_of(&parts)? } else { join(&text)?.into() };
    let mut out = J::obj([("role", role), ("content", content)]);
    if !reasoning.is_empty() {
        out.set("reasoning_content", join(&reasoning)?.into());
    }
    if !calls.is_empty() {
        out.set("tool_calls", J::List(calls));
    }
    messages.push(out);
    Ok(())
}

/// A client's reasoning effort as template kwargs (a J::Map); an unknown one is refused.
pub fn effort_kwargs(value: &J) -> Result<J> {
    let off = || J::obj([("enable_thinking", false.into())]);
    match value {
        J::Null => return Ok(J::Map(vec![])),
        J::Str(s) if s.is_empty() => return Ok(J::Map(vec![])),
        J::Bool(false) => return Ok(off()),
        _ => {}
    }
    let level = match py_strip(&py_str(value)).to_lowercase().as_str() {
        "none" | "off" | "minimal" | "disabled" | "false" => return Ok(off()),
        "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "max" | "maximum" => "xhigh",
        _ => return Err(Error::Invalid(format!("unknown reasoning effort {}: use none, low, medium, high or xhigh", py_repr(value)))),
    };
    Ok(J::obj([("reasoning_effort", level.into())]))
}

/// Anthropic's thinking budget as a level: under 2K low, under 8K medium, under 24K high, else xhigh.
fn budget_effort(tokens: &J) -> Result<J> {
    let n = match tokens {
        J::Bool(b) => *b as i128,
        J::Int(n) => *n,
        J::Float(f) if f.is_infinite() => return Err(malformed("OverflowError", "cannot convert float infinity to integer")),
        J::Float(f) if !f.is_nan() => *f as i128,
        J::Str(s) => match whole_number(s) {
            Some(n) => n,
            None => return Ok(J::Map(vec![])),
        },
        _ => return Ok(J::Map(vec![])),
    };
    let level = if n < 2048 { "low" } else if n < 8192 { "medium" } else if n < 24576 { "high" } else { "xhigh" };
    Ok(J::obj([("reasoning_effort", level.into())]))
}

/// int(text), at most i128's size.
fn whole_number(text: &str) -> Option<i128> {
    let s = text.trim_matches(py_space);
    let (minus, digits) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    if !digits.split('_').all(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())) {
        return None;
    }
    let n = digits.bytes().filter(u8::is_ascii_digit).fold(0i128, |n, b| n.saturating_mul(10).saturating_add((b - b'0') as i128));
    Some(if minus { -n } else { n })
}

/// "auto", "none", "required" (any tool), "named" and the tool's name, or "unknown" for a value of neither API.
pub fn tool_choice_of(choice: Option<&J>) -> Result<(String, Option<String>)> {
    let plain = |kind: &str| Ok((kind.to_owned(), None));
    let Some(choice) = choice.filter(|c| !c.is_null()) else { return plain("auto") };
    match choice.str().or_else(|| kind(choice)) {
        Some(k @ ("auto" | "none" | "required")) => plain(k),
        Some("any") if choice.map().is_some() => plain("required"),
        Some("function" | "tool") if choice.map().is_some() => {
            let name = choice.get("function").and_then(|f| f.get("name")).filter(|n| n.truthy()).or_else(|| choice.get("name"));
            match name.and_then(J::str).filter(|n| !n.is_empty()) {
                Some(name) => Ok(("named".to_owned(), Some(name.to_owned()))),
                None => plain("unknown"),
            }
        }
        _ => plain("unknown"),
    }
}

#[cfg(test)]
mod tests;
