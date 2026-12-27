//! A request's messages and tools in the template's shape.
use crate::error::Result;
use crate::fields::{array, flag, given, missing, name, object, objects, refuse, text, under, unsupported, whole, wrong};
use crate::json::{dumps, loads};
use crate::value::J;
use std::sync::{Mutex, PoisonError};

/// The message key of a note added after the conversation, which the next turn's prompt may not carry.
pub const LATE_NOTE: &str = "strata_late_note";

/// A thinking budget's names in a request, the first before the second.
pub const OWN_BUDGETS: [&str; 2] = ["reasoning_budget_tokens", "thinking_budget_tokens"];

/// What the template renders: the messages, the flat tools (J::Null: none), and the template kwargs (a J::Map) in the
/// client's thinking levels.
#[derive(Clone, Debug)]
pub struct Chat {
    pub messages: Vec<J>,
    pub tools: J,
    pub kwargs: J,
    /// The tools the model hears of only where a tool's result refers to them (Anthropic's `defer_loading`).
    pub deferred: Vec<J>,
    /// Hosted tools left out because this server cannot run them.
    pub skipped: Vec<String>,
}

impl Chat {
    /// Every tool the model may call, whether the prompt starts with it or not.
    pub fn callable(&self) -> Vec<J> {
        self.tools.list().unwrap_or(&[]).iter().chain(&self.deferred).cloned().collect()
    }

    pub fn without_tools(&mut self) {
        self.tools = J::Null;
        self.deferred.clear();
    }
}

/// What the request asks of the reply's calls.
#[derive(Clone, Default)]
pub struct Calls {
    /// The opening of the call the reply must make: the end of the prompt without thinking, written once the thinking is
    /// over with it.
    pub force: Option<String>,
    /// The reply ends with its first call.
    pub single: bool,
}

/// A piece of a message's content.
pub(crate) enum Part {
    Text(String),
    /// Text of the server's own, on lines of its own.
    Note(String),
    Image(Picture),
}

/// Where a message's picture is.
#[derive(Clone, Debug, PartialEq)]
pub enum Picture {
    /// A data: URL, an http(s) URL or a local file's path.
    Source(String),
    /// An uploaded file, and the request's field that names it.
    Uploaded { id: String, at: String },
}

impl Picture {
    /// The file that the field `key` of what is at `at` names.
    pub(crate) fn uploaded(v: &J, key: &str, at: &str) -> Result<Picture> {
        Ok(Picture::Uploaded { id: name(v, key, at)?.to_owned(), at: under(at, key) })
    }

    fn item(self) -> J {
        match self {
            Picture::Source(source) => J::obj([("type", "image".into()), ("source", source.into())]),
            Picture::Uploaded { id, at } => J::obj([("type", "image".into()), ("file_id", id.into()), ("at", at.into())]),
        }
    }

    /// None: the content's item is no picture.
    pub fn of(item: &J) -> Option<Picture> {
        let text = |k: &str| item.get(k).and_then(J::str).map(str::to_owned);
        if item.get("type").and_then(J::str) != Some("image") {
            return None;
        }
        text("source").map(Picture::Source).or_else(|| Some(Picture::Uploaded { id: text("file_id")?, at: text("at")? }))
    }
}

/// What stands in the prompt for a part that cannot be read. Not a refusal: clients send the whole history again, so one
/// would end the conversation; and not nothing: the model would go on looking for what the user says is there.
pub(crate) fn omitted(what: &str) -> Part {
    Part::Note(format!("[{what} omitted: this server reads only text and images]"))
}

/// A message's content for the template: a string when there is no image, else its text and image items in order.
pub(crate) fn content_of(parts: Vec<Part>) -> J {
    let item = |text: String| J::obj([("type", "text".into()), ("text", text.into())]);
    let (mut items, mut text, mut note) = (vec![], String::new(), false);
    for part in parts {
        match part {
            Part::Text(t) if t.is_empty() => {}
            Part::Text(t) => {
                if note && !t.starts_with('\n') {
                    text.push('\n');
                }
                text.push_str(&t);
                note = false;
            }
            Part::Note(t) => {
                if !text.is_empty() && !text.ends_with('\n') {
                    text.push('\n');
                }
                text.push_str(&t);
                note = true;
            }
            Part::Image(picture) => {
                if !text.is_empty() {
                    items.push(item(std::mem::take(&mut text)));
                }
                items.push(picture.item());
                note = false;
            }
        }
    }
    if items.is_empty() {
        return text.into();
    }
    if !text.is_empty() {
        items.push(item(text));
    }
    J::List(items)
}

/// The pictures in prompt order.
pub fn images_of(messages: &[J]) -> Vec<Picture> {
    let items = messages.iter().filter_map(|m| m.get("content")?.list()).flatten();
    items.filter_map(Picture::of).collect()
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

fn none_if_empty(tools: Vec<J>) -> J {
    if tools.is_empty() { J::Null } else { J::List(tools) }
}

fn tool_name(tool: &J) -> String {
    tool.get("name").and_then(J::str).unwrap_or("").to_owned()
}

/// A call's arguments from a client's history as the object the template renders. Text that is no JSON object is kept
/// under "arguments": a reply that `max_tokens` cut inside a call leaves such text in the history.
pub fn tool_arguments(raw: &str) -> J {
    if raw.trim().is_empty() {
        return J::Map(vec![]);
    }
    match loads(raw) {
        Ok(v @ J::Map(_)) => v,
        _ => J::obj([("arguments", raw.into())]),
    }
}

fn call_of(name: &str, arguments: J, id: Option<&str>) -> J {
    let mut call = J::obj([("function", J::obj([("name", name.into()), ("arguments", arguments)]))]);
    if let Some(id) = id {
        call.set("id", id.into());
    }
    call
}

/// The request's messages, with their paths.
fn messages_of(req: &J) -> Result<Vec<(String, &J)>> {
    let list = array(req, "messages", "")?.ok_or_else(|| missing("messages"))?;
    if list.is_empty() {
        return Err(refuse("messages", "messages must not be empty"));
    }
    objects(list, "messages")
}

fn chat_part(part: &J, at: &str) -> Result<Part> {
    Ok(match name(part, "type", at)? {
        "text" => Part::Text(text(part, "text", at)?.unwrap_or("").to_owned()),
        "refusal" => Part::Text(text(part, "refusal", at)?.unwrap_or("").to_owned()),
        "image_url" => {
            let image = object(part, "image_url", at)?.ok_or_else(|| missing(&under(at, "image_url")))?;
            Part::Image(Picture::Source(name(image, "url", &under(at, "image_url"))?.to_owned()))
        }
        "file" => {
            let here = under(at, "file");
            match object(part, "file", at)? {
                // the only part of this API that takes an id, and only pictures have one here
                Some(f) if given(f, "file_id").is_some() => {
                    if given(f, "file_data").is_some() {
                        return Err(refuse(&here, "a file has a file_id or file_data, not both"));
                    }
                    Part::Image(Picture::uploaded(f, "file_id", &here)?)
                }
                Some(f) => omitted(text(f, "filename", &here)?.unwrap_or("a file")),
                None => omitted("a file"),
            }
        }
        "input_audio" => omitted("a recording"),
        kind => return Err(refuse(&under(at, "type"), format!("content parts of type {kind:?} are not part of this API: text, image_url, file and input_audio are"))),
    })
}

fn chat_message(m: &J, at: &str, first: bool) -> Result<J> {
    let role = match name(m, "role", at)? {
        "developer" => "system",
        role @ ("system" | "user" | "assistant" | "tool") => role,
        role => return Err(refuse(&under(at, "role"), format!("unknown message role {role:?}: system, developer, user, assistant or tool"))),
    };
    let here = under(at, "content");
    let content = match m.get("content") {
        // null is what a reply without words says of itself, and clients send it back
        Some(J::Null) if role == "assistant" => "".into(),
        None if role == "assistant" && ["tool_calls", "refusal", "reasoning_content"].iter().any(|k| given(m, k).is_some()) => "".into(),
        None => return Err(missing(&here)),
        Some(J::Str(s)) => s.as_str().into(),
        Some(J::List(l)) => {
            let parts = objects(l, &here)?.iter().map(|(at, p)| chat_part(p, at)).collect::<Result<Vec<_>>>()?;
            if first && role == "system" && parts.iter().any(|p| matches!(p, Part::Image(_))) {
                return Err(unsupported(&here, "the model takes no image in the system message: send it in a user message"));
            }
            content_of(parts)
        }
        Some(v) => return Err(wrong(&here, "a string or an array of content parts", v)),
    };
    let refusal = text(m, "refusal", at)?.filter(|r| role == "assistant" && !r.is_empty());
    let content = match refusal {
        Some(r) => match content {
            J::Str(s) if s.is_empty() => r.into(),
            J::Str(s) => format!("{s}\n{r}").into(),
            _ => return Err(refuse(&under(at, "refusal"), "a message with images has no refusal")),
        },
        None => content,
    };
    let mut out = J::obj([("role", role.into()), ("content", content)]);
    if role == "tool" {
        out.set("tool_call_id", name(m, "tool_call_id", at)?.into());
    }
    if given(m, "function_call").is_some() {
        return Err(unsupported(&under(at, "function_call"), "function_call is not supported: tool_calls are"));
    }
    if let Some(r) = text(m, "reasoning_content", at)?.filter(|r| !r.is_empty()) {
        if role != "assistant" {
            return Err(refuse(&under(at, "reasoning_content"), "only an assistant message has reasoning_content"));
        }
        out.set("reasoning_content", r.into());
    }
    let calls = array(m, "tool_calls", at)?.unwrap_or(&[]);
    if !calls.is_empty() {
        if role != "assistant" {
            return Err(refuse(&under(at, "tool_calls"), "only an assistant message has tool_calls"));
        }
        let one = |(at, c): &(String, &J)| {
            let here = under(at, "function");
            let function = object(c, "function", at)?.ok_or_else(|| missing(&here))?;
            let arguments = text(function, "arguments", &here)?.ok_or_else(|| missing(&under(&here, "arguments")))?;
            Ok(call_of(name(function, "name", &here)?, tool_arguments(arguments), text(c, "id", at)?))
        };
        out.set("tool_calls", J::List(objects(calls, &under(at, "tool_calls"))?.iter().map(one).collect::<Result<_>>()?));
    }
    Ok(out)
}

fn chat_tools(req: &J) -> Result<Vec<J>> {
    let mut tools = vec![];
    for (at, tool) in objects(array(req, "tools", "")?.unwrap_or(&[]), "tools")? {
        let kind = name(tool, "type", &at)?;
        if kind != "function" {
            return Err(unsupported(&under(&at, "type"), format!("tools of type {kind:?} are not supported: function tools are")));
        }
        let here = under(&at, "function");
        let function = object(tool, "function", &at)?.ok_or_else(|| missing(&here))?;
        check_tool(function, "parameters", &here)?;
        tools.push(function.clone());
    }
    Ok(tools)
}

/// A function tool's fields, whichever API it comes from.
pub(crate) fn check_tool(tool: &J, schema: &str, at: &str) -> Result<()> {
    name(tool, "name", at)?;
    text(tool, "description", at)?;
    object(tool, schema, at)?;
    flag(tool, "strict", at)?;
    Ok(())
}

pub fn openai_to_messages(req: &J) -> Result<Chat> {
    for key in ["functions", "function_call"] {
        if given(req, key).is_some_and(J::truthy) {
            return Err(unsupported(key, format!("{key} is not supported: tools and tool_choice are")));
        }
    }
    if array(req, "modalities", "")?.unwrap_or(&[]).iter().any(|m| m.str() != Some("text")) {
        return Err(unsupported("modalities", "the model answers in text only"));
    }
    let messages = messages_of(req)?;
    let mut messages = messages.iter().enumerate().map(|(i, (at, m))| chat_message(m, at, i == 0)).collect::<Result<Vec<_>>>()?;
    let tools = none_if_empty(stable_tool_order(chat_tools(req)?, &tool_name));
    let kwargs = thinking_kwargs(req, None)?;
    late_system_to_user(&mut messages);
    Ok(Chat { messages, tools, kwargs, deferred: vec![], skipped: vec![] })
}

/// The thinking an OpenAI request asks for: `reasoning_effort`, or `reasoning.effort`, or vLLM's and llama.cpp's
/// `chat_template_kwargs`, whose enable_thinking turns it off whatever the level; `default` when it names none of them.
pub(crate) fn thinking_kwargs(req: &J, default: Option<&str>) -> Result<J> {
    let inside = |key: &str| object(req, key, "").map(|v| v.unwrap_or(&J::Null));
    let (reasoning, more) = (inside("reasoning")?, inside("chat_template_kwargs")?);
    let level = |v: &J, key: &str, at: &str| text(v, key, at)?.map(|l| effort_kwargs(l, &under(at, key))).transpose();
    let levels = [
        level(req, "reasoning_effort", "")?,
        level(reasoning, "effort", "reasoning")?,
        level(more, "reasoning_effort", "chat_template_kwargs")?,
    ];
    let on = flag(more, "enable_thinking", "chat_template_kwargs")?;
    if on == Some(false) {
        return Ok(J::obj([("enable_thinking", false.into())]));
    }
    match (levels.into_iter().flatten().next(), default) {
        (Some(kwargs), _) => Ok(kwargs),
        // asked to think, it does: a default of none gives way
        (None, Some(level)) if on.is_none() || level != "none" => effort_kwargs(level, "reasoning_effort"),
        _ => Ok(J::Map(vec![])),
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

/// The thinking budget of `thinking: {"type": "enabled"}`.
pub fn anthropic_budget(req: &J) -> Result<Option<i128>> {
    let Some(thinking) = object(req, "thinking", "")? else { return Ok(None) };
    let kind = name(thinking, "type", "thinking")?;
    if !["enabled", "disabled", "adaptive"].contains(&kind) {
        return Err(refuse("thinking.type", format!("thinking.type must be enabled, disabled or adaptive, not {kind:?}")));
    }
    let budget = whole(thinking, "budget_tokens", "thinking")?;
    if budget.is_some_and(|n| n < 1) {
        return Err(refuse("thinking.budget_tokens", "thinking.budget_tokens must be at least 1"));
    }
    if kind == "enabled" && budget.is_none() {
        return Err(missing("thinking.budget_tokens"));
    }
    Ok(budget.filter(|_| kind == "enabled"))
}

/// The tools Anthropic runs itself, by the start of their type.
const HOSTED: [&str; 6] = ["web_search_", "web_fetch_", "code_execution_", "tool_search_tool_", "advisor_", "mcp_toolset"];

/// The tools of an Anthropic request: those the prompt starts with, the deferred ones, and the hosted ones left out.
fn anthropic_tools(req: &J) -> Result<(Vec<J>, Vec<J>, Vec<String>)> {
    let (mut tools, mut deferred, mut skipped) = (vec![], vec![], vec![]);
    for (at, tool) in objects(array(req, "tools", "")?.unwrap_or(&[]), "tools")? {
        if let Some(kind) = text(tool, "type", &at)?.filter(|k| *k != "custom") {
            if !HOSTED.iter().any(|h| kind.starts_with(h)) {
                let why = format!("tools of type {kind:?} are not supported: this server has no schema for them, send a tool with an input_schema");
                return Err(unsupported(&under(&at, "type"), why));
            }
            skipped.push(kind.to_owned());
            continue;
        }
        check_tool(tool, "input_schema", &at)?;
        let flat = J::obj([
            ("name", tool.get("name").cloned().unwrap_or_default()),
            ("description", given(tool, "description").cloned().unwrap_or_else(|| "".into())),
            ("parameters", given(tool, "input_schema").cloned().ok_or_else(|| missing(&under(&at, "input_schema")))?),
        ]);
        if flag(tool, "defer_loading", &at)? == Some(true) { deferred.push(flat) } else { tools.push(flat) }
    }
    if skipped.iter().any(|k| k.starts_with("tool_search_tool_")) {
        // the search is Anthropic's own to run: without it the model would never hear of a deferred tool
        tools.append(&mut deferred);
    }
    if tools.is_empty() && !deferred.is_empty() {
        return Err(refuse("tools", "at least one tool must have defer_loading=false: the model could not find the others"));
    }
    Ok((stable_tool_order(tools, &tool_name), deferred, skipped))
}

pub fn anthropic_to_messages(req: &J, think_unasked: bool) -> Result<Chat> {
    let (tools, deferred, skipped) = anthropic_tools(req)?;
    let mut messages = vec![];
    match given(req, "system") {
        None => {}
        Some(J::Str(s)) if s.is_empty() => {}
        Some(J::Str(s)) => messages.push(system_message(s.clone())),
        Some(J::List(l)) => {
            let mut system = String::new();
            for (at, block) in objects(l, "system")? {
                if name(block, "type", &at)? != "text" {
                    return Err(refuse(&under(&at, "type"), "system takes text blocks only"));
                }
                system.push_str(text(block, "text", &at)?.ok_or_else(|| missing(&under(&at, "text")))?);
            }
            if !system.is_empty() {
                messages.push(system_message(system));
            }
        }
        Some(v) => return Err(wrong("system", "a string or an array of text blocks", v)),
    }
    let known: Vec<&J> = tools.iter().chain(&deferred).collect();
    for (at, m) in messages_of(req)? {
        anthropic_message(m, &at, &known, &mut messages)?;
    }
    let budget = anthropic_budget(req)?;
    let config = object(req, "output_config", "")?;
    if config.is_some_and(|c| given(c, "format").is_some()) {
        return Err(unsupported("output_config.format", "output_config.format is not supported on this endpoint: /v1/chat/completions takes a response_format"));
    }
    let effort = config.map(|c| text(c, "effort", "output_config")).transpose()?.flatten();
    let own_budget = OWN_BUDGETS.iter().map(|k| whole(req, k, "")).collect::<Result<Vec<_>>>()?.into_iter().flatten().next().is_some_and(|n| n > 0);
    let thinking = given(req, "thinking");
    let off = || J::obj([("enable_thinking", false.into())]);
    let kwargs = if thinking.and_then(|t| t.get("type")).and_then(J::str) == Some("disabled") {
        off()
    } else if let Some(effort) = effort {
        effort_kwargs(effort, "output_config.effort")?
    } else if let Some(budget) = budget {
        budget_effort(budget)
    } else if thinking.is_none() && !own_budget && !think_unasked {
        // Anthropic's thinking is opt-in: a helper call that allows a few dozen tokens would spend them all thinking
        off()
    } else {
        J::Map(vec![])
    };
    late_system_to_user(&mut messages);
    Ok(Chat { messages, tools: none_if_empty(tools), kwargs, deferred, skipped })
}

fn system_message(text: String) -> J {
    J::obj([("role", "system".into()), ("content", pin_billing_stamp(text).into())])
}

/// An image block's picture.
fn anthropic_image(block: &J, at: &str) -> Result<Part> {
    let here = under(at, "source");
    let source = object(block, "source", at)?.ok_or_else(|| missing(&here))?;
    Ok(Part::Image(match name(source, "type", &here)? {
        "base64" => Picture::Source(format!("data:{};base64,{}", name(source, "media_type", &here)?, name(source, "data", &here)?)),
        "url" => Picture::Source(name(source, "url", &here)?.to_owned()),
        "file" => Picture::uploaded(source, "file_id", &here)?,
        kind => return Err(unsupported(&under(&here, "type"), format!("image sources of type {kind:?} are not supported: base64, url and file are"))),
    }))
}

/// A document's text; one that is no text is said to be left out.
fn document(block: &J, at: &str, out: &mut Vec<Part>) -> Result<()> {
    let here = under(at, "source");
    let source = object(block, "source", at)?.ok_or_else(|| missing(&here))?;
    let title = text(block, "title", at)?.filter(|t| !t.is_empty());
    let kind = name(source, "type", &here)?;
    if kind == "file" {
        return Err(refuse(&under(&here, "file_id"), "a document block cannot name an uploaded file: this server keeps only pictures, which go in an image block"));
    }
    if !matches!(kind, "text" | "content") {
        out.push(omitted(title.unwrap_or("a document")));
        return Ok(());
    }
    out.extend(title.map(|t| Part::Note(t.to_owned())));
    if kind == "text" {
        out.push(Part::Text(text(source, "data", &here)?.ok_or_else(|| missing(&under(&here, "data")))?.to_owned()));
        return Ok(());
    }
    inner_blocks(source, &here, &[], out)
}

/// The `content` of a tool's result or a document: a string or blocks, none if it is not there.
fn inner_blocks(v: &J, at: &str, tools: &[&J], out: &mut Vec<Part>) -> Result<()> {
    let here = under(at, "content");
    match given(v, "content") {
        None => {}
        Some(J::Str(s)) => out.push(Part::Text(s.clone())),
        Some(J::List(l)) => {
            let mut found = vec![];
            for (at, block) in objects(l, &here)? {
                match name(block, "type", &at)? {
                    "tool_reference" => {
                        let tool = name(block, "tool_name", &at)?;
                        let known = tools.iter().find(|t| t.get("name").and_then(J::str) == Some(tool));
                        found.push(dumps(known.ok_or_else(|| refuse(&under(&at, "tool_name"), format!("tool reference {tool:?} not found in the request's tools")))?));
                    }
                    kind => block_part(kind, block, &at, out)?,
                }
            }
            if !found.is_empty() {
                out.push(Part::Note(format!("These functions are available now, called like the others:\n<tools>\n{}\n</tools>", found.join("\n"))));
            }
        }
        Some(v) => return Err(wrong(&here, "a string or an array of content blocks", v)),
    }
    Ok(())
}

/// A block that holds something to read.
fn block_part(kind: &str, block: &J, at: &str, out: &mut Vec<Part>) -> Result<()> {
    let own = |key: &str| text(block, key, at)?.ok_or_else(|| missing(&under(at, key)));
    match kind {
        "text" => out.push(Part::Text(own("text")?.to_owned())),
        "image" => out.push(anthropic_image(block, at)?),
        "document" => document(block, at, out)?,
        "search_result" => {
            out.push(Part::Note(format!("{} ({})", own("title")?, own("source")?)));
            let here = under(at, "content");
            for (at, b) in objects(array(block, "content", at)?.unwrap_or(&[]), &here)? {
                out.push(Part::Note(text(b, "text", &at)?.ok_or_else(|| missing(&under(&at, "text")))?.to_owned()));
            }
        }
        "compaction" => out.push(Part::Text(text(block, "content", at)?.unwrap_or("").to_owned())),
        // another model's, and unreadable to all but it
        "redacted_thinking" => {}
        kind => out.push(omitted(kind)),
    }
    Ok(())
}

/// One message, after the tool results in it, which are messages of their own.
fn anthropic_message(m: &J, at: &str, tools: &[&J], messages: &mut Vec<J>) -> Result<()> {
    let role = name(m, "role", at)?;
    if !["user", "assistant", "system"].contains(&role) {
        return Err(refuse(&under(at, "role"), format!("unknown message role {role:?}: user, assistant or system")));
    }
    let here = under(at, "content");
    let blocks = match given(m, "content") {
        Some(J::Str(s)) => {
            messages.push(J::obj([("role", role.into()), ("content", s.as_str().into())]));
            return Ok(());
        }
        Some(J::List(l)) => objects(l, &here)?,
        Some(v) => return Err(wrong(&here, "a string or an array of content blocks", v)),
        None => return Err(missing(&here)),
    };
    let (mut parts, mut reasoning, mut calls, mut results) = (vec![], String::new(), vec![], 0);
    for (at, block) in &blocks {
        match name(block, "type", at)? {
            kind @ ("thinking" | "tool_use") if role != "assistant" => {
                return Err(refuse(&under(at, "type"), format!("only an assistant message has {kind} blocks")));
            }
            "tool_result" if role != "user" => return Err(refuse(&under(at, "type"), "only a user message has tool_result blocks")),
            "thinking" => reasoning.push_str(text(block, "thinking", at)?.ok_or_else(|| missing(&under(at, "thinking")))?),
            "tool_use" => {
                let input = object(block, "input", at)?.ok_or_else(|| missing(&under(at, "input")))?;
                calls.push(call_of(name(block, "name", at)?, input.clone(), text(block, "id", at)?));
            }
            "tool_result" => {
                let mut inside = vec![];
                if flag(block, "is_error", at)? == Some(true) {
                    inside.push(Part::Note("[this tool call failed]".to_owned()));
                }
                inner_blocks(block, at, tools, &mut inside)?;
                let mut result = J::obj([("role", "tool".into()), ("content", content_of(inside))]);
                result.set("tool_call_id", name(block, "tool_use_id", at)?.into());
                messages.push(result);
                results += 1;
            }
            kind => block_part(kind, block, at, &mut parts)?,
        }
    }
    if results > 0 && results == blocks.len() {
        return Ok(());
    }
    let mut out = J::obj([("role", role.into()), ("content", content_of(parts))]);
    if !reasoning.is_empty() {
        out.set("reasoning_content", reasoning.into());
    }
    if !calls.is_empty() {
        out.set("tool_calls", J::List(calls));
    }
    messages.push(out);
    Ok(())
}

/// The most tokens a request's answer may have, by the first of `keys` it gives.
pub fn token_limit(req: &J, keys: &[&str]) -> Result<Option<i128>> {
    let mut limit = None;
    for key in keys {
        if let Some(n) = whole(req, key, "")? {
            if n < 1 {
                return Err(refuse(key, format!("{key} must be at least 1, not {n}")));
            }
            limit = limit.or(Some(n));
        }
    }
    Ok(limit)
}

/// A thinking level of either API as template kwargs (a J::Map); an unknown one is refused.
pub fn effort_kwargs(level: &str, at: &str) -> Result<J> {
    let level = match level {
        "none" => return Ok(J::obj([("enable_thinking", false.into())])),
        "minimal" | "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "max" => "xhigh",
        _ => return Err(refuse(at, format!("{at} must be none, minimal, low, medium, high, xhigh or max, not {level:?}"))),
    };
    Ok(J::obj([("reasoning_effort", level.into())]))
}

/// Anthropic's thinking budget as a level: under 2K low, under 8K medium, under 24K high, else xhigh.
fn budget_effort(n: i128) -> J {
    let level = if n < 2048 { "low" } else if n < 8192 { "medium" } else if n < 24576 { "high" } else { "xhigh" };
    J::obj([("reasoning_effort", level.into())])
}

/// Which tool the reply must call.
#[derive(Clone, Debug, PartialEq)]
pub enum Choice {
    Auto,
    None,
    Any,
    Named(String),
}

const CHOICE: &str = "tool_choice";

/// The words both OpenAI APIs have for it; None: an object, which each has its own way.
fn choice_word(v: &J) -> Result<Option<Choice>> {
    match v {
        J::Str(s) => match s.as_str() {
            "auto" => Ok(Some(Choice::Auto)),
            "none" => Ok(Some(Choice::None)),
            "required" => Ok(Some(Choice::Any)),
            s => Err(refuse(CHOICE, format!("tool_choice must be none, auto, required or name a tool, not {s:?}"))),
        },
        J::Map(_) => Ok(None),
        v => Err(wrong(CHOICE, "a string or an object", v)),
    }
}

/// Chat completions' tool_choice.
pub fn chat_choice(req: &J) -> Result<Choice> {
    let Some(v) = given(req, CHOICE) else { return Ok(Choice::Auto) };
    if let Some(c) = choice_word(v)? {
        return Ok(c);
    }
    match name(v, "type", CHOICE)? {
        "function" => {
            let f = object(v, "function", CHOICE)?.ok_or_else(|| missing("tool_choice.function"))?;
            Ok(Choice::Named(name(f, "name", "tool_choice.function")?.to_owned()))
        }
        kind => Err(unsupported("tool_choice.type", format!("a tool_choice of type {kind:?} is not supported: function is"))),
    }
}

/// Responses' tool_choice.
pub fn responses_choice(req: &J) -> Result<Choice> {
    let Some(v) = given(req, CHOICE) else { return Ok(Choice::Auto) };
    if let Some(c) = choice_word(v)? {
        return Ok(c);
    }
    match name(v, "type", CHOICE)? {
        "function" | "custom" => Ok(Choice::Named(name(v, "name", CHOICE)?.to_owned())),
        kind => Err(unsupported("tool_choice.type", format!("a tool_choice of type {kind:?} is not supported: function and custom are"))),
    }
}

/// Anthropic's tool_choice, and whether the reply may make only one call.
pub fn anthropic_choice(req: &J) -> Result<(Choice, bool)> {
    let Some(v) = object(req, CHOICE, "")? else { return Ok((Choice::Auto, false)) };
    let choice = match name(v, "type", CHOICE)? {
        "auto" => Choice::Auto,
        "none" => Choice::None,
        "any" => Choice::Any,
        "tool" => Choice::Named(name(v, "name", CHOICE)?.to_owned()),
        kind => return Err(refuse("tool_choice.type", format!("tool_choice.type must be auto, any, tool or none, not {kind:?}"))),
    };
    Ok((choice, flag(v, "disable_parallel_tool_use", CHOICE)? == Some(true)))
}

#[cfg(test)]
mod tests;
