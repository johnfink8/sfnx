//! OpenAI's Responses API, stateless, over the chat path. Nothing is stored: the client sends the whole conversation in
//! `input` every time, the reasoning, messages and calls of earlier answers included. Codex CLI is the first client.
use crate::contract::Event;
use crate::convert::{Chat, LATE_NOTE, Part, Picture, check_tool, content_of, omitted, thinking_kwargs, token_limit, tool_arguments};
use crate::error::{Error, Result};
use crate::fields::{array, given, missing, name, object, objects, refuse, text, under, unsupported, wrong};
use crate::json;
use crate::openai::{now, random_hex};
use crate::service::{Done, Out};
use crate::structured::{Validator, prepare_format};
use crate::value::J;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rustc_hash::FxHashMap;

/// Our own reasoning replay strings; others' are ignored. Base64, not encrypted: the client already holds the text.
pub const ENCRYPTED_PREFIX: &str = "strata.r1:";

/// The request read and checked: everything before the prompt is planned.
pub struct Request {
    pub chat: Chat,
    /// The request with the shared max tokens filled in; also the sampling fields.
    pub req: J,
    pub validator: Option<Validator>,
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
    namespace: Option<String>,
    name: String,
    custom: bool,
}

/// `effort`: the server's default level; `max_tokens`: the shared Chat settings' own.
pub fn read(req: &J, effort: Option<&str>, max_tokens: Option<i128>) -> Result<Request> {
    check_request(req)?;
    let messages = input_messages(req)?;
    let given_tools = Given::of(req)?;
    let kwargs = thinking_kwargs(req, effort)?;
    let (messages, validator) =
        text_format(req).and_then(|format| prepare_format(format.as_ref(), messages, !given_tools.tools.is_empty())).map_err(|e| match e {
            Error::Invalid(m) => refuse("text.format", m.replace("response_format", "text.format")),
            Error::Param { message, param, code } => {
                let ours = |s: String| s.replace("response_format.json_schema", "text.format").replace("response_format", "text.format");
                Error::Param { message: ours(message), param: param.map(ours), code }
            }
            e => e,
        })?;
    let mut req = req.clone();
    if let Some(n) = max_tokens.filter(|_| given(&req, "max_output_tokens").is_none()) {
        req.set("max_output_tokens", J::Int(n));
    }
    let Given { tools, names, strict, skipped } = given_tools;
    let tools = if tools.is_empty() { J::Null } else { J::List(tools) };
    Ok(Request { chat: Chat { messages, tools, kwargs, deferred: vec![], skipped }, req, validator, tools: ToolNames { names, strict } })
}

/// `{"error": {"message", "type", "param", "code"}}`
pub fn error_body(message: &str, kind: &str, param: Option<&str>, code: Option<&str>) -> J {
    let error = [("message", J::from(message)), ("type", J::from(kind)), ("param", J::from(param)), ("code", J::from(code))];
    J::obj([("error", J::obj(error))])
}

const NULL: &J = &J::Null;

fn field<'a>(v: &'a J, key: &str) -> &'a J {
    v.get(key).unwrap_or(NULL)
}

fn part(p: &J, at: &str) -> Result<Part> {
    let own = |key: &str| Ok(Part::Text(text(p, key, at)?.ok_or_else(|| missing(&under(at, key)))?.to_owned()));
    match name(p, "type", at)? {
        "input_text" | "output_text" | "text" | "summary_text" | "reasoning_text" => own("text"),
        "refusal" => own("refusal"),
        "input_image" => match (text(p, "image_url", at)?.filter(|u| !u.is_empty()), given(p, "file_id")) {
            (Some(_), Some(_)) => Err(refuse(at, "an input_image has an image_url or a file_id, not both")),
            (Some(url), None) => Ok(Part::Image(Picture::Source(url.to_owned()))),
            (None, Some(_)) => Ok(Part::Image(Picture::uploaded(p, "file_id", at)?)),
            (None, None) => Err(missing(&under(at, "image_url"))),
        },
        "input_file" if given(p, "file_id").is_some() => {
            Err(refuse(&under(at, "file_id"), "an input_file cannot name an uploaded file: this server keeps only pictures, which go in an input_image"))
        }
        "input_file" => Ok(omitted(text(p, "filename", at)?.unwrap_or("a file"))),
        "input_audio" => Ok(omitted("a recording")),
        kind => Err(refuse(&under(at, "type"), format!("content parts of type {kind:?} are not part of this API: input_text, input_image and input_file are"))),
    }
}

/// What is at `key`, a message's content or a tool's output, in pieces.
fn parts(v: &J, key: &str, at: &str) -> Result<Vec<Part>> {
    let here = under(at, key);
    match given(v, key) {
        Some(J::Str(s)) => Ok(vec![Part::Text(s.clone())]),
        Some(J::List(l)) => objects(l, &here)?.iter().map(|(at, p)| part(p, at)).collect(),
        Some(v) => Err(wrong(&here, "a string or an array of content parts", v)),
        None => Err(missing(&here)),
    }
}

/// The thinking a reasoning item carries: its reasoning_text content, else our own encrypted_content. A summary alone,
/// or another server's encrypted_content, carries none that can go back into the prompt.
fn reasoning_text(item: &J, at: &str) -> Result<String> {
    let here = under(at, "content");
    let mut out = String::new();
    for (at, p) in objects(array(item, "content", at)?.unwrap_or(&[]), &here)? {
        if matches!(name(p, "type", &at)?, "reasoning_text" | "text") {
            out.push_str(text(p, "text", &at)?.ok_or_else(|| missing(&under(&at, "text")))?);
        }
    }
    if !out.is_empty() {
        return Ok(out);
    }
    let Some(b64) = text(item, "encrypted_content", at)?.and_then(|e| e.strip_prefix(ENCRYPTED_PREFIX)) else {
        return Ok(String::new());
    };
    let text = STANDARD.decode(b64).ok().and_then(|b| String::from_utf8(b).ok()).and_then(|s| json::loads(&s).ok());
    text.and_then(|v| v.get("text").and_then(J::str).map(str::to_owned)).ok_or_else(|| Error::Param {
        message: "this reasoning item's encrypted_content is damaged".to_owned(),
        param: Some(under(at, "encrypted_content")),
        code: Some("invalid_encrypted_content".to_owned()),
    })
}

/// The messages while the input is read: the calls' ids beside them, for the order of the results.
#[derive(Default)]
struct Reading {
    messages: Vec<J>,
    /// Each message's own call_id (a tool result), and its calls' (an assistant turn).
    ids: Vec<(Option<String>, Vec<String>)>,
    /// Reasoning waiting for the assistant turn it belongs to.
    thinking: Vec<String>,
    /// The assistant message the next function_call joins.
    open: Option<usize>,
}

impl Reading {
    fn push(&mut self, message: J, call_id: Option<String>) {
        self.messages.push(message);
        self.ids.push((call_id, vec![]));
    }

    fn other(&mut self, message: J, call_id: Option<String>) {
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
        self.push(m, None);
        self.open = Some(self.messages.len() - 1);
        self.messages.len() - 1
    }
}

/// `instructions` + `input` as the chat template's messages.
pub fn input_messages(req: &J) -> Result<Vec<J>> {
    let mut r = Reading::default();
    if let Some(s) = text(req, "instructions", "")?.filter(|s| !s.is_empty()) {
        r.push(J::obj([("role", J::from("system")), ("content", J::from(s))]), None);
    }
    let one;
    let input = match given(req, "input") {
        None => return Err(missing("input")),
        Some(J::List(l)) => l.as_slice(),
        Some(s @ J::Str(_)) => {
            one = [J::obj([("role", J::from("user")), ("content", s.clone())])];
            &one
        }
        Some(v) => return Err(wrong("input", "a string or an array of input items", v)),
    };
    if input.is_empty() {
        return Err(refuse("input", "input must not be empty"));
    }
    for (at, item) in objects(input, "input")? {
        read_item(&mut r, item, &at)?;
    }
    order_tool_results(&mut r);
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
    let kind = match text(item, "type", at)? {
        Some(kind) => kind,
        None if item.get("role").is_some() => "message",
        None => return Err(missing(&under(at, "type"))),
    };
    match kind {
        "message" => {
            let role = name(item, "role", at)?;
            if !["user", "assistant", "system", "developer"].contains(&role) {
                return Err(refuse(&under(at, "role"), format!("unknown message role {role:?}: user, assistant, system or developer")));
            }
            let parts = parts(item, "content", at)?;
            let system = matches!(role, "system" | "developer");
            let image = parts.iter().any(|p| matches!(p, Part::Image(_)));
            if image && (role == "assistant" || system && r.messages.is_empty()) {
                let why = "the model takes images in user messages and tool results only";
                return Err(unsupported(&under(at, "content"), why));
            }
            match content_of(parts) {
                J::Str(s) if role == "assistant" => drop(r.turn(s)),
                content => r.other(J::obj([("role", J::from(if system { "system" } else { "user" })), ("content", content)]), None),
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
            let own = name(item, "name", at)?;
            let name = text(item, "namespace", at)?.map_or(own.to_owned(), |n| format!("{n}.{own}"));
            let whole = |key: &str| text(item, key, at)?.ok_or_else(|| missing(&under(at, key)));
            let args = if kind == "function_call" { tool_arguments(whole("arguments")?) } else { J::obj([("input", J::from(whole("input")?))]) };
            let id = call_id(item, at)?;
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
            r.ids[turn].1.push(id);
        }
        "function_call_output" | "custom_tool_call_output" => {
            let out = content_of(parts(item, "output", at)?);
            r.other(J::obj([("role", J::from("tool")), ("content", out)]), Some(call_id(item, at)?));
        }
        "additional_tools" => {} // tools the client adds as an input item: see request_tools
        "item_reference" => return Err(unsupported(at, "item references need stored responses, and this server keeps none: send the items themselves")),
        kind => return Err(unsupported(&under(at, "type"), format!("input items of type {kind:?} are not supported"))),
    }
    Ok(())
}

fn call_id(item: &J, at: &str) -> Result<String> {
    name(item, "call_id", at).map(str::to_owned)
}

/// The template places tool results by position: each run of tool messages is put in the order of the calls of the
/// assistant turn before it (a client may send the results in the order they finished).
fn order_tool_results(r: &mut Reading) {
    let is_tool = |m: &J| field(m, "role").str() == Some("tool");
    let mut i = 0;
    while i < r.messages.len() {
        if !is_tool(&r.messages[i]) {
            i += 1;
            continue;
        }
        let n = r.messages[i..].iter().take_while(|m| is_tool(m)).count();
        let order: &[String] = if i > 0 { &r.ids[i - 1].1 } else { &[] };
        let rank = |id: &Option<String>| order.iter().rposition(|x| Some(x) == id.as_ref()).unwrap_or(order.len());
        let mut run: Vec<(usize, J)> = (i..i + n).map(|k| (rank(&r.ids[k].0), std::mem::take(&mut r.messages[k]))).collect();
        run.sort_by_key(|(rank, _)| *rank);
        for (k, (_, m)) in run.into_iter().enumerate() {
            r.messages[i + k] = m;
        }
        i += n;
    }
}

/// The tools OpenAI runs itself, by the start of their type: this server cannot, so they are left out.
const HOSTED: [&str; 6] = ["web_search", "file_search", "code_interpreter", "image_generation", "mcp", "tool_search"];

/// The request's tools as they are read.
#[derive(Default)]
struct Given {
    /// Flat, as the template takes them.
    tools: Vec<J>,
    names: FxHashMap<String, Tool>,
    strict: FxHashMap<String, Validator>,
    skipped: Vec<String>,
}

impl Given {
    fn of(req: &J) -> Result<Given> {
        let mut out = Given::default();
        out.read(req, "")?;
        // `additional_tools` input items carry more definitions; they join the request's own
        for (i, item) in field(req, "input").list().unwrap_or(&[]).iter().enumerate() {
            if field(item, "type").str() == Some("additional_tools") {
                out.read(item, &format!("input[{i}]"))?;
            }
        }
        Ok(out)
    }

    fn read(&mut self, holder: &J, at: &str) -> Result<()> {
        for (at, tool) in objects(array(holder, "tools", at)?.unwrap_or(&[]), &under(at, "tools"))? {
            match name(tool, "type", &at)? {
                kind @ ("function" | "custom") => self.add(tool, kind == "custom", &at, None)?,
                "namespace" => {
                    let space = (name(tool, "name", &at)?, text(tool, "description", &at)?.unwrap_or(""));
                    for (at, member) in objects(array(tool, "tools", &at)?.unwrap_or(&[]), &under(&at, "tools"))? {
                        match text(member, "type", &at)? {
                            None | Some("function") => self.add(member, false, &at, Some(space))?,
                            Some("custom") => self.add(member, true, &at, Some(space))?,
                            Some(_) => return Err(refuse(&under(&at, "type"), "a namespace holds function and custom tools")),
                        }
                    }
                }
                kind if HOSTED.iter().any(|h| kind.starts_with(h)) => self.skipped.push(kind.to_owned()),
                kind => {
                    let why = format!("tools of type {kind:?} are not supported: function, custom and namespace are");
                    return Err(unsupported(&under(&at, "type"), why));
                }
            }
        }
        Ok(())
    }

    /// `space`: the name and description of the namespace it is in.
    fn add(&mut self, tool: &J, custom: bool, at: &str, space: Option<(&str, &str)>) -> Result<()> {
        check_tool(tool, "parameters", at)?;
        let own = name(tool, "name", at)?;
        let flat = space.map_or(own.to_owned(), |(s, _)| format!("{s}.{own}"));
        let about = space.map_or("", |(_, about)| about);
        let mut description = [about, text(tool, "description", at)?.unwrap_or("")].into_iter().filter(|d| !d.is_empty()).collect::<Vec<_>>().join("\n\n");
        let params = if custom {
            // free-form text, maybe in a grammar the model reads
            let here = under(at, "format");
            if let Some(format) = object(tool, "format", at)? {
                match name(format, "type", &here)? {
                    "text" => {}
                    "grammar" => {
                        let (syntax, definition) = (name(format, "syntax", &here)?, name(format, "definition", &here)?);
                        description.push_str(&format!("\n\nThe input must follow this {syntax} grammar:\n{definition}"));
                    }
                    kind => return Err(refuse(&under(&here, "type"), format!("a custom tool's format is text or grammar, not {kind:?}"))),
                }
            }
            let input = J::obj([("type", J::from("string")), ("description", J::from("the raw input"))]);
            J::obj([("type", J::from("object")), ("properties", J::obj([("input", input)])), ("required", J::List(vec![J::from("input")]))])
        } else {
            let none = || J::obj([("type", J::from("object")), ("properties", J::Map(vec![]))]);
            object(tool, "parameters", at)?.filter(|p| p.truthy()).cloned().unwrap_or_else(none)
        };
        if !custom && field(tool, "strict") == &J::Bool(true) {
            let here = under(at, "parameters");
            let check = Validator::of_schema(&params).map_err(|e| refuse(&here, format!("{here}: {}", e.to_string().replace("response_format", "a strict tool's"))))?;
            self.strict.insert(flat.clone(), check);
        }
        self.tools.push(J::obj([("name", J::from(flat.as_str())), ("description", J::from(description)), ("parameters", params)]));
        let entry = Tool { namespace: space.map(|(s, _)| s.to_owned()), name: own.to_owned(), custom };
        if let Some((s, _)) = space {
            // Qwen writes Codex's MCP tools as `mcp__server__tool` (the flat name it learned), not `mcp__server.tool`: map
            // that spelling back as well
            self.names.entry(format!("{s}__{own}")).or_insert(entry.clone());
        }
        self.names.insert(flat, entry);
        Ok(())
    }
}

/// `text.format` as the chat path's response_format (None: plain text).
fn text_format(req: &J) -> Result<Option<J>> {
    let format = object(req, "text", "")?.map(|t| object(t, "format", "text")).transpose()?.flatten();
    let Some(format) = format else { return Ok(None) };
    match name(format, "type", "text.format")? {
        "text" => Ok(None),
        "json_schema" => {
            let spec = ["name", "schema", "strict", "description"].into_iter().filter_map(|k| Some((k.to_owned(), format.get(k)?.clone())));
            Ok(Some(J::obj([("type", J::from("json_schema")), ("json_schema", J::Map(spec.collect()))])))
        }
        kind => Ok(Some(J::obj([("type", J::from(kind))]))),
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
        return Err(unsupported(key, why));
    }
    for (i, what) in array(req, "include", "")?.unwrap_or(&[]).iter().enumerate() {
        match what.str() {
            Some("message.output_text.logprobs") => return Err(unsupported("include", "logprobs are not supported")),
            Some(_) => {}
            None => return Err(wrong(&format!("include[{i}]"), "a string", what)),
        }
    }
    if let Some(t) = text(req, "truncation", "")?.filter(|t| !["auto", "disabled"].contains(t)) {
        return Err(refuse("truncation", format!("truncation must be auto or disabled, not {t:?}")));
    }
    token_limit(req, &["max_output_tokens"]).map(drop)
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
    namespace: Option<String>,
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
            namespace: None,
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
                if let Some(n) = &self.namespace {
                    v.set("namespace", J::from(n.as_str()));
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
            self.release(&held, "completed", out);
        }
        let tool = self.tools.names.get(name).cloned();
        let tool = tool.unwrap_or_else(|| Tool { namespace: None, name: name.to_owned(), custom: false });
        let mut item = Item::new(if tool.custom { Kind::Custom } else { Kind::Function });
        (item.call_id, item.name, item.namespace, item.flat) = (id.to_owned(), tool.name, tool.namespace, name.to_owned());
        self.open(item, out);
    }

    /// The call this id is of is the open item.
    fn in_call(&self, id: &str) -> bool {
        self.open && self.items.last().is_some_and(|i| i.is_call() && i.call_id == id)
    }

    /// A held structured answer (or the words written beside a tool call) as one message item.
    fn release(&mut self, text: &str, status: &'static str, out: &mut Vec<J>) {
        if text.trim().is_empty() {
            return;
        }
        self.open(Item::new(Kind::Message), out);
        self.write(text, out);
        self.close(status, out);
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
            self.release(&text, if length { "incomplete" } else { "completed" }, &mut out);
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
