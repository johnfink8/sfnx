//! What the three APIs say of a reply, what the Responses API reads, and the JSON answers' check.
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use sfnx_front::contract::{Event, ToolCall};
use sfnx_front::convert::{Picture, images_of};
use sfnx_front::error::{Error, Result};
use sfnx_front::responses::{self, Assembler, ENCRYPTED_PREFIX, Request, input_messages};
use sfnx_front::service::{Done, Out};
use sfnx_front::structured::{Validator, prepare_format};
use sfnx_front::value::J;
use sfnx_front::{anthropic, json, openai};

fn j(text: &str) -> J {
    json::loads(text).unwrap_or_else(|e| panic!("{e}: {text}"))
}

/// The value there, by a path of keys and indices.
fn at<'a>(v: &'a J, path: &str) -> &'a J {
    path.split('.').fold(v, |v, k| match v {
        J::List(l) => &l[k.parse::<usize>().expect("an index")],
        _ => v.get(k).unwrap_or_else(|| panic!("no {k} in {}", json::dumps(v))),
    })
}

fn s<'a>(v: &'a J, path: &str) -> &'a str {
    at(v, path).str().unwrap_or_else(|| panic!("{path} is no text"))
}

fn types(events: &[J]) -> Vec<&str> {
    events.iter().map(|e| s(e, "type")).collect()
}

fn read(req: &str) -> Result<Request> {
    responses::read(&j(req), None, None)
}

fn param(e: Error) -> Option<String> {
    match e {
        Error::Param { param, .. } => param,
        e => panic!("{e:?}"),
    }
}

fn refused(r: Result<Request>) -> Error {
    r.err().expect("refused")
}

fn text(t: &str) -> Out {
    Out::Event(Event::Content(t.into()))
}

fn think(t: &str) -> Out {
    Out::Event(Event::Reasoning(t.into()))
}

fn call(id: &str, name: &str, args: &str) -> Out {
    Out::Event(Event::ToolCall(ToolCall { id: id.into(), name: name.into(), arguments: j(args) }))
}

/// A call streamed in pieces of a few characters; `whole`: it also ends.
fn streamed(id: &str, name: &str, args: &str, whole: bool) -> Vec<Out> {
    let mut out = vec![Out::Event(Event::ToolStart { id: id.into(), name: name.into() })];
    let chars: Vec<char> = args.chars().collect();
    out.extend(chars.chunks(4).map(|c| Out::Event(Event::ToolArgs { id: id.into(), text: c.iter().collect() })));
    if whole {
        out.push(call(id, name, args));
    }
    out
}

fn done(finish: &str) -> Out {
    Out::Done(Done { finish: finish.into(), completion_tokens: 5, ..Done::default() })
}

/// The finish reason and the arguments, streamed and whole, from OpenAI then Anthropic.
fn answers(outs: &[Out]) -> [(String, String, Vec<String>); 2] {
    let mut o = openai::Stream::new("m", 10, None, true);
    let mut chunks = o.start();
    let mut a = anthropic::Stream::new("m", 10);
    let mut events = a.start();
    for out in outs {
        chunks.extend(o.push(out).expect("no format to break"));
        events.extend(a.push(out));
    }
    let mut args = String::new();
    // the last chunk is the usage's own
    for c in chunks.iter().filter(|c| !at(c, "choices").list().expect("choices").is_empty()) {
        for t in at(c, "choices.0.delta").get("tool_calls").and_then(J::list).unwrap_or(&[]) {
            args += t.get("function").and_then(|f| f.get("arguments")).and_then(J::str).unwrap_or("");
        }
    }
    let whole = openai::collect(&chunks);
    let calls = at(&whole, "choices.0.message").get("tool_calls").and_then(J::list).unwrap_or(&[]);
    let first = (
        s(&whole, "choices.0.finish_reason").to_owned(),
        args,
        calls.iter().map(|c| s(c, "function.arguments").to_owned()).collect(),
    );
    let mut args = String::new();
    for e in events.iter().filter(|e| s(e, "type") == "content_block_delta" && s(e, "delta.type") == "input_json_delta") {
        args += s(e, "delta.partial_json");
    }
    let whole = anthropic::collect(&events);
    let blocks = at(&whole, "content").list().expect("blocks");
    let inputs = blocks.iter().filter(|b| s(b, "type") == "tool_use").map(|b| json::dumps(at(b, "input"))).collect();
    [first, (s(&whole, "stop_reason").to_owned(), args, inputs)]
}

const CUT: &str = r#"{"path": "notes.txt", "content": "first half of the fi"#;
const WHOLE: &str = r#"{"path": "notes.txt", "content": "all of it"}"#;

#[test]
fn a_call_the_output_ends_inside_is_not_a_whole_one() {
    for (finish, openai, anthropic) in [("stop", "stop", "end_turn"), ("length", "length", "max_tokens")] {
        let mut outs = streamed("a", "write", CUT, false);
        outs.push(done(finish));
        let [o, a] = answers(&outs);
        assert_eq!(o, (openai.into(), CUT.into(), vec![]));
        assert_eq!(a, (anthropic.into(), CUT.into(), vec![]));
    }
}

#[test]
fn a_whole_call() {
    let mut outs = streamed("a", "write", WHOLE, true);
    outs.push(done("stop"));
    let [o, a] = answers(&outs);
    assert_eq!(o, ("tool_calls".into(), WHOLE.into(), vec![WHOLE.into()]));
    assert_eq!(a, ("tool_use".into(), WHOLE.into(), vec![WHOLE.into()]));
}

#[test]
fn collect_keeps_the_calls_whose_arguments_parse() {
    let chunk = |delta: &str, finish: &str| {
        j(&format!(r#"{{"id": "c", "created": 1, "model": "m", "usage": {{}}, "choices": [{{"index": 0, "delta": {delta}, "finish_reason": {finish}}}]}}"#))
    };
    let whole = chunk(r#"{"tool_calls": [{"index": 0, "id": "a", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}}]}"#, "null");
    let cut = chunk(r#"{"tool_calls": [{"index": 1, "id": "b", "type": "function", "function": {"name": "g", "arguments": "{\"y\": \"ha"}}]}"#, "null");
    for (finish, want) in [("stop", vec!["a"]), ("length", vec!["a"]), ("tool_calls", vec!["a", "b"])] {
        let r = openai::collect(&[whole.clone(), cut.clone(), chunk("{}", &format!("{finish:?}"))]);
        let calls = at(&r, "choices.0.message.tool_calls").list().expect("calls");
        assert_eq!(calls.iter().map(|c| s(c, "id")).collect::<Vec<_>>(), want, "{finish}");
    }
    let r = openai::collect(&[cut, chunk("{}", r#""stop""#)]);
    assert!(at(&r, "choices.0.message").get("tool_calls").is_none());
}

#[test]
fn a_call_in_the_thinking_goes_between_the_thinking_and_the_answer() {
    let mut a = anthropic::Stream::new("m", 10);
    let mut events = a.start();
    let mut outs = vec![think("Let me look.\n")];
    outs.extend(streamed("a", "write", r#"{"path": "file.txt"}"#, true));
    outs.extend([text("done"), done("stop")]);
    outs.iter().for_each(|o| events.extend(a.push(o)));
    let order: Vec<_> = events.iter().filter(|e| s(e, "type") == "content_block_start").map(|e| s(e, "content_block.type")).collect();
    assert_eq!(order, ["thinking", "tool_use", "text"]);
}

#[test]
fn usage_and_timings() {
    let last = |reused, timings: &str| {
        let d = Out::Done(Done { finish: "stop".into(), completion_tokens: 3, reused, timings: j(timings), ..Done::default() });
        let mut o = openai::Stream::new("m", 10, None, true);
        let mut a = anthropic::Stream::new("m", 10);
        let mut chunks = o.start();
        chunks.extend(o.push(&d).expect("no format to break"));
        let mut events = a.start();
        events.extend(a.push(&d));
        (openai::collect(&chunks), anthropic::collect(&events))
    };
    let (o, a) = last(4, r#"{"cache_n": 4}"#);
    assert_eq!(json::dumps(at(&o, "usage")), r#"{"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "prompt_tokens_details": {"cached_tokens": 4}}"#);
    assert_eq!(at(&o, "timings"), &j(r#"{"cache_n": 4}"#));
    let n = |k: &str| at(&a, &format!("usage.{k}")).num().expect("a count");
    assert_eq!((n("cache_read_input_tokens"), n("input_tokens"), n("output_tokens")), (4.0, 1.0, 3.0));
    assert_eq!(n("input_tokens") + n("cache_creation_input_tokens") + n("cache_read_input_tokens"), 10.0);
    let (o, _) = last(0, "null");
    assert!(o.get("timings").is_none());
    assert_eq!(at(&o, "usage.prompt_tokens_details.cached_tokens"), &J::Int(0));
}

// ---------------------------------------------------------------- reading a Responses request

fn messages(req: &str) -> String {
    json::dumps(&J::List(input_messages(&j(req)).expect("messages")))
}

#[test]
fn a_string_input_is_one_user_message() {
    assert_eq!(
        messages(r#"{"input": "hi", "instructions": "Be brief."}"#),
        r#"[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]"#
    );
}

#[test]
fn leading_developer_messages_join_the_system_message_and_later_ones_become_user() {
    let got = messages(
        r#"{"instructions": "I", "input": [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "D1"}, {"type": "input_text", "text": "D2"}]},
        {"role": "user", "content": "u"}, {"type": "message", "role": "developer", "content": "late"}]}"#,
    );
    assert_eq!(
        j(&got),
        j(r#"[{"role": "system", "content": "I\n\nD1D2"}, {"role": "user", "content": "u"},
            {"role": "user", "content": "late", "strata_late_note": true}]"#)
    );
}

#[test]
fn codex_history_becomes_one_assistant_turn_per_answer() {
    // the results in the order they finished, not the order of the calls
    let got = messages(
        r#"{"input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "edit it"}]},
        {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "look first"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
        {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "exec_command", "arguments": "{\"cmd\":\"cat a\"}"},
        {"type": "function_call", "id": "fc_2", "call_id": "c2", "name": "spawn_agent", "namespace": "multi_agent_v1", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c2", "output": "agent"},
        {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "before"}]},
        {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "s"}], "content": [{"type": "reasoning_text", "text": "now write"}]},
        {"type": "function_call", "call_id": "c3", "name": "exec_command", "arguments": "{\"cmd\":\"w\"}"},
        {"type": "function_call_output", "call_id": "c3", "output": "ok"}]}"#,
    );
    let want = r#"[{"role": "user", "content": "edit it"},
        {"role": "assistant", "content": "Looking.", "reasoning_content": "look first", "tool_calls": [
            {"function": {"name": "exec_command", "arguments": {"cmd": "cat a"}}},
            {"function": {"name": "multi_agent_v1.spawn_agent", "arguments": {}}}]},
        {"role": "tool", "content": "before"}, {"role": "tool", "content": "agent"},
        {"role": "assistant", "content": "", "reasoning_content": "now write", "tool_calls": [
            {"function": {"name": "exec_command", "arguments": {"cmd": "w"}}}]},
        {"role": "tool", "content": "ok"}]"#;
    assert_eq!(got, json::dumps(&j(want)));
}

#[test]
fn reasoning_comes_back_from_our_own_encrypted_content_only() {
    let ours = format!("{ENCRYPTED_PREFIX}{}", STANDARD.encode(r#"{"text": "hidden"}"#));
    for (enc, want) in [(ours.as_str(), Some("hidden")), ("gAAAAAB-someone-elses", None)] {
        let req = format!(
            r#"{{"input": [{{"role": "user", "content": "q"}}, {{"type": "reasoning", "summary": [], "encrypted_content": "{enc}"}},
            {{"role": "assistant", "content": "a"}}]}}"#
        );
        let msgs = input_messages(&j(&req)).expect("messages");
        assert_eq!(msgs[1].get("reasoning_content").and_then(J::str), want);
    }
    let bad = format!(r#"{{"input": [{{"type": "reasoning", "encrypted_content": "{ENCRYPTED_PREFIX}!!"}}]}}"#);
    assert_eq!(param(input_messages(&j(&bad)).expect_err("damaged")).as_deref(), Some("input[0].encrypted_content"));
}

#[test]
fn bad_arguments_from_a_cut_off_call_do_not_refuse_the_conversation() {
    let msgs = input_messages(&j(r#"{"input": [{"role": "user", "content": "q"},
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{\"a"},
        {"type": "function_call_output", "call_id": "c", "output": "x"}]}"#))
    .expect("messages");
    assert_eq!(at(&msgs[1], "tool_calls.0.function.arguments"), &j(r#"{"arguments": "{\"a"}"#));
}

#[test]
fn unsupported_items_are_named() {
    for (items, want) in [
        (r#"[{"type": "item_reference", "id": "msg_1"}]"#, "input[0]"),
        (r#"[{"type": "web_search_call"}]"#, "input[0].type"),
        (r#"[{"role": "user", "content": [{"type": "hologram"}]}]"#, "input[0].content[0].type"),
        (r#"[{"role": "user", "content": [{"type": "input_text"}]}]"#, "input[0].content[0].text"),
        (r#"[{"role": "user", "content": {"type": "input_text", "text": "x"}}]"#, "input[0].content"),
        (r#"[{"role": "user", "content": [{"type": "input_image"}]}]"#, "input[0].content[0].image_url"),
        (r#"[{"role": "user", "content": [{"type": "input_image", "image_url": "u", "file_id": "f"}]}]"#, "input[0].content[0]"),
        (r#"[{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]"#, "input[0].content[0].file_id"),
        (r#"[{"role": "assistant", "content": [{"type": "input_image", "file_id": "f"}]}]"#, "input[0].content"),
        (r#"[{"role": "system", "content": [{"type": "input_image", "image_url": "u"}]}]"#, "input[0].content"),
        (r#"["x"]"#, "input[0]"),
        (r#"[{"type": "function_call", "name": "f", "arguments": "{}"}]"#, "input[0].call_id"),
        (r#"[{"type": "function_call", "call_id": "c", "name": "f", "arguments": {}}]"#, "input[0].arguments"),
        (r#"[{"type": "function_call_output", "call_id": "c", "output": {}}]"#, "input[0].output"),
        ("[]", "input"),
        ("5", "input"),
        (r#"[{"role": "robot", "content": "x"}]"#, "input[0].role"),
    ] {
        let e = input_messages(&j(&format!(r#"{{"input": {items}}}"#))).expect_err(items);
        assert_eq!(param(e).as_deref(), Some(want));
    }
    assert!(input_messages(&j("{}")).is_err());
    let uploaded = r#"{"input": [{"type": "function_call_output", "call_id": "c", "output": [{"type": "input_image", "file_id": "f"}]}]}"#;
    let want = Picture::Uploaded { id: "f".into(), at: "input[0].output[0].file_id".into() };
    assert_eq!(images_of(&input_messages(&j(uploaded)).expect("messages")), [want]);
    let files = r#"{"input": [{"role": "user", "content": [{"type": "input_text", "text": "see"}, {"type": "input_file", "filename": "a.pdf", "file_data": "AA"}]}]}"#;
    assert_eq!(s(&input_messages(&j(files)).expect("messages")[0], "content"), "see\n[a.pdf omitted: this server reads only text and images]");
}

const TOOLS: &str = r#"{"type": "function", "name": "exec_command", "description": "Runs a command.", "strict": false,
    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}"#;

fn names(r: &Request) -> Vec<&str> {
    r.chat.tools.list().expect("tools").iter().map(|t| s(t, "name")).collect()
}

#[test]
fn namespaces_custom_and_hosted_tools() {
    let tools = format!(
        r#"[{TOOLS}, {{"type": "namespace", "name": "mcp_fs", "description": "Files.",
            "tools": [{{"type": "function", "name": "read", "parameters": {{"type": "object"}}}}]}},
        {{"type": "custom", "name": "apply_patch", "description": "Patch.",
            "format": {{"type": "grammar", "syntax": "lark", "definition": "start: \"x\""}}}}, {{"type": "web_search"}}]"#
    );
    let r = read(&format!(r#"{{"input": "x", "tools": {tools}}}"#)).expect("read");
    assert_eq!(names(&r), ["exec_command", "mcp_fs.read", "apply_patch"]);
    assert_eq!(s(&r.chat.tools, "1.description"), "Files.");
    assert!(s(&r.chat.tools, "2.description").contains("start: \"x\""));
    assert_eq!(r.chat.skipped, ["web_search"]);
    for (tool, want) in [(r#""f""#, "tools[0]"), (r#"{"type": "function"}"#, "tools[0].name"), (r#"{"type": "function", "name": "f", "parameters": "x"}"#, "tools[0].parameters")] {
        assert_eq!(param(refused(read(&format!(r#"{{"input": "x", "tools": [{tool}]}}"#)))).as_deref(), Some(want));
    }
}

#[test]
fn additional_tools_items_add_tools_and_no_message() {
    let r = read(&format!(
        r#"{{"input": [{{"type": "message", "role": "user", "content": "hi"}},
        {{"type": "additional_tools", "tools": [{{"type": "function", "name": "later_tool", "parameters": {{"type": "object"}}}}]}},
        {{"type": "additional_tools"}}], "tools": [{TOOLS}]}}"#
    ))
    .expect("read");
    assert_eq!(r.chat.messages.iter().map(|m| s(m, "role")).collect::<Vec<_>>(), ["user"]);
    assert_eq!(names(&r), ["exec_command", "later_tool"]);
}

#[test]
fn effort_and_text_format() {
    let kwargs = |fields: &str| read(&format!(r#"{{"input": "x"{fields}}}"#)).map(|r| json::dumps(&r.chat.kwargs));
    for (fields, want) in [
        (r#", "reasoning": {"effort": "minimal"}"#, r#"{"reasoning_effort": "low"}"#),
        (r#", "reasoning": {"effort": "high"}"#, r#"{"reasoning_effort": "high"}"#),
        (r#", "reasoning": {"summary": "auto"}"#, "{}"),
        // vLLM's flat fields
        (r#", "reasoning_effort": "none""#, r#"{"enable_thinking": false}"#),
        (r#", "chat_template_kwargs": {"enable_thinking": false}"#, r#"{"enable_thinking": false}"#),
        (r#", "reasoning": {"effort": "low"}, "reasoning_effort": "none""#, r#"{"enable_thinking": false}"#),
    ] {
        assert_eq!(kwargs(fields).expect(fields), want, "{fields}");
    }
    let default = responses::read(&j(r#"{"input": "x"}"#), Some("low"), Some(77)).expect("read");
    assert_eq!(json::dumps(&default.chat.kwargs), r#"{"reasoning_effort": "low"}"#);
    assert_eq!(at(&default.req, "max_output_tokens"), &J::Int(77));
    assert!(read(r#"{"input": "x", "text": {"format": {"type": "text"}}}"#).expect("read").validator.is_none());
    let format = r#"{"type": "json_schema", "name": "n", "schema": {"type": "object"}}"#;
    assert!(read(&format!(r#"{{"input": "x", "text": {{"format": {format}}}}}"#)).expect("read").validator.is_some());
}

#[test]
fn refusals_name_the_field() {
    for (req, want) in [
        (r#"{"model": "m"}"#, "input"),
        (r#"{"input": "x", "previous_response_id": "r"}"#, "previous_response_id"),
        (r#"{"input": "x", "reasoning": {"effort": "huge"}}"#, "reasoning.effort"),
        (r#"{"input": "x", "instructions": ["x"]}"#, "instructions"),
        (r#"{"input": "x", "max_output_tokens": 0}"#, "max_output_tokens"),
        (r#"{"input": "x", "include": ["message.output_text.logprobs"]}"#, "include"),
        (r#"{"input": "x", "text": {"format": {"type": "json_schema", "name": "n", "schema": {"type": "array"}}}}"#, "text.format"),
    ] {
        assert_eq!(param(refused(read(req))).as_deref(), Some(want), "{req}");
    }
    let body = responses::error_body("m", "invalid_request_error", None, None);
    assert_eq!(json::dumps(&body), r#"{"error": {"message": "m", "type": "invalid_request_error", "param": null, "code": null}}"#);
}

// ---------------------------------------------------------------- a Responses answer

/// All its events; Err with what was sent before.
fn answer(req: &str, outs: &[Out]) -> (Vec<J>, Option<Error>) {
    let mut asm = Assembler::new(&read(req).expect(req), "m", 10);
    let mut events = asm.start();
    for out in outs {
        match asm.push(out) {
            Ok(e) => events.extend(e),
            Err(e) => {
                events.push(asm.failed(&e.to_string(), "structured_output_failed"));
                return (events, Some(e));
            }
        }
    }
    (events, None)
}

#[test]
fn the_order_of_the_events() {
    let outs = [think("Read "), think("it.\n"), text("The file "), text("says before."), done("stop")];
    let (events, _) = answer(r#"{"input": "hi", "store": false, "include": ["reasoning.encrypted_content"]}"#, &outs);
    assert_eq!(
        types(&events),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_text.delta",
            "response.reasoning_text.delta",
            "response.reasoning_text.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    for (i, e) in events.iter().enumerate() {
        assert_eq!(at(e, "sequence_number"), &J::from(i));
    }
    let r = responses::collect(&events);
    assert_eq!((s(&r, "object"), s(&r, "status"), at(&r, "store")), ("response", "completed", &J::Bool(false)));
    assert_eq!(s(&r, "output.0.content.0.text"), "Read it.\n");
    assert_eq!(s(&r, "output.1.content.0.text"), "The file says before.");
    assert_eq!(at(&r, "usage.total_tokens"), &J::Int(15));
    // the encrypted content alone brings the thinking back
    let enc = s(&r, "output.0.encrypted_content");
    let next = format!(
        r#"{{"input": [{{"role": "user", "content": "hi"}}, {{"type": "reasoning", "summary": [], "encrypted_content": "{enc}"}}, {}]}}"#,
        json::dumps(at(&r, "output.1"))
    );
    assert_eq!(s(&input_messages(&j(&next)).expect("messages")[1], "reasoning_content"), "Read it.\n");
    let (events, _) = answer(r#"{"input": "hi"}"#, &outs);
    assert!(at(&responses::collect(&events), "output.0").get("encrypted_content").is_none());
}

#[test]
fn the_token_limit_ends_incomplete() {
    let (events, _) = answer(r#"{"input": "hi"}"#, &[think("Read"), done("length")]);
    assert_eq!(types(&events).last(), Some(&"response.incomplete"));
    let r = responses::collect(&events);
    assert_eq!((s(&r, "status"), s(&r, "output.0.status")), ("incomplete", "incomplete"));
    assert_eq!(at(&r, "incomplete_details"), &j(r#"{"reason": "max_output_tokens"}"#));
}

#[test]
fn calls_come_back_under_their_own_names() {
    let req = r#"{"input": "go", "tools": [
        {"type": "namespace", "name": "mcp__websearch", "description": "Search.", "tools": [
            {"type": "function", "name": "web_search", "parameters": {"type": "object"}}]},
        {"type": "namespace", "name": "multi_agent_v1", "description": "Agents.", "tools": [
            {"type": "function", "name": "spawn_agent", "parameters": {"type": "object"}}]},
        {"type": "custom", "name": "apply_patch", "description": "Edit files."}]}"#;
    // the model may write a namespace's tool in its flat form
    let mut outs = streamed("a", "mcp__websearch__web_search", r#"{"query": "sfnx"}"#, true);
    outs.extend(streamed("b", "multi_agent_v1.spawn_agent", r#"{"message": "hi"}"#, true));
    outs.extend([call("c", "apply_patch", r#"{"input": "*** Begin Patch"}"#), done("stop")]);
    let (events, _) = answer(req, &outs);
    let r = responses::collect(&events);
    let ns = |i: usize| (s(&r, &format!("output.{i}.namespace")), s(&r, &format!("output.{i}.name")), s(&r, &format!("output.{i}.arguments")));
    assert_eq!(ns(0), ("mcp__websearch", "web_search", r#"{"query": "sfnx"}"#));
    assert_eq!(ns(1), ("multi_agent_v1", "spawn_agent", r#"{"message": "hi"}"#));
    assert_eq!((s(&r, "output.2.type"), s(&r, "output.2.name"), s(&r, "output.2.input")), ("custom_tool_call", "apply_patch", "*** Begin Patch"));
    let mut items = vec![j(r#"{"role": "user", "content": "go"}"#)];
    items.extend(at(&r, "output").list().expect("items").iter().cloned());
    let msgs = input_messages(&J::obj([("input", J::List(items))])).expect("messages");
    let calls = at(&msgs[1], "tool_calls").list().expect("calls");
    assert_eq!(
        calls.iter().map(|c| s(c, "function.name")).collect::<Vec<_>>(),
        ["mcp__websearch.web_search", "multi_agent_v1.spawn_agent", "apply_patch"]
    );
}

const WITH_FORMAT: &str = r#"{"input": "review", "text": {"format": {"type": "json_schema", "name": "v", "strict": true, "schema": {
    "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}}, "tools": [
    {"type": "function", "name": "web_fetch", "strict": true, "parameters": {"type": "object",
        "properties": {"url": {"type": "string"}, "render": {"type": "boolean"}}, "required": ["url", "render"], "additionalProperties": false}},
    {"type": "function", "name": "loose", "parameters": {"type": "object"}}]}"#;

#[test]
fn a_call_passes_the_format_and_a_strict_one_is_held_to_its_schema() {
    for (name, args) in [("web_fetch", r#"{"url": "u", "render": false}"#), ("loose", r#"{"anything": 1}"#)] {
        let (events, error) = answer(WITH_FORMAT, &[call("a", name, args), done("stop")]);
        assert!(error.is_none());
        assert_eq!(types(&events).last(), Some(&"response.completed"));
        assert_eq!(s(&responses::collect(&events), "output.0.type"), "function_call");
    }
    let (events, error) = answer(WITH_FORMAT, &[call("a", "web_fetch", r#"{"url": "u"}"#), done("stop")]);
    let Some(Error::Structured(m)) = error else { panic!("{error:?}") };
    assert!(m.contains("web_fetch arguments:") && m.contains("render"), "{m}");
    let last = events.last().expect("events");
    assert_eq!((s(last, "type"), s(last, "response.error.code")), ("response.failed", "structured_output_failed"));
}

#[test]
fn a_text_answer_is_held_to_the_format_and_sent_whole() {
    let (events, error) = answer(WITH_FORMAT, &[text("{\"ok\""), text(": true}"), done("stop")]);
    assert!(error.is_none());
    let deltas: Vec<_> = events.iter().filter(|e| s(e, "type") == "response.output_text.delta").map(|e| s(e, "delta")).collect();
    assert_eq!(deltas, [r#"{"ok":true}"#]);
    for bad in ["Yes, that looks fine to me.", r#"{"ok": 3}"#] {
        let (events, error) = answer(WITH_FORMAT, &[text(bad), done("stop")]);
        assert!(matches!(error, Some(Error::Structured(_))), "{bad}");
        assert!(!types(&events).contains(&"response.output_text.delta"));
    }
}

// ---------------------------------------------------------------- JSON answers

fn schema(of: &str) -> Result<Validator> {
    let format = format!(r#"{{"type": "json_schema", "json_schema": {{"name": "n", "strict": true, "schema": {of}}}}}"#);
    prepare_format(Some(&j(&format)), vec![], false).map(|(_, v)| v.expect("a validator"))
}

fn object() -> Validator {
    prepare_format(Some(&j(r#"{"type": "json_object"}"#)), vec![], false).expect("a format").1.expect("a validator")
}

const STORY: &str = r#"{"type": "object", "required": ["title", "boxes"], "additionalProperties": false, "properties": {
    "title": {"type": "string"}, "boxes": {"type": "array", "minItems": 1, "maxItems": 1, "items": {"type": "object",
        "required": ["duration_ms"], "properties": {"duration_ms": {"type": "integer", "minimum": 1, "maximum": 15000}}}}}}"#;

#[test]
fn an_answer_is_checked_against_its_schema() {
    let v = schema(STORY).expect("a schema");
    let good = r#"{"title":"Photobooth","boxes":[{"duration_ms":15000}]}"#;
    assert_eq!(v.check(good, "stop").expect("good"), good);
    for bad in [
        "## Film Plan - Photobooth",
        r#"{"title":"Only a title"}"#,
        r#"{"title":"P","boxes":[{"duration_ms":15000}],"extra":true}"#,
        r#"{"title":"P","boxes":[{"duration_ms":"15000"}]}"#,
    ] {
        assert!(matches!(v.check(bad, "stop"), Err(Error::Structured(_))), "{bad}");
    }
}

#[test]
fn a_held_answer_streams_only_its_thinking() {
    let run = |answer: &str| {
        let mut o = openai::Stream::new("m", 10, Some(schema(STORY).expect("a schema")), true);
        let mut chunks = o.start();
        for out in [think("Consider."), text(answer)] {
            chunks.extend(o.push(&out).expect("nothing checked yet"));
        }
        assert!(chunks.iter().all(|c| at(c, "choices.0.delta").get("content").is_none_or(|t| t.str() == Some(""))));
        (o.push(&done("stop")), chunks)
    };
    let (last, chunks) = run(r#"{"title": "P", "boxes": [{"duration_ms": 1}]}"#);
    assert!(chunks.iter().any(|c| at(c, "choices.0.delta").get("reasoning_content").is_some()));
    assert_eq!(s(&last.expect("good")[0], "choices.0.delta.content"), r#"{"title":"P","boxes":[{"duration_ms":1}]}"#);
    assert!(matches!(run("no JSON").0, Err(Error::Structured(_))));
}

#[test]
fn an_object_is_strict_json_and_comes_out_of_what_is_around_it() {
    let v = object();
    for bad in ["[]", r#"{"x":NaN}"#, r#"{"x":1,"x":2}"#, r#"{"x":1e999}"#, "no json at all", r#"{"x":"#] {
        assert!(matches!(v.check(bad, "stop"), Err(Error::Structured(_))), "{bad}");
    }
    assert_eq!(v.check("```json\n{}\n```", "stop").expect("fenced"), "{}");
    assert_eq!(v.check(r#"Here it is: {"answer": 4} - done"#, "stop").expect("in prose"), r#"{"answer":4}"#);
    assert_eq!(v.check(r#"{"answer":"#, "length").expect("cut off"), r#"{"answer":"#);
}

#[test]
fn patterns_are_javascripts_and_multiples_exact() {
    let of = |s: &str| schema(&format!(r#"{{"type": "object", "properties": {{"x": {s}}}}}"#));
    for (rule, good, bad) in [
        (r#"{"pattern": "^(?<y>\\d{4})$"}"#, r#""2026""#, r#""x""#),
        (r#"{"pattern": "^(?P<y>\\d{4})$"}"#, r#""2026""#, r#""x""#),
        (r#"{"pattern": "^\\d$"}"#, r#""3""#, r#""٣""#),
        (r#"{"multipleOf": 0.01}"#, "19.99", "19.995"),
        (r#"{"multipleOf": 0.1}"#, "0.3", "0.35"),
    ] {
        let v = of(rule).expect(rule);
        assert!(v.check(&format!(r#"{{"x":{good}}}"#), "stop").is_ok(), "{rule} {good}");
        assert!(v.check(&format!(r#"{{"x":{bad}}}"#), "stop").is_err(), "{rule} {bad}");
    }
    for bad in [r#"{"pattern": "("}"#, r##"{"$ref": "#/$defs/none"}"##] {
        assert!(of(bad).is_err(), "{bad}");
    }
}

#[test]
fn malformed_formats_and_schemas_are_refused() {
    for format in [
        "[]",
        r#"{"type": "unsupported"}"#,
        r#"{"type": "json_schema"}"#,
        r#"{"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}"#,
        r#"{"type": "json_schema", "json_schema": {"name": "x", "strict": "true", "schema": {"type": "object"}}}"#,
    ] {
        assert!(matches!(prepare_format(Some(&j(format)), vec![], false), Err(Error::Param { .. })), "{format}");
    }
    let nullable = r#"{"type": "json_schema", "json_schema": {"name": "x", "strict": null, "schema": {"type": "object"}}}"#;
    assert!(prepare_format(Some(&j(nullable)), vec![], false).is_ok());
    let e = refused(read(r#"{"input": "x", "text": {"format": {"type": "json_schema", "name": "n", "strict": 5, "schema": {"type": "object"}}}}"#));
    assert_eq!((e.to_string().as_str(), param(e.clone()).as_deref()), ("text.format.strict must be true or false, not a number", Some("text.format.strict")));
    for of in [
        r#"{"$schema": "https://json-schema.org/draft/2019-09/schema", "type": "object", "properties": {"x": {"$recursiveRef": ""}}}"#,
        r#"{"type": "object", "properties": {"x": {"type": "invalid"}}}"#,
        r#"{"type": "object", "$ref": "https://other.example/schema"}"#,
    ] {
        assert!(matches!(schema(of), Err(Error::Invalid(_))), "{of}");
    }
    let v = schema(r##"{"type": "object", "properties": {"answer": {"$ref": "#/$defs/n"}}, "$defs": {"n": {"type": "integer"}}}"##);
    assert!(v.expect("a local reference").check(r#"{"answer":4}"#, "stop").is_ok());
}

#[test]
fn a_root_of_several_object_shapes_is_accepted() {
    let claim = r#"{"type": "object", "additionalProperties": false, "required": ["claim_text"], "properties": {"claim_text": {"type": "string", "minLength": 1}}}"#;
    let empty = r#"{"type": "object", "additionalProperties": false, "required": ["outcome"], "properties": {"outcome": {"type": "string", "enum": ["none"]}}}"#;
    for of in [
        format!(r#"{{"anyOf": [{claim}, {empty}]}}"#),
        format!(r#"{{"oneOf": [{claim}, {empty}]}}"#),
        format!(r#"{{"allOf": [{claim}, {{"required": ["claim_text"]}}]}}"#),
        format!(r##"{{"$ref": "#/$defs/claim", "$defs": {{"claim": {claim}}}}}"##),
        format!(r##"{{"anyOf": [{{"$ref": "#/$defs/claim"}}, {{"anyOf": [{empty}]}}], "$defs": {{"claim": {claim}}}}}"##),
    ] {
        let v = schema(&of).expect(&of);
        assert!(v.check(r#"{"claim_text":"The term is 12 months."}"#, "stop").is_ok(), "{of}");
        assert!(v.check("[1, 2]", "stop").is_err(), "{of}");
    }
}

#[test]
fn a_root_that_allows_more_than_objects_is_refused() {
    for of in [
        r#"{"type": "array", "items": {"type": "object"}}"#,
        r#"{"type": "string"}"#,
        r#"{"type": ["object", "null"]}"#,
        r#"{"anyOf": [{"type": "object"}, {"type": "string"}]}"#,
        r#"{"oneOf": [{"type": "object"}, {"type": "array"}]}"#,
        r#"{"allOf": [{"type": "string"}]}"#,
        r#"{"properties": {"x": {"type": "string"}}}"#,
        r##"{"$ref": "#/$defs/s", "$defs": {"s": {"type": "string"}}}"##,
    ] {
        let e = schema(of).err().expect(of).to_string();
        assert!(e.contains("only JSON objects"), "{of}: {e}");
    }
    for (of, why) in [
        (r##"{"$ref": "#/$defs/a", "$defs": {"a": {"$ref": "#/$defs/a"}}}"##, "leads back to itself"),
        (r##"{"$ref": "#/$defs/missing", "$defs": {}}"##, "#/$defs/missing"),
        (r#"{"anyOf": []}"#, "less than 1 item"),
    ] {
        let e = schema(of).err().expect(of).to_string();
        assert!(e.contains(why) && !e.contains("only JSON objects"), "{of}: {e}");
    }
}

#[test]
fn the_format_goes_last_and_names_the_tools() {
    let msgs = vec![j(r#"{"role": "system", "content": "s"}"#), j(r#"{"role": "user", "content": "u"}"#)];
    let (msgs, _) = prepare_format(Some(&j(r#"{"type": "json_object"}"#)), msgs, true).expect("a format");
    assert_eq!(msgs[0], j(r#"{"role": "system", "content": "s"}"#));
    let last = &msgs[2];
    assert_eq!(at(last, "strata_late_note"), &J::Bool(true));
    assert!(s(last, "content").contains("If you answer instead of calling a tool"));
}

/// On a test's own small stack: the depth is the checker's to carry.
#[test]
fn deep_schemas_and_answers_end_in_an_answer() {
    let row = |n: usize| {
        let defs: Vec<_> = (0..n).map(|i| format!(r##""{i}": {{"$ref": "#/$defs/{}"}}"##, i + 1)).collect();
        format!(r##"{{"type": "object", "properties": {{"a": {{"$ref": "#/$defs/0"}}}}, "$defs": {{{}, "{n}": {{"type": "string"}}}}}}"##, defs.join(", "))
    };
    assert!(schema(&row(900)).expect("a schema").check(r#"{"a":"s"}"#, "stop").is_ok());
    let e = schema(&row(9000)).expect("a schema").check(r#"{"a":"s"}"#, "stop").expect_err("too deep");
    assert_eq!(e.to_string(), "could not validate structured output: the answer is nested too deeply for this schema");
    assert!(schema(&row(20_000)).is_err());
    let v = schema(r##"{"type": "object", "properties": {"a": {"$ref": "#"}}}"##).expect("a schema");
    let nested = |leaf: &str| format!("{}{leaf}{}", r#"{"a":"#.repeat(120), "}".repeat(120));
    assert!(v.check(&nested("{}"), "stop").is_ok());
    assert!(v.check(&nested("1"), "stop").is_err());
}

/// The refusal, which must come at once and not after the checker has begun to build.
fn refused_at_once(of: &str) -> String {
    let at = std::time::Instant::now();
    let e = schema(of).err().expect(of);
    assert!(at.elapsed() < std::time::Duration::from_secs(1), "{:?}: {of}", at.elapsed());
    assert!(matches!(e, Error::Invalid(_)), "{e:?}");
    e.to_string()
}

#[test]
fn a_reference_cycle_through_an_unevaluated_keyword_is_refused() {
    for of in [
        r##"{"allOf": [{"type": "object", "properties": {"c": {"type": "object", "dependentSchemas": {"a": {"$ref": "#"}}, "unevaluatedProperties": false}}}]}"##,
        r##"{"type": "object", "$ref": "#/$defs/m", "$defs": {"m": {"additionalProperties": {"$ref": "#/$defs/m", "unevaluatedProperties": false}}}}"##,
        r##"{"type": "object", "properties": {"a": {"$ref": "#/$defs/m"}}, "$defs": {"m": {"contains": {"$ref": "#/$defs/m", "unevaluatedItems": false}}}}"##,
        // a loop through the names' own schema has the same end
        r##"{"type": "object", "propertyNames": {"allOf": [{"$ref": "#/$defs/m"}]}, "$defs": {"m": {"propertyNames": {"$ref": "#/$defs/m"}}}}"##,
    ] {
        assert!(refused_at_once(of).contains("refers back to itself"), "{of}");
    }
}

#[test]
fn a_tree_may_say_what_its_names_look_like() {
    let v = schema(r##"{"type": "object", "propertyNames": {"pattern": "^[a-z]$"}, "additionalProperties": {"$ref": "#"}}"##).expect("a tree");
    assert!(v.check(r#"{"a":{"b":{}}}"#, "stop").is_ok() && v.check(r#"{"a":{"B":{}}}"#, "stop").is_err());
}

#[test]
fn a_schema_that_doubles_at_every_step_is_refused() {
    let doubled = |n: usize, key: &str, more: &str, last: &str| {
        let defs: String = (0..n).map(|i| format!(r##""{i}": {{"{key}": [{{"$ref": "#/$defs/{0}"}}, {{"$ref": "#/$defs/{0}"}}]}}, "##, i + 1)).collect();
        format!(r##"{{{more} "$defs": {{{defs}"{n}": {last}}}}}"##)
    };
    let part = |tail: &str| format!(r##""type": "object", "properties": {{"a": {{"$ref": "#/$defs/0"{tail}}}}},"##);
    for of in [
        doubled(60, "allOf", &part(""), r#"{"type": "string"}"#),
        doubled(60, "allOf", &part(r#", "unevaluatedProperties": false"#), r#"{"type": "string"}"#),
        // at the root, where the search for "only objects" follows them first
        doubled(60, "anyOf", r##""$ref": "#/$defs/0","##, r#"{"type": "object"}"#),
        // without a reference: each level is built again by the one around it
        format!(r#"{{"type": "object", "properties": {{"a": {}true{}}}}}"#, r#"{"unevaluatedProperties": "#.repeat(60), "}".repeat(60)),
    ] {
        assert!(refused_at_once(&of).contains("grows too large"), "{of}");
    }
    assert!(schema(&doubled(6, "allOf", &part(""), r#"{"type": "string"}"#)).expect("small").check(r#"{"a":"s"}"#, "stop").is_ok());
}

#[test]
fn an_ordinary_recursive_schema_is_followed() {
    let v = schema(r##"{"$ref": "#/$defs/node", "$defs": {"node": {"type": "object", "required": ["name"], "additionalProperties": false,
        "properties": {"name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#/$defs/node"}}}}}}"##)
    .expect("a tree");
    assert!(v.check(r#"{"name":"a","children":[{"name":"b","children":[{"name":"c"}]}]}"#, "stop").is_ok());
    let e = v.check(r#"{"name":"a","children":[{"name":"b","children":[{"name":5}]}]}"#, "stop").expect_err("a number");
    assert!(e.to_string().contains("/children/0/children/0/name"), "{e}");
    let v = schema(r#"{"type": "object", "properties": {"a": {"type": "string"}}, "unevaluatedProperties": false}"#).expect("no cycle");
    assert!(v.check(r#"{"a":"s"}"#, "stop").is_ok() && v.check(r#"{"b":"s"}"#, "stop").is_err());
}

/// However it is entered, a loop for one value ends in an answer.
#[test]
fn a_loop_on_the_same_value_is_told() {
    for of in [
        r##"{"type": "object", "properties": {"a": {"$ref": "#/$defs/b/allOf/0"}}, "$defs": {"b": {"allOf": [{"$ref": "#/$defs/b"}]}}}"##,
        // two schemas of one id
        r##"{"type": "object", "$id": "x", "properties": {"a": {"$id": "x", "allOf": [{"$ref": "#"}]}}}"##,
        r##"{"type": "object", "properties": {"a": {"$dynamicAnchor": "n", "$ref": "#/$defs/b"}}, "$defs": {"b": {"$id": "x", "allOf": [{"$dynamicRef": "#n"}], "$dynamicAnchor": "n"}}}"##,
    ] {
        let e = schema(of).and_then(|v| v.check(r#"{"a":{}}"#, "stop")).expect_err(of).to_string();
        assert!(e.contains("leads back to itself") || e.contains("nested too deeply"), "{e}");
    }
}
