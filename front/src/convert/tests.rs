use super::*;
use crate::error::Error;

fn j(s: &str) -> J {
    loads(s).unwrap()
}

fn openai(req: &str) -> Chat {
    openai_to_messages(&j(req)).unwrap()
}

fn anthropic(req: &str) -> Chat {
    anthropic_to_messages(&j(req), true).unwrap()
}

/// The field a refusal names, and its words.
fn refusal<T: std::fmt::Debug>(r: Result<T>) -> (String, String) {
    let Err(Error::Param { message, param, .. }) = r else { panic!("{r:?}") };
    (param.expect("a field"), message)
}

fn chat_refusal(req: &str) -> (String, String) {
    refusal(openai_to_messages(&j(req)))
}

fn anthropic_refusal(req: &str) -> (String, String) {
    refusal(anthropic_to_messages(&j(req), true))
}

fn with(key: &str, value: &str) -> String {
    format!(r#"{{"messages": [{{"role": "user", "content": "u"}}], "{key}": {value}}}"#)
}

/// A request of one user message.
fn said(content: &str) -> String {
    format!(r#"{{"messages": [{{"role": "user", "content": {content}}}]}}"#)
}

fn contents(chat: &Chat) -> Vec<&str> {
    chat.messages.iter().map(|m| m.get("content").and_then(J::str).unwrap()).collect()
}

#[test]
fn messages_are_a_list_of_messages() {
    for (messages, at) in [
        ("null", "messages"),
        ("[]", "messages"),
        (r#""[]""#, "messages"),
        (r#"{"role": "user"}"#, "messages"),
        (r#"["hi"]"#, "messages[0]"),
        (r#"[{"role": "user", "content": "u"}, 3]"#, "messages[1]"),
        (r#"[{"content": "u"}]"#, "messages[0].role"),
        (r#"[{"role": "robot", "content": "u"}]"#, "messages[0].role"),
        (r#"[{"role": "user"}]"#, "messages[0].content"),
        (r#"[{"role": "assistant"}]"#, "messages[0].content"),
        (r#"[{"role": "user", "content": null}]"#, "messages[0].content"),
        (r#"[{"role": "user", "content": 5}]"#, "messages[0].content"),
        (r#"[{"role": "user", "content": {"type": "text", "text": "u"}}]"#, "messages[0].content"),
        (r#"[{"role": "user", "content": ["u"]}]"#, "messages[0].content[0]"),
        (r#"[{"role": "user", "content": [{"text": "u"}]}]"#, "messages[0].content[0].type"),
        (r#"[{"role": "user", "content": [{"type": "text", "text": 5}]}]"#, "messages[0].content[0].text"),
    ] {
        let req = format!(r#"{{"messages": {messages}}}"#);
        assert_eq!(chat_refusal(&req).0, at, "{messages}");
        assert_eq!(anthropic_refusal(&req).0, at, "{messages}");
    }
    assert_eq!(chat_refusal(&said("5")).1, "messages[0].content must be a string or an array of content parts, not a number");
    assert_eq!(anthropic_refusal(&said(r#"[{"type": "text"}]"#)).0, "messages[0].content[0].text");
    assert_eq!(contents(&openai(&said(r#"[{"type": "text", "text": null}]"#))), [""]);
    assert_eq!(chat_refusal(&said(r#"[{"type": "input_text", "text": "u"}]"#)).0, "messages[0].content[0].type");
}

#[test]
fn what_a_role_does_not_have_is_refused() {
    let call = r#"[{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]"#;
    for (m, at) in [
        (format!(r#"{{"role": "user", "content": "u", "tool_calls": {call}}}"#), "messages[0].tool_calls"),
        (r#"{"role": "user", "content": "u", "reasoning_content": "x"}"#.to_owned(), "messages[0].reasoning_content"),
        (r#"{"role": "tool", "content": "r"}"#.to_owned(), "messages[0].tool_call_id"),
        (r#"{"role": "assistant", "content": null, "function_call": {"name": "f"}}"#.to_owned(), "messages[0].function_call"),
    ] {
        assert_eq!(chat_refusal(&format!(r#"{{"messages": [{m}]}}"#)).0, at);
    }
    for (role, block, at) in [
        ("user", r#"{"type": "tool_use", "id": "t", "name": "f", "input": {}}"#, "messages[0].content[0].type"),
        ("user", r#"{"type": "thinking", "thinking": "x"}"#, "messages[0].content[0].type"),
        ("assistant", r#"{"type": "tool_result", "tool_use_id": "t"}"#, "messages[0].content[0].type"),
        ("assistant", r#"{"type": "thinking"}"#, "messages[0].content[0].thinking"),
        ("user", r#"{"type": "tool_result", "content": "x"}"#, "messages[0].content[0].tool_use_id"),
        ("user", r#"{"type": "tool_result", "tool_use_id": "t", "is_error": "yes"}"#, "messages[0].content[0].is_error"),
    ] {
        assert_eq!(anthropic_refusal(&format!(r#"{{"messages": [{{"role": "{role}", "content": [{block}]}}]}}"#)).0, at, "{block}");
    }
    for (key, value) in [("functions", r#"[{"name": "f"}]"#), ("function_call", r#""auto""#), ("modalities", r#"["text", "audio"]"#)] {
        assert_eq!(chat_refusal(&with(key, value)).0, key);
    }
    assert_eq!(contents(&openai(r#"{"messages": [{"role": "assistant", "content": null, "refusal": "I will not"}]}"#)), ["I will not"]);
    assert_eq!(contents(&openai(r#"{"messages": [{"role": "assistant", "content": "a", "refusal": "b"}]}"#)), ["a\nb"]);
    assert_eq!(contents(&openai(r#"{"messages": [{"role": "assistant", "reasoning_content": "x"}]}"#)), [""]);
    assert_eq!(contents(&openai(r#"{"messages": [{"role": "assistant", "content": null}]}"#)), [""]);
}

#[test]
fn a_failed_tool_call_says_so() {
    let of = |more: &str| anthropic(&said(&format!(r#"[{{"type": "tool_result", "tool_use_id": "t"{more}}}]"#)));
    assert_eq!(contents(&of(r#", "is_error": true"#)), ["[this tool call failed]"]);
    assert_eq!(contents(&of(r#", "is_error": true, "content": "no such file""#)), ["[this tool call failed]\nno such file"]);
    assert_eq!(contents(&of(r#", "is_error": false, "content": "ok""#)), ["ok"]);
}

#[test]
fn past_calls() {
    let turn = |calls: &str| format!(r#"{{"messages": [{{"role": "assistant", "content": null, "tool_calls": {calls}}}]}}"#);
    let of = |arguments: &str| turn(&format!(r#"[{{"id": "c1", "type": "function", "function": {{"name": "f", "arguments": {arguments}}}}}]"#));
    for (arguments, want) in [
        (r#""""#, "{}"),
        (r#""  ""#, "{}"),
        (r#""{\"a\": 1}""#, r#"{"a": 1}"#),
        (r#""{cut""#, r#"{"arguments": "{cut"}"#),
        (r#""[1, 2]""#, r#"{"arguments": "[1, 2]"}"#),
    ] {
        let chat = openai(&of(arguments));
        assert_eq!(dumps(&chat.messages[0]), format!(r#"{{"role": "assistant", "content": "", "tool_calls": [{{"function": {{"name": "f", "arguments": {want}}}, "id": "c1"}}]}}"#));
    }
    let function = "messages[0].tool_calls[0].function";
    for (req, at) in [
        (of(r#"{"a": 1}"#), format!("{function}.arguments")),
        (of("null"), format!("{function}.arguments")),
        (turn(r#""[]""#), "messages[0].tool_calls".to_owned()),
        (turn(r#"["f"]"#), "messages[0].tool_calls[0]".to_owned()),
        (turn(r#"[{"function": "f"}]"#), function.to_owned()),
        (turn(r#"[{"function": {"arguments": "{}"}}]"#), format!("{function}.name")),
    ] {
        assert_eq!(chat_refusal(&req).0, at, "{req}");
    }
    let used = |input: &str| format!(r#"{{"messages": [{{"role": "assistant", "content": [{{"type": "tool_use", "id": "t", "name": "f", "input": {input}}}]}}]}}"#);
    assert_eq!(dumps(anthropic(&used(r#"{"a": 1}"#)).messages[0].get("tool_calls").unwrap()), r#"[{"function": {"name": "f", "arguments": {"a": 1}}, "id": "t"}]"#);
    for bad in ["null", r#""{}""#, "[1]"] {
        assert_eq!(anthropic_refusal(&used(bad)).0, "messages[0].content[0].input");
    }
}

#[test]
fn tools_are_function_tools_with_a_name() {
    let function = |f: &str| with("tools", &format!(r#"[{{"type": "function", "function": {f}}}]"#));
    for (req, at) in [
        (with("tools", r#""[]""#), "tools"),
        (with("tools", r#"["get_weather"]"#), "tools[0]"),
        (with("tools", r#"[{"name": "f"}]"#), "tools[0].type"),
        (with("tools", r#"[{"type": "web_search"}]"#), "tools[0].type"),
        (function(r#""x""#), "tools[0].function"),
        (function(r#"{"name": ""}"#), "tools[0].function.name"),
        (function(r#"{"name": "f", "description": 5}"#), "tools[0].function.description"),
        (function(r#"{"name": "f", "parameters": ["a"]}"#), "tools[0].function.parameters"),
        (function(r#"{"name": "f", "strict": "true"}"#), "tools[0].function.strict"),
    ] {
        assert_eq!(chat_refusal(&req).0, at, "{req}");
    }
    for (tools, want) in [("[]", "null"), ("null", "null"), (r#"[{"type": "function", "function": {"name": "f", "parameters": null}}]"#, r#"[{"name": "f", "parameters": null}]"#)] {
        assert_eq!(dumps(&openai(&with("tools", tools)).tools), want);
    }
    for (tool, at) in [
        (r#"{"input_schema": {}}"#, "tools[0].name"),
        (r#"{"name": "f"}"#, "tools[0].input_schema"),
        (r#"{"name": "f", "input_schema": "x"}"#, "tools[0].input_schema"),
        (r#"{"type": "bash_20250124", "name": "bash"}"#, "tools[0].type"),
    ] {
        assert_eq!(anthropic_refusal(&with("tools", &format!("[{tool}]"))).0, at, "{tool}");
    }
    let chat = anthropic(&with("tools", r#"[{"name": "f", "input_schema": {}}, {"type": "web_search_20250305", "name": "web_search"}]"#));
    assert_eq!(dumps(&chat.tools), r#"[{"name": "f", "description": "", "parameters": {}}]"#);
    assert_eq!(chat.skipped, ["web_search_20250305"]);
}

#[test]
fn a_deferred_tool_is_shown_where_a_result_refers_to_it() {
    let req = |first: &str, found: &str| {
        format!(
            r#"{{"tools": [{first}{{"name": "far", "input_schema": {{"type": "object"}}, "defer_loading": true}}], "messages": [
            {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "t", "content": [{{"type": "tool_reference", "tool_name": "{found}"}}]}}]}}]}}"#
        )
    };
    let near = r#"{"name": "ToolSearch", "input_schema": {}}, "#;
    let chat = anthropic(&req(near, "far"));
    assert_eq!(chat.tools.list().unwrap().len(), 1);
    assert_eq!(chat.callable().len(), 2);
    assert_eq!(contents(&chat), ["These functions are available now, called like the others:\n<tools>\n{\"name\": \"far\", \"description\": \"\", \"parameters\": {\"type\": \"object\"}}\n</tools>"]);
    assert_eq!(anthropic_refusal(&req(near, "gone")).0, "messages[0].content[0].content[0].tool_name");
    assert_eq!(anthropic_refusal(&req("", "far")).0, "tools");
    // the search that would find it is not run here: the model must hear of it from the start
    let hosted = r#"{"type": "tool_search_tool_regex_20251119", "name": "s"}, "#;
    assert_eq!(anthropic(&req(hosted, "far")).tools.list().unwrap().len(), 1);
}

#[test]
fn a_tool_set_keeps_its_first_order() {
    let names = |tools: &[&str]| {
        let list = tools.iter().map(|n| J::obj([("name", (*n).into())])).collect();
        let sorted = stable_tool_order(list, &|t| t.get("name").and_then(J::str).unwrap().to_owned());
        sorted.iter().map(|t| t.get("name").and_then(J::str).unwrap().to_owned()).collect::<Vec<_>>()
    };
    let first = ["order_read", "order_bash", "order_ctx"];
    for shuffled in [first, ["order_ctx", "order_bash", "order_read"], ["order_bash", "order_ctx", "order_read"]] {
        assert_eq!(names(&shuffled), first);
    }
    assert_eq!(names(&["order_new", "order_ctx", "order_read"]), ["order_new", "order_ctx", "order_read"]);
    assert_eq!(names(&["order_x", "order_x"]), ["order_x", "order_x"]);
    assert_eq!(names(&["order_only"]), ["order_only"]);
}

#[test]
fn a_late_system_message_becomes_a_users() {
    let m = openai(r#"{"messages": [{"role": "developer", "content": "D"}, {"role": "user", "content": "u"}, {"role": "developer", "content": "late"}]}"#).messages;
    assert_eq!(dumps(&m[0]), r#"{"role": "system", "content": "D"}"#);
    assert_eq!(dumps(&m[2]), r#"{"role": "user", "content": "late", "strata_late_note": true}"#);
    let m = anthropic(r#"{"system": "S", "messages": [{"role": "user", "content": "u"}, {"role": "system", "content": [{"type": "text", "text": "x"}]}]}"#).messages;
    assert_eq!(m.iter().map(|m| m.get("role").and_then(J::str).unwrap()).collect::<Vec<_>>(), ["system", "user", "user"]);
}

#[test]
fn what_cannot_be_read_is_said_to_be_left_out() {
    let left = |what: &str| format!("this one\n[{what} omitted: this server reads only text and images]");
    for (part, what) in [
        (r#"{"type": "file", "file": {"filename": "a.pdf", "file_data": "AA"}}"#, "a.pdf"),
        (r#"{"type": "file", "file": {"file_data": "AA"}}"#, "a file"),
        (r#"{"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}}"#, "a recording"),
    ] {
        assert_eq!(contents(&openai(&said(&format!(r#"[{{"type": "text", "text": "this one"}}, {part}]"#)))), [left(what)]);
    }
    let block = |b: &str| anthropic(&said(&format!(r#"[{{"type": "text", "text": "this one"}}, {b}]"#)));
    for (b, what) in [
        (r#"{"type": "document", "title": "a.pdf", "source": {"type": "base64", "media_type": "application/pdf", "data": "AA"}}"#, "a.pdf"),
        (r#"{"type": "document", "source": {"type": "url", "url": "u"}}"#, "a document"),
        (r#"{"type": "container_upload", "file_id": "f"}"#, "container_upload"),
    ] {
        assert_eq!(contents(&block(b)), [left(what)]);
    }
    for (b, want) in [
        (r#"{"type": "document", "title": "T", "source": {"type": "text", "media_type": "text/plain", "data": "D"}}"#, "this one\nT\nD"),
        (r#"{"type": "document", "source": {"type": "content", "content": [{"type": "text", "text": "D"}]}}"#, "this oneD"),
        (r#"{"type": "search_result", "title": "T", "source": "u", "content": [{"type": "text", "text": "D"}]}"#, "this one\nT (u)\nD"),
        (r#"{"type": "redacted_thinking", "data": "x"}"#, "this one"),
    ] {
        assert_eq!(contents(&block(b)), [want]);
    }
    let m = openai(r#"{"messages": [{"role": "assistant", "content": [{"type": "refusal", "refusal": "No."}]}]}"#);
    assert_eq!(contents(&m), ["No."]);
}

fn sources(all: &[&str]) -> Vec<Picture> {
    all.iter().map(|s| Picture::Source(s.to_string())).collect()
}

#[test]
fn an_uploaded_picture_is_named_with_its_field() {
    let uploaded = |id: &str, at: &str| Picture::Uploaded { id: id.into(), at: at.into() };
    let chat = openai(&said(r#"[{"type": "text", "text": "a"}, {"type": "file", "file": {"file_id": "file-1"}}]"#));
    assert_eq!(images_of(&chat.messages), [uploaded("file-1", "messages[0].content[1].file.file_id")]);
    let block = r#"{"type": "image", "source": {"type": "file", "file_id": "file-2"}}"#;
    let chat = anthropic(&said(&format!(r#"[{{"type": "tool_result", "tool_use_id": "t", "content": [{block}]}}, {block}]"#)));
    assert_eq!(images_of(&chat.messages), [
        uploaded("file-2", "messages[0].content[0].content[0].source.file_id"),
        uploaded("file-2", "messages[0].content[1].source.file_id"),
    ]);
    assert_eq!(chat_refusal(&said(r#"[{"type": "file", "file": {"file_id": 5}}]"#)).0, "messages[0].content[0].file.file_id");
    assert_eq!(chat_refusal(&said(r#"[{"type": "file", "file": {"file_id": "f", "file_data": "AA"}}]"#)).0, "messages[0].content[0].file");
    assert_eq!(chat_refusal(r#"{"messages": [{"role": "system", "content": [{"type": "file", "file": {"file_id": "f"}}]}]}"#).0, "messages[0].content");
    for (block, at) in [(r#"{"type": "image", "source": {"type": "file"}}"#, "messages[0].content[0].source.file_id"), (r#"{"type": "document", "source": {"type": "file", "file_id": "f"}}"#, "messages[0].content[0].source.file_id")] {
        assert_eq!(anthropic_refusal(&said(&format!("[{block}]"))).0, at);
    }
}

#[test]
fn pictures_keep_their_place_and_source() {
    let chat = openai(&said(r#"[{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "x.png"}}, {"type": "text", "text": "b"}]"#));
    assert_eq!(dumps(chat.messages[0].get("content").unwrap()), r#"[{"type": "text", "text": "a"}, {"type": "image", "source": "x.png"}, {"type": "text", "text": "b"}]"#);
    assert_eq!(images_of(&chat.messages), sources(&["x.png"]));
    let block = r#"{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUI="}}"#;
    let chat = anthropic(&said(&format!(
        r#"[{{"type": "tool_result", "tool_use_id": "t", "content": [{block}]}}, {{"type": "text", "text": "see"}}, {{"type": "image", "source": {{"type": "url", "url": "u"}}}}]"#
    )));
    assert_eq!(images_of(&chat.messages), sources(&["data:image/jpeg;base64,QUI=", "u"]));
    assert_eq!(chat.messages[0].get("role").and_then(J::str), Some("tool"));
    for (image, at) in [("5", "messages[0].content[0].image_url"), (r#""x.png""#, "messages[0].content[0].image_url"), ("{}", "messages[0].content[0].image_url.url")] {
        assert_eq!(chat_refusal(&said(&format!(r#"[{{"type": "image_url", "image_url": {image}}}]"#))).0, at);
    }
    let picture = r#"[{"type": "image_url", "image_url": {"url": "x"}}]"#;
    assert_eq!(chat_refusal(&format!(r#"{{"messages": [{{"role": "system", "content": {picture}}}]}}"#)).0, "messages[0].content");
    // a later one is a user's to the model
    let late = format!(r#"{{"messages": [{{"role": "user", "content": "u"}}, {{"role": "system", "content": {picture}}}]}}"#);
    assert_eq!(images_of(&openai(&late).messages), sources(&["x"]));
    assert_eq!(anthropic_refusal(&format!(r#"{{"system": [{block}], "messages": [{{"role": "user", "content": "u"}}]}}"#)).0, "system[0].type");
}

#[test]
fn thinking_levels() {
    let kw = |more: &str| dumps(&openai(&format!(r#"{{"messages": [{{"role": "user", "content": "u"}}], {more}}}"#)).kwargs);
    let off = r#"{"enable_thinking": false}"#;
    let level = |l: &str| format!(r#"{{"reasoning_effort": "{l}"}}"#);
    for (v, want) in [("none", off.to_owned()), ("minimal", level("low")), ("low", level("low")), ("medium", level("medium")), ("high", level("high")), ("xhigh", level("xhigh")), ("max", level("xhigh"))] {
        assert_eq!(kw(&format!(r#""reasoning_effort": "{v}""#)), want);
    }
    assert_eq!(kw(r#""reasoning_effort": null"#), "{}");
    for bad in [r#""off""#, r#""disabled""#, "false", r#""maximum""#, r#""HIGH""#, r#"" low ""#, r#""""#] {
        assert_eq!(chat_refusal(&with("reasoning_effort", bad)).0, "reasoning_effort", "{bad}");
        assert_eq!(chat_refusal(&with("reasoning", &format!(r#"{{"effort": {bad}}}"#))).0, "reasoning.effort", "{bad}");
        assert_eq!(anthropic_refusal(&with("output_config", &format!(r#"{{"effort": {bad}}}"#))).0, "output_config.effort", "{bad}");
    }
    assert_eq!(kw(r#""reasoning": {"effort": "high"}"#), level("high"));
    assert_eq!(kw(r#""reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}"#), off);
    assert_eq!(kw(r#""chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "low"}"#), level("low"));
    // a default is for a request that says nothing of its own
    let by_default = |more: &str, default: &str| dumps(&thinking_kwargs(&j(&format!("{{{more}}}")), Some(default)).unwrap());
    assert_eq!(by_default("", "none"), off);
    assert_eq!(by_default(r#""chat_template_kwargs": {"enable_thinking": true}"#, "none"), "{}");
    assert_eq!(by_default(r#""chat_template_kwargs": {"enable_thinking": true}"#, "low"), level("low"));
    assert_eq!(by_default(r#""chat_template_kwargs": {"enable_thinking": false}"#, "low"), off);
    assert_eq!(by_default(r#""chat_template_kwargs": {"reasoning_effort": "high"}"#, "none"), level("high"));
    assert_eq!(chat_refusal(&with("reasoning_effort", r#""low", "reasoning": {"effort": "banana"}"#)).0, "reasoning.effort");
    assert_eq!(chat_refusal(&with("chat_template_kwargs", r#"{"enable_thinking": "false"}"#)).0, "chat_template_kwargs.enable_thinking");
}

#[test]
fn anthropic_thinks_only_when_asked() {
    let kw = |key: &str, value: &str, unasked: bool| dumps(&anthropic_to_messages(&j(&with(key, value)), unasked).unwrap().kwargs);
    let off = r#"{"enable_thinking": false}"#;
    assert_eq!((kw("stream", "null", true).as_str(), kw("stream", "null", false).as_str()), ("{}", off));
    assert_eq!(kw("thinking", r#"{"type": "disabled"}"#, true), off);
    assert_eq!(kw("thinking", r#"{"type": "adaptive"}"#, false), "{}");
    assert_eq!(kw("output_config", r#"{"effort": "medium"}"#, false), r#"{"reasoning_effort": "medium"}"#);
    assert_eq!(kw("reasoning_budget_tokens", "30", false), "{}");
    for (budget, level) in [(500, "low"), (2047, "low"), (2048, "medium"), (8191, "medium"), (8192, "high"), (31999, "xhigh")] {
        assert_eq!(kw("thinking", &format!(r#"{{"type": "enabled", "budget_tokens": {budget}}}"#), false), format!(r#"{{"reasoning_effort": "{level}"}}"#));
    }
    assert_eq!(anthropic_refusal(&with("output_config", r#"{"format": {"type": "json_schema"}}"#)).0, "output_config.format");
}

#[test]
fn anthropics_budget() {
    let of = |thinking: &str| anthropic_budget(&j(&format!(r#"{{"thinking": {thinking}}}"#)));
    for (thinking, want) in [("null", None), (r#"{"type": "enabled", "budget_tokens": 1024}"#, Some(1024)), (r#"{"type": "disabled"}"#, None), (r#"{"type": "adaptive"}"#, None)] {
        assert_eq!(of(thinking).unwrap(), want, "{thinking}");
    }
    for (thinking, at) in [
        ("true", "thinking"),
        (r#"{"budget_tokens": 1024}"#, "thinking.type"),
        (r#"{"type": "on"}"#, "thinking.type"),
        (r#"{"type": "enabled"}"#, "thinking.budget_tokens"),
        (r#"{"type": "enabled", "budget_tokens": 0}"#, "thinking.budget_tokens"),
        (r#"{"type": "enabled", "budget_tokens": true}"#, "thinking.budget_tokens"),
        (r#"{"type": "enabled", "budget_tokens": "9000"}"#, "thinking.budget_tokens"),
        (r#"{"type": "enabled", "budget_tokens": 1024.0}"#, "thinking.budget_tokens"),
    ] {
        assert_eq!(refusal(of(thinking)).0, at, "{thinking}");
    }
}

#[test]
fn token_limits() {
    let of = |s: &str| token_limit(&j(s), &["max_completion_tokens", "max_tokens"]);
    for (s, want) in [("{}", None), (r#"{"max_tokens": null}"#, None), (r#"{"max_tokens": 5}"#, Some(5)), (r#"{"max_tokens": 5, "max_completion_tokens": 7}"#, Some(7))] {
        assert_eq!(of(s).unwrap(), want, "{s}");
    }
    for bad in ["0", "-1", "true", "1.9", "20.0", r#""12""#, "[1]"] {
        assert_eq!(refusal(of(&format!(r#"{{"max_tokens": {bad}}}"#))).0, "max_tokens", "{bad}");
        assert_eq!(refusal(of(&format!(r#"{{"max_completion_tokens": 5, "max_tokens": {bad}}}"#))).0, "max_tokens", "{bad}");
    }
}

#[test]
fn the_billing_stamp_is_pinned() {
    let pin = |s: &str| pin_billing_stamp(s.to_owned());
    let h = "x-anthropic-billing-header:";
    assert_eq!(pin(&format!("{h} cc_version=2.1.170.bf4; cc_entrypoint=cli; cch=e4157;You are")), format!("{h} cc_version=2.1.170.fff; cc_entrypoint=cli; cch=fffff;You are"));
    assert_eq!(pin(&format!("{h} cc_version=2.1.220.é73;  cc_entrypoint=cli;You")), format!("{h} cc_version=2.1.220.fff;  cc_entrypoint=cli;You"));
    for kept in [
        format!("{h} cc_version=2.1.220; cc_entrypoint=cli;You are"),
        format!("{h} cch={};You are", "a".repeat(17)),
        format!("{h} {} cch=abcde;You are", "x".repeat(160)),
        format!("{h} cc_version=2.1.170.bf4 cch=abcde"),
        format!("Hello.\n{h} cch=abcde;"),
        "You are a helpful assistant. cch=abc; cc_version=1.2.3.4;".to_owned(),
    ] {
        assert_eq!(pin(&kept), kept);
    }
    let m = anthropic(&format!(r#"{{"system": [{{"type": "text", "text": "{h} cch=b145e;"}}, {{"type": "text", "text": "You"}}], "messages": [{{"role": "user", "content": "{h} cch=b145e;"}}]}}"#)).messages;
    assert_eq!(m.iter().map(|m| m.get("content").and_then(J::str).unwrap()).collect::<Vec<_>>(), [format!("{h} cch=fffff;You"), format!("{h} cch=b145e;")]);
}

#[test]
fn tool_choices() {
    let named = |n: &str| Choice::Named(n.to_owned());
    let of = |read: fn(&J) -> Result<Choice>, v: &str| read(&j(&format!(r#"{{"tool_choice": {v}}}"#)));
    for read in [chat_choice, responses_choice] {
        for (v, want) in [("null", Choice::Auto), (r#""auto""#, Choice::Auto), (r#""none""#, Choice::None), (r#""required""#, Choice::Any)] {
            assert_eq!(of(read, v).unwrap(), want, "{v}");
        }
        for bad in [r#""sometimes""#, r#""any""#, "5", "{}", r#"{"type": "banana"}"#, r#"{"type": "function"}"#] {
            assert!(refusal(of(read, bad)).0.starts_with("tool_choice"), "{bad}");
        }
    }
    assert_eq!(of(chat_choice, r#"{"type": "function", "function": {"name": "a"}}"#).unwrap(), named("a"));
    assert!(of(chat_choice, r#"{"type": "function", "name": "a"}"#).is_err());
    for kind in ["function", "custom"] {
        assert_eq!(of(responses_choice, &format!(r#"{{"type": "{kind}", "name": "a"}}"#)).unwrap(), named("a"));
    }
    let of = |v: &str| anthropic_choice(&j(&format!(r#"{{"tool_choice": {v}}}"#)));
    for (v, want) in [
        ("null", (Choice::Auto, false)),
        (r#"{"type": "any"}"#, (Choice::Any, false)),
        (r#"{"type": "none"}"#, (Choice::None, false)),
        (r#"{"type": "tool", "name": "a"}"#, (named("a"), false)),
        (r#"{"type": "auto", "disable_parallel_tool_use": true}"#, (Choice::Auto, true)),
    ] {
        assert_eq!(of(v).unwrap(), want, "{v}");
    }
    for bad in [r#""auto""#, r#"{"type": "required"}"#, r#"{"type": "tool"}"#] {
        assert!(refusal(of(bad)).0.starts_with("tool_choice"), "{bad}");
    }
}
