use super::*;

fn j(s: &str) -> J {
    loads(s).unwrap()
}

fn openai(req: &str) -> Chat {
    openai_to_messages(&j(req)).unwrap()
}

fn anthropic(req: &str) -> Chat {
    anthropic_to_messages(&j(req), true).unwrap()
}

fn refusal(r: Result<Chat>) -> String {
    r.unwrap_err().to_string()
}

fn with(key: &str, value: &str) -> J {
    let mut req = j(r#"{"messages": [{"role": "user", "content": "u"}]}"#);
    req.set(key, j(value));
    req
}

#[test]
fn messages_sent_as_a_json_string() {
    let call = r#"[{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}}]"#;
    let listed = format!(r#"[{{"role": "user", "content": "u"}}, {{"role": "assistant", "content": "", "tool_calls": {call}}}]"#);
    let want = openai(&format!(r#"{{"messages": {listed}}}"#)).messages;
    assert_eq!(dumps(want[1].get("tool_calls").unwrap()), r#"[{"function": {"name": "f", "arguments": {"x": 1}}, "id": "c1"}]"#);
    let mut encoded = j(&listed);
    if let J::List(l) = &mut encoded {
        l[1].set("tool_calls", call.into());
    }
    for messages in [listed, dumps(&encoded)] {
        assert_eq!(openai_to_messages(&J::obj([("messages", messages.into())])).unwrap().messages, want);
    }
    for none in ["{}", r#"{"messages": null}"#] {
        assert!(openai(none).messages.is_empty() && anthropic(none).messages.is_empty());
    }
    for bad in [r#""not json""#, r#""\"a\"""#, r#""{\"role\": \"user\"}""#, r#"["hi"]"#, r#"[{"role": "user"}, 3]"#, "5", r#"{"role": "user"}"#] {
        let req = J::obj([("messages", j(bad))]);
        for e in [refusal(openai_to_messages(&req)), refusal(anthropic_to_messages(&req, true))] {
            assert!(e.starts_with("messages must be a list of objects"), "{bad}: {e}");
        }
    }
    for calls in [r#"["f"]"#, r#""[1]""#, r#"[{"function": "f"}]"#, r#""{""#] {
        let e = refusal(openai_to_messages(&j(&format!(r#"{{"messages": [{{"role": "assistant", "tool_calls": {calls}}}]}}"#))));
        assert!(e.starts_with("tool_calls must be a list of objects"), "{e}");
    }
}

#[test]
fn a_call_keeps_arguments_that_are_no_object_as_text() {
    for (raw, want) in [
        ("null", "{}"),
        (r#""""#, "{}"),
        (r#""  ""#, "{}"),
        (r#"{"a": 1}"#, r#"{"a": 1}"#),
        (r#""{\"a\": 1}""#, r#"{"a": 1}"#),
        (r#""{cut""#, r#"{"arguments": "{cut"}"#),
        (r#""[1, 2]""#, r#"{"arguments": "[1, 2]"}"#),
        ("[1, 2]", r#"{"arguments": "[1, 2]"}"#),
        ("7", r#"{"arguments": "7"}"#),
    ] {
        assert_eq!(tool_arguments(Some(&j(raw))), j(want), "{raw}");
        let m = anthropic(&format!(r#"{{"messages": [{{"role": "assistant", "content": [{{"type": "tool_use", "name": "f", "input": {raw}}}]}}]}}"#)).messages;
        assert_eq!(dumps(&m[0]), format!(r#"{{"role": "assistant", "content": "", "tool_calls": [{{"function": {{"name": "f", "arguments": {want}}}}}]}}"#));
    }
}

#[test]
fn malformed_tools_are_refused() {
    for bad in [r#""auto""#, r#"["get_weather"]"#, r#"[{"description": "no name"}]"#, r#"{"name": "x"}"#, r#"[{"type": "function", "function": "x"}]"#, r#"[{"type": "function", "function": {"name": ""}}]"#] {
        let req = with("tools", bad);
        for e in [refusal(openai_to_messages(&req)), refusal(anthropic_to_messages(&req, true))] {
            assert!(e.starts_with("tools"), "{e}");
        }
    }
    for (schema, kind) in [(r#""x""#, "str"), (r#"["a"]"#, "list"), ("5", "int"), ("true", "bool")] {
        let e = refusal(openai_to_messages(&with("tools", &format!(r#"[{{"type": "function", "function": {{"name": "f", "parameters": {schema}}}}}]"#))));
        assert_eq!(e, format!("tools[0] (f): \"parameters\" must be an object (the JSON schema of its parameters), not {kind}"));
        let e = refusal(anthropic_to_messages(&with("tools", &format!(r#"[{{"name": "f", "input_schema": {schema}}}]"#)), true));
        assert_eq!(e, format!("tools[0] (f): \"input_schema\" must be an object (the JSON schema of its parameters), not {kind}"));
    }
    for (tools, want) in [
        (r#"[{"name": "f"}]"#, r#"[{"name": "f"}]"#),
        (r#"[{"type": "function", "function": {"name": "f", "parameters": null}}]"#, r#"[{"name": "f", "parameters": null}]"#),
        (r#""[{\"name\": \"f\"}]""#, r#"[{"name": "f"}]"#),
        ("[]", "null"),
        ("null", "null"),
    ] {
        assert_eq!(dumps(&openai_to_messages(&with("tools", tools)).unwrap().tools), want);
    }
    assert_eq!(dumps(&anthropic_to_messages(&with("tools", r#"[{"name": "f"}]"#), true).unwrap().tools), r#"[{"name": "f", "description": "", "parameters": {}}]"#);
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
fn parts_this_server_does_not_read_are_left_out() {
    let chat = |part: &str| dumps(&J::List(openai(&format!(r#"{{"messages": [{{"role": "user", "content": [{{"type": "text", "text": "this one"}}{part}]}}]}}"#)).messages));
    for part in [r#"{"type": "file", "file": {"filename": "a.pdf"}}"#, r#"{"type": "input_audio", "input_audio": {"data": "AA"}}"#] {
        assert_eq!(chat(&format!(", {part}")), chat(""));
    }
    let messages = |b: &str| {
        let req = format!(
            r#"{{"messages": [{{"role": "assistant", "content": [{{"type": "text", "text": "ok"}}{b}]}},
                {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "t1", "content": [{{"type": "text", "text": "found"}}{b}]}}]}}]}}"#
        );
        dumps(&J::List(anthropic(&req).messages))
    };
    for block in ["document", "search_result", "server_tool_use", "web_search_tool_result", "container_upload", "redacted_thinking", "tool_reference"] {
        assert_eq!(messages(&format!(r#", {{"type": "{block}", "content": []}}"#)), messages(""));
    }
    let m = openai(r#"{"messages": [{"role": "system", "content": [{"type": "text", "text": "be brief"}, {"type": "image_url", "image_url": "x"}]}, {"role": "assistant", "content": [{"type": "refusal", "refusal": "No."}]}]}"#);
    assert_eq!(m.messages.iter().map(|m| m.get("content").and_then(J::str).unwrap()).collect::<Vec<_>>(), ["be brief", "No."]);
}

#[test]
fn pictures_keep_their_place_and_source() {
    let chat = openai(r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "x.png"}}, {"type": "input_image", "image_url": "y"}]}]}"#);
    assert_eq!(dumps(chat.messages[0].get("content").unwrap()), r#"[{"type": "text", "text": "a"}, {"type": "image", "source": "x.png"}, {"type": "image", "source": "y"}]"#);
    assert_eq!(images_of(&chat.messages), ["x.png", "y"]);
    let block = r#"{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUI="}}"#;
    let chat = anthropic(&format!(
        r#"{{"messages": [{{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "t", "content": [{block}]}}, {{"type": "text", "text": "see"}}, {{"type": "image", "source": {{"type": "url", "url": "u"}}}}]}}]}}"#
    ));
    assert_eq!(images_of(&chat.messages), ["data:image/jpeg;base64,QUI=", "u"]);
    assert_eq!(chat.messages[0].get("role").and_then(J::str), Some("tool"));
    let e = refusal(openai_to_messages(&j(r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": 5}]}]}"#)));
    assert_eq!(e, "the request is malformed (AttributeError: 'int' object has no attribute 'startswith')");
}

#[test]
fn wrong_shapes_are_refused_in_pythons_words() {
    for (content, want) in [
        ("5", "TypeError: 'int' object is not iterable"),
        (r#"["x"]"#, "AttributeError: 'str' object has no attribute 'get'"),
        (r#"[{"type": "text", "text": null}]"#, "TypeError: sequence item 0: expected str instance, NoneType found"),
    ] {
        let e = refusal(anthropic_to_messages(&j(&format!(r#"{{"messages": [{{"role": "user", "content": {content}}}]}}"#)), true));
        assert_eq!(e, format!("the request is malformed ({want})"));
    }
    let e = refusal(anthropic_to_messages(&j(r#"{"messages": [{"content": "x"}]}"#), true));
    assert_eq!(e, "the request is malformed (KeyError: 'role')");
}

#[test]
fn thinking_levels() {
    let level = |v: &str| effort_kwargs(&j(v)).map(|k| dumps(&k)).map_err(|e| e.to_string());
    let off = r#"{"enable_thinking": false}"#;
    for (v, want) in [("null", "{}"), (r#""""#, "{}"), ("false", off), (r#""none""#, off), (r#""Minimal""#, off), (r#"" LOW ""#, r#"{"reasoning_effort": "low"}"#), (r#""max""#, r#"{"reasoning_effort": "xhigh"}"#)] {
        assert_eq!(level(v).as_deref(), Ok(want));
    }
    assert_eq!(level(r#""it's""#), Err("unknown reasoning effort \"it's\": use none, low, medium, high or xhigh".into()));
    let kw = |req: &str| dumps(&openai(req).kwargs);
    assert_eq!(kw(r#"{"reasoning_effort": false, "reasoning": {"effort": "high"}}"#), off);
    assert_eq!(kw(r#"{"reasoning_effort": "", "reasoning": {"effort": "high"}}"#), r#"{"reasoning_effort": "high"}"#);
    assert_eq!(kw(r#"{"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}"#), off);
    assert_eq!(kw(r#"{"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "low"}}"#), r#"{"reasoning_effort": "low"}"#);
}

#[test]
fn anthropic_thinks_only_when_asked() {
    let kw = |extra: &str, unasked: bool| dumps(&anthropic_to_messages(&j(extra), unasked).unwrap().kwargs);
    let off = r#"{"enable_thinking": false}"#;
    assert_eq!((kw("{}", true).as_str(), kw("{}", false).as_str()), ("{}", off));
    assert_eq!(kw(r#"{"thinking": {"type": "disabled"}}"#, true), off);
    assert_eq!(kw(r#"{"output_config": {"effort": "medium"}}"#, false), r#"{"reasoning_effort": "medium"}"#);
    assert_eq!(kw(r#"{"reasoning_budget_tokens": 30}"#, false), "{}");
    for (budget, level) in [("500", "low"), ("2047", "low"), ("2048", "medium"), ("8191", "medium"), ("8192", "high"), ("31999", "xhigh"), (r#"" 9_000 ""#, "high")] {
        assert_eq!(kw(&format!(r#"{{"thinking": {{"type": "enabled", "budget_tokens": {budget}}}}}"#), false), format!(r#"{{"reasoning_effort": "{level}"}}"#));
    }
}

#[test]
fn anthropics_budget() {
    for (req, want) in [
        (r#"{"thinking": {"type": "enabled", "budget_tokens": 1024}}"#, Some(1024)),
        (r#"{"thinking": {"type": "disabled", "budget_tokens": 1024}}"#, None),
        (r#"{"thinking": {"budget_tokens": 1024}, "reasoning_budget_tokens": 0}"#, None),
        (r#"{"thinking": {"budget_tokens": 1024}, "reasoning_budget_tokens": null}"#, Some(1024)),
        (r#"{"thinking": {"budget_tokens": true}}"#, None),
        (r#"{"thinking": {"budget_tokens": 0}}"#, None),
        ("{}", None),
    ] {
        assert_eq!(anthropic_budget(&j(req)), want, "{req}");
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
    for (choice, kind, name) in [
        ("null", "auto", None),
        (r#""none""#, "none", None),
        (r#""required""#, "required", None),
        (r#"{"type": "any"}"#, "required", None),
        (r#"{"type": "none"}"#, "none", None),
        (r#"{"type": "tool", "name": "a"}"#, "named", Some("a")),
        (r#"{"type": "function", "function": {"name": "a"}}"#, "named", Some("a")),
        (r#"{"type": "function", "name": "a"}"#, "named", Some("a")),
        (r#"{"type": "function"}"#, "unknown", None),
        (r#"{"type": "banana"}"#, "unknown", None),
        (r#""sometimes""#, "unknown", None),
    ] {
        assert_eq!(tool_choice_of(Some(&j(choice))).unwrap(), (kind.to_owned(), name.map(str::to_owned)), "{choice}");
    }
}
