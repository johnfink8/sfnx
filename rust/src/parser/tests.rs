use super::*;
use crate::json::loads;

const WRITE: &str = r#"[{"name": "write", "parameters": {"properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}]"#;
const TOOLS: &str = r#"[{"name": "functions.exec", "parameters": {"properties": {"input": {"type": "string"}}}},
    {"name": "shell", "parameters": {"properties": {"cmd": {"type": "string"}}}},
    {"name": "ns.web_search", "parameters": {"properties": {"q": {"type": "string"}}}},
    {"name": "read_file", "parameters": {"properties": {"limit": {"type": "integer"}, "path": {"type": "string"}}}}]"#;
const CALL: &str = "<tool_call>\n<function=write>\n<parameter=path>\nfile.txt\n</parameter>\n</function>\n</tool_call>";
const WIDTHS: [usize; 5] = [1, 2, 3, 7, 100_000];

fn j(s: &str) -> J {
    loads(s).unwrap()
}

/// What a client sees of a reply, whatever the pieces: the texts, the calls, and each call's streamed arguments.
#[derive(Debug, PartialEq, Default)]
struct Seen {
    reasoning: String,
    content: String,
    calls: Vec<(String, J)>,
    streamed: Vec<String>,
}

impl Seen {
    fn names(&self) -> Vec<&str> {
        self.calls.iter().map(|c| c.0.as_str()).collect()
    }
}

fn read(p: &mut dyn Parser, text: &str, width: usize, reason: Option<&str>) -> Seen {
    let chars: Vec<char> = text.chars().collect();
    let mut evs: Vec<Event> = chars.chunks(width).flat_map(|c| p.feed(&c.iter().collect::<String>())).collect();
    evs.extend(p.finish(reason));
    let (mut seen, mut ids) = (Seen::default(), vec![]);
    for e in evs {
        match e {
            Event::Reasoning(t) => seen.reasoning += &t,
            Event::Content(t) => seen.content += &t,
            Event::ToolStart { id, .. } => {
                assert!(id.len() == 29 && !ids.contains(&id));
                ids.push(id);
                seen.streamed.push(String::new());
            }
            Event::ToolArgs { id, text } => {
                assert_eq!(ids.last(), Some(&id));
                *seen.streamed.last_mut().unwrap() += &text;
            }
            Event::ToolCall(c) => seen.calls.push((c.name, c.arguments)),
        }
    }
    seen
}

/// The reply cut every way, which must all look the same.
fn every_way(make: &dyn Fn() -> Box<dyn Parser>, text: &str, reason: Option<&str>) -> Seen {
    let whole = read(&mut *make(), text, 100_000, reason);
    for width in WIDTHS {
        assert_eq!(read(&mut *make(), text, width, reason), whole, "{text:?} by {width}");
    }
    whole
}

fn thinking(tools: &str, text: &str, reason: Option<&str>) -> Seen {
    every_way(&|| qwen(true, &j(tools), true, false), text, reason)
}

fn answering(tools: &str, text: &str) -> Seen {
    every_way(&|| qwen(false, &j(tools), true, true), text, None)
}

fn args(s: &str) -> J {
    j(s)
}

// ------------------------------------------------------------------ calls in the answer
#[test]
fn a_value_keeps_the_terminators() {
    let content = "Close each value with </parameter> and the call with </function></tool_call>.\n<parameter=x>\nnot a parameter\n</parameter>\nend";
    let text = format!("</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\ndoc.md\n</parameter>\n<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>");
    let seen = thinking(WRITE, &text, None);
    let want = J::obj([("path", "doc.md".into()), ("content", content.into())]);
    assert_eq!(seen.calls, [("write".to_owned(), want.clone())]);
    assert_eq!((loads(&seen.streamed[0]), seen.content.as_str()), (Ok(want), ""));
}

#[test]
fn a_tag_named_in_prose_is_content() {
    for prose in ["I will use the `<tool_call>` format now.", "Next I emit a <tool_call> block.", "Two tags <tool_call> and <tool_call>x, then the call."] {
        let seen = thinking(WRITE, &format!("</think>\n\n{prose}\n{CALL}"), None);
        assert_eq!((seen.names(), seen.content.as_str()), (vec!["write"], prose));
    }
    let seen = thinking(WRITE, "</think>\n\nThe format starts with <tool_call>", None);
    assert_eq!((seen.names(), seen.content.as_str()), (vec![], "The format starts with <tool_call>"));
}

#[test]
fn a_call_the_reply_ends_inside_stays_open() {
    let call = "</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\nnotes.txt\n</parameter>\n<parameter=content>\n";
    let cut = thinking(WRITE, &format!("{call}first half of the fi"), None);
    assert_eq!((cut.names(), cut.streamed[0].as_str()), (vec![], r#"{"path":"notes.txt","content":"first half of the fi"#));
    for end in ["\n</tool_call>", ""] {
        let seen = thinking(WRITE, &format!("{call}all of it\n</parameter>\n</function>{end}"), None);
        assert_eq!(seen.names(), ["write"]);
        assert_eq!(loads(&seen.streamed[0]), Ok(args(r#"{"path": "notes.txt", "content": "all of it"}"#)));
    }
}

#[test]
fn a_body_that_does_not_read_is_unread() {
    let mut p = qwen(false, &j(WRITE), true, false);
    let seen = read(&mut *p, "<tool_call><function=write>junk <parameter=x</tool_call>then", 3, None);
    assert_eq!((seen.names(), seen.streamed[0].as_str(), seen.content.as_str()), (vec![], "{}", "then"));
    assert_eq!(p.counts(), (0, 0, 1));
}

fn body(opener: &str, param: &str, value: &str) -> String {
    format!("<tool_call>\n{opener}\n<parameter={param}>\n{value}\n</parameter>\n</function>\n</tool_call>")
}

#[test]
fn a_drifted_opener_is_still_the_call() {
    for opener in ["<=functions.exec>", "<function:functions.exec>", "<function =functions.exec>", "<functions.exec>", "<= functions.exec >", "<function=functions.exec>"] {
        let seen = answering(TOOLS, &body(opener, "input", "1+1"));
        assert_eq!((seen.calls, seen.content.as_str()), (vec![("functions.exec".to_owned(), args(r#"{"input": "1+1"}"#))], ""), "{opener}");
    }
    let seen = answering(TOOLS, &format!("Let me run it.\n{}\nDone.", body("<=shell>", "cmd", "ls")));
    assert_eq!((seen.names(), seen.content.as_str()), (vec!["shell"], "Let me run it.Done."));
}

#[test]
fn an_undeclared_name_stays_text() {
    for (raw, unread) in [(body("<=missing>", "input", "1"), 1), ("Use a <tool_call> block for that.".to_owned(), 0), ("<tool_call> then the name".to_owned(), 0)] {
        let mut p = qwen(false, &j(TOOLS), true, true);
        let seen = read(&mut *p, &raw, 3, None);
        assert_eq!((seen.names(), seen.streamed.len(), &seen.content, p.counts().2), (vec![], 0, &raw, unread));
    }
    let other = body("<function=get_indicators>", "symbol", "600076");
    let seen = answering(TOOLS, &format!("I will check.\n{other}"));
    assert_eq!((seen.streamed.len(), seen.content), (0, format!("I will check.\n{other}")));
    let seen = answering(TOOLS, &format!("{other}\n{}", body("<function=shell>", "cmd", "ls")));
    assert_eq!((seen.names(), &seen.content), (vec!["shell"], &other));
}

#[test]
fn a_namespace_tool_in_the_responses_spelling_counts() {
    assert_eq!(answering(TOOLS, &body("<function=ns__web_search>", "q", "x")).names(), ["ns__web_search"]);
}

#[test]
fn without_tools_a_call_counts_only_when_asked_for() {
    let raw = body("<function=search>", "q", "2+2");
    for tools in ["null", "[]"] {
        assert_eq!(answering(tools, &raw).content, raw);
        assert_eq!(every_way(&|| qwen(false, &j(tools), true, false), &raw, None).names(), ["search"]);
    }
}

#[test]
fn a_space_before_the_name() {
    let tools = r#"[{"name": "capture", "parameters": {"properties": {"content": {"type": "string"}}}}]"#;
    let call = body("<function= capture>", "content", "42");
    for text in [format!("Let me save this.\n{call}\n"), format!("Saving it.</think>\n\n{call}")] {
        assert_eq!(thinking(tools, &text, Some("stop")).calls, [("capture".to_owned(), args(r#"{"content": "42"}"#))]);
    }
}

#[test]
fn typed_arguments() {
    let schema = j(r#"{"parameters": {"properties": {"s": {"type": "string"}, "n": {"type": "integer"}, "bad": 5}}}"#);
    let call = parse_tool_call("<function=f><parameter=s>1</parameter><parameter=n>\n1\n</parameter><parameter=bad>[1]</parameter><parameter=x>a b</parameter></function>", Some(&schema));
    assert_eq!(call.unwrap().arguments, args(r#"{"s": "1", "n": 1, "bad": [1], "x": "a b"}"#));
    assert_eq!(parse_tool_call("no call", None), Err("malformed tool call: no call".into()));
}

// ------------------------------------------------------------------ calls in the thinking
#[test]
fn every_specimen() {
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../front/fixtures/rcall_specimens.json");
    let all = j(&std::fs::read_to_string(file).unwrap());
    let specimens = all.get("specimens").unwrap().list().unwrap();
    let mut acts = 0;
    for s in specimens {
        let tools = s.get("tools").unwrap().list().unwrap().iter().map(|n| J::obj([("name", n.clone())])).collect();
        let tools = J::List(tools);
        let seen = every_way(&|| qwen(true, &tools, true, false), s.get("input").unwrap().str().unwrap(), s.get("finish").unwrap().str());
        let want: Vec<&str> = s.get("calls").unwrap().list().unwrap().iter().map(|c| c.str().unwrap()).collect();
        assert_eq!(seen.names(), want, "{:?}", s.get("name"));
        acts += !want.is_empty() as usize;
    }
    assert_eq!((specimens.len(), acts), (37, 16));
}

#[test]
fn a_call_alone_at_the_end_of_the_thinking_is_an_act() {
    for (text, n) in [
        (format!("I will write it now.\n\n{CALL}"), 1),
        (CALL.to_owned(), 1),
        (format!("Hmm.\n  {CALL}\n"), 1),
        (format!("Two steps.\n{CALL}\n\n{CALL}"), 2),
        (format!("Two steps.\n{CALL}\n</think>\n\ndone"), 1),
        (format!("```\nx\n```\n{CALL}"), 1),
        (format!("~~~\nx\n~~~\n{CALL}"), 1),
        (format!("a `b` c\n{CALL}"), 1),
    ] {
        let seen = thinking(WRITE, &text, Some("stop"));
        assert_eq!((seen.calls.len(), seen.streamed.len()), (n, 0), "{text}");
    }
    assert_eq!(thinking(WRITE, &format!("Let me think.\n\n{CALL}"), None).reasoning, "Let me think.\n\n");
}

#[test]
fn a_quoted_call_in_the_thinking_is_reasoning() {
    let rm = CALL.replace("file.txt", "rm -rf build");
    for text in [
        format!("I could run\n{rm}\nbut first let me check what build holds..."),
        format!("Example:\n```xml\n{rm}\n```\nok"),
        format!("Example:\n~~~\n{rm}\n~~~\nok"),
        format!("~~~\n```\n{rm}"),
        format!("The format is {rm} ok."),
        "I must emit `<tool_call>` then more".to_owned(),
        format!("Use `\n{rm}"),
        format!("> {rm}"),
        format!("Plan: {rm}"),
        format!("go\n{}", rm.replace("write", "other")),
        format!("ok\n{rm}\n<tool_c"),
        "before<tool_call>\n<function=write>\n".to_owned(),
    ] {
        let seen = thinking(WRITE, &text, Some("stop"));
        assert_eq!((seen.names(), &seen.reasoning), (vec![], &text));
    }
    for cut in ["length", "cancel", "error", "disconnect"] {
        let text = format!("Now.\n{rm}");
        assert_eq!(thinking(WRITE, &text, Some(cut)).reasoning, text);
    }
}

#[test]
fn a_call_in_the_thinking_waits_and_is_counted() {
    for (reason, counts) in [("length", (0, 1, 0)), ("stop", (1, 0, 0))] {
        let mut p = qwen(true, &j(WRITE), true, false);
        assert_eq!(p.feed(&format!("go\n{CALL}")), [Event::Reasoning("go\n".into())]);
        assert!(p.has_pending() && p.thinking());
        p.finish(Some(reason));
        assert_eq!(p.counts(), counts);
    }
}

#[test]
fn without_tools_the_thinking_is_only_text() {
    for tools in ["null", "[]"] {
        let seen = thinking(tools, &format!("before\n{CALL}\n</think>\n\nanswer"), None);
        assert_eq!((seen.names(), &seen.reasoning, seen.content.as_str()), (vec![], &format!("before\n{CALL}\n"), "answer"));
    }
}

#[test]
fn the_thinking_ending_inside_a_call_makes_it_text() {
    let seen = thinking(WRITE, "a\n<tool_call>\n<function=write>\nhmm</think>\n\nthe answer", None);
    assert_eq!((seen.reasoning.as_str(), seen.content.as_str()), ("a\n<tool_call>\n<function=write>\nhmm", "the answer"));
}

#[test]
fn a_tag_that_never_closes_stops_holding_the_thinking() {
    let mut p = qwen(true, &j(WRITE), true, false);
    p.feed("a\n<tool_call>");
    assert_eq!(p.feed(&"é".repeat(32768)), []);
    assert_eq!(p.feed("é"), [Event::Reasoning(format!("<tool_call>{}", "é".repeat(32769)))]);
}

#[test]
fn a_partial_tag_is_held() {
    let mut p = qwen(true, &j(WRITE), true, false);
    assert_eq!(p.feed("hello <tool_c"), [Event::Reasoning("hello ".into())]);
    assert_eq!(p.held(), "<tool_c");
    assert_eq!(p.feed("ats"), [Event::Reasoning("<tool_cats".into())]);
}

#[test]
fn a_quoted_think_end_is_reasoning() {
    for quote in ["in rcall, `</think>` could arrive inside", "returns \"</think>\\n\\n2\", no call", "split it on '</think>' first"] {
        let seen = thinking(WRITE, &format!("plan\n{quote}\ndone\n</think>\n\nanswer"), None);
        assert_eq!((seen.reasoning, seen.content.as_str()), (format!("plan\n{quote}\ndone\n"), "answer"));
    }
    for thought in ["she said \"yes\"", "it is `x`", "it is 'x'"] {
        assert_eq!(thinking(WRITE, &format!("{thought}</think>\n\nanswer"), None).reasoning, thought);
        // a template with no line break after the tag has no such tell
        let seen = every_way(&|| qwen(true, &J::Null, false, true), &format!("{thought}</think>answer"), None);
        assert_eq!((seen.reasoning.as_str(), seen.content.as_str()), (thought, "answer"));
    }
    let seen = thinking(WRITE, "say \"</think>", None);
    assert_eq!((seen.reasoning.as_str(), seen.content.as_str()), ("say \"", ""));
}

#[test]
fn code_in_the_answer_quotes_calls() {
    for body in [
        format!("Format:\n```xml\n{CALL}\n```\nDone."),
        format!("Format:\n~~~\n{CALL}\n~~~\nDone."),
        format!("Use `{CALL}` like this."),
        format!("Use `x`, then `\n{CALL}`"),
        format!("```\n{CALL}"),
        format!("Text\n\n```python\nx = 1\n```\n```\n{CALL}"),
    ] {
        let seen = thinking(WRITE, &format!("ok</think>\n\n{body}"), None);
        assert_eq!((seen.names(), &seen.content), (vec![], &body));
    }
    for before in ["", "Let me do it.\n\n", "Let me do it. ", "```\ncode\n```\n", "`a` and `b` ", "~~~\nx\n~~~\n\n"] {
        assert_eq!(thinking(WRITE, &format!("ok</think>\n\n{before}{CALL}"), Some("length")).names(), ["write"], "{before}");
    }
}

// ------------------------------------------------------------------ the pieces
#[test]
fn held_ends() {
    let tags = ["a", "aaa", "abab", "baab", "<tool_call>", "</think>"];
    let slow = |text: &str| (1..=text.len()).rev().find(|n| text.is_char_boundary(text.len() - n) && tags.iter().any(|t| t.len() > *n && t.starts_with(&text[text.len() - n..]))).unwrap_or(0);
    let mut texts = vec![String::new()];
    for _ in 0..7 {
        texts = texts.iter().flat_map(|t| ["", "a", "b", "<", "é"].map(|c| format!("{t}{c}"))).collect();
        texts.dedup();
        for t in texts.iter().step_by(1 + texts.len() / 2000) {
            assert_eq!(hold(t, &tags), slow(t), "{t}");
        }
    }
    for n in 0.."<tool_call>".len() {
        assert_eq!(hold(&format!("🙂日本語<<{}", &"<tool_call>"[..n]), &tags), n.max(1));
    }
}

#[test]
fn code_tracking() {
    let mut t = Track::default();
    for (text, ok, code) in [
        ("Reasoning `inline", false, true),
        ("` café 🙂\n\n", true, false),
        ("  ``", false, false),
        ("`python\n", false, true),
        ("~~~\n", false, true),
        ("```\n", true, false),
        ("```quoted```\n", true, false),
        ("\u{1c} ", true, false),
        ("a `\n", false, true),
        ("\n", true, false),
    ] {
        t.add(text);
        assert_eq!((t.opener_ok(), t.in_code()), (ok, code), "{text:?}");
    }
}

/// A piece costs the same after 100K of them: each reply here once made a parser search its whole text again.
#[test]
fn a_piece_costs_its_own_length() {
    let open = "<tool_call><function=write><parameter=content>";
    let raw = "<tool_call><function=write><parameter=x>";
    let cases = [
        (true, "", "word "),
        (true, "a\n<tool_call>", "x"),
        (false, "", "\n"),
        (false, open, "word "),
        (false, &format!("{open}</parameter></tool_call>"), "word "),
        (false, &format!("{open}</parameter>"), " "),
        (false, raw, "word "),
        (false, &format!("{raw}</tool_call></parameter>"), " "),
        (false, "<tool_call>", " "),
        (false, "<tool_call><=", "a"),
        (false, "<tool_call><function=", "a"),
        (false, "<tool_call><function=write", "\n"),
    ];
    for (think, start, piece) in cases {
        run(qwen(think, &j(WRITE), true, true), start, piece);
    }
    for (start, piece) in [("[THINK]", "word "), ("", "\n"), ("[TOOL_CALLS]write[ARGS]", " "), ("[TOOL_CALLS]write[ARGS]{\"a\": \"", "word ")] {
        run(mistral(true, &j(WRITE), true), start, piece);
    }
    fn run(mut p: Box<dyn Parser>, start: &str, piece: &str) {
        let t = std::time::Instant::now();
        p.feed(start);
        for _ in 0..200_000 {
            p.feed(piece);
        }
        p.finish(None);
        assert!(t.elapsed().as_secs_f64() < 2.0, "{start:?} and {piece:?} took {:?}", t.elapsed());
    }
}

// ------------------------------------------------------------------ Mistral's format
const FG: &str = r#"[{"name": "f"}, {"name": "g"}]"#;

fn nano(text: &str) -> Seen {
    every_way(&|| mistral(true, &j(FG), false), text, None)
}

#[test]
fn a_mistral_reply() {
    let seen = nano("[THINK]x [y] z[/THINK]\nAnswer {not json}.[TOOL_CALLS]f[ARGS]{\"s\": \"a\\\"}[TOOL_CALLS]\", \"n\": [1]}[TOOL_CALLS]g[ARGS] {}");
    assert_eq!((seen.reasoning.as_str(), seen.content.as_str()), ("x [y] z", "Answer {not json}."));
    assert_eq!(seen.calls, [("f".to_owned(), args(r#"{"s": "a\"}[TOOL_CALLS]", "n": [1]}"#)), ("g".to_owned(), args("{}"))]);
    assert_eq!(seen.streamed.iter().map(|s| j(s)).collect::<Vec<_>>(), seen.calls.iter().map(|c| c.1.clone()).collect::<Vec<_>>());
    let seen = nano("[THINK]plan[TOOL_CALLS]f[ARGS]{\"a\": 1}");
    assert_eq!((seen.reasoning.as_str(), seen.content.as_str(), seen.names()), ("plan", "", vec!["f"]));
}

#[test]
fn mistral_calls_that_are_not_calls_are_text() {
    for text in ["[TOOL_CALLS]h[ARGS]{\"a\": 1}", "[TOOL_CALLS]f[ARGS][1, 2]", "[TOOL_CALLS]f no args\nmore"] {
        assert_eq!(nano(text), Seen { content: text.to_owned(), ..Default::default() });
        let mut p = mistral(true, &j(FG), false);
        read(&mut *p, text, 1, None);
        assert_eq!(p.counts(), (0, 0, 1));
    }
}

#[test]
fn a_cut_mistral_call_stays_unfinished() {
    let mut p = mistral(true, &j(FG), false);
    let seen = read(&mut *p, "[TOOL_CALLS]f[ARGS]{\"a\": 1", 3, None);
    assert_eq!((seen.names(), seen.streamed[0].as_str()), (vec![], "{\"a\": 1"));
    assert!(p.in_content());
}

#[test]
fn a_mistral_call_without_declared_tools() {
    for (declared_only, calls) in [(false, vec!["f"]), (true, vec![])] {
        assert_eq!(every_way(&|| mistral(true, &J::Null, declared_only), "[TOOL_CALLS]f[ARGS]{\"a\": 1}", None).names(), calls);
    }
}
