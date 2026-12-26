use super::*;
use crate::convert::{Chat, anthropic_to_messages, openai_to_messages};
use crate::json::{dumps, loads};
use crate::reply::Detokenizer;
use crate::tokenizer::Tokenizer;
use std::path::PathBuf;

const PACKS: [(&str, &Profile); 3] = [("tokenizer", &QWEN38), ("tokenizer-35b", &QWEN4), ("tokenizer-nano", &NANO)];
const TOOLS: &str = r#"[{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}]"#;

fn pack(name: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../data")).join(name)
}

fn source(name: &str) -> String {
    std::fs::read_to_string(pack(name).join("chat_template.jinja")).unwrap()
}

fn j(s: &str) -> J {
    loads(s).unwrap()
}

fn render(name: &str, chat: Chat) -> String {
    let t = Template::new(&source(name)).unwrap();
    let p = Profile::of(&t).unwrap();
    t.render(chat.messages, p.tools(chat.tools), p.kwargs(&chat.kwargs).unwrap(), false).unwrap()
}

fn openai(name: &str, extra: &str) -> String {
    render(name, openai_to_messages(&j(&format!(r#"{{"messages": [{{"role": "user", "content": "hello"}}], {extra}}}"#))).unwrap())
}

fn anthropic(name: &str, extra: &str) -> String {
    render(name, anthropic_to_messages(&j(&format!(r#"{{"messages": [{{"role": "user", "content": "hello"}}], {extra}}}"#)), true).unwrap())
}

#[test]
fn each_pack_has_its_profile_and_ids() {
    for (name, want) in PACKS {
        let t = Template::new(&source(name)).unwrap();
        assert_eq!(t.source(), source(name));
        assert!(std::ptr::eq(Profile::of(&t).unwrap(), want));
        let tok = Tokenizer::load(&pack(name)).unwrap();
        let mut eos: Vec<u32> = want.stop_tokens.iter().map(|s| tok.id(s).unwrap()).collect();
        eos.sort_unstable();
        assert_eq!((eos.as_slice(), tok.id(want.turn_token)), (want.eos_ids, Some(want.turn_id)));
        assert_eq!(tok.decode(&[want.turn_id]).as_deref(), Ok(want.turn_token));
        assert_eq!(tok.id("no such token"), None);
        let (mut ids, text) = (vec![], "Grüße 你好，世界 🌊👩‍💻 def f(x): return x**2\n".repeat(5));
        tok.encode(&text, &[], &mut ids, &mut vec![]);
        assert_eq!(tok.decode(&ids).as_deref(), Ok(text.as_str()));
        let mut d = Detokenizer::default();
        assert_eq!(ids.iter().map(|i| d.push(&tok, *i)).collect::<String>(), text);
        assert_eq!((d.push(&tok, u32::MAX).as_str(), tok.bytes(tok.n_vocab as u32)), ("\u{fffd}", None));
        assert!(tok.decode(&[u32::MAX]).is_err());
    }
}

#[test]
fn an_unknown_template_is_refused() {
    let other = source("tokenizer-35b").replace("('xhigh', 'high', 'low', 'off')", "('xhigh', 'high', 'medium', 'low', 'off')");
    assert_ne!(other, source("tokenizer-35b"));
    for s in ["{{ messages[0].content }}", &other] {
        let e = Profile::of(&Template::new(s).unwrap()).unwrap_err();
        assert!(e.starts_with("the chat template is none this server knows (qwen3.8, qwen4, nano): its generation prompt ends \""), "{e}");
    }
}

#[test]
fn levels_reach_the_prompt() {
    let effort = |v: &str| format!(r#""reasoning_effort": {v}"#);
    for (given, main, small, nano) in [
        ("null", "xhigh", "high", "high"),
        (r#""none""#, "off", "off", "low"),
        (r#""minimal""#, "low", "low", "low"),
        (r#""medium""#, "medium", "high", "high"),
        (r#""high""#, "xhigh", "high", "high"),
        (r#""xhigh""#, "xhigh", "xhigh", "max"),
        (r#""max""#, "xhigh", "xhigh", "max"),
    ] {
        let p = openai("tokenizer", &effort(given));
        let seen = ["low", "xhigh"].into_iter().find(|l| p.contains(&format!("Reasoning effort is set to {l}.")));
        assert_eq!(if p.ends_with(QWEN38.closed) { "off" } else { seen.unwrap_or("medium") }, main, "{given}");
        let p = openai("tokenizer-35b", &effort(given));
        assert!(p.starts_with(&format!("<|im_start|>system\nReasoning effort is set to {small}.<|im_end|>\n")), "{p}");
        assert!(p.ends_with(if small == "off" { QWEN4.closed } else { QWEN4.opens }));
        let p = openai("tokenizer-nano", &effort(given));
        assert!(p.starts_with("<s>") && p.ends_with("[/INST]"));
        assert!(p.contains(&format!("[MODEL_SETTINGS]{{\"reasoning_effort\": \"{nano}\"}}[/MODEL_SETTINGS][INST]")), "{p}");
    }
    for (req, small, nano) in [
        (r#""thinking": {"type": "disabled"}"#, "off", "low"),
        (r#""output_config": {"effort": "medium"}"#, "high", "high"),
        (r#""thinking": {"type": "enabled", "budget_tokens": 1024}"#, "low", "low"),
        (r#""thinking": {"type": "enabled", "budget_tokens": 31999}"#, "xhigh", "max"),
    ] {
        assert!(anthropic("tokenizer-35b", req).contains(&format!("Reasoning effort is set to {small}.")));
        assert!(anthropic("tokenizer-nano", req).contains(&format!("{{\"reasoning_effort\": \"{nano}\"}}")));
    }
    let e = QWEN4.kwargs(&j(r#"{"reasoning_effort": "huge"}"#)).unwrap_err().to_string();
    assert_eq!(e, "reasoning effort \"huge\" has no level in the qwen4 template");
}

#[test]
fn tool_turns_reach_the_prompt() {
    let calls = r#"{"role": "assistant", "content": "", "tool_calls": [
        {"id": "ca", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}},
        {"id": "cb", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 2}"}}]},
        {"role": "tool", "tool_call_id": "cb", "content": "B"}, {"role": "tool", "tool_call_id": "ca", "content": "A"}"#;
    let req = j(&format!(r#"{{"messages": [{{"role": "user", "content": "hello"}}, {calls}], "tools": {TOOLS}}}"#));
    let small = render("tokenizer-35b", openai_to_messages(&req).unwrap());
    assert!(small.ends_with("<|im_start|>tool\nA\n<|im_end|>\n<|im_start|>tool\nB\n<|im_end|>\n<|im_start|>assistant\n<think>"), "{small}");
    assert!(small.contains("<think></think><tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call><tool_call>"));
    let nano = render("tokenizer-nano", openai_to_messages(&req).unwrap());
    assert!(nano.contains(r#"[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}][/AVAILABLE_TOOLS]"#));
    assert!(nano.ends_with(r#"[/INST][TOOL_CALLS]f[ARGS]{"a": 1}[TOOL_CALLS]f[ARGS]{"a": 2}</s>[TOOL_RESULTS]A[/TOOL_RESULTS][TOOL_RESULTS]B[/TOOL_RESULTS]"#), "{nano}");
    let odd = r#"{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": "{malformed"}}]}]}"#;
    assert!(render("tokenizer", openai_to_messages(&j(odd)).unwrap()).contains("<function=f>\n<parameter=arguments>\n{malformed"));
}

#[test]
fn empty_turns() {
    let t = Template::new(&source("tokenizer")).unwrap();
    let say = |messages: &str, keep| t.render(j(messages).list().unwrap().to_vec(), J::Null, vec![], keep).unwrap();
    let ask = r#"{"role": "user", "content": "ls"}"#;
    for content in ["null", r#""""#, r#"" \n\t""#, "[]", r#"[{"type": "text", "text": ""}]"#] {
        let turn = |more: &str| say(&format!(r#"[{ask}, {{"role": "assistant", "content": {content}{more}}}, {ask}]"#), false);
        assert_eq!(turn(""), say(&format!("[{ask}, {ask}]"), false));
        assert!(turn(r#", "reasoning_content": "Let me.""#).contains("Let me."));
    }
    let empty = format!(r#"[{ask}, {{"role": "assistant", "content": ""}}, {ask}]"#);
    assert_ne!(say(&empty, true), say(&empty, false));
    assert!(say(&format!(r#"[{ask}, {{"role": "assistant", "content": ""}}]"#), false).contains("<|im_start|>assistant\n"));
    let picture = r#"[{"role": "user", "content": "u"}, {"role": "assistant", "content": [{"type": "image", "source": "x"}]}, {"role": "user", "content": "u"}]"#;
    assert!(say(picture, false).contains("<|vision_start|><|image_pad|><|vision_end|>"));
    assert!(say(&format!(r#"[{{"role": "user", "content": ""}}, {{"role": "tool", "content": ""}}, {ask}]"#), false).contains("<tool_response>\n\n</tool_response>"));
}

#[test]
fn capabilities_follow_the_template() {
    let caps = |s: &str| dumps(&capabilities(&Template::new(s).unwrap())).replace("supports_", "");
    let all = |v: [bool; 5]| dumps(&J::obj([("tools", v[0].into()), ("tool_calls", v[1].into()), ("system_role", v[2].into()), ("parallel_tool_calls", v[3].into()), ("preserve_reasoning", v[4].into())]));
    let main = source("tokenizer");
    assert_eq!(caps(&main), all([true; 5]));
    let one = "{% for m in messages %}{% if m.tool_calls and m.tool_calls|length > 1 %}{{ raise_exception('Only one tool call is supported.') }}{% endif %}{% endfor %}";
    assert_eq!(caps(&format!("{one}{main}")), all([true, true, true, false, true]));
    assert_eq!(caps(&format!("{{% set preserve_thinking = false %}}{main}")), all([true, true, true, true, false]));
    for none in ["{{ missing_global() }}", "{# tools <tool_call> <function= #}{{ messages[-1].content }}"] {
        assert_eq!(caps(none), all([false; 5]));
    }
}

#[test]
fn forced_calls() {
    let tools = |l: &str| j(l).list().unwrap().to_vec();
    let (one, two) = (tools(r#"[{"name": "a"}]"#), tools(r#"[{"name": "a"}, {"name": "b"}]"#));
    let named = |n: &str| Choice::Named(n.into());
    for (p, any, a, b) in [(&QWEN4, "<tool_call>\n<function=", "<tool_call>\n<function=a>\n", "<tool_call>\n<function=b>\n"), (&NANO, "[TOOL_CALLS]", "[TOOL_CALLS]a[ARGS]", "[TOOL_CALLS]b[ARGS]")] {
        assert_eq!(p.forced_call(&Choice::Any, &one).unwrap().as_deref(), Some(a));
        assert_eq!(p.forced_call(&Choice::Any, &two).unwrap().as_deref(), Some(any));
        assert_eq!(p.forced_call(&named("b"), &two).unwrap().as_deref(), Some(b));
        for (choice, tools) in [(Choice::Auto, &one), (Choice::None, &one), (Choice::Auto, &vec![])] {
            assert_eq!(p.forced_call(&choice, tools).unwrap(), None);
        }
        for (choice, tools) in [(named("b"), &one), (named("a"), &vec![]), (Choice::Any, &vec![])] {
            assert!(matches!(p.forced_call(&choice, tools), Err(Error::Param { param: Some(at), .. }) if at == "tool_choice"));
        }
    }
}

#[test]
fn a_reply_of_each_format() {
    use crate::contract::Event;
    let calls = |p: &Profile, thinking: bool, text: &str| {
        let mut parser = p.parser(thinking, &j(r#"[{"name": "f"}]"#), true);
        let mut evs = parser.feed(text);
        evs.extend(parser.finish(Some("stop")));
        evs.retain(|e| !matches!(e, Event::ToolStart { .. } | Event::ToolArgs { .. }));
        evs.into_iter().map(|e| match e {
            Event::Reasoning(t) => format!("r:{t}"),
            Event::Content(t) => format!("c:{t}"),
            Event::ToolCall(c) => format!("{}:{}", c.name, dumps(&c.arguments)),
            _ => unreachable!(),
        }).collect::<Vec<_>>()
    };
    let qwen = "He said \"hi\"</think>Calling f.<tool_call>\n<function=f>\n<parameter=a>\n7\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(calls(&QWEN4, true, qwen), ["r:He said \"hi\"", "c:Calling f.", r#"f:{"a": 7}"#]);
    // no switch turns Nano's thinking off, so it is read whatever the request says
    assert_eq!(calls(&NANO, false, "[THINK]hm[/THINK]Calling f.[TOOL_CALLS]f[ARGS]{\"a\": 7}"), ["r:hm", "c:Calling f.", r#"f:{"a": 7}"#]);
}
