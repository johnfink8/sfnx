//! The three APIs and structured output on generated input, for check_api.py: a JSON line in, a JSON line out.
use sfnx_front::contract::{Event, ToolCall};
use sfnx_front::error::{Error, Result};
use sfnx_front::service::{Done, Out};
use sfnx_front::structured::{Validator, prepare_format};
use sfnx_front::value::J;
use sfnx_front::{anthropic, json, openai, responses};
use std::io::{BufRead, Write};

fn text(v: &J, at: usize) -> String {
    v.list().and_then(|l| l.get(at)).and_then(J::str).expect("a text").to_owned()
}

fn number(v: &J, key: &str) -> usize {
    v.get(key).and_then(J::num).unwrap_or(0.0) as usize
}

fn out(v: &J) -> Out {
    let part = |i: usize| v.list().expect("an event")[i].clone();
    Out::Event(match text(v, 0).as_str() {
        "ping" => return Out::Ping,
        "done" => {
            let d = part(1);
            return Out::Done(Done {
                finish: d.get("finish").and_then(J::str).expect("a finish").to_owned(),
                completion_tokens: number(&d, "completion_tokens"),
                reused: number(&d, "reused") as u64,
                timings: d.get("timings").cloned().unwrap_or_default(),
                reasoning_tokens: number(&d, "reasoning_tokens"),
                stop_sequence: d.get("stop_sequence").and_then(J::str).map(str::to_owned),
            });
        }
        "reasoning" => Event::Reasoning(text(v, 1)),
        "content" => Event::Content(text(v, 1)),
        "tool_start" => Event::ToolStart { id: text(v, 1), name: text(v, 2) },
        "tool_args" => Event::ToolArgs { id: text(v, 1), text: text(v, 2) },
        "tool_call" => Event::ToolCall(ToolCall { id: text(v, 1), name: text(v, 2), arguments: part(3) }),
        k => panic!("event {k}"),
    })
}

/// The levels as the request gives them, checked; `convert` reads them in the server.
fn levels(v: &J) -> Result<J> {
    let level = match v {
        J::Null => return Ok(J::Map(vec![])),
        J::Str(s) if s.is_empty() => return Ok(J::Map(vec![])),
        J::Bool(false) => "none".to_owned(),
        J::Str(s) => s.trim().to_lowercase(),
        _ => String::new(),
    };
    match level.as_str() {
        "none" | "off" | "minimal" => Ok(J::obj([("enable_thinking", J::Bool(false))])),
        "low" | "medium" | "high" | "xhigh" => Ok(J::obj([("reasoning_effort", J::from(level))])),
        _ => Err(Error::invalid("unknown reasoning effort")),
    }
}

fn error(e: &Error) -> J {
    let (param, code) = match e {
        Error::Param { param, code, .. } => (param.as_deref(), code.as_deref()),
        _ => (None, None),
    };
    responses::error_body(&e.to_string(), if matches!(e, Error::Structured(_)) { "structured" } else { "invalid_request_error" }, param, code)
}

/// Every step's items, and the error that ended them.
fn steps(given: &J, sent: &mut Vec<J>, mut push: impl FnMut(&Out) -> Result<Vec<J>>) -> J {
    for v in given.get("events").and_then(J::list).expect("events") {
        match push(&out(v)) {
            Ok(more) => sent.extend(more),
            Err(e) => return error(&e),
        }
    }
    J::Null
}

fn answer(given: &J) -> Result<J> {
    let n = number(given, "prompt_tokens");
    let get = |k: &str| given.get(k).filter(|v| !v.is_null());
    let done = |sent: Vec<J>, error: J, whole: J| J::obj([("sent", J::List(sent)), ("error", error), ("whole", whole)]);
    match given.get("op").and_then(J::str).expect("an op") {
        "openai" => {
            let validator = prepare_format(get("format"), vec![], false)?.1;
            let mut s = openai::Stream::new("m", n, validator);
            let mut sent = s.start();
            let error = steps(given, &mut sent, |o| s.push(o));
            let whole = if error.is_null() { openai::collect(&sent) } else { J::Null };
            Ok(done(sent, error, whole))
        }
        "anthropic" => {
            let mut s = anthropic::Stream::new("m", n);
            let mut sent = s.start();
            let error = steps(given, &mut sent, |o| Ok(s.push(o)));
            let whole = anthropic::collect(&sent);
            Ok(done(sent, error, whole))
        }
        "responses" => {
            let max = match given.get("max_tokens") {
                Some(J::Int(n)) => Some(*n),
                _ => None,
            };
            let r = responses::read_with(given.get("req").expect("a request"), get("effort").and_then(J::str), max, &levels)?;
            let mut a = responses::Assembler::new(&r, "m", n);
            let mut sent = a.start();
            sent.push(a.in_progress());
            let error = steps(given, &mut sent, |o| a.push(o));
            if let Some(m) = error.get("error").and_then(|e| e.get("message")).and_then(J::str) {
                sent.push(a.failed(m, "structured_output_failed"));
            }
            let whole = responses::collect(&sent);
            let skipped = J::List(r.skipped.iter().map(|s| J::from(s.as_str())).collect());
            let mut v = done(sent, error, whole);
            v.set("read", J::List(vec![J::List(r.chat.messages), r.chat.tools, r.chat.kwargs, skipped, r.req]));
            Ok(v)
        }
        "format" => {
            let (messages, validator) = prepare_format(get("format"), vec![], given.get("with_tools").is_some_and(J::truthy))?;
            let check = |v: &Validator, a: &J| match v.check(&text(a, 0), &text(a, 1)) {
                Ok(s) => J::List(vec![J::from("ok"), J::from(s)]),
                Err(e) => J::List(vec![J::from("bad"), J::from(e.to_string())]),
            };
            let answers = given.get("answers").and_then(J::list).unwrap_or(&[]);
            let checked = validator.map_or(J::Null, |v| J::List(answers.iter().map(|a| check(&v, a)).collect()));
            Ok(J::obj([("messages", J::List(messages)), ("answers", checked)]))
        }
        op => panic!("op {op}"),
    }
}

fn main() {
    let mut to = std::io::BufWriter::new(std::io::stdout().lock());
    for line in std::io::stdin().lock().lines() {
        let given = json::loads(&line.expect("a line")).expect("JSON");
        let v = answer(&given).unwrap_or_else(|e| J::obj([("refused", error(&e))]));
        writeln!(to, "{}", json::dumps(&v)).expect("stdout");
    }
}
