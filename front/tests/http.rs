//! The whole server over the mock engine: its start, its endpoints, its end.
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use sfnx_front::json;
use sfnx_front::value::J;

fn num(j: &J, key: &str) -> f64 {
    j.get(key).and_then(J::num).unwrap_or_else(|| panic!("no {key} in {j:?}"))
}

struct Server {
    child: Child,
    port: u16,
    lines: Vec<String>,
}

impl Server {
    fn start(args: &[&str]) -> Server {
        let pack = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/tokenizer");
        let mut child = Command::new(env!("CARGO_BIN_EXE_sfnx-front"))
            .args(["--engine", "mock", "--port", "0", "--tokenizer", pack])
            .args(args)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let mut lines = vec![];
        let port = loop {
            let mut line = String::new();
            assert!(out.read_line(&mut line).unwrap() > 0, "it ended after {lines:?}");
            lines.push(line.trim_end().to_owned());
            if let Some(rest) = line.strip_prefix("ready: http://127.0.0.1:") {
                break rest.split('/').next().unwrap().parse().unwrap();
            }
        };
        std::thread::spawn(move || out.read_to_end(&mut vec![]));
        Server { child, port, lines }
    }

    /// The status and the body.
    fn ask(&self, method: &str, path: &str, headers: &str, body: &str) -> (u16, String) {
        let mut c = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        write!(c, "{method} {path} HTTP/1.0\r\nHost: localhost\r\n{headers}Content-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        let (head, body) = out.split_once("\r\n\r\n").unwrap();
        (head.split(' ').nth(1).unwrap().parse().unwrap(), body.to_owned())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

const HI: &str = r#""messages": [{"role": "user", "content": "hi"}], "max_tokens": 200"#;

#[test]
fn every_api_answers_whole_and_streamed() {
    let s = Server::start(&["--script", "Thinking.</think>\n\nHello there.", "--no-api-monitor"]);
    assert!(s.lines[0].starts_with("[sfnx] chat template: "), "{:?}", s.lines);
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let (code, body) = s.ask("POST", path, "", &format!("{{{HI}}}"));
        assert!(code == 200 && body.contains("Hello there."), "{path}: {body}");
        let (code, body) = s.ask("POST", path, "", &format!("{{{HI}, \"stream\": true}}"));
        assert!(code == 200 && body.contains("data: {"), "{path}: {body}");
        assert_eq!(body.ends_with("data: [DONE]\n\n"), path == "/v1/chat/completions");
    }
    let (code, body) = s.ask("POST", "/v1/responses", "", r#"{"input": "hi"}"#);
    assert!(code == 200 && body.contains("Hello there."), "{body}");
    let (code, body) = s.ask("POST", "/v1/responses", "", r#"{"input": "hi", "stream": true}"#);
    assert!(code == 200 && body.contains("event: response.completed\n"), "{body}");
    let (code, body) = s.ask("POST", "/v1/messages/count_tokens", "", &format!("{{{HI}}}"));
    assert!(code == 200 && body.starts_with("{\"input_tokens\": "), "{body}");
    for path in ["/health", "/metrics", "/settings", "/status", "/v1/models", "/props", "/slots", "/v1/status"] {
        assert_eq!(s.ask("GET", path, "", "").0, 200, "{path}");
    }
    assert_eq!(s.ask("GET", "/props?model=other", "", "").0, 404);
}

#[test]
fn bad_requests_are_told_in_the_apis_own_shape() {
    let s = Server::start(&[]);
    for (path, body, has) in [
        ("/v1/chat/completions", r#"{"messages": 5}"#, "invalid_request_error"),
        ("/v1/chat/completions", &format!("{{{HI}, \"temperature\": \"hot\"}}"), "temperature"),
        ("/v1/chat/completions", &format!("{{{HI}, \"max_completion_tokens\": \"x\"}}"), "\"param\": \"max_completion_tokens\""),
        ("/v1/messages", &format!("{{{HI}, \"stop_sequences\": 5}}"), "stop_sequences"),
        ("/v1/responses", r#"{"input": "hi", "temperature": "hot"}"#, "\"param\": \"temperature\""),
        ("/v1/responses", r#"{"input": "hi", "stop": 5}"#, "\"param\": \"stop\""),
        ("/v1/chat/completions", &format!("{{{HI}, \"stream\": \"true\"}}"), "stream must be true or false, not a string"),
        ("/v1/chat/completions", &format!("{{{HI}, \"response_format\": {{\"type\": \"xml\"}}}}"), "\"param\": \"response_format.type\""),
        ("/v1/chat/completions", &format!("{{{HI}, \"n\": 2}}"), "\"param\": \"n\""),
        ("/v1/chat/completions", &format!("{{{HI}, \"logprobs\": true}}"), "\"param\": \"logprobs\""),
        ("/v1/chat/completions", &format!("{{{HI}, \"temperature\": 2.5}}"), "\"param\": \"temperature\""),
        ("/v1/chat/completions", &format!("{{{HI}, \"tool_choice\": \"required\"}}"), "\"param\": \"tool_choice\""),
        ("/v1/chat/completions", &format!("{{{HI}, \"temperature\": 1, \"temperature\": 0}}"), "temperature"),
        ("/v1/messages", &format!("{{{HI}, \"tool_choice\": {{\"type\": \"any\"}}}}"), "{\"type\": \"error\", \"error\": {\"type\": \"invalid_request_error\""),
        ("/v1/messages", r#"{"messages": [{"role": "robot", "content": "u"}]}"#, "messages[0].role: unknown message role"),
        ("/v1/chat/completions", &format!("{{{HI}, \"model\": 5}}"), "\"param\": \"model\""),
        ("/v1/chat/completions", &format!("{{{HI}, \"repeat_penalty\": \"x\", \"repetition_penalty\": 1.1}}"), "\"param\": \"repeat_penalty\""),
        ("/v1/chat/completions", &format!("{{{HI}, \"repeat_last_n\": -1}}"), "\"param\": \"repeat_last_n\""),
        ("/v1/chat/completions", &format!("{{{HI}, \"repeat_penalty\": -3, \"repetition_penalty\": 1.1}}"), "\"param\": \"repeat_penalty\""),
        ("/v1/chat/completions", &format!("{{{HI}, \"stop\": \"a\", \"stop_sequences\": 5}}"), "\"param\": \"stop_sequences\""),
        ("/v1/responses", r#"{"input": "hi", "metadata": 5}"#, "\"param\": \"metadata\""),
        ("/v1/responses", r#"{"input": "hi", "truncation": 7}"#, "\"param\": \"truncation\""),
        ("/v1/responses", r#"{"input": "hi", "tools": [{"type": "fucntion", "name": "f"}]}"#, "\"param\": \"tools[0].type\""),
        ("/v1/responses", r#"{"input": "hi", "tool_choice": "required"}"#, "\"param\": \"tool_choice\""),
        ("/v1/responses", r#"{"input": "hi", "max_output_tokens": 0}"#, "\"param\": \"max_output_tokens\""),
    ] {
        let (code, answer) = s.ask("POST", path, "", body);
        assert!(code == 400 && answer.contains(has), "{path} {body}: {code} {answer}");
    }
    let (code, answer) = s.ask("POST", "/v1/chat/completions", "Origin: http://localhost:3000\r\nContent-Type: application/json\r\n",
        r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "/etc/hosts"}}]}]}"#);
    assert!(code == 400 && answer.contains("a web page of another origin"), "{answer}");
}

#[test]
fn a_requests_own_budget_comes_before_the_shared_one() {
    let s = Server::start(&["--script-cycle", "--script", &format!("{}</think>\n\nfine", "word ".repeat(60))]);
    assert_eq!(s.ask("POST", "/settings", "Content-Type: application/json\r\n", r#"{"defaults": {"reasoning_budget_tokens": 200}}"#).0, 200);
    for key in ["reasoning_budget_tokens", "thinking_budget_tokens"] {
        let (code, body) = s.ask("POST", "/v1/chat/completions", "", &format!("{{{HI}, \"{key}\": 3}}"));
        assert!(code == 200 && body.contains("thought about this long enough"), "{key}: {body}");
    }
}

/// `closed`: the prompt itself ends the thinking, so all of the reply is the answer.
#[test]
fn a_shared_level_gives_way_to_the_requests_own() {
    let s = Server::start(&["--script-cycle", "--script", "hello"]);
    let closed = |path: &str, req: &str| {
        let (code, body) = s.ask("POST", path, "", req);
        assert_eq!(code, 200, "{body}");
        !body.contains("\"reasoning_content\": \"hello\"") && !body.contains("reasoning_text")
    };
    for level in ["none", "low"] {
        s.ask("POST", "/settings", "Content-Type: application/json\r\n", &format!(r#"{{"defaults": {{"reasoning_effort": "{level}"}}}}"#));
        let on = r#""chat_template_kwargs": {"enable_thinking": true}"#;
        assert_eq!(closed("/v1/chat/completions", &format!("{{{HI}}}")), level == "none");
        assert_eq!(closed("/v1/chat/completions", &format!("{{{HI}, {on}}}")), false);
        assert_eq!(closed("/v1/responses", r#"{"input": "hi"}"#), level == "none");
        assert_eq!(closed("/v1/responses", &format!("{{\"input\": \"hi\", {on}}}")), false);
    }
}

const TOOL: &str = r#"{"name": "f", "parameters": {"type": "object", "properties": {"s": {"type": ["string", "null"]}, "n": {"type": "integer"}}}}"#;

fn events(body: &str) -> Vec<J> {
    body.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]").map(|l| json::loads(l).unwrap()).collect()
}

#[test]
fn usage_streams_only_when_asked_for() {
    let s = Server::start(&["--script", "ok.</think>\n\nfine"]);
    let ask = |more: &str| events(&s.ask("POST", "/v1/chat/completions", "", &format!("{{{HI}, \"stream\": true{more}}}")).1);
    assert!(ask("").iter().all(|e| e.get("usage").is_none()));
    let asked = ask(r#", "stream_options": {"include_usage": true}"#);
    let (last, rest) = asked.split_last().unwrap();
    assert!(last.get("choices").and_then(J::list).unwrap().is_empty() && num(last.get("usage").unwrap(), "completion_tokens") > 0.0);
    assert!(rest.iter().all(|e| e.get("usage") == Some(&J::Null)));
    // the monitor has it either way
    let records = s.ask("GET", "/api/requests", "", "").1;
    assert_eq!(records.matches("\"completion_tokens\": ").count(), 2, "{records}");
}

#[test]
fn a_choice_of_tool_and_one_call_at_a_time() {
    let call = |s: &str| format!("<tool_call>\n<function=f>\n<parameter=s>\n{s}\n</parameter>\n</function>\n</tool_call>");
    let s = Server::start(&["--script-cycle", "--script", &format!("ok.</think>\n\n{}\n{}", call("123"), call("true"))]);
    let chat = format!(r#""tools": [{{"type": "function", "function": {TOOL}}}]"#);
    let tool = TOOL.replacen('{', r#"{"type": "function", "#, 1);
    let anthropic = TOOL.replace("parameters", "input_schema");
    let calls = |path: &str, body: &str| {
        let (code, body) = s.ask("POST", path, "", body);
        assert_eq!(code, 200, "{body}");
        (body.matches("\\\"s\\\":\\\"").count() + body.matches("{\"s\": \"").count(), body)
    };
    for (one, n) in [(false, 2), (true, 1)] {
        let (got, body) = calls("/v1/chat/completions", &format!("{{{HI}, {chat}, \"parallel_tool_calls\": {}}}", !one));
        assert_eq!(got, n, "{body}");
        let (got, body) = calls("/v1/responses", &format!("{{\"input\": \"hi\", \"tools\": [{tool}], \"parallel_tool_calls\": {}}}", !one));
        assert_eq!(got, n, "{body}");
        let (got, body) = calls("/v1/messages", &format!("{{{HI}, \"tools\": [{anthropic}], \"tool_choice\": {{\"type\": \"auto\", \"disable_parallel_tool_use\": {one}}}}}"));
        assert_eq!(got, n, "{body}");
    }
    let (code, body) = s.ask("POST", "/v1/responses", "", &format!(r#"{{"input": "hi", "tools": [{tool}], "tool_choice": {{"type": "function", "name": "g"}}}}"#));
    assert!(code == 400 && body.contains("tool_choice names"), "{body}");
}

#[test]
fn an_answer_cut_off_by_its_limit_keeps_what_there_is() {
    let s = Server::start(&["--script", "ok.</think>\n\n{\"a\": \"one two three four five six seven\"}"]);
    let body = r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 9, "response_format": {"type": "json_object"}}"#;
    let (code, body) = s.ask("POST", "/v1/chat/completions", "", body);
    assert!(code == 200 && body.contains("\"finish_reason\": \"length\"") && body.contains("{\\\"a\\\": \\\"one"), "{code} {body}");
}

#[test]
fn the_monitor_keeps_a_request_and_its_end() {
    let s = Server::start(&["--script", "ok.</think>\n\nfine"]);
    s.ask("POST", "/v1/chat/completions", "", &format!("{{{HI}, \"stream\": true}}"));
    s.ask("POST", "/v1/chat/completions", "", r#"{"messages": 5}"#);
    let (code, body) = s.ask("GET", "/api/requests", "", "");
    assert!(code == 200 && body.contains("\"completed\"") && body.contains("\"error\""), "{body}");
    assert_eq!(s.ask("GET", "/api/requests?id=none", "", "").0, 404);
}

/// From the first byte of the request, a slow upload included, to the last of the model's output.
#[test]
fn the_monitor_times_the_whole_request() {
    let s = Server::start(&["--script", "ok.</think>\n\nfine"]);
    let slow = |path: &str, body: &str| {
        let mut c = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
        std::thread::sleep(Duration::from_millis(400)); // connected ahead of its request: not counted
        write!(c, "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        c.write_all(body.as_bytes()).unwrap();
        c.read_to_string(&mut String::new()).unwrap();
    };
    for (path, ask) in [("/v1/chat/completions", HI), ("/v1/messages", HI), ("/v1/responses", r#""input": "hi""#)] {
        for stream in [false, true] {
            slow(path, &format!("{{{ask}, \"stream\": {stream}}}"));
            let records = json::loads(&s.ask("GET", "/api/requests", "", "").1).unwrap();
            let newest = records.get("requests").and_then(J::list).unwrap().iter().max_by(|a, b| num(a, "started_at").total_cmp(&num(b, "started_at"))).unwrap();
            let (took, wall) = (num(newest, "request_s"), num(newest, "wallclock_s"));
            assert!((0.3..0.65).contains(&took) && took <= wall && num(newest, "first_token_s") >= 0.3, "{path} {stream}: {newest:?}");
            let metrics = json::loads(&s.ask("GET", "/metrics?requests=all", "", "").1).unwrap();
            let row = metrics.get("requests").and_then(J::list).unwrap().iter().find(|r| r.get("record") == newest.get("id")).unwrap();
            assert_eq!(row.get("request_s"), newest.get("request_s"));
        }
    }
    slow("/v1/chat/completions", r#"{"messages": 5}"#);
    let body = s.ask("GET", "/api/requests", "", "").1;
    assert!(body.contains("\"request_s\": null"), "{body}"); // no output, so no time of its last token
}

#[test]
fn a_client_that_left_has_no_request_time() {
    let s = Server::start(&["--script", &format!("ok.</think>\n\n{}", "word ".repeat(150)), "--script-delay", "0.05"]);
    let newest = || json::loads(&s.ask("GET", "/api/requests", "", "").1).unwrap().get("requests").and_then(J::list).unwrap()[0].clone();
    for stream in [true, false] {
        let mut c = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
        let body = format!("{{{HI}, \"stream\": {stream}}}");
        write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        std::thread::sleep(Duration::from_millis(500)); // some of it has been sent
        drop(c);
        let t = std::time::Instant::now();
        while newest().get("finished_at").is_none() {
            assert!(t.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(50));
        }
        let r = newest();
        assert!(r.get("state").and_then(J::str) == Some("disconnected") && r.get("request_s") == Some(&J::Null), "{r:?}");
        assert!(num(&r, "first_token_s") < 0.5);
    }
}

#[test]
fn a_signal_stops_it_cleanly() {
    let mut s = Server::start(&[]);
    // SAFETY: the process is this test's own child, not yet waited for.
    unsafe { libc::kill(s.child.id() as i32, libc::SIGTERM) };
    assert_eq!(s.child.wait().unwrap().code(), Some(0));
}

#[test]
fn a_bad_command_line_is_a_2_and_help_a_0() {
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_sfnx-front")).args(args).output().unwrap();
    let r = run(&["--port", "x"]);
    assert!(r.status.code() == Some(2) && r.stdout.is_empty() && String::from_utf8_lossy(&r.stderr).contains("--port must be a whole number"));
    let r = run(&["--help"]);
    assert!(r.status.code() == Some(0) && r.stdout.starts_with(b"usage: "));
    let r = run(&["--check-config", "/none.json"]);
    assert!(r.status.code() == Some(1) && r.stderr.starts_with(b"[sfnx] /none.json: "));
}
