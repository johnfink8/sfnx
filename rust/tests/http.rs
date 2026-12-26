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
        write!(c, "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{headers}Content-Length: {}\r\n\r\n{body}", body.len()).unwrap();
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
#[ignore = "needs the merge"]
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
#[ignore = "needs the merge"]
fn bad_requests_are_told_in_the_apis_own_shape() {
    let s = Server::start(&[]);
    for (path, body, has) in [
        ("/v1/chat/completions", r#"{"messages": 5}"#, "invalid_request_error"),
        ("/v1/chat/completions", &format!("{{{HI}, \"temperature\": \"hot\"}}"), "temperature"),
        ("/v1/chat/completions", &format!("{{{HI}, \"max_completion_tokens\": \"x\"}}"), "max_tokens"),
        ("/v1/messages", &format!("{{{HI}, \"stop_sequences\": 5}}"), "stop_sequences"),
        ("/v1/responses", r#"{"input": "hi", "temperature": "hot"}"#, "\"param\": \"temperature\""),
        ("/v1/responses", r#"{"input": "hi", "stop": 5}"#, "\"param\": \"stop\""),
    ] {
        let (code, answer) = s.ask("POST", path, "", body);
        assert!(code == 400 && answer.contains(has), "{path} {body}: {code} {answer}");
    }
    let (code, answer) = s.ask("POST", "/v1/chat/completions", "Origin: http://localhost:3000\r\nContent-Type: application/json\r\n",
        r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "/etc/hosts"}}]}]}"#);
    assert!(code == 400 && answer.contains("a web page of another origin"), "{answer}");
}

#[test]
#[ignore = "needs the merge"]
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
#[ignore = "needs the merge"]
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
    assert!(r.status.code() == Some(2) && r.stdout.is_empty() && String::from_utf8_lossy(&r.stderr).contains("invalid int value: 'x'"));
    let r = run(&["--help"]);
    assert!(r.status.code() == Some(0) && r.stdout.starts_with(b"usage: "));
    let r = run(&["--check-config", "/none.json"]);
    assert!(r.status.code() == Some(1) && r.stderr.starts_with(b"[sfnx] /none.json: "));
}
